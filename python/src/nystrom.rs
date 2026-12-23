//! Python `PyO3` bindings for Randomized Nyström Low-Rank Approximation and
//! Frangella–Tropp–Udell Nyström-PCG Preconditioning (`NystromResult`, `nystrom_approx`,
//! `nystrom_pcg`, `Preconditioner.nystrom`).

use libresparse::{
    Backend, ComputeClient, DeviceVec, IterativeConfig, LibreSparseError, LinearOperator,
    NystromApprox, NystromConfig, NystromPreconditioner, NystromSketch, Result as CoreResult,
    Scalar, nystrom_approx as core_nystrom_approx, nystrom_approx_csr, nystrom_approx_dense,
    nystrom_pcg_solve,
};
#[cfg(feature = "cuda")]
use libresparse::CudaRuntime;
#[cfg(feature = "wgpu")]
use libresparse::WgpuRuntime;

use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::{
    ClientHandle, CsrInner, DenseInner, Dtype, PrecondInner, PyContext, PyCsrMatrix, PyDenseMatrix,
    PyDeviceVec, PyPreconditioner, PySolveReport, VecInner, map_err,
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

trait PyNystromScalar<R: Backend>: Scalar {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<R, Self>) -> PyDeviceVec;
    fn copy_py_vec_into(
        client: &ComputeClient<R>,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<R, Self>,
    ) -> CoreResult<()>;
}

#[cfg(feature = "cuda")]
impl PyNystromScalar<CudaRuntime> for f32 {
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
impl PyNystromScalar<CudaRuntime> for f64 {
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
impl PyNystromScalar<WgpuRuntime> for f32 {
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
impl PyNystromScalar<WgpuRuntime> for f64 {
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

struct PyCallbackLinearOp {
    ctx: PyContext,
    dim: usize,
    matvec: Py<PyAny>,
}

impl<R: Backend, F: PyNystromScalar<R>> LinearOperator<R, F> for PyCallbackLinearOp {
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
// NystromResult Class
// ============================================================================

enum NystromInner {
    #[cfg(feature = "cuda")]
    CudaF32(NystromApprox<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(NystromApprox<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(NystromApprox<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(NystromApprox<WgpuRuntime, f64>),
}

/// Output of randomized Nyström approximation: `A ≈ U * diag(eigenvalues) * U^T`.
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
            #[cfg(feature = "cuda")]
            NystromInner::CudaF32(a) => a.nrows(),
            #[cfg(feature = "cuda")]
            NystromInner::CudaF64(a) => a.nrows(),
            #[cfg(feature = "wgpu")]
            NystromInner::WgpuF32(a) => a.nrows(),
            #[cfg(feature = "wgpu-spirv")]
            NystromInner::WgpuF64(a) => a.nrows(),
        }
    }

    /// Approximation rank `k`.
    #[getter]
    fn rank(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            NystromInner::CudaF32(a) => a.rank(),
            #[cfg(feature = "cuda")]
            NystromInner::CudaF64(a) => a.rank(),
            #[cfg(feature = "wgpu")]
            NystromInner::WgpuF32(a) => a.rank(),
            #[cfg(feature = "wgpu-spirv")]
            NystromInner::WgpuF64(a) => a.rank(),
        }
    }

    /// GPU-resident `DeviceVec` of the top `k` approximate eigenvalues (descending).
    #[getter]
    fn eigenvalues(&self) -> PyResult<PyDeviceVec> {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (NystromInner::CudaF32(a), ClientHandle::Cuda { client, .. }) => {
                VecInner::CudaF32(a.eigenvalues.clone_device(client))
            }
            #[cfg(feature = "cuda")]
            (NystromInner::CudaF64(a), ClientHandle::Cuda { client, .. }) => {
                VecInner::CudaF64(a.eigenvalues.clone_device(client))
            }
            #[cfg(feature = "wgpu")]
            (NystromInner::WgpuF32(a), ClientHandle::Wgpu { client, .. }) => {
                VecInner::WgpuF32(a.eigenvalues.clone_device(client))
            }
            #[cfg(feature = "wgpu-spirv")]
            (NystromInner::WgpuF64(a), ClientHandle::Wgpu { client, .. }) => {
                VecInner::WgpuF64(a.eigenvalues.clone_device(client))
            }
            _ => unreachable!(),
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
            #[cfg(feature = "cuda")]
            NystromInner::CudaF32(a) => a.eigenvalues_host.clone(),
            #[cfg(feature = "cuda")]
            NystromInner::CudaF64(a) => a.eigenvalues_host.clone(),
            #[cfg(feature = "wgpu")]
            NystromInner::WgpuF32(a) => a.eigenvalues_host.clone(),
            #[cfg(feature = "wgpu-spirv")]
            NystromInner::WgpuF64(a) => a.eigenvalues_host.clone(),
        }
    }

    /// GPU-resident `DenseMatrix` (`n x k`) of orthonormal approximate eigenvectors `U`.
    #[getter]
    fn eigenvectors(&self) -> PyResult<PyDenseMatrix> {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (NystromInner::CudaF32(a), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF32(a.eigenvectors.clone_device(client))
            }
            #[cfg(feature = "cuda")]
            (NystromInner::CudaF64(a), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF64(a.eigenvectors.clone_device(client))
            }
            #[cfg(feature = "wgpu")]
            (NystromInner::WgpuF32(a), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF32(a.eigenvectors.clone_device(client))
            }
            #[cfg(feature = "wgpu-spirv")]
            (NystromInner::WgpuF64(a), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF64(a.eigenvectors.clone_device(client))
            }
            _ => unreachable!(),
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
            #[cfg(feature = "cuda")]
            NystromInner::CudaF32(a) => a.tail_eigenvalue,
            #[cfg(feature = "cuda")]
            NystromInner::CudaF64(a) => a.tail_eigenvalue,
            #[cfg(feature = "wgpu")]
            NystromInner::WgpuF32(a) => a.tail_eigenvalue,
            #[cfg(feature = "wgpu-spirv")]
            NystromInner::WgpuF64(a) => a.tail_eigenvalue,
        }
    }

    /// Stabilization shift `nu` used during factorization.
    #[getter]
    fn shift_used(&self) -> f64 {
        match &self.inner {
            #[cfg(feature = "cuda")]
            NystromInner::CudaF32(a) => a.shift_used,
            #[cfg(feature = "cuda")]
            NystromInner::CudaF64(a) => a.shift_used,
            #[cfg(feature = "wgpu")]
            NystromInner::WgpuF32(a) => a.shift_used,
            #[cfg(feature = "wgpu-spirv")]
            NystromInner::WgpuF64(a) => a.shift_used,
        }
    }

    /// Estimate the effective dimension `d_eff(mu) = sum_i lam_i / (lam_i + mu)`.
    fn effective_dimension(&self, mu: f64) -> f64 {
        match &self.inner {
            #[cfg(feature = "cuda")]
            NystromInner::CudaF32(a) => a.effective_dimension(mu),
            #[cfg(feature = "cuda")]
            NystromInner::CudaF64(a) => a.effective_dimension(mu),
            #[cfg(feature = "wgpu")]
            NystromInner::WgpuF32(a) => a.effective_dimension(mu),
            #[cfg(feature = "wgpu-spirv")]
            NystromInner::WgpuF64(a) => a.effective_dimension(mu),
        }
    }

    /// Apply the low-rank Nyström surrogate on GPU: `y = U * diag(eigenvalues) * (U^T * x)`.
    fn apply(&self, x: &PyDeviceVec) -> PyResult<PyDeviceVec> {
        let n = self.nrows();
        let inner = match (&self.inner, &x.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                NystromInner::CudaF32(a),
                VecInner::CudaF32(xv),
                ClientHandle::Cuda { client, .. },
            ) => {
                let mut y = DeviceVec::<CudaRuntime, f32>::zeros(client, n);
                a.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::CudaF32(y)
            }
            #[cfg(feature = "cuda")]
            (
                NystromInner::CudaF64(a),
                VecInner::CudaF64(xv),
                ClientHandle::Cuda { client, .. },
            ) => {
                let mut y = DeviceVec::<CudaRuntime, f64>::zeros(client, n);
                a.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::CudaF64(y)
            }
            #[cfg(feature = "wgpu")]
            (
                NystromInner::WgpuF32(a),
                VecInner::WgpuF32(xv),
                ClientHandle::Wgpu { client, .. },
            ) => {
                let mut y = DeviceVec::<WgpuRuntime, f32>::zeros(client, n);
                a.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::WgpuF32(y)
            }
            #[cfg(feature = "wgpu-spirv")]
            (
                NystromInner::WgpuF64(a),
                VecInner::WgpuF64(xv),
                ClientHandle::Wgpu { client, .. },
            ) => {
                let mut y = DeviceVec::<WgpuRuntime, f64>::zeros(client, n);
                a.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::WgpuF64(y)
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

    /// Materialize the dense `n x n` Nyström approximation `U * diag(eigenvalues) * U^T` on GPU.
    fn reconstruct_dense(&self) -> PyResult<PyDenseMatrix> {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (NystromInner::CudaF32(a), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF32(a.reconstruct_dense(client).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (NystromInner::CudaF64(a), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF64(a.reconstruct_dense(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (NystromInner::WgpuF32(a), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF32(a.reconstruct_dense(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (NystromInner::WgpuF64(a), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF64(a.reconstruct_dense(client).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Build a GPU `Preconditioner` from this Nyström approximation for `(A + mu * I) x = b`
    /// without re-sketching `A`.
    #[pyo3(signature = (mu=0.0))]
    fn to_preconditioner(&self, mu: f64) -> PyResult<PyPreconditioner> {
        let n = self.nrows();
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (NystromInner::CudaF32(a), ClientHandle::Cuda { client, .. }) => {
                let cloned = NystromApprox {
                    eigenvalues: a.eigenvalues.clone_device(client),
                    eigenvalues_host: a.eigenvalues_host.clone(),
                    eigenvectors: a.eigenvectors.clone_device(client),
                    tail_eigenvalue: a.tail_eigenvalue,
                    shift_used: a.shift_used,
                };
                PrecondInner::CudaF32(Box::new(
                    NystromPreconditioner::from_approx(client, cloned, mu).map_err(map_err)?,
                ))
            }
            #[cfg(feature = "cuda")]
            (NystromInner::CudaF64(a), ClientHandle::Cuda { client, .. }) => {
                let cloned = NystromApprox {
                    eigenvalues: a.eigenvalues.clone_device(client),
                    eigenvalues_host: a.eigenvalues_host.clone(),
                    eigenvectors: a.eigenvectors.clone_device(client),
                    tail_eigenvalue: a.tail_eigenvalue,
                    shift_used: a.shift_used,
                };
                PrecondInner::CudaF64(Box::new(
                    NystromPreconditioner::from_approx(client, cloned, mu).map_err(map_err)?,
                ))
            }
            #[cfg(feature = "wgpu")]
            (NystromInner::WgpuF32(a), ClientHandle::Wgpu { client, .. }) => {
                let cloned = NystromApprox {
                    eigenvalues: a.eigenvalues.clone_device(client),
                    eigenvalues_host: a.eigenvalues_host.clone(),
                    eigenvectors: a.eigenvectors.clone_device(client),
                    tail_eigenvalue: a.tail_eigenvalue,
                    shift_used: a.shift_used,
                };
                PrecondInner::WgpuF32(Box::new(
                    NystromPreconditioner::from_approx(client, cloned, mu).map_err(map_err)?,
                ))
            }
            #[cfg(feature = "wgpu-spirv")]
            (NystromInner::WgpuF64(a), ClientHandle::Wgpu { client, .. }) => {
                let cloned = NystromApprox {
                    eigenvalues: a.eigenvalues.clone_device(client),
                    eigenvalues_host: a.eigenvalues_host.clone(),
                    eigenvectors: a.eigenvectors.clone_device(client),
                    tail_eigenvalue: a.tail_eigenvalue,
                    shift_used: a.shift_used,
                };
                PrecondInner::WgpuF64(Box::new(
                    NystromPreconditioner::from_approx(client, cloned, mu).map_err(map_err)?,
                ))
            }
            _ => unreachable!(),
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

/// Compute a shifted/truncated randomized Nyström approximation `A ≈ U * diag(lambda) * U^T`.
///
/// `a` may be a `CsrMatrix`, a `DenseMatrix`, or a Python matrix-free callable
/// `matvec(x: DeviceVec) -> DeviceVec` (in which case `ctx` and `dim` must be provided).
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
        let inner = match (&csr.inner, csr.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => {
                NystromInner::CudaF32(nystrom_approx_csr(client, m, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => {
                NystromInner::CudaF64(nystrom_approx_csr(client, m, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => {
                NystromInner::WgpuF32(nystrom_approx_csr(client, m, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => {
                NystromInner::WgpuF64(nystrom_approx_csr(client, m, cfg).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        return Ok(PyNystromResult {
            ctx: csr.ctx.clone(),
            dtype: dt,
            inner,
        });
    }

    if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
        let dt = dense.dtype_enum();
        let inner = match (&dense.inner, dense.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => {
                NystromInner::CudaF32(nystrom_approx_dense(client, m, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => {
                NystromInner::CudaF64(nystrom_approx_dense(client, m, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (DenseInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => {
                NystromInner::WgpuF32(nystrom_approx_dense(client, m, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (DenseInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => {
                NystromInner::WgpuF64(nystrom_approx_dense(client, m, cfg).map_err(map_err)?)
            }
            _ => unreachable!(),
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
        let op = PyCallbackLinearOp {
            ctx: ctx.clone(),
            dim,
            matvec: a.clone().unbind(),
        };
        let inner = match (ctx.handle.as_ref(), dt) {
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F32) => NystromInner::CudaF32(
                core_nystrom_approx::<CudaRuntime, f32, _>(client, &op, cfg).map_err(map_err)?,
            ),
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => NystromInner::CudaF64(
                core_nystrom_approx::<CudaRuntime, f64, _>(client, &op, cfg).map_err(map_err)?,
            ),
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => NystromInner::WgpuF32(
                core_nystrom_approx::<WgpuRuntime, f32, _>(client, &op, cfg).map_err(map_err)?,
            ),
            #[cfg(feature = "wgpu-spirv")]
            (ClientHandle::Wgpu { client, spirv: true }, Dtype::F64) => NystromInner::WgpuF64(
                core_nystrom_approx::<WgpuRuntime, f64, _>(client, &op, cfg).map_err(map_err)?,
            ),
            _ => {
                return Err(PyRuntimeError::new_err(
                    "requested dtype is not supported on this backend",
                ));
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
        let inner = match (&csr.inner, csr.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF32(
                Box::new(NystromPreconditioner::from_csr(client, m, mu, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF64(
                Box::new(NystromPreconditioner::from_csr(client, m, mu, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF32(
                Box::new(NystromPreconditioner::from_csr(client, m, mu, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF64(
                Box::new(NystromPreconditioner::from_csr(client, m, mu, cfg).map_err(map_err)?),
            ),
            _ => unreachable!(),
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
        let inner = match (&dense.inner, dense.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF32(
                Box::new(NystromPreconditioner::from_dense(client, m, mu, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF64(
                Box::new(NystromPreconditioner::from_dense(client, m, mu, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu")]
            (DenseInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF32(
                Box::new(NystromPreconditioner::from_dense(client, m, mu, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (DenseInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF64(
                Box::new(NystromPreconditioner::from_dense(client, m, mu, cfg).map_err(map_err)?),
            ),
            _ => unreachable!(),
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

/// Solve `(A + mu * I) x = b` on GPU using Frangella–Tropp–Udell Nyström-PCG.
///
/// Supports `CsrMatrix` and `DenseMatrix`. Returns `(x: DeviceVec, report: SolveReport)`.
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
        let (x_inner, rep) = match (&csr.inner, &b.inner, csr.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(am), VecInner::CudaF32(bv), ClientHandle::Cuda { client, .. }) => {
                let mut x = DeviceVec::<CudaRuntime, f32>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::CudaF32(x), rep)
            }
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(am), VecInner::CudaF64(bv), ClientHandle::Cuda { client, .. }) => {
                let mut x = DeviceVec::<CudaRuntime, f64>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::CudaF64(x), rep)
            }
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(am), VecInner::WgpuF32(bv), ClientHandle::Wgpu { client, .. }) => {
                let mut x = DeviceVec::<WgpuRuntime, f32>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::WgpuF32(x), rep)
            }
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(am), VecInner::WgpuF64(bv), ClientHandle::Wgpu { client, .. }) => {
                let mut x = DeviceVec::<WgpuRuntime, f64>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::WgpuF64(x), rep)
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
        let (x_inner, rep) = match (&dense.inner, &b.inner, dense.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                DenseInner::CudaF32(am),
                VecInner::CudaF32(bv),
                ClientHandle::Cuda { client, .. },
            ) => {
                let mut x = DeviceVec::<CudaRuntime, f32>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::CudaF32(x), rep)
            }
            #[cfg(feature = "cuda")]
            (
                DenseInner::CudaF64(am),
                VecInner::CudaF64(bv),
                ClientHandle::Cuda { client, .. },
            ) => {
                let mut x = DeviceVec::<CudaRuntime, f64>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::CudaF64(x), rep)
            }
            #[cfg(feature = "wgpu")]
            (
                DenseInner::WgpuF32(am),
                VecInner::WgpuF32(bv),
                ClientHandle::Wgpu { client, .. },
            ) => {
                let mut x = DeviceVec::<WgpuRuntime, f32>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::WgpuF32(x), rep)
            }
            #[cfg(feature = "wgpu-spirv")]
            (
                DenseInner::WgpuF64(am),
                VecInner::WgpuF64(bv),
                ClientHandle::Wgpu { client, .. },
            ) => {
                let mut x = DeviceVec::<WgpuRuntime, f64>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::WgpuF64(x), rep)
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
