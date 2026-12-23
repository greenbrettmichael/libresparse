//! Python `PyO3` bindings for GPU Interpolative Decomposition (`IdResult`, `interpolative_decomp`)
//! and two-sided CUR Decomposition (`CurResult`, `cur_decomp`).

use libresparse::{
    CurConfig, CurCoreMethod, CurDecomposition, DeviceVec, IdConfig, IdMethod, IdSide,
    InterpolativeDecomp, cur_decomp as core_cur_decomp,
    interpolative_decomp as core_interpolative_decomp,
};
#[cfg(feature = "cuda")]
use libresparse::CudaRuntime;
#[cfg(feature = "wgpu")]
use libresparse::WgpuRuntime;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::{ClientHandle, DenseInner, PyContext, PyDenseMatrix, PyDeviceVec, VecInner, map_err};

fn parse_id_side(s: &str) -> PyResult<IdSide> {
    match s.to_ascii_lowercase().as_str() {
        "column" | "col" => Ok(IdSide::Column),
        "row" => Ok(IdSide::Row),
        other => Err(PyValueError::new_err(format!(
            "unknown ID side `{other}` (expected 'column' or 'row')"
        ))),
    }
}

fn parse_id_method(s: &str) -> PyResult<IdMethod> {
    match s.to_ascii_lowercase().as_str() {
        "direct" | "qr" | "geqp3" => Ok(IdMethod::Direct),
        "randomized" | "rand" => Ok(IdMethod::Randomized),
        other => Err(PyValueError::new_err(format!(
            "unknown ID/CUR method `{other}` (expected 'randomized' or 'direct')"
        ))),
    }
}

fn parse_cur_core_method(s: &str) -> PyResult<CurCoreMethod> {
    match s.to_ascii_lowercase().as_str() {
        "least_squares" | "ls" | "pinv" => Ok(CurCoreMethod::LeastSquares),
        "intersection" | "cross" => Ok(CurCoreMethod::Intersection),
        other => Err(PyValueError::new_err(format!(
            "unknown CUR core_method `{other}` (expected 'least_squares' or 'intersection')"
        ))),
    }
}

// ============================================================================
// IdResult
// ============================================================================

enum IdInner {
    #[cfg(feature = "cuda")]
    CudaF32(InterpolativeDecomp<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(InterpolativeDecomp<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(InterpolativeDecomp<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(InterpolativeDecomp<WgpuRuntime, f64>),
}

/// Output of GPU Interpolative Decomposition (`A ~= C * Z` for column ID or `A ~= X * R` for row ID).
#[pyclass(name = "IdResult")]
pub struct PyIdResult {
    ctx: PyContext,
    inner: IdInner,
}

#[pymethods]
impl PyIdResult {
    /// Decomposition side: `'column'` or `'row'`.
    #[getter]
    fn side(&self) -> &'static str {
        let s = match &self.inner {
            #[cfg(feature = "cuda")]
            IdInner::CudaF32(d) => d.side,
            #[cfg(feature = "cuda")]
            IdInner::CudaF64(d) => d.side,
            #[cfg(feature = "wgpu")]
            IdInner::WgpuF32(d) => d.side,
            #[cfg(feature = "wgpu-spirv")]
            IdInner::WgpuF64(d) => d.side,
        };
        match s {
            IdSide::Column => "column",
            IdSide::Row => "row",
        }
    }

    /// Number of rows `m` of the approximated matrix.
    #[getter]
    fn nrows(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            IdInner::CudaF32(d) => d.nrows(),
            #[cfg(feature = "cuda")]
            IdInner::CudaF64(d) => d.nrows(),
            #[cfg(feature = "wgpu")]
            IdInner::WgpuF32(d) => d.nrows(),
            #[cfg(feature = "wgpu-spirv")]
            IdInner::WgpuF64(d) => d.nrows(),
        }
    }

    /// Number of columns `n` of the approximated matrix.
    #[getter]
    fn ncols(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            IdInner::CudaF32(d) => d.ncols(),
            #[cfg(feature = "cuda")]
            IdInner::CudaF64(d) => d.ncols(),
            #[cfg(feature = "wgpu")]
            IdInner::WgpuF32(d) => d.ncols(),
            #[cfg(feature = "wgpu-spirv")]
            IdInner::WgpuF64(d) => d.ncols(),
        }
    }

    /// Shape `(nrows, ncols)` of the approximated matrix.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    /// Selected factorization rank `k`.
    #[getter]
    fn rank(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            IdInner::CudaF32(d) => d.rank(),
            #[cfg(feature = "cuda")]
            IdInner::CudaF64(d) => d.rank(),
            #[cfg(feature = "wgpu")]
            IdInner::WgpuF32(d) => d.rank(),
            #[cfg(feature = "wgpu-spirv")]
            IdInner::WgpuF64(d) => d.rank(),
        }
    }

    /// Effective numerical rank used in the triangular solve (`<= rank`).
    #[getter]
    fn numerical_rank(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            IdInner::CudaF32(d) => d.numerical_rank,
            #[cfg(feature = "cuda")]
            IdInner::CudaF64(d) => d.numerical_rank,
            #[cfg(feature = "wgpu")]
            IdInner::WgpuF32(d) => d.numerical_rank,
            #[cfg(feature = "wgpu-spirv")]
            IdInner::WgpuF64(d) => d.numerical_rank,
        }
    }

    /// Selected 0-based skeleton column or row indices.
    #[getter]
    fn indices(&self) -> Vec<usize> {
        match &self.inner {
            #[cfg(feature = "cuda")]
            IdInner::CudaF32(d) => d.indices.clone(),
            #[cfg(feature = "cuda")]
            IdInner::CudaF64(d) => d.indices.clone(),
            #[cfg(feature = "wgpu")]
            IdInner::WgpuF32(d) => d.indices.clone(),
            #[cfg(feature = "wgpu-spirv")]
            IdInner::WgpuF64(d) => d.indices.clone(),
        }
    }

    /// GPU skeleton submatrix (`C = A[:, J]` for column ID, `R = A[I, :]` for row ID).
    #[getter]
    fn skeleton(&self) -> PyDenseMatrix {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (IdInner::CudaF32(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF32(d.skeleton.clone_device(client))
            }
            #[cfg(feature = "cuda")]
            (IdInner::CudaF64(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF64(d.skeleton.clone_device(client))
            }
            #[cfg(feature = "wgpu")]
            (IdInner::WgpuF32(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF32(d.skeleton.clone_device(client))
            }
            #[cfg(feature = "wgpu-spirv")]
            (IdInner::WgpuF64(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF64(d.skeleton.clone_device(client))
            }
            _ => unreachable!(),
        };
        PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        }
    }

    /// GPU interpolation matrix (`Z` for column ID, `X` for row ID).
    #[getter]
    fn interp(&self) -> PyDenseMatrix {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (IdInner::CudaF32(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF32(d.interp.clone_device(client))
            }
            #[cfg(feature = "cuda")]
            (IdInner::CudaF64(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF64(d.interp.clone_device(client))
            }
            #[cfg(feature = "wgpu")]
            (IdInner::WgpuF32(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF32(d.interp.clone_device(client))
            }
            #[cfg(feature = "wgpu-spirv")]
            (IdInner::WgpuF64(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF64(d.interp.clone_device(client))
            }
            _ => unreachable!(),
        };
        PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        }
    }

    /// Materialize the dense ID approximation on GPU (`C * Z` or `X * R`).
    fn reconstruct(&self) -> PyResult<PyDenseMatrix> {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (IdInner::CudaF32(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF32(d.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (IdInner::CudaF64(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF64(d.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (IdInner::WgpuF32(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF32(d.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (IdInner::WgpuF64(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF64(d.reconstruct(client).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Apply the low-rank ID operator on GPU: `y = A_hat @ x`.
    fn apply(&self, x: &PyDeviceVec) -> PyResult<PyDeviceVec> {
        let m = self.nrows();
        let inner = match (&self.inner, &x.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (IdInner::CudaF32(d), VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
                let mut y = DeviceVec::<CudaRuntime, f32>::zeros(client, m);
                d.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::CudaF32(y)
            }
            #[cfg(feature = "cuda")]
            (IdInner::CudaF64(d), VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
                let mut y = DeviceVec::<CudaRuntime, f64>::zeros(client, m);
                d.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::CudaF64(y)
            }
            #[cfg(feature = "wgpu")]
            (IdInner::WgpuF32(d), VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
                let mut y = DeviceVec::<WgpuRuntime, f32>::zeros(client, m);
                d.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::WgpuF32(y)
            }
            #[cfg(feature = "wgpu-spirv")]
            (IdInner::WgpuF64(d), VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
                let mut y = DeviceVec::<WgpuRuntime, f64>::zeros(client, m);
                d.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::WgpuF64(y)
            }
            _ => {
                return Err(PyTypeError::new_err(
                    "IdResult.apply: vector backend/dtype mismatch",
                ));
            }
        };
        Ok(PyDeviceVec {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Apply the transposed low-rank ID operator on GPU: `y = A_hat.T @ x`.
    fn apply_transpose(&self, x: &PyDeviceVec) -> PyResult<PyDeviceVec> {
        let n = self.ncols();
        let inner = match (&self.inner, &x.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (IdInner::CudaF32(d), VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
                let mut y = DeviceVec::<CudaRuntime, f32>::zeros(client, n);
                d.apply_transpose(client, xv, &mut y).map_err(map_err)?;
                VecInner::CudaF32(y)
            }
            #[cfg(feature = "cuda")]
            (IdInner::CudaF64(d), VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
                let mut y = DeviceVec::<CudaRuntime, f64>::zeros(client, n);
                d.apply_transpose(client, xv, &mut y).map_err(map_err)?;
                VecInner::CudaF64(y)
            }
            #[cfg(feature = "wgpu")]
            (IdInner::WgpuF32(d), VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
                let mut y = DeviceVec::<WgpuRuntime, f32>::zeros(client, n);
                d.apply_transpose(client, xv, &mut y).map_err(map_err)?;
                VecInner::WgpuF32(y)
            }
            #[cfg(feature = "wgpu-spirv")]
            (IdInner::WgpuF64(d), VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
                let mut y = DeviceVec::<WgpuRuntime, f64>::zeros(client, n);
                d.apply_transpose(client, xv, &mut y).map_err(map_err)?;
                VecInner::WgpuF64(y)
            }
            _ => {
                return Err(PyTypeError::new_err(
                    "IdResult.apply_transpose: vector backend/dtype mismatch",
                ));
            }
        };
        Ok(PyDeviceVec {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "IdResult(side='{}', shape=({}, {}), rank={}, numerical_rank={})",
            self.side(),
            self.nrows(),
            self.ncols(),
            self.rank(),
            self.numerical_rank()
        )
    }
}

// ============================================================================
// CurResult
// ============================================================================

enum CurInner {
    #[cfg(feature = "cuda")]
    CudaF32(CurDecomposition<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(CurDecomposition<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(CurDecomposition<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(CurDecomposition<WgpuRuntime, f64>),
}

/// Output of GPU two-sided CUR decomposition: `A ~= C @ U @ R`.
#[pyclass(name = "CurResult")]
pub struct PyCurResult {
    ctx: PyContext,
    inner: CurInner,
}

#[pymethods]
impl PyCurResult {
    /// Number of rows `m` of `A`.
    #[getter]
    fn nrows(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CurInner::CudaF32(d) => d.nrows(),
            #[cfg(feature = "cuda")]
            CurInner::CudaF64(d) => d.nrows(),
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF32(d) => d.nrows(),
            #[cfg(feature = "wgpu-spirv")]
            CurInner::WgpuF64(d) => d.nrows(),
        }
    }

    /// Number of columns `n` of `A`.
    #[getter]
    fn ncols(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CurInner::CudaF32(d) => d.ncols(),
            #[cfg(feature = "cuda")]
            CurInner::CudaF64(d) => d.ncols(),
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF32(d) => d.ncols(),
            #[cfg(feature = "wgpu-spirv")]
            CurInner::WgpuF64(d) => d.ncols(),
        }
    }

    /// Shape `(nrows, ncols)` of `A`.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    /// Number of selected skeleton columns `k_c`.
    #[getter]
    fn col_rank(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CurInner::CudaF32(d) => d.col_rank(),
            #[cfg(feature = "cuda")]
            CurInner::CudaF64(d) => d.col_rank(),
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF32(d) => d.col_rank(),
            #[cfg(feature = "wgpu-spirv")]
            CurInner::WgpuF64(d) => d.col_rank(),
        }
    }

    /// Number of selected skeleton rows `k_r`.
    #[getter]
    fn row_rank(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CurInner::CudaF32(d) => d.row_rank(),
            #[cfg(feature = "cuda")]
            CurInner::CudaF64(d) => d.row_rank(),
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF32(d) => d.row_rank(),
            #[cfg(feature = "wgpu-spirv")]
            CurInner::WgpuF64(d) => d.row_rank(),
        }
    }

    /// Selected 0-based column indices `J`.
    #[getter]
    fn col_indices(&self) -> Vec<usize> {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CurInner::CudaF32(d) => d.col_indices.clone(),
            #[cfg(feature = "cuda")]
            CurInner::CudaF64(d) => d.col_indices.clone(),
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF32(d) => d.col_indices.clone(),
            #[cfg(feature = "wgpu-spirv")]
            CurInner::WgpuF64(d) => d.col_indices.clone(),
        }
    }

    /// Selected 0-based row indices `I`.
    #[getter]
    fn row_indices(&self) -> Vec<usize> {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CurInner::CudaF32(d) => d.row_indices.clone(),
            #[cfg(feature = "cuda")]
            CurInner::CudaF64(d) => d.row_indices.clone(),
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF32(d) => d.row_indices.clone(),
            #[cfg(feature = "wgpu-spirv")]
            CurInner::WgpuF64(d) => d.row_indices.clone(),
        }
    }

    /// GPU skeleton column matrix `C = A[:, J]` (`m x k_c`).
    #[getter]
    fn c(&self) -> PyDenseMatrix {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CurInner::CudaF32(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF32(d.c.clone_device(client))
            }
            #[cfg(feature = "cuda")]
            (CurInner::CudaF64(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF64(d.c.clone_device(client))
            }
            #[cfg(feature = "wgpu")]
            (CurInner::WgpuF32(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF32(d.c.clone_device(client))
            }
            #[cfg(feature = "wgpu-spirv")]
            (CurInner::WgpuF64(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF64(d.c.clone_device(client))
            }
            _ => unreachable!(),
        };
        PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        }
    }

    /// GPU core linking matrix `U` (`k_c x k_r`).
    #[getter]
    fn u(&self) -> PyDenseMatrix {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CurInner::CudaF32(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF32(d.u.clone_device(client))
            }
            #[cfg(feature = "cuda")]
            (CurInner::CudaF64(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF64(d.u.clone_device(client))
            }
            #[cfg(feature = "wgpu")]
            (CurInner::WgpuF32(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF32(d.u.clone_device(client))
            }
            #[cfg(feature = "wgpu-spirv")]
            (CurInner::WgpuF64(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF64(d.u.clone_device(client))
            }
            _ => unreachable!(),
        };
        PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        }
    }

    /// GPU skeleton row matrix `R = A[I, :]` (`k_r x n`).
    #[getter]
    fn r(&self) -> PyDenseMatrix {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CurInner::CudaF32(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF32(d.r.clone_device(client))
            }
            #[cfg(feature = "cuda")]
            (CurInner::CudaF64(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF64(d.r.clone_device(client))
            }
            #[cfg(feature = "wgpu")]
            (CurInner::WgpuF32(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF32(d.r.clone_device(client))
            }
            #[cfg(feature = "wgpu-spirv")]
            (CurInner::WgpuF64(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF64(d.r.clone_device(client))
            }
            _ => unreachable!(),
        };
        PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        }
    }

    /// Materialize the dense CUR approximation `C @ U @ R` on GPU.
    fn reconstruct(&self) -> PyResult<PyDenseMatrix> {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CurInner::CudaF32(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF32(d.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (CurInner::CudaF64(d), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF64(d.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (CurInner::WgpuF32(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF32(d.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (CurInner::WgpuF64(d), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF64(d.reconstruct(client).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Apply the low-rank CUR operator on GPU: `y = C @ (U @ (R @ x))`.
    fn apply(&self, x: &PyDeviceVec) -> PyResult<PyDeviceVec> {
        let m = self.nrows();
        let inner = match (&self.inner, &x.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CurInner::CudaF32(d), VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
                let mut y = DeviceVec::<CudaRuntime, f32>::zeros(client, m);
                d.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::CudaF32(y)
            }
            #[cfg(feature = "cuda")]
            (CurInner::CudaF64(d), VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
                let mut y = DeviceVec::<CudaRuntime, f64>::zeros(client, m);
                d.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::CudaF64(y)
            }
            #[cfg(feature = "wgpu")]
            (CurInner::WgpuF32(d), VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
                let mut y = DeviceVec::<WgpuRuntime, f32>::zeros(client, m);
                d.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::WgpuF32(y)
            }
            #[cfg(feature = "wgpu-spirv")]
            (CurInner::WgpuF64(d), VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
                let mut y = DeviceVec::<WgpuRuntime, f64>::zeros(client, m);
                d.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::WgpuF64(y)
            }
            _ => {
                return Err(PyTypeError::new_err(
                    "CurResult.apply: vector backend/dtype mismatch",
                ));
            }
        };
        Ok(PyDeviceVec {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Apply the transposed low-rank CUR operator on GPU: `y = R.T @ (U.T @ (C.T @ x))`.
    fn apply_transpose(&self, x: &PyDeviceVec) -> PyResult<PyDeviceVec> {
        let n = self.ncols();
        let inner = match (&self.inner, &x.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CurInner::CudaF32(d), VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
                let mut y = DeviceVec::<CudaRuntime, f32>::zeros(client, n);
                d.apply_transpose(client, xv, &mut y).map_err(map_err)?;
                VecInner::CudaF32(y)
            }
            #[cfg(feature = "cuda")]
            (CurInner::CudaF64(d), VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
                let mut y = DeviceVec::<CudaRuntime, f64>::zeros(client, n);
                d.apply_transpose(client, xv, &mut y).map_err(map_err)?;
                VecInner::CudaF64(y)
            }
            #[cfg(feature = "wgpu")]
            (CurInner::WgpuF32(d), VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
                let mut y = DeviceVec::<WgpuRuntime, f32>::zeros(client, n);
                d.apply_transpose(client, xv, &mut y).map_err(map_err)?;
                VecInner::WgpuF32(y)
            }
            #[cfg(feature = "wgpu-spirv")]
            (CurInner::WgpuF64(d), VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
                let mut y = DeviceVec::<WgpuRuntime, f64>::zeros(client, n);
                d.apply_transpose(client, xv, &mut y).map_err(map_err)?;
                VecInner::WgpuF64(y)
            }
            _ => {
                return Err(PyTypeError::new_err(
                    "CurResult.apply_transpose: vector backend/dtype mismatch",
                ));
            }
        };
        Ok(PyDeviceVec {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "CurResult(shape=({}, {}), col_rank={}, row_rank={})",
            self.nrows(),
            self.ncols(),
            self.col_rank(),
            self.row_rank()
        )
    }
}

// ============================================================================
// Top-Level Python Functions
// ============================================================================

/// Compute a GPU Column or Row Interpolative Decomposition of a dense matrix `a`.
#[pyfunction]
#[pyo3(signature = (a, rank, side="column", method="randomized", oversampling=10, power_iters=2, tol=None, seed=None))]
#[allow(clippy::too_many_arguments)]
fn interpolative_decomp(
    a: &PyDenseMatrix,
    rank: usize,
    side: &str,
    method: &str,
    oversampling: usize,
    power_iters: usize,
    tol: Option<f64>,
    seed: Option<u64>,
) -> PyResult<PyIdResult> {
    let mut cfg = IdConfig::new(rank)
        .with_side(parse_id_side(side)?)
        .with_method(parse_id_method(method)?)
        .with_oversampling(oversampling)
        .with_power_iters(power_iters)
        .with_tol(tol);
    if let Some(s) = seed {
        cfg = cfg.with_seed(s);
    }

    let inner = match (&a.inner, a.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
            IdInner::CudaF32(core_interpolative_decomp(client, am, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "cuda")]
        (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
            IdInner::CudaF64(core_interpolative_decomp(client, am, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu")]
        (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
            IdInner::WgpuF32(core_interpolative_decomp(client, am, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu-spirv")]
        (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
            IdInner::WgpuF64(core_interpolative_decomp(client, am, &cfg).map_err(map_err)?)
        }
        _ => unreachable!(),
    };
    Ok(PyIdResult {
        ctx: a.ctx.clone(),
        inner,
    })
}

/// Compute a GPU two-sided CUR matrix decomposition `A ~= C @ U @ R` of a dense matrix `a`.
#[pyfunction]
#[pyo3(signature = (a, col_rank, row_rank=None, method="randomized", core_method="least_squares", oversampling=10, power_iters=2, tol=None, rcond=None, seed=None))]
#[allow(clippy::too_many_arguments)]
fn cur_decomp(
    a: &PyDenseMatrix,
    col_rank: usize,
    row_rank: Option<usize>,
    method: &str,
    core_method: &str,
    oversampling: usize,
    power_iters: usize,
    tol: Option<f64>,
    rcond: Option<f64>,
    seed: Option<u64>,
) -> PyResult<PyCurResult> {
    let mut cfg = CurConfig::new(col_rank)
        .with_row_rank(row_rank.unwrap_or(col_rank))
        .with_method(parse_id_method(method)?)
        .with_core_method(parse_cur_core_method(core_method)?)
        .with_oversampling(oversampling)
        .with_power_iters(power_iters)
        .with_tol(tol)
        .with_rcond(rcond);
    if let Some(s) = seed {
        cfg = cfg.with_seed(s);
    }

    let inner = match (&a.inner, a.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
            CurInner::CudaF32(core_cur_decomp(client, am, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "cuda")]
        (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
            CurInner::CudaF64(core_cur_decomp(client, am, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu")]
        (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
            CurInner::WgpuF32(core_cur_decomp(client, am, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu-spirv")]
        (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
            CurInner::WgpuF64(core_cur_decomp(client, am, &cfg).map_err(map_err)?)
        }
        _ => unreachable!(),
    };
    Ok(PyCurResult {
        ctx: a.ctx.clone(),
        inner,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyIdResult>()?;
    m.add_class::<PyCurResult>()?;
    m.add_function(wrap_pyfunction!(interpolative_decomp, m)?)?;
    m.add_function(wrap_pyfunction!(cur_decomp, m)?)?;
    Ok(())
}
