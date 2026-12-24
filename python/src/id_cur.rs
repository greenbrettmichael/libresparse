//! Python `PyO3` bindings for GPU Interpolative Decomposition (`IdResult`,
//! `interpolative_decomp`) and two-sided CUR Decomposition (`CurResult`, `cur_decomp`).
//!
//! Provides interpretable, structure-preserving low-rank matrix approximations
//! (`A ≈ C Z`, `A ≈ X R`, and `A ≈ C U R`) using actual columns and rows of the input matrix.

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

/// Result of a GPU Interpolative Decomposition (ID).
///
/// Represents an interpretable, structure-preserving low-rank approximation of
/// an ``m × n`` matrix ``A`` using a subset of its actual columns or rows:
///
/// - **Column ID** (``side='column'``): ``A ≈ C @ Z`` where ``C = A[:, J]``
///   has shape ``(m, k)`` and ``Z`` has shape ``(k, n)`` with ``Z[:, J] = I_k``.
/// - **Row ID** (``side='row'``): ``A ≈ X @ R`` where ``R = A[I, :]`` has
///   shape ``(k, n)`` and ``X`` has shape ``(m, k)`` with ``X[I, :] = I_k``.
///
/// Commonly used for interpretable feature/column subset selection, fast
/// matrix-vector products on compressed operators, hierarchical (H/HSS) matrix
/// compression, and building two-sided CUR factorizations.
///
/// Attributes
/// ----------
/// side : str
///     Decomposition side: ``'column'`` or ``'row'``.
/// nrows : int
///     Number of rows ``m`` of the approximated matrix.
/// ncols : int
///     Number of columns ``n`` of the approximated matrix.
/// shape : tuple[int, int]
///     Matrix dimensions ``(nrows, ncols)``.
/// rank : int
///     Selected skeleton rank ``k``.
/// numerical_rank : int
///     Effective numerical rank used in the triangular interpolation solve
///     (``<= rank``).
/// indices : list[int]
///     Selected 0-based skeleton column indices ``J`` (column ID) or row
///     indices ``I`` (row ID).
/// skeleton : DenseMatrix
///     GPU-resident skeleton submatrix ``C = A[:, J]`` or ``R = A[I, :]``.
/// interp : DenseMatrix
///     GPU-resident interpolation matrix ``Z`` or ``X``.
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

    /// Materialize the dense low-rank ID approximation on GPU.
    ///
    /// Computes ``C @ Z`` (for ``side='column'``) or ``X @ R`` (for
    /// ``side='row'``) using GPU GEMM.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     GPU-resident dense matrix of shape ``(nrows, ncols)`` with the same
    ///     dtype and backend as the input matrix.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the GPU GEMM fails or memory allocation fails.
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

    /// Apply the low-rank ID approximation to a GPU vector: ``y = Â x``.
    ///
    /// Evaluates ``C @ (Z @ x)`` (column ID) or ``X @ (R @ x)`` (row ID) in
    /// ``O((m + n) k)`` operations without materializing the dense ``m × n``
    /// matrix.
    ///
    /// Parameters
    /// ----------
    /// x : DeviceVec
    ///     Input GPU vector of length ``ncols`` matching this result's backend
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
    ///     If `x` does not match this result's GPU backend or dtype.
    /// RuntimeError
    ///     If ``len(x) != ncols`` or GPU execution fails.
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

    /// Apply the transposed low-rank ID approximation to a GPU vector: ``y = Âᵀ x``.
    ///
    /// Evaluates ``Zᵀ @ (Cᵀ @ x)`` (column ID) or ``Rᵀ @ (Xᵀ @ x)`` (row ID)
    /// in ``O((m + n) k)`` operations on the GPU.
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
    ///     Output GPU vector of length ``ncols``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If `x` does not match this result's GPU backend or dtype.
    /// RuntimeError
    ///     If ``len(x) != nrows`` or GPU execution fails.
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

/// Result of a GPU two-sided CUR matrix decomposition (``A ≈ C @ U @ R``).
///
/// Factorizes an ``m × n`` matrix ``A`` into three GPU-resident dense factors:
///
/// - ``C = A[:, J]`` (``m × k_c``): actual columns of ``A``.
/// - ``U`` (``k_c × k_r``): small core linking matrix computed via
///   pseudoinverse least squares ``U = C⁺ A R⁺`` or intersection inversion
///   ``U = A[I, J]⁺``.
/// - ``R = A[I, :]`` (``k_r × n``): actual rows of ``A``.
///
/// Commonly used for interpretable data analysis (genomics, recommender
/// systems, document-term matrices), preserving sparsity and non-negativity
/// of the original rows and columns, and fast low-rank matrix-vector products.
///
/// Attributes
/// ----------
/// nrows : int
///     Number of rows ``m`` of ``A``.
/// ncols : int
///     Number of columns ``n`` of ``A``.
/// shape : tuple[int, int]
///     Matrix dimensions ``(nrows, ncols)``.
/// col_rank : int
///     Number of selected skeleton columns ``k_c``.
/// row_rank : int
///     Number of selected skeleton rows ``k_r``.
/// col_indices : list[int]
///     Selected 0-based column indices ``J`` of length ``col_rank``.
/// row_indices : list[int]
///     Selected 0-based row indices ``I`` of length ``row_rank``.
/// c : DenseMatrix
///     GPU-resident skeleton column matrix ``C = A[:, J]`` of shape ``(m, k_c)``.
/// u : DenseMatrix
///     GPU-resident core linking matrix ``U`` of shape ``(k_c, k_r)``.
/// r : DenseMatrix
///     GPU-resident skeleton row matrix ``R = A[I, :]`` of shape ``(k_r, n)``.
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

    /// Materialize the dense CUR approximation ``C @ U @ R`` on GPU.
    ///
    /// Computes ``(C @ U) @ R`` on the GPU using two GEMM calls.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     GPU-resident dense matrix of shape ``(nrows, ncols)`` with the same
    ///     dtype and backend as the input matrix.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If GPU memory allocation or GEMM fails.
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

    /// Apply the low-rank CUR operator to a GPU vector: ``y = C @ (U @ (R @ x))``.
    ///
    /// Evaluates the matrix-vector product in ``O((m + k_r) k_c + n k_r)``
    /// operations without materializing the dense ``m × n`` matrix.
    ///
    /// Parameters
    /// ----------
    /// x : DeviceVec
    ///     Input GPU vector of length ``ncols`` matching this result's backend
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
    ///     If `x` does not match this result's GPU backend or dtype.
    /// RuntimeError
    ///     If ``len(x) != ncols`` or GPU execution fails.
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

    /// Apply the transposed low-rank CUR operator to a GPU vector: ``y = Rᵀ (Uᵀ (Cᵀ x))``.
    ///
    /// Evaluates the transposed matrix-vector product in
    /// ``O((m + k_r) k_c + n k_r)`` operations without materializing the dense
    /// ``m × n`` matrix.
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
    ///     Output GPU vector of length ``ncols``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If `x` does not match this result's GPU backend or dtype.
    /// RuntimeError
    ///     If ``len(x) != nrows`` or GPU execution fails.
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

/// Compute a GPU Column or Row Interpolative Decomposition (ID) of a dense matrix.
///
/// Approximates a dense ``m × n`` matrix ``A`` by a rank-``k`` factorization
/// built directly from actual columns or rows of ``A``:
///
/// - Column ID (``side='column'``): ``A ≈ A[:, J] P`` where ``J`` indexes
///   ``k`` skeleton columns and ``P`` is a ``k × n`` interpolation matrix with
///   entries bounded in magnitude.
/// - Row ID (``side='row'``): ``A ≈ Q A[I, :]`` where ``I`` indexes ``k``
///   skeleton rows and ``Q`` is an ``m × k`` interpolation matrix.
///
/// Because the basis vectors are genuine columns or rows of ``A``, ID
/// preserves structural properties such as sparsity and non-negativity, making
/// it ideal for data compression, kernel matrix approximation, and building
/// hierarchical / H-matrix representations.
///
/// Parameters
/// ----------
/// a : DenseMatrix
///     Input ``m × n`` dense GPU matrix (``float32`` or ``float64``).
/// rank : int
///     Target decomposition rank ``k`` (``1 <= k <= min(m, n)``).
/// side : str, default='column'
///     Decomposition orientation: ``'column'`` (alias ``'col'``) for Column ID
///     or ``'row'`` for Row ID.
/// method : str, default='randomized'
///     Pivoting algorithm: ``'randomized'`` (alias ``'rand'``) for randomized
///     range-finder + pivoted QR (Voronin & Martinsson 2017) or ``'direct'``
///     (aliases ``'qr'``, ``'geqp3'``) for direct column-pivoted QR on ``A``.
/// oversampling : int, default=10
///     Gaussian sketch oversampling parameter ``p`` used when
///     ``method='randomized'``.
/// power_iters : int, default=2
///     Number of subspace power iterations ``q`` applied during randomized
///     range finding to improve accuracy for slowly decaying singular values.
/// tol : float, optional
///     Optional relative truncation tolerance allowing early rank termination
///     below `rank`.
/// seed : int, optional
///     Optional PRNG seed for deterministic randomized sketching.
///
/// Returns
/// -------
/// IdResult
///     GPU-resident Interpolative Decomposition containing skeleton indices,
///     skeleton matrix, and interpolation matrix.
///
/// Raises
/// ------
/// ValueError
///     If `side` or `method` is unrecognized.
/// RuntimeError
///     If `rank` is invalid or GPU decomposition fails.
///
/// References
/// ----------
/// Cheng, H., Gimbutas, Z., Martinsson, P.-G., & Rokhlin, V. (2005). "On the
/// compression of low rank matrices." *SIAM Journal on Scientific Computing*,
/// 26(4), 1389–1404.
///
/// Voronin, S., & Martinsson, P.-G. (2017). "Efficient algorithms for CUR and
/// interpolative matrix decompositions." *Advances in Computational
/// Mathematics*, 43(3), 495–516.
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

/// Compute a GPU two-sided CUR matrix decomposition ``A ≈ C U R`` of a dense matrix.
///
/// Approximates a dense ``m × n`` matrix ``A`` using actual columns and rows
/// selected from ``A``:
///
/// - ``C = A[:, J]`` is an ``m × k_c`` matrix of selected skeleton columns,
/// - ``R = A[I, :]`` is a ``k_r × n`` matrix of selected skeleton rows, and
/// - ``U`` is a small ``k_c × k_r`` core coupling matrix.
///
/// CUR decompositions are directly interpretable in terms of original data
/// columns and rows and preserve structural properties such as sparsity and
/// non-negativity, making them well suited for scientific data analysis,
/// feature selection, and kernel / integral-operator compression.
///
/// Parameters
/// ----------
/// a : DenseMatrix
///     Input ``m × n`` dense GPU matrix (``float32`` or ``float64``).
/// col_rank : int
///     Target number of skeleton columns ``k_c`` (``1 <= k_c <= min(m, n)``).
/// row_rank : int, optional
///     Target number of skeleton rows ``k_r`` (defaults to `col_rank` when
///     ``None``).
/// method : str, default='randomized'
///     Skeleton-selection algorithm: ``'randomized'`` (alias ``'rand'``) for
///     randomized range-finder + pivoted QR (Voronin & Martinsson 2017) or
///     ``'direct'`` (aliases ``'qr'``, ``'geqp3'``) for direct column-pivoted
///     QR.
/// core_method : str, default='least_squares'
///     Strategy for computing the core matrix ``U``:
///     - ``'least_squares'`` (aliases ``'ls'``, ``'pinv'``): optimal
///       Frobenius-norm fit ``U = C⁺ A R⁺``.
///     - ``'intersection'`` (alias ``'cross'``): cross-approximation core
///       ``U = A[I, J]⁺`` using only the intersection submatrix.
/// oversampling : int, default=10
///     Gaussian sketch oversampling parameter ``p`` when
///     ``method='randomized'``.
/// power_iters : int, default=2
///     Number of subspace power iterations ``q`` during randomized sketching.
/// tol : float, optional
///     Optional relative truncation tolerance for adaptive rank reduction.
/// rcond : float, optional
///     Optional relative singular-value cutoff for the truncated
///     pseudoinverse used when computing ``U``.
/// seed : int, optional
///     Optional PRNG seed for deterministic randomized sketching.
///
/// Returns
/// -------
/// CurResult
///     GPU-resident CUR factorization containing `c`, `u`, `r`, and skeleton
///     index arrays `col_indices` and `row_indices`.
///
/// Raises
/// ------
/// ValueError
///     If `method` or `core_method` is unrecognized.
/// RuntimeError
///     If ranks are invalid or GPU decomposition fails.
///
/// References
/// ----------
/// Mahoney, M. W., & Drineas, P. (2009). "CUR matrix decompositions for
/// improved data analysis." *Proceedings of the National Academy of Sciences*,
/// 106(3), 697–702.
///
/// Voronin, S., & Martinsson, P.-G. (2017). "Efficient algorithms for CUR and
/// interpolative matrix decompositions." *Advances in Computational
/// Mathematics*, 43(3), 495–516.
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
