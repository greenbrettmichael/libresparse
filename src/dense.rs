//! Column-major dense matrix container and BLAS/LAPACK layout descriptors.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas2::gemv;
use crate::error::{LibreSparseError, Result};
use crate::pcg::LinearOperator;
use crate::types::{DeviceVec, WORKGROUP_SIZE, best_vector_size, launch_config_1d};

/// Matrix transposition specifier (matching BLAS `CBLAS_TRANSPOSE` / `cublasOperation_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Transpose {
    /// Use the matrix as-is ($A$).
    NoTrans,
    /// Use the transpose of the matrix ($A^T$).
    Trans,
}

/// Triangular storage selector (matching BLAS `CBLAS_UPLO` / `cublasFillMode_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Uplo {
    /// Lower triangle (`row >= col`).
    Lower,
    /// Upper triangle (`row <= col`).
    Upper,
}

/// Diagonal type selector for triangular matrices (matching BLAS `CBLAS_DIAG`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Diag {
    /// Use the explicitly stored diagonal entries of the matrix.
    NonUnit,
    /// Treat the diagonal entries as implicitly equal to `1.0` without reading them.
    Unit,
}

/// Side selector for triangular solve `trsm` (matching BLAS `CBLAS_SIDE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// Solve $\operatorname{op}(A)\, X = \alpha B$.
    Left,
    /// Solve $X\, \operatorname{op}(A) = \alpha B$.
    Right,
}

#[cube(launch_unchecked)]
fn dense_fill_kernel<F: Float + CubeElement, N: Size>(
    out: &mut Array<Vector<F, N>>,
    value: F,
    n_vecs: u32,
) {
    let v = Vector::<F, N>::new(value);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        out[i] = v;
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_identity_kernel<F: Float>(out: &mut Array<F>, n: u32, ld: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n_usize = n as usize;
    let ld_usize = ld as usize;
    let total = n_usize * n_usize;
    while idx < total {
        let row = idx % n_usize;
        let col = idx / n_usize;
        let val = if row == col { F::new(1.0) } else { F::new(0.0) };
        out[row + col * ld_usize] = val;
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_copy_strided_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
    nrows: u32,
    ncols: u32,
    src_ld: u32,
    dst_ld: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows as usize;
    let total = m * (ncols as usize);
    let sld = src_ld as usize;
    let dld = dst_ld as usize;
    while idx < total {
        let row = idx % m;
        let col = idx / m;
        dst[row + col * dld] = src[row + col * sld];
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_scale_submatrix_kernel<F: Float + CubeElement>(
    a: &mut Array<F>,
    alpha: F,
    offset: u32,
    nrows: u32,
    ncols: u32,
    ld: u32,
    #[comptime] zero_overwrite: bool,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows as usize;
    let total = m * (ncols as usize);
    let base = offset as usize;
    let ldu = ld as usize;
    while idx < total {
        let row = idx % m;
        let col = idx / m;
        let pos = base + row + col * ldu;
        if comptime!(zero_overwrite) {
            a[pos] = F::new(0.0);
        } else {
            a[pos] *= alpha;
        }
        idx += stride;
    }
}

/// Lightweight copyable descriptor for a device buffer, used to build CubeCL [`ArrayArg`]s
/// across multiple submatrix kernel launches without cloning [`ArrayArg`].
#[derive(Clone, Copy)]
pub(crate) struct RawBuf<'a> {
    pub handle: &'a Handle,
    pub len: usize,
}

impl<'a> RawBuf<'a> {
    #[inline]
    pub fn new(handle: &'a Handle, len: usize) -> Self {
        Self {
            handle,
            len: len.max(1),
        }
    }

    #[inline]
    pub fn as_arg<R: Runtime>(self) -> ArrayArg<R> {
        // SAFETY: callers guarantee `handle` has at least `len` elements of the kernel's element type.
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), self.len) }
    }

    #[inline]
    pub fn as_vec4_arg<R: Runtime>(self) -> ArrayArg<R> {
        // SAFETY: callers guarantee `handle` has at least `len` scalar elements (aligned to 4).
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), (self.len / 4).max(1)) }
    }

    #[inline]
    pub fn as_vec_arg<R: Runtime>(self, vec_size: usize) -> ArrayArg<R> {
        // SAFETY: callers guarantee `handle` has at least `len` scalar elements (aligned to `vec_size`).
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), (self.len / vec_size).max(1)) }
    }
}

/// Scale or zero an `nrows x ncols` column-major submatrix in-place on device.
///
/// When `alpha == 0.0`, entries are overwritten with `0.0` without reading prior values (NaN-safe).
pub(crate) fn scale_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: RawBuf<'_>,
    offset: usize,
    nrows: usize,
    ncols: usize,
    ld: usize,
    alpha: F,
) {
    let total = nrows * ncols;
    if total == 0 {
        return;
    }
    let zero_overwrite = alpha == F::new(0.0);
    if !zero_overwrite && alpha == F::new(1.0) {
        return;
    }
    let (cube_count, cube_dim) = launch_config_1d(total);
    unsafe {
        dense_scale_submatrix_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            a.as_arg(),
            alpha,
            offset as u32,
            nrows as u32,
            ncols as u32,
            ld as u32,
            zero_overwrite,
        );
    }
}

/// Column-major dense matrix residing in device memory.
///
/// Element `(row, col)` (0-based, `0 <= row < nrows`, `0 <= col < ncols`) is stored at linear
/// index `row + col * ld`, matching BLAS, LAPACK, cuBLAS, and cuSOLVER conventions.
pub struct DenseMatrix<R: Runtime, F: Float> {
    handle: Handle,
    nrows: usize,
    ncols: usize,
    ld: usize,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float> DenseMatrix<R, F> {
    /// Number of rows (`m`).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns (`n`).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Leading dimension (column stride in elements; always `>= nrows`).
    #[inline]
    pub fn ld(&self) -> usize {
        self.ld
    }

    /// Zero-copy view of the first `k` columns (`k <= self.ncols`) sharing the underlying handle.
    #[inline]
    pub(crate) fn prefix_cols_view(&self, k: usize) -> Self {
        debug_assert!(k <= self.ncols);
        Self {
            handle: self.handle.clone(),
            nrows: self.nrows,
            ncols: k,
            ld: self.ld,
            _marker: PhantomData,
        }
    }

    /// Returns `true` if the matrix has zero rows or zero columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    /// Total number of allocated storage elements (`ld * ncols`, or at least `1` when empty).
    #[inline]
    pub fn storage_len(&self) -> usize {
        self.ld.saturating_mul(self.ncols).max(1)
    }

    /// Underlying CubeCL buffer handle.
    #[inline]
    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Construct a CubeCL [`ArrayArg`] referencing this matrix's full storage buffer.
    #[inline]
    pub fn as_array_arg(&self) -> ArrayArg<R> {
        // SAFETY: `self.handle` was allocated with at least `self.storage_len()` elements of `F`.
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), self.storage_len()) }
    }

    #[inline]
    pub(crate) fn raw_buf(&self) -> RawBuf<'_> {
        RawBuf::new(&self.handle, self.storage_len())
    }
}

impl<R: Runtime, F: Float + CubeElement> DenseMatrix<R, F> {
    /// Allocate a tightly packed (`ld = nrows`) column-major matrix from a host slice.
    pub fn from_col_major(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        data: &[F],
    ) -> Result<Self> {
        let expected = nrows.checked_mul(ncols).ok_or_else(|| {
            LibreSparseError::InvalidMatrix("matrix dimensions overflow usize".to_string())
        })?;
        if data.len() != expected {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::from_col_major",
                expected,
                actual: data.len(),
            });
        }
        let handle = if expected == 0 {
            client.empty(size_of::<F>())
        } else {
            client.create_from_slice(F::as_bytes(data))
        };
        Ok(Self {
            handle,
            nrows,
            ncols,
            ld: nrows,
            _marker: PhantomData,
        })
    }

    /// Allocate a column-major matrix with an explicit leading dimension `ld >= nrows`.
    pub fn from_col_major_ld(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        ld: usize,
        data: &[F],
    ) -> Result<Self> {
        if ld < nrows {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "leading dimension ld ({ld}) must be >= nrows ({nrows})"
            )));
        }
        let expected = ld.checked_mul(ncols).ok_or_else(|| {
            LibreSparseError::InvalidMatrix("matrix storage size overflows usize".to_string())
        })?;
        if data.len() != expected {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::from_col_major_ld",
                expected,
                actual: data.len(),
            });
        }
        let handle = if expected == 0 {
            client.empty(size_of::<F>())
        } else {
            client.create_from_slice(F::as_bytes(data))
        };
        Ok(Self {
            handle,
            nrows,
            ncols,
            ld,
            _marker: PhantomData,
        })
    }

    /// Allocate a column-major device matrix initialized from a row-major host slice.
    pub fn from_row_major(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        data: &[F],
    ) -> Result<Self> {
        let expected = nrows.checked_mul(ncols).ok_or_else(|| {
            LibreSparseError::InvalidMatrix("matrix dimensions overflow usize".to_string())
        })?;
        if data.len() != expected {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::from_row_major",
                expected,
                actual: data.len(),
            });
        }
        if expected == 0 {
            return Ok(Self::uninit(client, nrows, ncols));
        }
        let mut col_major = vec![F::new(0.0); expected];
        for row in 0..nrows {
            for col in 0..ncols {
                col_major[row + col * nrows] = data[row * ncols + col];
            }
        }
        Self::from_col_major(client, nrows, ncols, &col_major)
    }

    /// Allocate an uninitialized tightly packed (`ld = nrows`) column-major device matrix.
    pub fn uninit(client: &ComputeClient<R>, nrows: usize, ncols: usize) -> Self {
        let alloc_elems = nrows.saturating_mul(ncols).max(1);
        let handle = client.empty(alloc_elems * size_of::<F>());
        Self {
            handle,
            nrows,
            ncols,
            ld: nrows,
            _marker: PhantomData,
        }
    }

    /// Wrap an existing tightly packed (`ld = nrows`) device handle as a [`DenseMatrix`].
    #[inline]
    pub(crate) fn from_raw_handle(handle: Handle, nrows: usize, ncols: usize) -> Self {
        Self {
            handle,
            nrows,
            ncols,
            ld: nrows,
            _marker: PhantomData,
        }
    }

    /// Allocate a tightly packed matrix filled with `value` directly on device.
    pub fn fill(client: &ComputeClient<R>, nrows: usize, ncols: usize, value: F) -> Self {
        let mat = Self::uninit(client, nrows, ncols);
        let total = nrows * ncols;
        if total > 0 {
            let vec_size = best_vector_size::<F>(total);
            let n_vecs = total / vec_size;
            let (cube_count, cube_dim) = launch_config_1d(n_vecs);
            unsafe {
                dense_fill_kernel::launch_unchecked::<F, R>(
                    client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    mat.as_array_arg(),
                    value,
                    n_vecs as u32,
                );
            }
        }
        mat
    }

    /// Allocate a zero-initialized tightly packed (`ld = nrows`) device matrix.
    pub fn zeros(client: &ComputeClient<R>, nrows: usize, ncols: usize) -> Self {
        Self::fill(client, nrows, ncols, F::new(0.0))
    }

    /// Allocate an `n x n` identity matrix directly on device.
    pub fn identity(client: &ComputeClient<R>, n: usize) -> Self {
        let mat = Self::uninit(client, n, n);
        let total = n * n;
        if total > 0 {
            let (cube_count, cube_dim) = launch_config_1d(total);
            unsafe {
                dense_identity_kernel::launch_unchecked::<F, R>(
                    client,
                    cube_count,
                    cube_dim,
                    mat.as_array_arg(),
                    n as u32,
                    mat.ld as u32,
                );
            }
        }
        mat
    }

    /// Copy matrix entries back to host in tightly packed column-major order (`nrows * ncols`).
    pub fn to_col_major_vec(&self, client: &ComputeClient<R>) -> Result<Vec<F>> {
        if self.is_empty() {
            return Ok(Vec::new());
        }
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let slice = F::from_bytes(&bytes);
        let storage_needed = self.ld * self.ncols;
        if slice.len() < storage_needed {
            return Err(LibreSparseError::DeviceError(format!(
                "short read: expected {} elements, got {}",
                storage_needed,
                slice.len()
            )));
        }
        if self.ld == self.nrows {
            Ok(slice[..self.nrows * self.ncols].to_vec())
        } else {
            let mut out = Vec::with_capacity(self.nrows * self.ncols);
            for col in 0..self.ncols {
                let start = col * self.ld;
                out.extend_from_slice(&slice[start..start + self.nrows]);
            }
            Ok(out)
        }
    }

    /// Copy matrix entries back to host in tightly packed row-major order (`nrows * ncols`).
    pub fn to_row_major_vec(&self, client: &ComputeClient<R>) -> Result<Vec<F>> {
        let col_major = self.to_col_major_vec(client)?;
        if col_major.is_empty() {
            return Ok(col_major);
        }
        let mut out = vec![F::new(0.0); self.nrows * self.ncols];
        for col in 0..self.ncols {
            for row in 0..self.nrows {
                out[row * self.ncols + col] = col_major[row + col * self.nrows];
            }
        }
        Ok(out)
    }

    /// Copy entries from `src` into `self` entirely on device (supports differing `ld`).
    pub fn copy_from(&mut self, client: &ComputeClient<R>, src: &Self) -> Result<()> {
        if self.nrows != src.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::copy_from (nrows)",
                expected: self.nrows,
                actual: src.nrows,
            });
        }
        if self.ncols != src.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::copy_from (ncols)",
                expected: self.ncols,
                actual: src.ncols,
            });
        }
        let total = self.nrows * self.ncols;
        if total == 0 {
            return Ok(());
        }
        let (cube_count, cube_dim) = launch_config_1d(total);
        unsafe {
            dense_copy_strided_kernel::launch_unchecked::<F, R>(
                client,
                cube_count,
                cube_dim,
                src.as_array_arg(),
                self.as_array_arg(),
                self.nrows as u32,
                self.ncols as u32,
                src.ld as u32,
                self.ld as u32,
            );
        }
        Ok(())
    }

    /// Allocate a fresh tightly packed (`ld = nrows`) device copy of this matrix.
    pub fn clone_device(&self, client: &ComputeClient<R>) -> Self {
        let mut out = Self::uninit(client, self.nrows, self.ncols);
        if !self.is_empty() {
            // Dimensions match by construction.
            let _ = out.copy_from(client, self);
        }
        out
    }

    /// Launch configuration helper for 1D elementwise dense operations.
    #[allow(dead_code)]
    pub(crate) fn block_1d(n: usize) -> (CubeCount, CubeDim) {
        let blocks = (n as u64).div_ceil(WORKGROUP_SIZE as u64).max(1) as u32;
        (
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
        )
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> LinearOperator<R, F>
    for DenseMatrix<R, F>
{
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if self.nrows != self.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::apply (matrix must be square)",
                expected: self.nrows,
                actual: self.ncols,
            });
        }
        gemv(client, Transpose::NoTrans, F::new(1.0), self, x, F::new(0.0), y)
    }
}

#[cube(launch_unchecked)]
fn dense_cast_strided_kernel<Src: Float, Dst: Float>(
    src: &Array<Src>,
    dst: &mut Array<Dst>,
    nrows_u32: u32,
    ncols_u32: u32,
    src_ld_u32: u32,
    dst_ld_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let total = nrows * (ncols_u32 as usize);
    let src_ld = src_ld_u32 as usize;
    let dst_ld = dst_ld_u32 as usize;
    while idx < total {
        let col = idx / nrows;
        let row = idx - col * nrows;
        dst[row + col * dst_ld] = Dst::cast_from(src[row + col * src_ld]);
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_add_diag_scalar_kernel<F: Float + CubeElement>(
    a: &mut Array<F>,
    lambda: F,
    n_u32: u32,
    ld_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    while i < n {
        a[i + i * ld] += lambda;
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_add_diag_vec_kernel<F: Float + CubeElement>(
    a: &mut Array<F>,
    diag: &Array<F>,
    lambda: F,
    n_u32: u32,
    ld_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    while i < n {
        a[i + i * ld] += lambda * diag[i];
        i += stride;
    }
}

/// Cast a dense matrix elementwise from `Src` to `Dst` (e.g., `f64 -> f32` for mixed-precision solves).
pub fn cast_dense<R: Runtime, Src: Float + CubeElement, Dst: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, Src>,
) -> DenseMatrix<R, Dst> {
    let dst = DenseMatrix::<R, Dst>::uninit(client, src.nrows(), src.ncols());
    let total = src.nrows() * src.ncols();
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            dense_cast_strided_kernel::launch_unchecked::<Src, Dst, R>(
                client,
                cc,
                cd,
                src.as_array_arg(),
                dst.as_array_arg(),
                src.nrows() as u32,
                src.ncols() as u32,
                src.ld() as u32,
                dst.ld() as u32,
            );
        }
    }
    dst
}

/// Add a diagonal damping shift in-place on device:
/// `A[i, i] <- A[i, i] + lambda * diag[i]` (or `A[i, i] + lambda` when `diag` is `None`).
pub fn dense_add_diagonal<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
    lambda: F,
    diag: Option<&DeviceVec<R, F>>,
) -> Result<()> {
    let n = a.nrows().min(a.ncols());
    if let Some(d) = diag {
        if d.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "dense_add_diagonal",
                expected: n,
                actual: d.len(),
            });
        }
        if n > 0 {
            let (cc, cd) = launch_config_1d(n);
            unsafe {
                dense_add_diag_vec_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    a.as_array_arg(),
                    d.as_array_arg(),
                    lambda,
                    n as u32,
                    a.ld() as u32,
                );
            }
        }
    } else if n > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            dense_add_diag_scalar_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a.as_array_arg(),
                lambda,
                n as u32,
                a.ld() as u32,
            );
        }
    }
    Ok(())
}

