//! Column-major GPU dense matrix container ([`DenseMatrix`]) and zero-copy submatrix views
//! ([`DenseView`], [`DenseViewMut`]).
//!
//! ## Column-Major BLAS/LAPACK Layout
//! Entry `(row, col)` (0-based, `0 <= row < nrows`, `0 <= col < ncols`) is stored at linear
//! element offset `row + col * ld`, where `ld >= nrows` is the leading dimension (column
//! stride in elements). This matches Fortran BLAS, LAPACK, cuBLAS, and cuSOLVER conventions,
//! allowing zero-copy interoperability with external dense linear algebra libraries and
//! submatrix panel blocking via [`DenseView`] / [`DenseViewMut`].

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceVec, best_vector_size, launch_config_1d};

#[cube(launch_unchecked)]
fn dense_fill_kernel<F: Float + CubeElement, N: Size>(
    out: &mut [Vector<F, N>],
    value: InputScalar,
    n_vecs: u32,
) {
    let value = value.get::<F>();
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
fn dense_identity_kernel<F: Float>(out: &mut [F], n: u32, ld: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n_usize = n as usize;
    let ld_usize = ld as usize;
    let total = n_usize * n_usize;
    while idx < total {
        let row = idx % n_usize;
        let col = idx / n_usize;
        let val = if row == col {
            F::new(1.0_f32)
        } else {
            F::new(0.0_f32)
        };
        out[row + col * ld_usize] = val;
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_copy_strided_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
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
    a: &mut [F],
    alpha: InputScalar,
    offset: u32,
    nrows: u32,
    ncols: u32,
    ld: u32,
    #[comptime] zero_overwrite: bool,
) {
    let alpha = alpha.get::<F>();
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
            a[pos] = F::new(0.0_f32);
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
    pub fn as_arg(self) -> BufferArg {
        // SAFETY: callers guarantee `handle` has at least `len` elements of the kernel's element type.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len) }
    }

    #[inline]
    pub fn as_vec4_arg(self) -> BufferArg {
        // SAFETY: callers guarantee `handle` has at least `len` scalar elements (aligned to 4).
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), (self.len / 4).max(1)) }
    }

    #[inline]
    pub fn as_vec_arg(self, vec_size: usize) -> BufferArg {
        // SAFETY: callers guarantee `handle` has at least `len` scalar elements (aligned to `vec_size`).
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), (self.len / vec_size).max(1)) }
    }
}

/// Scale or zero an `nrows x ncols` column-major submatrix in-place on device.
///
/// When `alpha == 0.0`, entries are overwritten with `0.0` without reading prior values (NaN-safe).
pub(crate) fn scale_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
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
        dense_scale_submatrix_kernel::launch_unchecked::<F>(
            client,
            cube_count,
            cube_dim,
            a.as_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            offset as u32,
            nrows as u32,
            ncols as u32,
            ld as u32,
            zero_overwrite,
        );
    }
}

/// Column-major dense matrix residing in GPU device memory.
///
/// Element `(row, col)` (0-based, `0 <= row < nrows`, `0 <= col < ncols`) is stored at linear
/// index `row + col * ld`, matching BLAS, LAPACK, cuBLAS, and cuSOLVER conventions.
///
/// Commonly used for dense BLAS-2/BLAS-3 operations (`gemv`, `gemm`, `syrk`, `trsm`), dense
/// direct factorizations (`potrf`, `getrf`, `sytrf`, `geqrf`, `geqp3`, `gelsd`), eigensolvers
/// and SVD (`syevd`, `sygvd`, `gesvd`, `geev`), multiple right-hand sides (`solve_mat`,
/// `csr_spmm`), and Krylov/LOBPCG/randomized-SVD basis blocks. Use [`Self::submatrix`] /
/// [`Self::submatrix_mut`] to borrow zero-copy [`DenseView`] / [`DenseViewMut`] windows for
/// blocked algorithms.
pub struct DenseMatrix<F: Float> {
    handle: Handle,
    nrows: usize,
    ncols: usize,
    ld: usize,
    _marker: PhantomData<F>,
}

impl<F: Float> DenseMatrix<F> {
    /// Returns the number of rows (`m`) of the matrix.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`DenseMatrix`].
    ///
    /// # Returns
    /// Row count `nrows`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns (`n`) of the matrix.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`DenseMatrix`].
    ///
    /// # Returns
    /// Column count `ncols`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the leading dimension (column stride in elements; always `>= self.nrows()`).
    ///
    /// # Parameters
    /// - `self`: Reference to this [`DenseMatrix`].
    ///
    /// # Returns
    /// Column stride `ld`.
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
    ///
    /// # Parameters
    /// - `self`: Reference to this [`DenseMatrix`].
    ///
    /// # Returns
    /// `true` when `self.nrows() == 0 || self.ncols() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    /// Returns the total number of allocated storage elements (`ld * ncols`, or `1` when empty).
    ///
    /// # Parameters
    /// - `self`: Reference to this [`DenseMatrix`].
    ///
    /// # Returns
    /// Backing buffer element capacity.
    #[inline]
    pub fn storage_len(&self) -> usize {
        self.ld.saturating_mul(self.ncols).max(1)
    }

    /// Constructs a CubeCL [`BufferArg`] referencing this matrix's full column-major storage
    /// buffer.
    ///
    /// Commonly used when launching custom `#[cube]` kernels via `crate::low_level::cubecl`.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`DenseMatrix`].
    ///
    /// # Returns
    /// A CubeCL [`BufferArg`] of length `self.storage_len()`.
    #[inline]
    pub fn as_array_arg(&self) -> BufferArg {
        // SAFETY: `self.handle` was allocated with at least `self.storage_len()` elements of `F`.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.storage_len()) }
    }

    #[inline]
    pub(crate) fn raw_buf(&self) -> RawBuf<'_> {
        RawBuf::new(&self.handle, self.storage_len())
    }

    /// Underlying CubeCL buffer handle.
    #[inline]
    pub(crate) fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Wrap an existing tightly-packed (`ld = nrows`) CubeCL buffer handle as a `DenseMatrix`.
    #[inline]
    pub(crate) fn from_handle_packed(handle: Handle, nrows: usize, ncols: usize) -> Self {
        Self {
            handle,
            nrows,
            ncols,
            ld: nrows,
            _marker: PhantomData,
        }
    }
}

impl<F: Float + CubeElement> DenseMatrix<F> {
    /// Allocates a tightly packed (`ld == nrows`) column-major [`DenseMatrix`] initialized from
    /// a host slice.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and upload device memory.
    /// - `nrows`: Number of rows.
    /// - `ncols`: Number of columns.
    /// - `data`: Column-major host slice of length `nrows * ncols` where entry `(row, col)`
    ///   resides at `data[row + col * nrows]`.
    ///
    /// # Returns
    /// A tightly packed column-major [`DenseMatrix`] residing in device memory.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `nrows * ncols` overflows `usize`.
    /// - [`LibreSparseError::DimensionMismatch`] if `data.len() != nrows * ncols`.
    pub fn from_col_major(client: &Client, nrows: usize, ncols: usize, data: &[F]) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_col_major")?;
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

    /// Allocates a column-major [`DenseMatrix`] with an explicit padded leading dimension
    /// `ld >= nrows`.
    ///
    /// Useful when matching padded column strides (e.g., 128-bit or warp-aligned columns) or
    /// ingesting strided BLAS/LAPACK buffers directly from the host.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and upload device memory.
    /// - `nrows`: Logical number of rows.
    /// - `ncols`: Number of columns.
    /// - `ld`: Column stride in elements (must satisfy `ld >= nrows`).
    /// - `data`: Host slice of length `ld * ncols` where entry `(row, col)` resides at
    ///   `data[row + col * ld]`.
    ///
    /// # Returns
    /// A column-major [`DenseMatrix`] with leading dimension `ld` in device memory.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `ld < nrows` or `ld * ncols` overflows `usize`.
    /// - [`LibreSparseError::DimensionMismatch`] if `data.len() != ld * ncols`.
    pub fn from_col_major_ld(
        client: &Client,
        nrows: usize,
        ncols: usize,
        ld: usize,
        data: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_col_major_ld")?;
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

    /// Allocates a tightly packed column-major [`DenseMatrix`] initialized from a row-major
    /// host slice, converting layout on the host before upload.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the converted buffer.
    /// - `nrows`: Number of rows.
    /// - `ncols`: Number of columns.
    /// - `data`: Row-major host slice of length `nrows * ncols` where entry `(row, col)`
    ///   resides at `data[row * ncols + col]`.
    ///
    /// # Returns
    /// A tightly packed (`ld == nrows`) column-major [`DenseMatrix`] in device memory.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `nrows * ncols` overflows `usize`.
    /// - [`LibreSparseError::DimensionMismatch`] if `data.len() != nrows * ncols`.
    pub fn from_row_major(client: &Client, nrows: usize, ncols: usize, data: &[F]) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_row_major")?;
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

    /// Allocates an uninitialized tightly packed (`ld == nrows`) column-major [`DenseMatrix`]
    /// in device memory.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate device memory.
    /// - `nrows`: Number of rows.
    /// - `ncols`: Number of columns.
    ///
    /// # Returns
    /// An uninitialized [`DenseMatrix`] of shape `nrows × ncols`.
    pub fn uninit(client: &Client, nrows: usize, ncols: usize) -> Self {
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

    /// Allocates a tightly packed (`ld == nrows`) column-major [`DenseMatrix`] filled with
    /// `value` directly on the GPU.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and launch the fill kernel.
    /// - `nrows`: Number of rows.
    /// - `ncols`: Number of columns.
    /// - `value`: Constant fill value written to every matrix entry.
    ///
    /// # Returns
    /// A [`DenseMatrix`] of shape `nrows × ncols` filled with `value`.
    pub fn fill(client: &Client, nrows: usize, ncols: usize, value: F) -> Self {
        let total = nrows * ncols;
        if total > 0 && !crate::context::client_supports_float::<F>(client) {
            let host = vec![value; total];
            return Self {
                handle: client.create_from_slice(F::as_bytes(&host)),
                nrows,
                ncols,
                ld: nrows,
                _marker: PhantomData,
            };
        }
        let mat = Self::uninit(client, nrows, ncols);
        if total > 0 {
            let vec_size = best_vector_size::<F>(total);
            let n_vecs = total / vec_size;
            let (cube_count, cube_dim) = launch_config_1d(n_vecs);
            unsafe {
                dense_fill_kernel::launch_unchecked::<F>(
                    client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    mat.as_array_arg(),
                    InputScalar::new(value, F::elem_type_native()),
                    n_vecs as u32,
                );
            }
        }
        mat
    }

    /// Allocates a zero-initialized tightly packed (`ld == nrows`) column-major [`DenseMatrix`]
    /// directly on the GPU.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and zero-fill the matrix.
    /// - `nrows`: Number of rows.
    /// - `ncols`: Number of columns.
    ///
    /// # Returns
    /// A zero-initialized [`DenseMatrix`] of shape `nrows × ncols`.
    pub fn zeros(client: &Client, nrows: usize, ncols: usize) -> Self {
        let total = nrows * ncols;
        if total > 0 && !crate::context::client_supports_float::<F>(client) {
            let mat = Self::uninit(client, nrows, ncols);
            crate::types::fill_zeros_raw(client, &mat.handle, total * size_of::<F>());
            return mat;
        }
        Self::fill(client, nrows, ncols, F::new(0.0))
    }

    /// Allocates an `n × n` identity matrix (`I_n`) directly on the GPU.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and populate the matrix.
    /// - `n`: Matrix order (`nrows == ncols == n`).
    ///
    /// # Returns
    /// A tightly packed `n × n` [`DenseMatrix`] with `1.0` on the main diagonal and `0.0`
    /// elsewhere.
    pub fn identity(client: &Client, n: usize) -> Self {
        let total = n * n;
        if total > 0 && !crate::context::client_supports_float::<F>(client) {
            let mut host = vec![F::new(0.0); total];
            for i in 0..n {
                host[i + i * n] = F::new(1.0);
            }
            return Self {
                handle: client.create_from_slice(F::as_bytes(&host)),
                nrows: n,
                ncols: n,
                ld: n,
                _marker: PhantomData,
            };
        }
        let mat = Self::uninit(client, n, n);
        if total > 0 {
            let (cube_count, cube_dim) = launch_config_1d(total);
            unsafe {
                dense_identity_kernel::launch_unchecked::<F>(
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

    /// Copies matrix entries back to host memory in tightly packed column-major order
    /// (`nrows * ncols`, stripping any leading-dimension padding when `ld > nrows`).
    ///
    /// # Parameters
    /// - `self`: Device-resident [`DenseMatrix`] to download.
    /// - `client`: CubeCL [`Client`] used to read device memory.
    ///
    /// # Returns
    /// A host `Vec<F>` of length `self.nrows() * self.ncols()` in column-major order.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if the backend read-back fails or returns
    /// fewer elements than `self.ld() * self.ncols()`.
    pub fn to_col_major_vec(&self, client: &Client) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "to_col_major_vec")?;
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

    /// Copies matrix entries back to host memory in tightly packed row-major order
    /// (`nrows * ncols`).
    ///
    /// # Parameters
    /// - `self`: Device-resident [`DenseMatrix`] to download.
    /// - `client`: CubeCL [`Client`] used to read device memory.
    ///
    /// # Returns
    /// A host `Vec<F>` of length `self.nrows() * self.ncols()` where entry `(row, col)` resides
    /// at `out[row * self.ncols() + col]`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if the underlying GPU read-back fails.
    pub fn to_row_major_vec(&self, client: &Client) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "to_row_major_vec")?;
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

    /// Copies all logical entries from `src` into `self` entirely on the GPU (supports
    /// differing leading dimensions `src.ld()` and `self.ld()` with zero host synchronization).
    ///
    /// # Parameters
    /// - `self`: Destination [`DenseMatrix`] in device memory.
    /// - `client`: CubeCL [`Client`] used to enqueue the strided copy kernel.
    /// - `src`: Source [`DenseMatrix`] with identical `(nrows, ncols)` in device memory.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the device-to-device copy.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `self.nrows() != src.nrows()` or
    /// `self.ncols() != src.ncols()`.
    pub fn copy_from(&mut self, client: &Client, src: &Self) -> Result<()> {
        crate::context::require_float_support::<F>(client, "copy_from")?;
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
            dense_copy_strided_kernel::launch_unchecked::<F>(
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

    /// Allocates a fresh tightly packed (`ld == nrows`) copy of `self` entirely on the GPU
    /// without host synchronization.
    ///
    /// # Parameters
    /// - `self`: Source [`DenseMatrix`] to clone on device.
    /// - `client`: CubeCL [`Client`] used to allocate and copy the buffer.
    ///
    /// # Returns
    /// A newly allocated tightly packed [`DenseMatrix`] holding a copy of `self`.
    pub fn clone_device(&self, client: &Client) -> Self {
        let mut out = Self::uninit(client, self.nrows, self.ncols);
        if !self.is_empty() {
            if !crate::context::client_supports_float::<F>(client) && self.ld == self.nrows {
                crate::types::copy_bytes_raw(
                    client,
                    &self.handle,
                    &out.handle,
                    self.nrows * self.ncols * size_of::<F>(),
                );
                return out;
            }
            // Dimensions match by construction.
            let _ = out.copy_from(client, self);
        }
        out
    }
}

#[cube(launch_unchecked)]
fn dense_cast_strided_kernel<Src: Float, Dst: Float>(
    src: &[Src],
    dst: &mut [Dst],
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
    a: &mut [F],
    lambda: InputScalar,
    n_u32: u32,
    ld_u32: u32,
) {
    let lambda = lambda.get::<F>();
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
    a: &mut [F],
    diag: &[F],
    lambda: InputScalar,
    n_u32: u32,
    ld_u32: u32,
) {
    let lambda = lambda.get::<F>();
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    while i < n {
        a[i + i * ld] += lambda * diag[i];
        i += stride;
    }
}

/// Casts a [`DenseMatrix`] elementwise from scalar type `Src` to scalar type `Dst` on the GPU.
///
/// Allocates a new tightly packed (`ld == nrows`) column-major [`DenseMatrix`] of element type
/// `Dst` and converts every logical entry via `Dst::cast_from(src[row, col])` without host
/// synchronization, supporting strided (`src.ld() > src.nrows()`) source matrices. Commonly used
/// in mixed-precision dense linear algebra and iterative refinement (`f64 → f32` for fast
/// low-precision factorization and `f32 → f64` for residual accumulation).
///
/// # Parameters
/// - `client`: CubeCL [`Client`] used to allocate the output matrix and launch the cast
///   kernel.
/// - `src`: Source [`DenseMatrix`] of scalar type `Src` residing in device memory.
///
/// # Returns
/// A newly allocated tightly packed [`DenseMatrix`] of shape `(src.nrows(), src.ncols())` and
/// scalar type `Dst`.
pub fn cast_dense<Src: Float + CubeElement, Dst: Float + CubeElement>(
    client: &Client,
    src: &DenseMatrix<Src>,
) -> DenseMatrix<Dst> {
    assert!(
        crate::context::client_supports_float::<Src>(client)
            && crate::context::client_supports_float::<Dst>(client),
        "cast_dense: f64 is not supported by the active GPU device (missing hardware shaderFloat64)"
    );
    let dst = DenseMatrix::<Dst>::uninit(client, src.nrows(), src.ncols());
    let total = src.nrows() * src.ncols();
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            dense_cast_strided_kernel::launch_unchecked::<Src, Dst>(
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

#[cube(launch_unchecked)]
fn dense_copy_col_to_vec_kernel<F: Float>(
    mat: &[F],
    vec: &mut [F],
    col_off_u32: u32,
    nrows_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let base = col_off_u32 as usize;
    let n = nrows_u32 as usize;
    while i < n {
        vec[i] = mat[base + i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_copy_vec_to_col_kernel<F: Float>(
    vec: &[F],
    mat: &mut [F],
    col_off_u32: u32,
    nrows_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let base = col_off_u32 as usize;
    let n = nrows_u32 as usize;
    while i < n {
        mat[base + i] = vec[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_scale_rows_vec_kernel<F: Float>(
    scale: &[F],
    src: &[F],
    dst: &mut [F],
    nrows_u32: u32,
    ncols_u32: u32,
    src_ld_u32: u32,
    dst_ld_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let sld = src_ld_u32 as usize;
    let dld = dst_ld_u32 as usize;
    while idx < total {
        let col = idx / m;
        let row = idx - col * m;
        dst[row + col * dld] = scale[row] * src[row + col * sld];
        idx += stride;
    }
}

impl<F: Float + CubeElement> DenseMatrix<F> {
    /// Copy column `col` of `self` into `dst` (`dst.len() == self.nrows()`) on GPU (zero host sync).
    pub(crate) fn copy_col_to_vec(
        &self,
        client: &Client,
        col: usize,
        dst: &mut DeviceVec<F>,
    ) -> Result<()> {
        if col >= self.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::copy_col_to_vec (col out of bounds)",
                expected: self.ncols,
                actual: col,
            });
        }
        if dst.len() != self.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::copy_col_to_vec",
                expected: self.nrows,
                actual: dst.len(),
            });
        }
        if self.nrows > 0 {
            let (cc, cd) = launch_config_1d(self.nrows);
            unsafe {
                dense_copy_col_to_vec_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    self.as_array_arg(),
                    dst.as_array_arg(),
                    (col * self.ld) as u32,
                    self.nrows as u32,
                );
            }
        }
        Ok(())
    }

    /// Copy `src` (`src.len() == self.nrows()`) into column `col` of `self` on GPU (zero host sync).
    pub(crate) fn copy_vec_to_col(
        &mut self,
        client: &Client,
        col: usize,
        src: &DeviceVec<F>,
    ) -> Result<()> {
        if col >= self.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::copy_vec_to_col (col out of bounds)",
                expected: self.ncols,
                actual: col,
            });
        }
        if src.len() != self.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::copy_vec_to_col",
                expected: self.nrows,
                actual: src.len(),
            });
        }
        if self.nrows > 0 {
            let (cc, cd) = launch_config_1d(self.nrows);
            unsafe {
                dense_copy_vec_to_col_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    src.as_array_arg(),
                    self.as_array_arg(),
                    (col * self.ld) as u32,
                    self.nrows as u32,
                );
            }
        }
        Ok(())
    }
}

/// Row-scale a dense matrix on GPU: `dst[i, j] = scale[i] * src[i, j]`.
pub(crate) fn dense_scale_rows_vec<F: Float + CubeElement>(
    client: &Client,
    scale: &DeviceVec<F>,
    src: &DenseMatrix<F>,
    dst: &mut DenseMatrix<F>,
) -> Result<()> {
    if scale.len() != src.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dense_scale_rows_vec (scale.len != src.nrows)",
            expected: src.nrows(),
            actual: scale.len(),
        });
    }
    if dst.nrows() != src.nrows() || dst.ncols() != src.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dense_scale_rows_vec (dst shape)",
            expected: src.nrows() * src.ncols(),
            actual: dst.nrows() * dst.ncols(),
        });
    }
    let total = src.nrows() * src.ncols();
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            dense_scale_rows_vec_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                scale.as_array_arg(),
                src.as_array_arg(),
                dst.as_array_arg(),
                src.nrows() as u32,
                src.ncols() as u32,
                src.ld() as u32,
                dst.ld() as u32,
            );
        }
    }
    Ok(())
}

/// Adds a diagonal damping shift in-place on the GPU to a [`DenseMatrix`].
///
/// Updates the leading `n = min(a.nrows(), a.ncols())` diagonal entries in-place:
/// - When `diag` is `Some(d)`: `A[i, i] ← A[i, i] + λ · d[i]`.
/// - When `diag` is `None`: `A[i, i] ← A[i, i] + λ`.
///
/// Commonly used in Levenberg-Marquardt nonlinear least squares, Tikhonov regularization, and
/// shifted eigenvalue / linear systems (`A + λ I` or `A + λ diag(d)`).
///
/// # Parameters
/// - `client`: CubeCL [`Client`] used to enqueue the diagonal-shift kernel.
/// - `a`: Target [`DenseMatrix`] updated in-place in device memory.
/// - `lambda`: Scalar damping factor `λ`.
/// - `diag`: Optional [`DeviceVec`] of length `min(a.nrows(), a.ncols())` providing per-entry
///   diagonal weights; pass `None` for a uniform scalar shift `λ I`.
///
/// # Returns
/// `Ok(())` after enqueuing the GPU update (no-op if `a` has zero rows or columns).
///
/// # Errors
/// Returns [`LibreSparseError::DimensionMismatch`] if `diag` is `Some(d)` and
/// `d.len() != min(a.nrows(), a.ncols())`.
pub fn dense_add_diagonal<F: Float + CubeElement>(
    client: &Client,
    a: &mut DenseMatrix<F>,
    lambda: F,
    diag: Option<&DeviceVec<F>>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "dense_add_diagonal")?;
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
                dense_add_diag_vec_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.as_array_arg(),
                    d.as_array_arg(),
                    InputScalar::new(lambda, F::elem_type_native()),
                    n as u32,
                    a.ld() as u32,
                );
            }
        }
    } else if n > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            dense_add_diag_scalar_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.as_array_arg(),
                InputScalar::new(lambda, F::elem_type_native()),
                n as u32,
                a.ld() as u32,
            );
        }
    }
    Ok(())
}

#[cube(launch_unchecked)]
fn copy_submatrix_2d_kernel<F: Float + CubeElement>(
    src: &[F],
    dst: &mut [F],
    src_off_u32: u32,
    src_ld_u32: u32,
    dst_off_u32: u32,
    dst_ld_u32: u32,
    nrows_u32: u32,
    ncols_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let total = nrows * (ncols_u32 as usize);
    let src_off = src_off_u32 as usize;
    let src_ld = src_ld_u32 as usize;
    let dst_off = dst_off_u32 as usize;
    let dst_ld = dst_ld_u32 as usize;
    while idx < total {
        let col = idx / nrows;
        let row = idx - col * nrows;
        dst[dst_off + row + col * dst_ld] = src[src_off + row + col * src_ld];
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn copy_submatrix_2d_vec4_kernel<F: Float + CubeElement>(
    src: &[Vector<F, Const<4>>],
    dst: &mut [Vector<F, Const<4>>],
    src_off4_u32: u32,
    src_ld4_u32: u32,
    dst_off4_u32: u32,
    dst_ld4_u32: u32,
    nrows4_u32: u32,
    ncols_u32: u32,
) {
    let row4 = ABSOLUTE_POS_X as usize;
    let col = ABSOLUTE_POS_Y as usize;
    let nrows4 = nrows4_u32 as usize;
    let ncols = ncols_u32 as usize;
    if row4 < nrows4 && col < ncols {
        let src_off4 = src_off4_u32 as usize;
        let src_ld4 = src_ld4_u32 as usize;
        let dst_off4 = dst_off4_u32 as usize;
        let dst_ld4 = dst_ld4_u32 as usize;
        dst[dst_off4 + row4 + col * dst_ld4] = src[src_off4 + row4 + col * src_ld4];
    }
}

/// Copies an `nrows × ncols` column-major submatrix between two raw device buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_submatrix_2d<F: Float + CubeElement>(
    client: &Client,
    src: RawBuf<'_>,
    src_off: usize,
    src_ld: usize,
    dst: RawBuf<'_>,
    dst_off: usize,
    dst_ld: usize,
    nrows: usize,
    ncols: usize,
) {
    let total = nrows * ncols;
    if total == 0 {
        return;
    }
    if core::mem::size_of::<F>() == 4
        && (nrows & 3) == 0
        && (src_off & 3) == 0
        && (src_ld & 3) == 0
        && (dst_off & 3) == 0
        && (dst_ld & 3) == 0
        && (src.len & 3) == 0
        && (dst.len & 3) == 0
    {
        let nrows4 = nrows >> 2;
        unsafe {
            copy_submatrix_2d_vec4_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(nrows4.div_ceil(16) as u32, ncols.div_ceil(16) as u32, 1),
                CubeDim::new_2d(16, 16),
                src.as_vec4_arg(),
                dst.as_vec4_arg(),
                (src_off >> 2) as u32,
                (src_ld >> 2) as u32,
                (dst_off >> 2) as u32,
                (dst_ld >> 2) as u32,
                nrows4 as u32,
                ncols as u32,
            );
        }
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        copy_submatrix_2d_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            src.as_arg(),
            dst.as_arg(),
            src_off as u32,
            src_ld as u32,
            dst_off as u32,
            dst_ld as u32,
            nrows as u32,
            ncols as u32,
        );
    }
}

/// Zero-copy immutable submatrix view over a [`DenseMatrix`] in GPU device memory.
///
/// Represents a contiguous rectangular window `rows[row_offset .. row_offset + nrows]`,
/// `cols[col_offset .. col_offset + ncols]` sharing the parent matrix's device buffer and
/// column-major leading dimension `ld`. Entry `(i, j)` of the view resides at linear element
/// offset `self.linear_offset() + i + j * self.ld()` inside the parent buffer.
///
/// Commonly used for zero-copy panel and trailing-submatrix blocking in blocked dense BLAS-3
/// and LAPACK factorizations (`gemm_view`, `trsm_view`, `syrk_view`, blocked Cholesky / LU /
/// QR / SVD) without allocating temporary GPU copies. Implements `Copy` and `Clone` cheaply.
pub struct DenseView<'a, F: Float> {
    matrix: &'a DenseMatrix<F>,
    row_offset: usize,
    col_offset: usize,
    nrows: usize,
    ncols: usize,
}

impl<'a, F: Float> Clone for DenseView<'a, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, F: Float> Copy for DenseView<'a, F> {}

/// Zero-copy mutable submatrix view over a [`DenseMatrix`] in GPU device memory.
///
/// Represents an exclusively borrowed rectangular window `rows[row_offset .. row_offset + nrows]`,
/// `cols[col_offset .. col_offset + ncols]` sharing the parent matrix's device buffer and
/// column-major leading dimension `ld`.
///
/// Commonly used as the in-place output target for blocked BLAS-3 updates (`gemm_view`,
/// `trsm_view`, `syrk_view`), panel updates in dense LAPACK factorizations, and submatrix
/// device-to-device copies ([`Self::copy_from`]).
pub struct DenseViewMut<'a, F: Float> {
    matrix: &'a mut DenseMatrix<F>,
    row_offset: usize,
    col_offset: usize,
    nrows: usize,
    ncols: usize,
}

fn validate_submatrix_bounds(
    context: &'static str,
    parent_rows: usize,
    parent_cols: usize,
    row: usize,
    col: usize,
    nrows: usize,
    ncols: usize,
) -> Result<()> {
    if row.saturating_add(nrows) > parent_rows {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: parent_rows,
            actual: row.saturating_add(nrows),
        });
    }
    if col.saturating_add(ncols) > parent_cols {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: parent_cols,
            actual: col.saturating_add(ncols),
        });
    }
    Ok(())
}

impl<F: Float> DenseMatrix<F> {
    /// Borrows the entire matrix as a zero-copy immutable [`DenseView`].
    ///
    /// # Parameters
    /// - `self`: Target [`DenseMatrix`].
    ///
    /// # Returns
    /// A [`DenseView`] with `row_offset == 0`, `col_offset == 0`, `nrows == self.nrows()`, and
    /// `ncols == self.ncols()`.
    #[inline]
    pub fn as_view(&self) -> DenseView<'_, F> {
        DenseView {
            matrix: self,
            row_offset: 0,
            col_offset: 0,
            nrows: self.nrows,
            ncols: self.ncols,
        }
    }

    /// Mutably borrows the entire matrix as a zero-copy [`DenseViewMut`].
    ///
    /// # Parameters
    /// - `self`: Target [`DenseMatrix`].
    ///
    /// # Returns
    /// A [`DenseViewMut`] spanning the full matrix with zero offsets.
    #[inline]
    pub fn as_view_mut(&mut self) -> DenseViewMut<'_, F> {
        let nrows = self.nrows;
        let ncols = self.ncols;
        DenseViewMut {
            matrix: self,
            row_offset: 0,
            col_offset: 0,
            nrows,
            ncols,
        }
    }

    /// Borrows an immutable zero-copy submatrix view covering rows `row..row + nrows` and
    /// columns `col..col + ncols`.
    ///
    /// # Parameters
    /// - `self`: Parent [`DenseMatrix`].
    /// - `row`: Starting 0-based row offset.
    /// - `col`: Starting 0-based column offset.
    /// - `nrows`: Number of rows in the submatrix view.
    /// - `ncols`: Number of columns in the submatrix view.
    ///
    /// # Returns
    /// A [`DenseView`] referencing the requested submatrix without copying GPU memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `row + nrows > self.nrows()` or
    /// `col + ncols > self.ncols()`.
    pub fn submatrix(
        &self,
        row: usize,
        col: usize,
        nrows: usize,
        ncols: usize,
    ) -> Result<DenseView<'_, F>> {
        validate_submatrix_bounds(
            "DenseMatrix::submatrix",
            self.nrows,
            self.ncols,
            row,
            col,
            nrows,
            ncols,
        )?;
        Ok(DenseView {
            matrix: self,
            row_offset: row,
            col_offset: col,
            nrows,
            ncols,
        })
    }

    /// Mutably borrows a zero-copy submatrix view covering rows `row..row + nrows` and columns
    /// `col..col + ncols`.
    ///
    /// # Parameters
    /// - `self`: Parent [`DenseMatrix`].
    /// - `row`: Starting 0-based row offset.
    /// - `col`: Starting 0-based column offset.
    /// - `nrows`: Number of rows in the submatrix view.
    /// - `ncols`: Number of columns in the submatrix view.
    ///
    /// # Returns
    /// A [`DenseViewMut`] referencing the requested submatrix without copying GPU memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `row + nrows > self.nrows()` or
    /// `col + ncols > self.ncols()`.
    pub fn submatrix_mut(
        &mut self,
        row: usize,
        col: usize,
        nrows: usize,
        ncols: usize,
    ) -> Result<DenseViewMut<'_, F>> {
        validate_submatrix_bounds(
            "DenseMatrix::submatrix_mut",
            self.nrows,
            self.ncols,
            row,
            col,
            nrows,
            ncols,
        )?;
        Ok(DenseViewMut {
            matrix: self,
            row_offset: row,
            col_offset: col,
            nrows,
            ncols,
        })
    }

    /// Borrows column `j` as a zero-copy `nrows × 1` [`DenseView`].
    ///
    /// # Parameters
    /// - `self`: Parent [`DenseMatrix`].
    /// - `j`: 0-based column index (`0 <= j < self.ncols()`).
    ///
    /// # Returns
    /// A `self.nrows() × 1` [`DenseView`] over column `j`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `j >= self.ncols()`.
    #[inline]
    pub fn col(&self, j: usize) -> Result<DenseView<'_, F>> {
        self.submatrix(0, j, self.nrows, 1)
    }

    /// Mutably borrows column `j` as a zero-copy `nrows × 1` [`DenseViewMut`].
    ///
    /// # Parameters
    /// - `self`: Parent [`DenseMatrix`].
    /// - `j`: 0-based column index (`0 <= j < self.ncols()`).
    ///
    /// # Returns
    /// A `self.nrows() × 1` [`DenseViewMut`] over column `j`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `j >= self.ncols()`.
    #[inline]
    pub fn col_mut(&mut self, j: usize) -> Result<DenseViewMut<'_, F>> {
        let nrows = self.nrows;
        self.submatrix_mut(0, j, nrows, 1)
    }

    /// Borrows a contiguous column panel `col..col + ncols` as a zero-copy [`DenseView`].
    ///
    /// # Parameters
    /// - `self`: Parent [`DenseMatrix`].
    /// - `col`: Starting 0-based column index.
    /// - `ncols`: Number of columns in the panel.
    ///
    /// # Returns
    /// A `self.nrows() × ncols` [`DenseView`] over columns `col..col + ncols`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `col + ncols > self.ncols()`.
    #[inline]
    pub fn cols(&self, col: usize, ncols: usize) -> Result<DenseView<'_, F>> {
        self.submatrix(0, col, self.nrows, ncols)
    }

    /// Mutably borrows a contiguous column panel `col..col + ncols` as a zero-copy
    /// [`DenseViewMut`].
    ///
    /// # Parameters
    /// - `self`: Parent [`DenseMatrix`].
    /// - `col`: Starting 0-based column index.
    /// - `ncols`: Number of columns in the panel.
    ///
    /// # Returns
    /// A `self.nrows() × ncols` [`DenseViewMut`] over columns `col..col + ncols`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `col + ncols > self.ncols()`.
    #[inline]
    pub fn cols_mut(&mut self, col: usize, ncols: usize) -> Result<DenseViewMut<'_, F>> {
        let nrows = self.nrows;
        self.submatrix_mut(0, col, nrows, ncols)
    }

    /// Borrows a contiguous row slab `row..row + nrows` as a zero-copy [`DenseView`].
    ///
    /// # Parameters
    /// - `self`: Parent [`DenseMatrix`].
    /// - `row`: Starting 0-based row index.
    /// - `nrows`: Number of rows in the slab.
    ///
    /// # Returns
    /// An `nrows × self.ncols()` [`DenseView`] over rows `row..row + nrows`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `row + nrows > self.nrows()`.
    #[inline]
    pub fn rows(&self, row: usize, nrows: usize) -> Result<DenseView<'_, F>> {
        self.submatrix(row, 0, nrows, self.ncols)
    }

    /// Mutably borrows a contiguous row slab `row..row + nrows` as a zero-copy [`DenseViewMut`].
    ///
    /// # Parameters
    /// - `self`: Parent [`DenseMatrix`].
    /// - `row`: Starting 0-based row index.
    /// - `nrows`: Number of rows in the slab.
    ///
    /// # Returns
    /// An `nrows × self.ncols()` [`DenseViewMut`] over rows `row..row + nrows`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `row + nrows > self.nrows()`.
    #[inline]
    pub fn rows_mut(&mut self, row: usize, nrows: usize) -> Result<DenseViewMut<'_, F>> {
        let ncols = self.ncols;
        self.submatrix_mut(row, 0, nrows, ncols)
    }
}

impl<F: Float + CubeElement> DenseMatrix<F> {
    /// Reinterprets a [`DeviceVec`] of length `n` as an `n × 1` tightly packed column-major
    /// [`DenseMatrix`] with **zero GPU allocation or copy**.
    ///
    /// Transfers ownership of `vec`'s underlying CubeCL buffer handle directly into the matrix.
    ///
    /// # Parameters
    /// - `vec`: Device-resident [`DeviceVec`] of length `n`.
    ///
    /// # Returns
    /// An `n × 1` [`DenseMatrix`] (`ld == n`) backed by the same GPU buffer.
    #[inline]
    pub fn from_vec(vec: DeviceVec<F>) -> Self {
        let n = vec.len();
        Self {
            handle: vec.into_handle(),
            nrows: n,
            ncols: 1,
            ld: n,
            _marker: PhantomData,
        }
    }

    /// Reinterprets a tightly packed `n × 1` [`DenseMatrix`] (`ncols == 1 && ld == nrows`) as a
    /// [`DeviceVec`] with **zero GPU allocation or copy**.
    ///
    /// # Parameters
    /// - `self`: Tightly packed single-column [`DenseMatrix`] to consume.
    ///
    /// # Returns
    /// A [`DeviceVec`] of length `self.nrows()` backed by the same GPU buffer.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `self.ncols() != 1` or
    /// `self.ld() != self.nrows()`.
    pub fn into_vec(self) -> Result<DeviceVec<F>> {
        if self.ncols != 1 {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::into_vec (expected 1 column)",
                expected: 1,
                actual: self.ncols,
            });
        }
        if self.ld != self.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::into_vec (matrix must be tightly packed: ld == nrows)",
                expected: self.nrows,
                actual: self.ld,
            });
        }
        Ok(DeviceVec::from_handle(self.handle, self.nrows))
    }

    /// Overwrites this [`DenseMatrix`] in-place from a tightly packed column-major host slice of
    /// length `self.nrows() * self.ncols()`.
    ///
    /// When `self.ld() == self.nrows()`, replaces the backing buffer directly; when `self` has
    /// padded columns (`ld > nrows`), uploads into a temporary buffer and performs a strided
    /// GPU-side copy to preserve `self.ld()`.
    ///
    /// # Parameters
    /// - `self`: Target [`DenseMatrix`] in device memory.
    /// - `client`: CubeCL [`Client`] used to upload data (and copy if padded).
    /// - `data`: Column-major host slice of length `self.nrows() * self.ncols()`.
    ///
    /// # Returns
    /// `Ok(())` after updating device memory (no-op if `self.is_empty()`).
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if
    /// `data.len() != self.nrows() * self.ncols()`.
    pub fn write_col_major(&mut self, client: &Client, data: &[F]) -> Result<()> {
        crate::context::require_float_support::<F>(client, "write_col_major")?;
        let expected = self.nrows.saturating_mul(self.ncols);
        if data.len() != expected {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::write_col_major",
                expected,
                actual: data.len(),
            });
        }
        if expected == 0 {
            return Ok(());
        }
        if self.ld == self.nrows {
            self.handle = client.create_from_slice(F::as_bytes(data));
        } else {
            let tmp = Self::from_col_major(client, self.nrows, self.ncols, data)?;
            self.as_view_mut().copy_from(client, tmp.as_view())?;
        }
        Ok(())
    }

    /// Overwrites this [`DenseMatrix`] in-place from a row-major host slice of length
    /// `self.nrows() * self.ncols()`, transposing layout on the host before uploading.
    ///
    /// # Parameters
    /// - `self`: Target [`DenseMatrix`] in device memory.
    /// - `client`: CubeCL [`Client`] used to upload the converted data.
    /// - `data`: Row-major host slice of length `self.nrows() * self.ncols()` where entry
    ///   `(row, col)` resides at `data[row * self.ncols() + col]`.
    ///
    /// # Returns
    /// `Ok(())` after updating device memory (no-op if `self.is_empty()`).
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if
    /// `data.len() != self.nrows() * self.ncols()`.
    pub fn write_row_major(&mut self, client: &Client, data: &[F]) -> Result<()> {
        crate::context::require_float_support::<F>(client, "write_row_major")?;
        let expected = self.nrows.saturating_mul(self.ncols);
        if data.len() != expected {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::write_row_major",
                expected,
                actual: data.len(),
            });
        }
        if expected == 0 {
            return Ok(());
        }
        let mut col_major = vec![F::new(0.0); expected];
        for r in 0..self.nrows {
            for c in 0..self.ncols {
                col_major[r + c * self.nrows] = data[r * self.ncols + c];
            }
        }
        self.write_col_major(client, &col_major)
    }
}

impl<'a, F: Float> DenseView<'a, F> {
    /// Returns the number of rows in this submatrix view.
    ///
    /// # Parameters
    /// - `self`: Target [`DenseView`].
    ///
    /// # Returns
    /// View row count (`nrows`).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns in this submatrix view.
    ///
    /// # Parameters
    /// - `self`: Target [`DenseView`].
    ///
    /// # Returns
    /// View column count (`ncols`).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the leading dimension (column stride in elements) inherited from the parent
    /// [`DenseMatrix`].
    ///
    /// # Parameters
    /// - `self`: Target [`DenseView`].
    ///
    /// # Returns
    /// Parent column stride `ld >= self.nrows()`.
    #[inline]
    pub fn ld(&self) -> usize {
        self.matrix.ld()
    }

    /// Returns the 0-based starting row offset of this view inside its parent [`DenseMatrix`].
    ///
    /// # Parameters
    /// - `self`: Target [`DenseView`].
    ///
    /// # Returns
    /// Starting row index in the parent matrix.
    #[inline]
    pub fn row_offset(&self) -> usize {
        self.row_offset
    }

    /// Returns the 0-based starting column offset of this view inside its parent [`DenseMatrix`].
    ///
    /// # Parameters
    /// - `self`: Target [`DenseView`].
    ///
    /// # Returns
    /// Starting column index in the parent matrix.
    #[inline]
    pub fn col_offset(&self) -> usize {
        self.col_offset
    }

    /// Returns `true` if this view has zero rows or zero columns.
    ///
    /// # Parameters
    /// - `self`: Target [`DenseView`].
    ///
    /// # Returns
    /// `true` iff `self.nrows() == 0 || self.ncols() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    /// Returns the linear element offset of entry `(0, 0)` of this view inside the parent
    /// matrix's column-major device buffer (`row_offset + col_offset * ld`).
    ///
    /// # Parameters
    /// - `self`: Target [`DenseView`].
    ///
    /// # Returns
    /// Base element offset in the parent storage array.
    #[inline]
    pub fn linear_offset(&self) -> usize {
        self.row_offset + self.col_offset * self.matrix.ld()
    }

    #[inline]
    pub(crate) fn as_array_arg(&self) -> BufferArg {
        self.matrix.as_array_arg()
    }

    #[inline]
    pub(crate) fn raw_buf(&self) -> RawBuf<'_> {
        self.matrix.raw_buf()
    }

    /// Further slices this view into a nested zero-copy immutable [`DenseView`] relative to
    /// `self`'s origin.
    ///
    /// # Parameters
    /// - `self`: Outer [`DenseView`].
    /// - `row`: Starting 0-based row offset relative to `self`.
    /// - `col`: Starting 0-based column offset relative to `self`.
    /// - `nrows`: Number of rows in the nested view.
    /// - `ncols`: Number of columns in the nested view.
    ///
    /// # Returns
    /// A nested [`DenseView`] sharing the original parent lifetime `'a`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `row + nrows > self.nrows()` or
    /// `col + ncols > self.ncols()`.
    pub fn submatrix(
        &self,
        row: usize,
        col: usize,
        nrows: usize,
        ncols: usize,
    ) -> Result<DenseView<'a, F>> {
        validate_submatrix_bounds(
            "DenseView::submatrix",
            self.nrows,
            self.ncols,
            row,
            col,
            nrows,
            ncols,
        )?;
        Ok(DenseView {
            matrix: self.matrix,
            row_offset: self.row_offset + row,
            col_offset: self.col_offset + col,
            nrows,
            ncols,
        })
    }

    /// Borrows column `j` of this view as a zero-copy `nrows × 1` [`DenseView`].
    ///
    /// # Parameters
    /// - `self`: Outer [`DenseView`].
    /// - `j`: 0-based column index relative to `self` (`0 <= j < self.ncols()`).
    ///
    /// # Returns
    /// A `self.nrows() × 1` [`DenseView`] over column `j`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `j >= self.ncols()`.
    #[inline]
    pub fn col(&self, j: usize) -> Result<DenseView<'a, F>> {
        self.submatrix(0, j, self.nrows, 1)
    }
}

impl<'a, F: Float + CubeElement> DenseView<'a, F> {
    /// Materializes this submatrix view into a newly allocated tightly packed (`ld == nrows`)
    /// [`DenseMatrix`] entirely on the GPU without host synchronization.
    ///
    /// # Parameters
    /// - `self`: Source [`DenseView`] in device memory.
    /// - `client`: CubeCL [`Client`] used to allocate and run the 2D strided copy kernel.
    ///
    /// # Returns
    /// A newly owned tightly packed [`DenseMatrix`] of shape `(self.nrows(), self.ncols())`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] only if internal dimension validation fails
    /// (infallible for valid views).
    pub fn to_owned_matrix(&self, client: &Client) -> Result<DenseMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_owned_matrix")?;
        let mut out = DenseMatrix::<F>::uninit(client, self.nrows, self.ncols);
        out.as_view_mut().copy_from(client, *self)?;
        Ok(out)
    }

    /// Copies the submatrix elements back to host memory in tightly packed column-major order
    /// (`self.nrows() * self.ncols()`).
    ///
    /// Compacts the strided view on the GPU via [`Self::to_owned_matrix`] before downloading so
    /// only the submatrix entries are transferred over PCIe.
    ///
    /// # Parameters
    /// - `self`: Source [`DenseView`] in device memory.
    /// - `client`: CubeCL [`Client`] used to pack and download the submatrix.
    ///
    /// # Returns
    /// A host `Vec<F>` of length `self.nrows() * self.ncols()` in column-major order.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if the backend read-back fails.
    pub fn to_col_major_vec(&self, client: &Client) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "to_col_major_vec")?;
        if self.is_empty() {
            return Ok(Vec::new());
        }
        let owned = self.to_owned_matrix(client)?;
        owned.to_col_major_vec(client)
    }
}

impl<'a, F: Float> DenseViewMut<'a, F> {
    /// Returns the number of rows in this mutable submatrix view.
    ///
    /// # Parameters
    /// - `self`: Target [`DenseViewMut`].
    ///
    /// # Returns
    /// View row count (`nrows`).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns in this mutable submatrix view.
    ///
    /// # Parameters
    /// - `self`: Target [`DenseViewMut`].
    ///
    /// # Returns
    /// View column count (`ncols`).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the leading dimension (column stride in elements) inherited from the parent
    /// [`DenseMatrix`].
    ///
    /// # Parameters
    /// - `self`: Target [`DenseViewMut`].
    ///
    /// # Returns
    /// Parent column stride `ld >= self.nrows()`.
    #[inline]
    pub fn ld(&self) -> usize {
        self.matrix.ld()
    }

    /// Returns the 0-based starting row offset of this view inside its parent [`DenseMatrix`].
    ///
    /// # Parameters
    /// - `self`: Target [`DenseViewMut`].
    ///
    /// # Returns
    /// Starting row index in the parent matrix.
    #[inline]
    pub fn row_offset(&self) -> usize {
        self.row_offset
    }

    /// Returns the 0-based starting column offset of this view inside its parent [`DenseMatrix`].
    ///
    /// # Parameters
    /// - `self`: Target [`DenseViewMut`].
    ///
    /// # Returns
    /// Starting column index in the parent matrix.
    #[inline]
    pub fn col_offset(&self) -> usize {
        self.col_offset
    }

    /// Returns `true` if this mutable view has zero rows or zero columns.
    ///
    /// # Parameters
    /// - `self`: Target [`DenseViewMut`].
    ///
    /// # Returns
    /// `true` iff `self.nrows() == 0 || self.ncols() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    /// Returns the linear element offset of entry `(0, 0)` of this view inside the parent
    /// matrix's column-major device buffer (`row_offset + col_offset * ld`).
    ///
    /// # Parameters
    /// - `self`: Target [`DenseViewMut`].
    ///
    /// # Returns
    /// Base element offset in the parent storage array.
    #[inline]
    pub fn linear_offset(&self) -> usize {
        self.row_offset + self.col_offset * self.matrix.ld()
    }

    /// Reborrows this mutable view as an immutable [`DenseView`].
    ///
    /// # Parameters
    /// - `self`: Source [`DenseViewMut`].
    ///
    /// # Returns
    /// An immutable [`DenseView`] spanning the same offsets and dimensions.
    #[inline]
    pub fn as_view(&self) -> DenseView<'_, F> {
        DenseView {
            matrix: self.matrix,
            row_offset: self.row_offset,
            col_offset: self.col_offset,
            nrows: self.nrows,
            ncols: self.ncols,
        }
    }

    #[inline]
    pub(crate) fn as_array_arg(&self) -> BufferArg {
        self.matrix.as_array_arg()
    }

    #[inline]
    pub(crate) fn raw_buf(&self) -> RawBuf<'_> {
        self.matrix.raw_buf()
    }

    /// Further slices this mutable view into a nested zero-copy [`DenseViewMut`] relative to
    /// `self`'s origin.
    ///
    /// # Parameters
    /// - `self`: Outer [`DenseViewMut`].
    /// - `row`: Starting 0-based row offset relative to `self`.
    /// - `col`: Starting 0-based column offset relative to `self`.
    /// - `nrows`: Number of rows in the nested view.
    /// - `ncols`: Number of columns in the nested view.
    ///
    /// # Returns
    /// A nested [`DenseViewMut`] referencing the requested sub-window.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `row + nrows > self.nrows()` or
    /// `col + ncols > self.ncols()`.
    pub fn submatrix_mut(
        &mut self,
        row: usize,
        col: usize,
        nrows: usize,
        ncols: usize,
    ) -> Result<DenseViewMut<'_, F>> {
        validate_submatrix_bounds(
            "DenseViewMut::submatrix_mut",
            self.nrows,
            self.ncols,
            row,
            col,
            nrows,
            ncols,
        )?;
        Ok(DenseViewMut {
            matrix: self.matrix,
            row_offset: self.row_offset + row,
            col_offset: self.col_offset + col,
            nrows,
            ncols,
        })
    }

    /// Mutably borrows column `j` of this view as a zero-copy `nrows × 1` [`DenseViewMut`].
    ///
    /// # Parameters
    /// - `self`: Outer [`DenseViewMut`].
    /// - `j`: 0-based column index relative to `self` (`0 <= j < self.ncols()`).
    ///
    /// # Returns
    /// A `self.nrows() × 1` [`DenseViewMut`] over column `j`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `j >= self.ncols()`.
    #[inline]
    pub fn col_mut(&mut self, j: usize) -> Result<DenseViewMut<'_, F>> {
        let nrows = self.nrows;
        self.submatrix_mut(0, j, nrows, 1)
    }
}

impl<'a, F: Float + CubeElement> DenseViewMut<'a, F> {
    /// Copies elements from `src` into `self` entirely on the GPU without host synchronization,
    /// handling arbitrary submatrix offsets and leading dimensions.
    ///
    /// # Parameters
    /// - `self`: Destination [`DenseViewMut`] in device memory.
    /// - `client`: CubeCL [`Client`] used to enqueue the 2D strided copy kernel.
    /// - `src`: Source [`DenseView`] of identical `(nrows, ncols)` shape in device memory.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the GPU copy (no-op if `self.is_empty()`).
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `self.nrows() != src.nrows()` or
    /// `self.ncols() != src.ncols()`.
    pub fn copy_from(&mut self, client: &Client, src: DenseView<'_, F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "copy_from")?;
        if self.nrows != src.nrows || self.ncols != src.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseViewMut::copy_from",
                expected: self.nrows * self.ncols,
                actual: src.nrows * src.ncols,
            });
        }
        let total = self.nrows * self.ncols;
        if total == 0 {
            return Ok(());
        }
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            copy_submatrix_2d_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                src.as_array_arg(),
                self.as_array_arg(),
                src.linear_offset() as u32,
                src.ld() as u32,
                self.linear_offset() as u32,
                self.ld() as u32,
                self.nrows as u32,
                self.ncols as u32,
            );
        }
        Ok(())
    }

    /// Materializes this mutable submatrix view into a newly allocated tightly packed
    /// [`DenseMatrix`] on the GPU without host synchronization.
    ///
    /// # Parameters
    /// - `self`: Source [`DenseViewMut`] in device memory.
    /// - `client`: CubeCL [`Client`] used to allocate and copy the submatrix.
    ///
    /// # Returns
    /// A newly owned tightly packed [`DenseMatrix`] of shape `(self.nrows(), self.ncols())`.
    ///
    /// # Errors
    /// Delegates to [`DenseView::to_owned_matrix`].
    #[inline]
    pub fn to_owned_matrix(&self, client: &Client) -> Result<DenseMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_owned_matrix")?;
        self.as_view().to_owned_matrix(client)
    }

    /// Copies the submatrix elements back to host memory in tightly packed column-major order
    /// (`self.nrows() * self.ncols()`).
    ///
    /// # Parameters
    /// - `self`: Source [`DenseViewMut`] in device memory.
    /// - `client`: CubeCL [`Client`] used to pack and download the submatrix.
    ///
    /// # Returns
    /// A host `Vec<F>` of length `self.nrows() * self.ncols()` in column-major order.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if the backend read-back fails.
    #[inline]
    pub fn to_col_major_vec(&self, client: &Client) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "to_col_major_vec")?;
        self.as_view().to_col_major_vec(client)
    }
}
