//! Fixed-size strided-batched dense BLAS & LAPACK operations on GPU.
//!
//! Designed for high-throughput execution of hundreds to hundreds of thousands of independent
//! small-to-medium dense linear algebra problems of identical dimensions `(m, n)` stored at a
//! uniform inter-matrix `stride` in a single contiguous GPU allocation. Common workloads include:
//! - Structured nonlinear least-squares / Bundle Adjustment Schur complements (`3×3`, `6×6`, `9×9`
//!   camera and landmark blocks),
//! - Block-Jacobi preconditioner diagonal block factorizations and triangular solves,
//! - Batched Model Predictive Control (MPC) / Riccati recursions and trajectory optimization,
//! - Batched Finite Element Method (FEM) element stiffness assembly and local solves.
//!
//! # Key Types & Operations
//! - [`BatchedDenseMatrix`]: column-major strided-batched device container.
//! - [`BatchedCholeskyStatus`], [`BatchedLuPivots`], [`BatchedLuStatus`]: device-resident pivot
//!   and per-batch status buffers supporting zero-sync GPU pipelines.
//! - Level-3 BLAS:
//!   - [`gemm_strided_batched`]: `C_b ← α op(A_b) op(B_b) + β C_b`,
//!   - [`syrk_strided_batched`]: `C_b ← α op(A_b) op(A_b)ᵀ + β C_b`,
//!   - [`trsm_strided_batched`]: triangular solves across all 16 `Side × Uplo × Transpose × Diag` modes.
//! - Factorizations & Linear Solvers:
//!   - [`potrf_strided_batched`], [`potrf_strided_batched_device_status`], [`potrs_strided_batched`],
//!     and [`potrs_vec_strided_batched`] (lower-triangular Cholesky `A_b = L_b L_bᵀ`),
//!   - [`getrf_strided_batched`], [`getrf_strided_batched_device_status`], [`getrs_strided_batched`],
//!     and [`getrs_vec_strided_batched`] (partial-pivoting LU `P_b A_b = L_b U_b`),
//!   - [`geqrf_strided_batched`], [`ormqr_strided_batched`], and [`qr_solve_strided_batched`]
//!     (Householder QR `A_b = Q_b R_b` and least-squares solves).
//!
//! # References
//! - Dongarra, J., Duff, I., Gates, M., Haidar, A., Hammarling, S., Higham, N. J., Hogg, J.,
//!   Valero-Lara, P., Relton, S. D., Tomov, S., & Zounon, M. (2017). *The Design and Performance
//!   of Batched BLAS on Modern High-Performance Computing Systems*. Procedia Computer Science,
//!   108, 495–504.
//! - Abdelfattah, A., Haidar, A., Tomov, S., & Dongarra, J. (2016). *Performance, Design, and
//!   Autotuning of Batched GEMM for GPUs*. ISC High Performance 2016, LNCS 9697, 21–38.
//! - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
//!   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
//!   29(2), 193–208.
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
//!   University Press.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::cholesky::{POTRF_BLOCK_SIZE, potrf_cta_impl};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::{
    DeviceVec, MAX_GRID_BLOCKS, best_vector_size, launch_config_1d, plane_reduction_dim,
};

const BATCH_TILE: usize = 16;
const BATCH_SMEM_STRIDE: usize = 17;

/// Compute a 2D CubeCount `(gx, gy, 1)` covering `num_blocks` logical blocks while staying safely
/// below WebGPU's 65,535 per-dimension limit.
#[inline]
fn grid_2d_blocks(num_blocks: usize) -> (CubeCount, u32) {
    let nb = num_blocks.max(1);
    let max_x = MAX_GRID_BLOCKS as usize;
    if nb <= max_x {
        (CubeCount::Static(nb as u32, 1, 1), nb as u32)
    } else {
        let gx = max_x;
        let gy = nb.div_ceil(gx);
        (CubeCount::Static(gx as u32, gy as u32, 1), gx as u32)
    }
}

#[cube(launch_unchecked)]
fn batched_fill_kernel<F: Float + CubeElement, N: Size>(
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
fn batched_copy_kernel<F: Float, N: Size>(
    src: &[Vector<F, N>],
    dst: &mut [Vector<F, N>],
    n_vecs: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        dst[i] = src[i];
        i += stride;
    }
}

/// Device-resident fixed-size strided-batched column-major dense matrix collection.
///
/// Stores `batch_count` dense matrices of uniform dimensions `(nrows, ncols)` in a single
/// contiguous GPU buffer. Entry `(row, col)` of batch `b` (`0 <= b < batch_count`) resides at
/// linear element offset `b * stride + row + col * ld`, where `ld >= nrows` is the column leading
/// dimension and `stride >= ld * ncols` is the inter-batch element stride.
///
/// # Common Uses
/// This opinionated fixed-size batched container avoids per-matrix GPU allocations and host-side
/// pointer arrays, enabling a single kernel dispatch across thousands of small or medium dense
/// problems such as:
/// - `3×3`, `6×6`, and `9×9` camera/landmark Schur complement blocks in Bundle Adjustment and SLAM,
/// - Diagonal blocks in fixed-block-size Block-Jacobi preconditioners,
/// - Stage Hessians and Riccati recursion matrices in batched Model Predictive Control (MPC),
/// - Per-element stiffness/mass matrices in batched Finite Element Method (FEM) simulations.
///
/// For batches whose matrices have differing dimensions `(m_b, n_b)`, see
/// `crate::vbatched::VariableBatchedMatrix`.
pub struct BatchedDenseMatrix<F: Float> {
    pub(crate) handle: Handle,
    batch_count: usize,
    nrows: usize,
    ncols: usize,
    ld: usize,
    stride: usize,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement> BatchedDenseMatrix<F> {
    /// Allocate an uninitialized, tightly packed strided batch (`ld = nrows`, `stride = nrows * ncols`)
    /// on the GPU.
    ///
    /// Allocates at least one element on device when `batch_count * nrows * ncols == 0` so the
    /// underlying buffer handle remains valid for empty-batch kernel checks.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to allocate device storage.
    /// - `batch_count`: Number of matrices in the batch.
    /// - `nrows`: Number of rows `m` of every matrix in the batch.
    /// - `ncols`: Number of columns `n` of every matrix in the batch.
    ///
    /// # Returns
    /// A newly allocated `BatchedDenseMatrix<R, F>` with uninitialized element values.
    pub fn uninit(client: &Client, batch_count: usize, nrows: usize, ncols: usize) -> Self {
        let ld = nrows;
        let stride = nrows * ncols;
        let total = batch_count * stride;
        let bytes = total.max(1) * size_of::<F>();
        Self {
            handle: client.empty(bytes),
            batch_count,
            nrows,
            ncols,
            ld,
            stride,
            _marker: PhantomData,
        }
    }

    /// Allocate a zero-initialized, tightly packed strided batch (`ld = nrows`,
    /// `stride = nrows * ncols`) on the GPU.
    ///
    /// Uses a vectorized 1D GPU fill kernel so zeroing occurs completely on device with zero host
    /// transfer overhead.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to allocate and zero-fill device storage.
    /// - `batch_count`: Number of matrices in the batch.
    /// - `nrows`: Number of rows `m` of every matrix in the batch.
    /// - `ncols`: Number of columns `n` of every matrix in the batch.
    ///
    /// # Returns
    /// A newly allocated `BatchedDenseMatrix<R, F>` whose entries are all `0.0`.
    pub fn zeros(client: &Client, batch_count: usize, nrows: usize, ncols: usize) -> Self {
        let mat = Self::uninit(client, batch_count, nrows, ncols);
        let total = batch_count * mat.stride;
        if total > 0 {
            if !crate::context::client_supports_float::<F>(client) {
                crate::types::fill_zeros_raw(client, &mat.handle, total * size_of::<F>());
                return mat;
            }
            let vec_size = best_vector_size::<F>(total);
            let n_vecs = total / vec_size;
            let (cc, cd) = launch_config_1d(n_vecs);
            unsafe {
                batched_fill_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    vec_size,
                    mat.as_array_arg(),
                    InputScalar::new(F::new(0.0), F::elem_type_native()),
                    n_vecs as u32,
                );
            }
        }
        mat
    }

    /// Upload a tightly packed column-major host slice of length `batch_count * nrows * ncols`
    /// into a new device-resident [`BatchedDenseMatrix`].
    ///
    /// Each consecutive block of `nrows * ncols` elements in `data` represents one matrix `A_b`
    /// stored in column-major order (`data[b * nrows * ncols + row + col * nrows]`).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client performing the host-to-device upload.
    /// - `batch_count`: Number of matrices in the batch.
    /// - `nrows`: Number of rows `m` per matrix.
    /// - `ncols`: Number of columns `n` per matrix.
    /// - `data`: Contiguous host slice of length `batch_count * nrows * ncols` containing all
    ///   batches in column-major order.
    ///
    /// # Returns
    /// A tightly packed (`ld = nrows`, `stride = nrows * ncols`) `BatchedDenseMatrix<R, F>` on
    /// device.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`]: if `data.len() != batch_count * nrows * ncols`.
    pub fn from_col_major(
        client: &Client,
        batch_count: usize,
        nrows: usize,
        ncols: usize,
        data: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_col_major")?;
        let stride = nrows * ncols;
        let expected = batch_count * stride;
        if data.len() != expected {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BatchedDenseMatrix::from_col_major",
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
            batch_count,
            nrows,
            ncols,
            ld: nrows,
            stride,
            _marker: PhantomData,
        })
    }

    /// Return the number of matrices (`batch_count`) in this batch.
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.batch_count
    }

    /// Return the number of rows `m` of each matrix in the batch.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Return the number of columns `n` of each matrix in the batch.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Return the column leading dimension `ld` (element stride between consecutive columns of a
    /// matrix; `ld >= nrows`).
    #[inline]
    pub fn ld(&self) -> usize {
        self.ld
    }

    /// Return the inter-batch element stride (element offset between matrix `b` and matrix `b + 1`;
    /// `stride >= ld * ncols`).
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Return the total number of elements allocated across the strided buffer (`batch_count * stride`).
    #[inline]
    pub fn total_storage(&self) -> usize {
        self.batch_count * self.stride
    }

    /// Return `true` if `batch_count == 0`, `nrows == 0`, or `ncols == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.batch_count == 0 || self.nrows == 0 || self.ncols == 0
    }

    #[inline]
    pub(crate) fn as_array_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.total_storage().max(1)) }
    }

    /// Download all matrices in the batch to host memory as a tightly packed column-major `Vec<F>`
    /// of length `batch_count * nrows * ncols`.
    ///
    /// If the device buffer has padding (`ld > nrows` or `stride > nrows * ncols`), padding entries
    /// are stripped on host so the returned vector is always tightly packed.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for the device-to-host readback.
    ///
    /// # Returns
    /// A tightly packed `Vec<F>` containing all `batch_count` column-major matrices (empty if
    /// [`Self::is_empty`] is `true`).
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if the device readback fails or returns fewer bytes
    ///   than `self.total_storage()`.
    pub fn to_col_major_vec(&self, client: &Client) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "to_col_major_vec")?;
        if self.is_empty() {
            return Ok(Vec::new());
        }
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let slice = F::from_bytes(&bytes);
        let needed = self.total_storage();
        if slice.len() < needed {
            return Err(LibreSparseError::DeviceError(format!(
                "short read: expected {} elements, got {}",
                needed,
                slice.len()
            )));
        }
        if self.ld == self.nrows && self.stride == self.nrows * self.ncols {
            Ok(slice[..needed].to_vec())
        } else {
            let mut out = Vec::with_capacity(self.batch_count * self.nrows * self.ncols);
            for b in 0..self.batch_count {
                let base = b * self.stride;
                for c in 0..self.ncols {
                    let off = base + c * self.ld;
                    out.extend_from_slice(&slice[off..off + self.nrows]);
                }
            }
            Ok(out)
        }
    }

    /// Allocate a fresh device-resident deep copy of this batch, preserving `ld` and `stride`.
    ///
    /// Uses a vectorized 1D device-to-device copy kernel with zero host synchronization.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to allocate and copy the buffer.
    ///
    /// # Returns
    /// A new `BatchedDenseMatrix<R, F>` with identical dimensions, layout, and element values.
    pub fn clone_device(&self, client: &Client) -> Self {
        let total = self.total_storage();
        let out = Self {
            handle: client.empty(total.max(1) * size_of::<F>()),
            batch_count: self.batch_count,
            nrows: self.nrows,
            ncols: self.ncols,
            ld: self.ld,
            stride: self.stride,
            _marker: PhantomData,
        };
        if total > 0 {
            if !crate::context::client_supports_float::<F>(client) {
                crate::types::copy_bytes_raw(
                    client,
                    &self.handle,
                    &out.handle,
                    total * size_of::<F>(),
                );
                return out;
            }
            let vec_size = best_vector_size::<F>(total);
            let n_vecs = total / vec_size;
            let (cc, cd) = launch_config_1d(n_vecs);
            unsafe {
                batched_copy_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    vec_size,
                    self.as_array_arg(),
                    out.as_array_arg(),
                    n_vecs as u32,
                );
            }
        }
        out
    }

    /// Copy all elements from `src` into `self` completely on device via a vectorized 1D copy
    /// kernel.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client executing the device-to-device copy.
    /// - `src`: Source batch whose `batch_count`, `nrows`, `ncols`, `ld`, and `stride` must all
    ///   match `self`.
    ///
    /// # Returns
    /// `Ok(())` after queuing the copy kernel.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`]: if any of `batch_count`, `nrows`, `ncols`, `ld`,
    ///   or `stride` differ between `self` and `src`.
    pub fn copy_from(&mut self, client: &Client, src: &Self) -> Result<()> {
        crate::context::require_float_support::<F>(client, "copy_from")?;
        if self.batch_count != src.batch_count
            || self.nrows != src.nrows
            || self.ncols != src.ncols
            || self.ld != src.ld
            || self.stride != src.stride
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BatchedDenseMatrix::copy_from",
                expected: self.total_storage(),
                actual: src.total_storage(),
            });
        }
        let total = self.total_storage();
        if total > 0 {
            let vec_size = best_vector_size::<F>(total);
            let n_vecs = total / vec_size;
            let (cc, cd) = launch_config_1d(n_vecs);
            unsafe {
                batched_copy_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    vec_size,
                    src.as_array_arg(),
                    self.as_array_arg(),
                    n_vecs as u32,
                );
            }
        }
        Ok(())
    }
}

/// Device-resident per-batch Cholesky factorization status buffer returned by
/// [`potrf_strided_batched_device_status`].
///
/// Stores one LAPACK-style `i32` status code per matrix in the batch: `0` indicates that the
/// leading principal minors were strictly positive (SPD factorization succeeded), while `k > 0`
/// indicates that the leading minor of order `k` (1-based) was not positive definite.
///
/// # Common Uses
/// Keeping status codes on the GPU avoids a host-synchronizing readback after batched Cholesky
/// factorization—essential inside iterative Levenberg–Marquardt / Bundle Adjustment damping loops,
/// Block-Jacobi setup, and batched Riccati recursions where callers either check status lazily or
/// inspect which specific blocks failed SPD checks.
pub struct BatchedCholeskyStatus {
    pub(crate) handle: Handle,
    batch_count: usize,
    _marker: PhantomData<()>,
}

impl BatchedCholeskyStatus {
    /// Return the number of per-batch status entries stored in this buffer.
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.batch_count
    }

    /// Download all per-batch LAPACK `info` codes from device to host (`0` = SPD success,
    /// `k > 0` = 1-based non-positive-definite pivot index).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for the device-to-host readback.
    ///
    /// # Returns
    /// A `Vec<i32>` of length `self.batch_count()` containing the status code for each batch
    /// matrix.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if reading the device buffer fails.
    pub fn to_host(&self, client: &Client) -> Result<Vec<i32>> {
        if self.batch_count == 0 {
            return Ok(Vec::new());
        }
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        Ok(i32::from_bytes(&bytes)[..self.batch_count].to_vec())
    }

    /// Read all per-batch status codes from device and verify that every matrix in the batch was
    /// symmetric positive definite.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to read the status buffer.
    ///
    /// # Returns
    /// `Ok(())` if every batch entry is `0`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if reading the device buffer fails.
    /// - [`LibreSparseError::BatchedNotPositiveDefinite`]: for the first batch index `batch` whose
    ///   status code `pivot > 0` indicates a non-positive pivot.
    pub fn check(&self, client: &Client) -> Result<()> {
        let infos = self.to_host(client)?;
        for (batch, info) in infos.into_iter().enumerate() {
            if info > 0 {
                return Err(LibreSparseError::BatchedNotPositiveDefinite {
                    batch,
                    pivot: info as usize,
                });
            }
        }
        Ok(())
    }
}

// ============================================================================
// Strided-Batched GEMM
// ============================================================================

/// Packed 1D thread-per-output-element batched GEMM for tiny matrices (`m <= 8 && n <= 8`).
/// Packs multiple batches per 256-thread CTA for 100% lane utilization and zero barriers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_batched_tiny_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    stride_a_u32: u32,
    stride_b_u32: u32,
    stride_c_u32: u32,
    batch_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let mn = m * n;
    let total = (batch_u32 as usize) * mn;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;
    let sa = stride_a_u32 as usize;
    let sb = stride_b_u32 as usize;
    let sc = stride_c_u32 as usize;

    let mut idx = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let batch = idx / mn;
        let rem = idx - batch * mn;
        let col = rem / m;
        let row = rem - col * m;

        let a_base = batch * sa;
        let b_base = batch * sb;
        let mut acc = F::new(0.0_f32);
        let mut p = 0usize;
        while p < k {
            let av = if comptime!(trans_a) {
                a[a_base + p + row * lda]
            } else {
                a[a_base + row + p * lda]
            };
            let bv = if comptime!(trans_b) {
                b[b_base + col + p * ldb]
            } else {
                b[b_base + p + col * ldb]
            };
            acc += av * bv;
            p += 1;
        }
        let c_idx = batch * sc + row + col * ldc;
        if comptime!(beta_is_zero) {
            c[c_idx] = alpha * acc;
        } else {
            c[c_idx] = alpha * acc + beta * c[c_idx];
        }
        idx += gstride;
    }
}

/// 2D `16×16` shared-memory tiled batched GEMM (`2 * 16 * 17 * sizeof(F) <= 4.35 KB` SMEM)
/// flattened across a 2D grid so arbitrary `batch_count` stays within WebGPU limits.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_batched_tiled_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    stride_a_u32: u32,
    stride_b_u32: u32,
    stride_c_u32: u32,
    tiles_m_u32: u32,
    tiles_n_u32: u32,
    total_blocks_u32: u32,
    grid_x_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    if bid >= total_blocks_u32 as usize {
        terminate!();
    }

    let tm = tiles_m_u32 as usize;
    let tn = tiles_n_u32 as usize;
    let tiles_per_batch = tm * tn;
    let batch = bid / tiles_per_batch;
    let local_tile = bid - batch * tiles_per_batch;
    let tile_c = local_tile / tm;
    let tile_r = local_tile - tile_c * tm;

    let tx = UNIT_POS_X as usize; // 0..16 (row)
    let ty = UNIT_POS_Y as usize; // 0..16 (col)

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;

    let row = tile_r * BATCH_TILE + tx;
    let col = tile_c * BATCH_TILE + ty;
    let a_base = batch * (stride_a_u32 as usize);
    let b_base = batch * (stride_b_u32 as usize);

    let mut sa = Shared::<[F]>::new_slice(BATCH_TILE * BATCH_SMEM_STRIDE);
    let mut sb = Shared::<[F]>::new_slice(BATCH_TILE * BATCH_SMEM_STRIDE);

    let mut acc = F::new(0.0_f32);
    let mut k0 = 0usize;
    while k0 < k {
        let a_col = k0 + ty;
        let mut av = F::new(0.0_f32);
        if row < m && a_col < k {
            av = if comptime!(trans_a) {
                a[a_base + a_col + row * lda]
            } else {
                a[a_base + row + a_col * lda]
            };
        }
        sa[ty * BATCH_SMEM_STRIDE + tx] = av;

        let b_row = k0 + tx;
        let mut bv = F::new(0.0_f32);
        if b_row < k && col < n {
            bv = if comptime!(trans_b) {
                b[b_base + col + b_row * ldb]
            } else {
                b[b_base + b_row + col * ldb]
            };
        }
        sb[ty * BATCH_SMEM_STRIDE + tx] = bv;

        sync_cube();

        #[unroll]
        for p in 0..16usize {
            acc += sa[p * BATCH_SMEM_STRIDE + tx] * sb[ty * BATCH_SMEM_STRIDE + p];
        }

        sync_cube();
        k0 += BATCH_TILE;
    }

    if row < m && col < n {
        let c_idx = batch * (stride_c_u32 as usize) + row + col * ldc;
        if comptime!(beta_is_zero) {
            c[c_idx] = alpha * acc;
        } else {
            c[c_idx] = alpha * acc + beta * c[c_idx];
        }
    }
}

/// Strided-batched general matrix-matrix multiplication (`GEMM`): for every batch `b` in
/// `0..batch_count`, computes `C_b ← α op(A_b) op(B_b) + β C_b`.
///
/// Here `op(X) = X` for [`Transpose::NoTrans`] and `op(X) = Xᵀ` for [`Transpose::Trans`], with
/// `op(A_b)` of shape `m × k`, `op(B_b)` of shape `k × n`, and `C_b` of shape `m × n`.
///
/// # Algorithm & GPU Dispatch
/// Selects between two GPU scheduling strategies based on output dimensions `(m, n)`:
/// - **Tiny matrices (`m <= 12 && n <= 12`)**: 1D thread-per-output-element kernel packing many
///   independent batches into each 256-thread workgroup for 100% lane utilization and zero
///   synchronization barriers (ideal for `3×3`, `6×6`, `9×9` Bundle Adjustment and robotics
///   batches).
/// - **Medium/large matrices (`m > 12 || n > 12`)**: 2D `16×16` shared-memory tiled GEMM using
///   padded `16×17` SMEM tiles (`<= 4.35 KB` SMEM per CTA) flattened across a 2D grid so arbitrary
///   `batch_count` remains below WebGPU's 65,535 per-dimension block limit.
///
/// When `beta == 0`, existing entries of `C_b` are not read (safe for uninitialized `c` or buffers
/// containing `NaN`/`Inf`).
///
/// # References
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Abdelfattah, A., Haidar, A., Tomov, S., & Dongarra, J. (2016). *Performance, Design, and
///   Autotuning of Batched GEMM for GPUs*. ISC High Performance 2016, LNCS 9697, 21–38.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §1.1. Johns Hopkins
///   University Press.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the batched GEMM kernel.
/// - `trans_a`: Whether to use `A_b` ([`Transpose::NoTrans`]) or `A_bᵀ` ([`Transpose::Trans`]).
/// - `trans_b`: Whether to use `B_b` ([`Transpose::NoTrans`]) or `B_bᵀ` ([`Transpose::Trans`]).
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: Left operand batch with `op(A_b)` of shape `m × k`.
/// - `b`: Right operand batch with `op(B_b)` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to `C_b`.
/// - `c`: Mutable output batch of shape `batch_count × m × n`. **Updated in-place** with
///   `α op(A_b) op(B_b) + β C_b`.
///
/// # Returns
/// `Ok(())` once the GPU kernel has been queued (no-op when `batch_count == 0`, `m == 0`, or
/// `n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `batch_count` differs across `a`, `b`, and `c`,
///   if the inner contraction dimensions `k` of `op(A_b)` and `op(B_b)` do not match, or if `c`
///   does not have shape `(m, n)`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_strided_batched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: F,
    a: &BatchedDenseMatrix<F>,
    b: &BatchedDenseMatrix<F>,
    beta: F,
    c: &mut BatchedDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "gemm_strided_batched")?;
    let batch = a.batch_count();
    if b.batch_count() != batch || c.batch_count() != batch {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemm_strided_batched batch_count",
            expected: batch,
            actual: if b.batch_count() != batch {
                b.batch_count()
            } else {
                c.batch_count()
            },
        });
    }
    let (m, ka) = match trans_a {
        Transpose::NoTrans => (a.nrows(), a.ncols()),
        Transpose::Trans => (a.ncols(), a.nrows()),
    };
    let (kb, n) = match trans_b {
        Transpose::NoTrans => (b.nrows(), b.ncols()),
        Transpose::Trans => (b.ncols(), b.nrows()),
    };
    if ka != kb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemm_strided_batched inner k",
            expected: ka,
            actual: kb,
        });
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemm_strided_batched output C shape",
            expected: m * n,
            actual: c.nrows() * c.ncols(),
        });
    }
    if batch == 0 || m == 0 || n == 0 {
        return Ok(());
    }

    let ta = trans_a == Transpose::Trans;
    let tb = trans_b == Transpose::Trans;
    let beta_is_zero = beta == <F as num_traits::Zero>::zero();

    if m <= 12 && n <= 12 {
        let total = batch * m * n;
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            gemm_batched_tiny_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.as_array_arg(),
                b.as_array_arg(),
                c.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                m as u32,
                n as u32,
                ka as u32,
                a.ld() as u32,
                b.ld() as u32,
                c.ld() as u32,
                a.stride() as u32,
                b.stride() as u32,
                c.stride() as u32,
                batch as u32,
                ta,
                tb,
                beta_is_zero,
            );
        }
    } else {
        let tm = m.div_ceil(BATCH_TILE);
        let tn = n.div_ceil(BATCH_TILE);
        let total_blocks = batch * tm * tn;
        let (cc, gx) = grid_2d_blocks(total_blocks);
        unsafe {
            gemm_batched_tiled_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(BATCH_TILE as u32, BATCH_TILE as u32),
                a.as_array_arg(),
                b.as_array_arg(),
                c.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                m as u32,
                n as u32,
                ka as u32,
                a.ld() as u32,
                b.ld() as u32,
                c.ld() as u32,
                a.stride() as u32,
                b.stride() as u32,
                c.stride() as u32,
                tm as u32,
                tn as u32,
                total_blocks as u32,
                gx,
                ta,
                tb,
                beta_is_zero,
            );
        }
    }

    Ok(())
}

// ============================================================================
// Strided-Batched SYRK
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn syrk_batched_tiny_kernel<F: Float + CubeElement>(
    a: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    n_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    ldc_u32: u32,
    stride_a_u32: u32,
    stride_c_u32: u32,
    batch_u32: u32,
    #[comptime] lower: bool,
    #[comptime] trans: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let nn = n * n;
    let total = (batch_u32 as usize) * nn;
    let lda = lda_u32 as usize;
    let ldc = ldc_u32 as usize;
    let sa = stride_a_u32 as usize;
    let sc = stride_c_u32 as usize;

    let mut idx = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let batch = idx / nn;
        let rem = idx - batch * nn;
        let col = rem / n;
        let row = rem - col * n;
        let active = if comptime!(lower) {
            row >= col
        } else {
            row <= col
        };
        if active {
            let a_base = batch * sa;
            let mut acc = F::new(0.0_f32);
            let mut p = 0usize;
            while p < k {
                let ar = if comptime!(trans) {
                    a[a_base + p + row * lda]
                } else {
                    a[a_base + row + p * lda]
                };
                let ac = if comptime!(trans) {
                    a[a_base + p + col * lda]
                } else {
                    a[a_base + col + p * lda]
                };
                acc += ar * ac;
                p += 1;
            }
            let c_idx = batch * sc + row + col * ldc;
            if comptime!(beta_is_zero) {
                c[c_idx] = alpha * acc;
            } else {
                c[c_idx] = alpha * acc + beta * c[c_idx];
            }
        }
        idx += gstride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn syrk_batched_tiled_kernel<F: Float + CubeElement>(
    a: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    n_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    ldc_u32: u32,
    stride_a_u32: u32,
    stride_c_u32: u32,
    tiles_n_u32: u32,
    total_blocks_u32: u32,
    grid_x_u32: u32,
    #[comptime] lower: bool,
    #[comptime] trans: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    if bid >= total_blocks_u32 as usize {
        terminate!();
    }

    let tn = tiles_n_u32 as usize;
    let tiles_per_batch = tn * tn;
    let batch = bid / tiles_per_batch;
    let local_tile = bid - batch * tiles_per_batch;
    let tile_c = local_tile / tn;
    let tile_r = local_tile - tile_c * tn;

    if comptime!(lower) {
        if tile_r < tile_c {
            terminate!();
        }
    } else if tile_r > tile_c {
        terminate!();
    }

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let lda = lda_u32 as usize;
    let ldc = ldc_u32 as usize;

    let row = tile_r * BATCH_TILE + tx;
    let col = tile_c * BATCH_TILE + ty;
    let a_base = batch * (stride_a_u32 as usize);

    let mut sa = Shared::<[F]>::new_slice(BATCH_TILE * BATCH_SMEM_STRIDE);
    let mut sb = Shared::<[F]>::new_slice(BATCH_TILE * BATCH_SMEM_STRIDE);

    let mut acc = F::new(0.0_f32);
    let mut k0 = 0usize;
    while k0 < k {
        let pk_a = k0 + ty;
        let mut av = F::new(0.0_f32);
        if row < n && pk_a < k {
            av = if comptime!(trans) {
                a[a_base + pk_a + row * lda]
            } else {
                a[a_base + row + pk_a * lda]
            };
        }
        sa[ty * BATCH_SMEM_STRIDE + tx] = av;

        let pk_b = k0 + tx;
        let mut bv = F::new(0.0_f32);
        if col < n && pk_b < k {
            bv = if comptime!(trans) {
                a[a_base + pk_b + col * lda]
            } else {
                a[a_base + col + pk_b * lda]
            };
        }
        sb[ty * BATCH_SMEM_STRIDE + tx] = bv;

        sync_cube();

        #[unroll]
        for p in 0..16usize {
            acc += sa[p * BATCH_SMEM_STRIDE + tx] * sb[ty * BATCH_SMEM_STRIDE + p];
        }

        sync_cube();
        k0 += BATCH_TILE;
    }

    if row < n && col < n {
        let active = if comptime!(lower) {
            row >= col
        } else {
            row <= col
        };
        if active {
            let c_idx = batch * (stride_c_u32 as usize) + row + col * ldc;
            if comptime!(beta_is_zero) {
                c[c_idx] = alpha * acc;
            } else {
                c[c_idx] = alpha * acc + beta * c[c_idx];
            }
        }
    }
}

/// Strided-batched symmetric rank-`k` update (`SYRK`): for every batch `b` in `0..batch_count`,
/// computes `C_b ← α op(A_b) op(A_b)ᵀ + β C_b`, updating only the triangle specified by `uplo`.
///
/// Here `op(A_b) = A_b` (`n × k`) when `trans == Transpose::NoTrans`, and `op(A_b) = A_bᵀ`
/// (`n × k` from a `k × n` stored matrix) when `trans == Transpose::Trans`.
///
/// # Algorithm & GPU Dispatch
/// Dispatches across two specialized GPU paths:
/// - **Tiny matrices (`n <= 12`)**: 1D thread-per-entry kernel packing many batches into each
///   256-thread workgroup with zero barriers, skipping entries outside the target triangle.
/// - **Medium/large matrices (`n > 12`)**: `16×16` shared-memory tiled kernel (`16×17` padded SMEM
///   tiles) flattened across a 2D grid to stay below WebGPU's 65,535 per-dimension block limit,
///   early-terminating tiles strictly outside the requested triangle.
///
/// When `beta == 0`, the existing contents of `C_b` are never read (safe even if `c` was created
/// with [`BatchedDenseMatrix::uninit`] or contains `NaN`/`Inf`).
///
/// # References
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Abdelfattah, A., Haidar, A., Tomov, S., & Dongarra, J. (2016). *Performance, Design, and
///   Autotuning of Batched GEMM for GPUs*. ISC High Performance 2016, LNCS 9697, 21–38.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §1.1. Johns Hopkins
///   University Press.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the SYRK kernel.
/// - `uplo`: [`Uplo::Lower`] to update only the lower triangle (`row >= col`) of each `C_b`, or
///   [`Uplo::Upper`] to update only the upper triangle (`row <= col`). The opposite triangle is
///   untouched.
/// - `trans`: [`Transpose::NoTrans`] for `α A_b A_bᵀ + β C_b`, or [`Transpose::Trans`] for
///   `α A_bᵀ A_b + β C_b`.
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: Input batch of shape `batch_count × n × k` (`NoTrans`) or `batch_count × k × n`
///   (`Trans`).
/// - `beta`: Scalar multiplier `β` applied to the target triangle of `C_b`.
/// - `c`: Mutable square `batch_count × n × n` output batch. **Updated in-place** on the triangle
///   specified by `uplo`.
///
/// # Returns
/// `Ok(())` once the GPU kernel has been queued (no-op when `batch_count == 0` or `n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `c.batch_count() != a.batch_count()`, or if
///   `c.nrows() != n` or `c.ncols() != n`.
#[allow(clippy::too_many_arguments)]
pub fn syrk_strided_batched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    alpha: F,
    a: &BatchedDenseMatrix<F>,
    beta: F,
    c: &mut BatchedDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "syrk_strided_batched")?;
    let batch = a.batch_count();
    if c.batch_count() != batch {
        return Err(LibreSparseError::DimensionMismatch {
            context: "syrk_strided_batched batch_count",
            expected: batch,
            actual: c.batch_count(),
        });
    }
    let (n, k) = match trans {
        Transpose::NoTrans => (a.nrows(), a.ncols()),
        Transpose::Trans => (a.ncols(), a.nrows()),
    };
    if c.nrows() != n || c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "syrk_strided_batched output C shape",
            expected: n * n,
            actual: c.nrows() * c.ncols(),
        });
    }
    if batch == 0 || n == 0 {
        return Ok(());
    }

    let lower = uplo == Uplo::Lower;
    let is_trans = trans == Transpose::Trans;
    let beta_is_zero = beta == <F as num_traits::Zero>::zero();

    if n <= 12 {
        let total = batch * n * n;
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            syrk_batched_tiny_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.as_array_arg(),
                c.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                n as u32,
                k as u32,
                a.ld() as u32,
                c.ld() as u32,
                a.stride() as u32,
                c.stride() as u32,
                batch as u32,
                lower,
                is_trans,
                beta_is_zero,
            );
        }
    } else {
        let tn = n.div_ceil(BATCH_TILE);
        let total_blocks = batch * tn * tn;
        let (cc, gx) = grid_2d_blocks(total_blocks);
        unsafe {
            syrk_batched_tiled_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(BATCH_TILE as u32, BATCH_TILE as u32),
                a.as_array_arg(),
                c.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                n as u32,
                k as u32,
                a.ld() as u32,
                c.ld() as u32,
                a.stride() as u32,
                c.stride() as u32,
                tn as u32,
                total_blocks as u32,
                gx,
                lower,
                is_trans,
                beta_is_zero,
            );
        }
    }
    Ok(())
}

// ============================================================================
// Strided-Batched Cholesky Factorization (`potrf_strided_batched`)
// ============================================================================

/// 1-thread-per-batch in-place lower Cholesky for tiny SPD blocks (`n <= 16`, e.g. `3x3`, `6x6`,
/// `9x9`, `12x12` camera/landmark & Block-Jacobi blocks). Zero barriers, 256 batches/CTA!
#[cube(launch_unchecked)]
fn potrf_batched_small_kernel<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    n_u32: u32,
    ld_u32: u32,
    stride_u32: u32,
    batch_u32: u32,
) {
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    let stride = stride_u32 as usize;
    let batch_count = batch_u32 as usize;

    let mut b = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while b < batch_count {
        let base = b * stride;
        let mut fail = 0i32;

        let mut j = 0usize;
        while j < n && fail == 0 {
            // Left-looking dot product for diagonal (j, j): A[j, j] - sum_{k < j} L[j, k]^2.
            let mut sum_d = a[base + j + j * ld];
            let mut k = 0usize;
            while k < j {
                let ljk = a[base + j + k * ld];
                sum_d -= ljk * ljk;
                k += 1;
            }
            let is_pos = sum_d > F::new(0.0_f32);
            if !is_pos {
                fail = (j + 1) as i32;
            } else {
                let diag = F::sqrt(sum_d);
                let inv = F::new(1.0_f32) / diag;
                a[base + j + j * ld] = diag;

                // Update column j below diagonal: L[i, j] = (A[i, j] - sum_{k < j} L[i, k] * L[j, k]) / diag.
                let mut i = j + 1;
                while i < n {
                    let mut s = a[base + i + j * ld];
                    let mut k2 = 0usize;
                    while k2 < j {
                        s -= a[base + i + k2 * ld] * a[base + j + k2 * ld];
                        k2 += 1;
                    }
                    a[base + i + j * ld] = s * inv;
                    i += 1;
                }
                j += 1;
            }
        }

        info[b] = fail;
        b += gstride;
    }
}

/// Cooperative SMEM right-looking batched lower Cholesky for `n <= 32`.
///
/// Packs `m_per_cta` independent matrices per workgroup (`CubeDim = (tile, m_per_cta)`),
/// loads and stores columns 100% coalesced across `tx`, performs the entire factorization
/// in bank-conflict-free SMEM (`stride = tile + 1`) with only 2 barriers per column, and
/// writes per-batch `info[b]` directly (eliminating the separate `zero_i32_kernel` launch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn potrf_batched_smem_kernel<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    n_u32: u32,
    ld_u32: u32,
    stride_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] tile: usize,
    #[comptime] m_per_cta: usize,
) {
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    let stride = stride_u32 as usize;
    let b = bid * m_per_cta + ty;
    let valid_b = b < batch_u32 as usize;
    let a_base = b * stride;

    let sm_stride = comptime!(tile + 1);
    let mat_elems = comptime!(tile * (tile + 1));
    let mut s_mat = Shared::<[F]>::new_slice(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_inv = Shared::<[F]>::new_slice(m_per_cta);
    let mut s_fail = Shared::<[i32]>::new_slice(m_per_cta);
    let mat_off = ty * mat_elems;

    // Coalesced load of lower triangle into column-major SMEM.
    if valid_b && tx < n {
        let mut c = 0usize;
        while c <= tx {
            s_mat[mat_off + c * sm_stride + tx] = a[a_base + tx + c * ld];
            c += 1;
        }
    }
    if tx == 0 {
        s_fail[ty] = 0i32;
        s_inv[ty] = F::new(0.0_f32);
    }
    sync_cube();

    // Right-looking in-SMEM Cholesky: 2 workgroup-uniform barriers per column k.
    let mut k = 0usize;
    while k < n {
        if valid_b && tx == k && s_fail[ty] == 0i32 {
            let diag_val = s_mat[mat_off + k * sm_stride + k];
            if diag_val > F::new(0.0_f32) {
                let d = F::sqrt(diag_val);
                s_mat[mat_off + k * sm_stride + k] = d;
                s_inv[ty] = F::new(1.0_f32) / d;
            } else {
                s_fail[ty] = (k + 1) as i32;
            }
        }
        sync_cube();

        let failed = s_fail[ty] != 0i32;
        let mut l_ik = F::new(0.0_f32);
        if valid_b && !failed && tx > k && tx < n {
            l_ik = s_mat[mat_off + k * sm_stride + tx] * s_inv[ty];
            s_mat[mat_off + k * sm_stride + tx] = l_ik;
        }
        sync_cube();

        if valid_b && !failed && tx > k && tx < n {
            let mut c = k + 1;
            while c <= tx {
                let l_ck = s_mat[mat_off + k * sm_stride + c];
                let idx = mat_off + c * sm_stride + tx;
                s_mat[idx] -= l_ik * l_ck;
                c += 1;
            }
        }
        k += 1;
    }

    sync_cube();

    // Coalesced store of lower triangle + per-batch status.
    if valid_b {
        if tx < n {
            let mut c = 0usize;
            while c <= tx {
                a[a_base + tx + c * ld] = s_mat[mat_off + c * sm_stride + tx];
                c += 1;
            }
        }
        if tx == 0 {
            info[b] = s_fail[ty];
        }
    }
}

/// 1-CTA-per-batch lower Cholesky for medium/large blocks (`n > 32`), reusing `potrf_cta_impl`.
#[cube(launch_unchecked)]
fn potrf_batched_cta_kernel<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    n_u32: u32,
    ld_u32: u32,
    stride_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
    #[comptime] use_tile64: bool,
    #[comptime] need_storage_sync: bool,
) {
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    if bid >= batch_u32 as usize {
        terminate!();
    }
    let a_off = bid * (stride_u32 as usize);
    potrf_cta_impl::<F>(
        a,
        info,
        bid,
        a_off,
        0usize,
        n_u32 as usize,
        ld_u32 as usize,
        use_plane,
        is_f32,
        use_tile64,
        need_storage_sync,
    );
}

#[cube(launch_unchecked)]
fn zero_i32_kernel(out: &mut [i32], n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        out[i] = 0i32;
        i += stride;
    }
}

/// Strided-batched lower-triangular Cholesky factorization (`A_b = L_b L_bᵀ`) with zero-sync
/// device-resident per-batch status reporting.
///
/// # Algorithm & GPU Dispatch
/// Computes `O(n³ / 3)` lower-triangular Cholesky factorization across three size-tuned GPU tiers:
/// - **Tiny blocks (`n <= 6`, or `n <= 9` for `f64`)**: 1-thread-per-batch left-looking Cholesky
///   with zero barriers and up to 256 independent matrices per CTA (ideal for `3×3`, `6×6`, `9×9`
///   Bundle Adjustment landmark/camera blocks and tiny Block-Jacobi preconditioner blocks).
/// - **Small blocks (`n <= 32`)**: cooperative multi-matrix-per-CTA right-looking SMEM Cholesky
///   packing `m_per_cta` matrices per workgroup in bank-conflict-free `(tile + 1)`-padded SMEM
///   with 2 workgroup-uniform barriers per column and direct per-batch `info` writeback.
/// - **Medium/large blocks (`n > 32`)**: 1-CTA-per-batch tiled Cholesky reusing the core CTA
///   implementation (`potrf_cta_impl`) with plane/subgroup reductions where supported.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2.5. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the factorization kernels.
/// - `a`: Mutable square `batch_count × n × n` SPD matrix batch. Only the lower triangle (including
///   diagonal) of each `A_b` is read and **overwritten in-place** with `L_b`; the strictly upper
///   triangle is untouched.
///
/// # Returns
/// A [`BatchedCholeskyStatus`] holding device-resident LAPACK `info` codes (`0` = SPD success,
/// `k > 0` = 1-based non-positive-definite pivot index) with zero host synchronization. Call
/// [`BatchedCholeskyStatus::check`] or [`BatchedCholeskyStatus::to_host`] when host inspection is
/// desired.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `a` is not square (`a.nrows() != a.ncols()`).
pub fn potrf_strided_batched_device_status<F: Float + CubeElement>(
    client: &Client,
    a: &mut BatchedDenseMatrix<F>,
) -> Result<BatchedCholeskyStatus> {
    crate::context::require_float_support::<F>(client, "potrf_strided_batched_device_status")?;
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrf_strided_batched (matrices must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    let batch = a.batch_count();
    let n = a.nrows();
    let info_handle = client.empty(batch.max(1) * size_of::<i32>());
    if batch == 0 || n == 0 {
        return Ok(BatchedCholeskyStatus {
            handle: info_handle,
            batch_count: batch,
            _marker: PhantomData,
        });
    }

    if n <= 6 || (size_of::<F>() > 4 && n <= 9) {
        let (cc, cd) = launch_config_1d(batch);
        unsafe {
            potrf_batched_small_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.as_array_arg(),
                BufferArg::from_raw_parts(info_handle.clone(), batch),
                n as u32,
                a.ld() as u32,
                a.stride() as u32,
                batch as u32,
            );
        }
    } else if n <= 32 {
        let (tile, m_per_cta) = if n <= 8 {
            (8usize, 8usize)
        } else if n <= 16 {
            (16usize, 4usize)
        } else if size_of::<F>() <= 4 {
            (32usize, 2usize)
        } else {
            (32usize, 1usize)
        };
        let num_blocks = batch.div_ceil(m_per_cta);
        let (cc, gx) = grid_2d_blocks(num_blocks);
        unsafe {
            potrf_batched_smem_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(tile as u32, m_per_cta as u32),
                a.as_array_arg(),
                BufferArg::from_raw_parts(info_handle.clone(), batch),
                n as u32,
                a.ld() as u32,
                a.stride() as u32,
                batch as u32,
                gx,
                tile,
                m_per_cta,
            );
        }
    } else {
        // Zero per-batch status flags before calling potrf_cta_impl.
        let (cc_z, cd_z) = launch_config_1d(batch);
        unsafe {
            zero_i32_kernel::launch_unchecked(
                client,
                cc_z,
                cd_z,
                BufferArg::from_raw_parts(info_handle.clone(), batch),
                batch as u32,
            );
        }
        let use_plane = plane_reduction_dim(client) == Some(POTRF_BLOCK_SIZE as u32);
        let is_f32 = core::mem::size_of::<F>() == 4;
        let use_tile64 = is_f32;
        let need_storage_sync = !crate::context::is_cuda_or_hip(client);
        let (cc, gx) = grid_2d_blocks(batch);
        unsafe {
            potrf_batched_cta_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                a.as_array_arg(),
                BufferArg::from_raw_parts(info_handle.clone(), batch),
                n as u32,
                a.ld() as u32,
                a.stride() as u32,
                batch as u32,
                gx,
                use_plane,
                is_f32,
                use_tile64,
                need_storage_sync,
            );
        }
    }

    Ok(BatchedCholeskyStatus {
        handle: info_handle,
        batch_count: batch,
        _marker: PhantomData,
    })
}

/// Strided-batched lower-triangular Cholesky factorization (`A_b = L_b L_bᵀ`) with host-side
/// positive-definiteness verification.
///
/// Convenience wrapper around [`potrf_strided_batched_device_status`] that runs the batched
/// Cholesky factorization on GPU and immediately calls [`BatchedCholeskyStatus::check`] to read
/// per-batch status codes back to host. Use [`potrf_strided_batched_device_status`] directly when
/// you want to keep error checking on device without host synchronization.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2.5. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the factorization and status readback.
/// - `a`: Mutable square `batch_count × n × n` SPD matrix batch. Only the lower triangle (including
///   diagonal) of each `A_b` is read and **overwritten in-place** with the lower-triangular
///   Cholesky factor `L_b`; the strictly upper triangle is untouched.
///
/// # Returns
/// `Ok(())` if every matrix in the batch is symmetric positive definite and has been factored.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::DeviceError`]: if reading the device status buffer fails.
/// - [`LibreSparseError::BatchedNotPositiveDefinite`]: if any batch matrix encounters a non-positive
///   diagonal pivot (reports the first failing `batch` index and 1-based `pivot` index).
pub fn potrf_strided_batched<F: Float + CubeElement>(
    client: &Client,
    a: &mut BatchedDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrf_strided_batched")?;
    let status = potrf_strided_batched_device_status(client, a)?;
    status.check(client)
}

// ============================================================================
// Strided-Batched TRSM & Fused Cholesky Solve (`potrs_strided_batched`)
// ============================================================================

/// 1-thread-per-(batch, rhs_col) Left TRSM kernel supporting all 8 `Uplo × Transpose × Diag` modes.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn trsm_left_batched_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &mut [F],
    alpha: InputScalar,
    m_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    ldb_u32: u32,
    stride_a_u32: u32,
    stride_b_u32: u32,
    batch_u32: u32,
    #[comptime] lower: bool,
    #[comptime] trans: bool,
    #[comptime] unit: bool,
) {
    let alpha = alpha.get::<F>();
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let total = (batch_u32 as usize) * n;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let sa = stride_a_u32 as usize;
    let sb = stride_b_u32 as usize;

    // Effective forward vs backward direction:
    // Lower + NoTrans => forward (0..m)
    // Upper + Trans   => forward (0..m)
    // Lower + Trans   => backward (m-1..=0)
    // Upper + NoTrans => backward (m-1..=0)
    let forward = comptime!(lower != trans);

    let mut idx = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let batch = idx / n;
        let col = idx - batch * n;
        let a_base = batch * sa;
        let b_col = batch * sb + col * ldb;

        if comptime!(forward) {
            let mut i = 0usize;
            while i < m {
                let mut sum = alpha * b[b_col + i];
                let mut k = 0usize;
                while k < i {
                    let aik = if comptime!(trans) {
                        a[a_base + k + i * lda]
                    } else {
                        a[a_base + i + k * lda]
                    };
                    sum -= aik * b[b_col + k];
                    k += 1;
                }
                if comptime!(!unit) {
                    sum /= a[a_base + i + i * lda];
                }
                b[b_col + i] = sum;
                i += 1;
            }
        } else {
            let mut step = 0usize;
            while step < m {
                let i = m - 1 - step;
                let mut sum = alpha * b[b_col + i];
                let mut k = i + 1;
                while k < m {
                    let aik = if comptime!(trans) {
                        a[a_base + k + i * lda]
                    } else {
                        a[a_base + i + k * lda]
                    };
                    sum -= aik * b[b_col + k];
                    k += 1;
                }
                if comptime!(!unit) {
                    sum /= a[a_base + i + i * lda];
                }
                b[b_col + i] = sum;
                step += 1;
            }
        }

        idx += gstride;
    }
}

/// 1-thread-per-(batch, lhs_row) Right TRSM kernel supporting all 8 `Uplo × Transpose × Diag` modes:
/// `X * op(A) = alpha * B`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn trsm_right_batched_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &mut [F],
    alpha: InputScalar,
    m_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    ldb_u32: u32,
    stride_a_u32: u32,
    stride_b_u32: u32,
    batch_u32: u32,
    #[comptime] lower: bool,
    #[comptime] trans: bool,
    #[comptime] unit: bool,
) {
    let alpha = alpha.get::<F>();
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let total = (batch_u32 as usize) * m;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let sa = stride_a_u32 as usize;
    let sb = stride_b_u32 as usize;

    // For Right TRSM X * op(A) = alpha * B:
    // Lower + Trans (X * L^T = B)   => forward j = 0..n
    // Upper + NoTrans (X * U = B)   => forward j = 0..n
    // Lower + NoTrans (X * L = B)   => backward j = n-1..=0
    // Upper + Trans (X * U^T = B)   => backward j = n-1..=0
    let forward = comptime!(lower == trans);

    let mut idx = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let batch = idx / m;
        let row = idx - batch * m;
        let a_base = batch * sa;
        let b_row = batch * sb + row;

        if comptime!(forward) {
            let mut j = 0usize;
            while j < n {
                let mut sum = alpha * b[b_row + j * ldb];
                let mut k = 0usize;
                while k < j {
                    let akj = if comptime!(trans) {
                        a[a_base + j + k * lda]
                    } else {
                        a[a_base + k + j * lda]
                    };
                    sum -= b[b_row + k * ldb] * akj;
                    k += 1;
                }
                if comptime!(!unit) {
                    sum /= a[a_base + j + j * lda];
                }
                b[b_row + j * ldb] = sum;
                j += 1;
            }
        } else {
            let mut step = 0usize;
            while step < n {
                let j = n - 1 - step;
                let mut sum = alpha * b[b_row + j * ldb];
                let mut k = j + 1;
                while k < n {
                    let akj = if comptime!(trans) {
                        a[a_base + j + k * lda]
                    } else {
                        a[a_base + k + j * lda]
                    };
                    sum -= b[b_row + k * ldb] * akj;
                    k += 1;
                }
                if comptime!(!unit) {
                    sum /= a[a_base + j + j * lda];
                }
                b[b_row + j * ldb] = sum;
                step += 1;
            }
        }

        idx += gstride;
    }
}

/// Fused single-launch batched Cholesky solve (`L * L^T * X = B`):
/// executes forward substitution `L * Y = B` followed immediately by backward substitution
/// `L^T * X = Y` inside one kernel (halving launch overhead and global traffic for Block-Jacobi!).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn potrs_batched_fused_kernel<F: Float>(
    l: &[F],
    b: &mut [F],
    n_u32: u32,
    nrhs_u32: u32,
    ldl_u32: u32,
    ldb_u32: u32,
    stride_l_u32: u32,
    stride_b_u32: u32,
    batch_u32: u32,
) {
    let n = n_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let total = (batch_u32 as usize) * nrhs;
    let ldl = ldl_u32 as usize;
    let ldb = ldb_u32 as usize;
    let sl = stride_l_u32 as usize;
    let sb = stride_b_u32 as usize;

    let mut idx = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let batch = idx / nrhs;
        let col = idx - batch * nrhs;
        let l_base = batch * sl;
        let b_col = batch * sb + col * ldb;

        // Forward solve: L * y = b.
        let mut i = 0usize;
        while i < n {
            let mut sum = b[b_col + i];
            let mut k = 0usize;
            while k < i {
                sum -= l[l_base + i + k * ldl] * b[b_col + k];
                k += 1;
            }
            b[b_col + i] = sum / l[l_base + i + i * ldl];
            i += 1;
        }

        // Backward solve: L^T * x = y.
        let mut step = 0usize;
        while step < n {
            let i = n - 1 - step;
            let mut sum = b[b_col + i];
            let mut k = i + 1;
            while k < n {
                sum -= l[l_base + k + i * ldl] * b[b_col + k];
                k += 1;
            }
            b[b_col + i] = sum / l[l_base + i + i * ldl];
            step += 1;
        }

        idx += gstride;
    }
}

/// Fused single-launch out-of-place batched Cholesky vector solve:
/// given contiguous vector `r` partitioned into `batch_count` blocks of length `n` (plus optional
/// tail), solves `L_b * L_b^T * z_b = r_b` directly into `z`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn potrs_vec_batched_out_of_place_kernel<F: Float>(
    l: &[F],
    r: &[F],
    z: &mut [F],
    n_u32: u32,
    ldl_u32: u32,
    stride_l_u32: u32,
    batch_u32: u32,
) {
    let n = n_u32 as usize;
    let ldl = ldl_u32 as usize;
    let sl = stride_l_u32 as usize;
    let batch_count = batch_u32 as usize;

    let mut batch = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while batch < batch_count {
        let l_base = batch * sl;
        let v_base = batch * n;

        // Forward solve: L * y = r -> z.
        let mut i = 0usize;
        while i < n {
            let mut sum = r[v_base + i];
            let mut k = 0usize;
            while k < i {
                sum -= l[l_base + i + k * ldl] * z[v_base + k];
                k += 1;
            }
            z[v_base + i] = sum / l[l_base + i + i * ldl];
            i += 1;
        }

        // Backward solve: L^T * x = y -> z.
        let mut step = 0usize;
        while step < n {
            let i = n - 1 - step;
            let mut sum = z[v_base + i];
            let mut k = i + 1;
            while k < n {
                sum -= l[l_base + k + i * ldl] * z[v_base + k];
                k += 1;
            }
            z[v_base + i] = sum / l[l_base + i + i * ldl];
            step += 1;
        }

        batch += gstride;
    }
}

/// Cooperative SMEM strided-batched Left TRSM (`op(A_b) * X_b = alpha * B_b`) for `m <= 32`.
///
/// Loads `op(A_b)` once into padded SMEM (pre-inverting non-unit diagonals) and streams strips of
/// `col_tile` RHS columns coalesced through SMEM with zero inner-loop barriers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_left_batched_smem_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &mut [F],
    alpha: InputScalar,
    m_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    ldb_u32: u32,
    stride_a_u32: u32,
    stride_b_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] tile: usize,
    #[comptime] col_tile: usize,
    #[comptime] m_per_cta: usize,
    #[comptime] lower: bool,
    #[comptime] trans: bool,
    #[comptime] unit: bool,
) {
    let alpha = alpha.get::<F>();
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let batch = bid * m_per_cta + ty;
    let valid_b = batch < batch_u32 as usize;
    let a_base = batch * (stride_a_u32 as usize);
    let b_base = batch * (stride_b_u32 as usize);

    let sm_stride = comptime!(tile + 1);
    let a_elems = comptime!(tile * (tile + 1));
    let b_elems = comptime!(col_tile * (tile + 1));
    let mut s_a = Shared::<[F]>::new_slice(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_b = Shared::<[F]>::new_slice(comptime!(m_per_cta * col_tile * (tile + 1)));
    let a_off = ty * a_elems;
    let b_off = ty * b_elems;

    // Coalesced load of op(A_b) into s_a[a_off + col * sm_stride + row] with reciprocal diagonals.
    if valid_b && tx < m {
        if comptime!(lower) {
            let mut c = 0usize;
            while c < tx {
                let val = a[a_base + tx + c * lda];
                if comptime!(!trans) {
                    s_a[a_off + c * sm_stride + tx] = val;
                } else {
                    s_a[a_off + tx * sm_stride + c] = val;
                }
                c += 1;
            }
        } else {
            let mut c = tx + 1;
            while c < m {
                let val = a[a_base + tx + c * lda];
                if comptime!(!trans) {
                    s_a[a_off + c * sm_stride + tx] = val;
                } else {
                    s_a[a_off + tx * sm_stride + c] = val;
                }
                c += 1;
            }
        }
        if comptime!(!unit) {
            s_a[a_off + tx * sm_stride + tx] = F::new(1.0_f32) / a[a_base + tx + tx * lda];
        }
    }

    let forward = comptime!((lower && !trans) || (!lower && trans));

    let mut c0 = 0usize;
    while c0 < n {
        let mut w = n - c0;
        if w > col_tile {
            w = col_tile;
        }

        if valid_b && tx < m {
            let mut lc = 0usize;
            while lc < w {
                s_b[b_off + lc * sm_stride + tx] = alpha * b[b_base + tx + (c0 + lc) * ldb];
                lc += 1;
            }
        }
        sync_cube();

        if valid_b && tx < w {
            let col_off = b_off + tx * sm_stride;
            if comptime!(forward) {
                let mut i = 0usize;
                while i < m {
                    let mut sum = s_b[col_off + i];
                    let mut k = 0usize;
                    while k < i {
                        sum -= s_a[a_off + k * sm_stride + i] * s_b[col_off + k];
                        k += 1;
                    }
                    if comptime!(!unit) {
                        sum *= s_a[a_off + i * sm_stride + i];
                    }
                    s_b[col_off + i] = sum;
                    i += 1;
                }
            } else {
                let mut step = 0usize;
                while step < m {
                    let i = m - 1 - step;
                    let mut sum = s_b[col_off + i];
                    let mut k = i + 1;
                    while k < m {
                        sum -= s_a[a_off + k * sm_stride + i] * s_b[col_off + k];
                        k += 1;
                    }
                    if comptime!(!unit) {
                        sum *= s_a[a_off + i * sm_stride + i];
                    }
                    s_b[col_off + i] = sum;
                    step += 1;
                }
            }
        }
        sync_cube();

        if valid_b && tx < m {
            let mut lc = 0usize;
            while lc < w {
                b[b_base + tx + (c0 + lc) * ldb] = s_b[b_off + lc * sm_stride + tx];
                lc += 1;
            }
        }
        c0 += col_tile;
        if c0 < n {
            sync_cube();
        }
    }
}

/// Cooperative SMEM strided-batched Right TRSM (`X_b * op(A_b) = alpha * B_b`) for `n <= 32`.
///
/// Loads `op(A_b)` once into padded SMEM (pre-inverting non-unit diagonals) and streams strips of
/// `row_tile` rows coalesced through SMEM with broadcast reads from `s_a` and zero bank conflicts.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_right_batched_smem_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &mut [F],
    alpha: InputScalar,
    m_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    ldb_u32: u32,
    stride_a_u32: u32,
    stride_b_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] tile: usize,
    #[comptime] row_tile: usize,
    #[comptime] m_per_cta: usize,
    #[comptime] lower: bool,
    #[comptime] trans: bool,
    #[comptime] unit: bool,
) {
    let alpha = alpha.get::<F>();
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let batch = bid * m_per_cta + ty;
    let valid_b = batch < batch_u32 as usize;
    let a_base = batch * (stride_a_u32 as usize);
    let b_base = batch * (stride_b_u32 as usize);

    let sm_stride = comptime!(tile + 1);
    let b_stride = comptime!(row_tile + 1);
    let a_elems = comptime!(tile * (tile + 1));
    let b_elems = comptime!(tile * (row_tile + 1));
    let mut s_a = Shared::<[F]>::new_slice(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_b = Shared::<[F]>::new_slice(comptime!(m_per_cta * tile * (row_tile + 1)));
    let a_off = ty * a_elems;
    let b_off = ty * b_elems;

    // Coalesced load of op(A_b) into s_a[a_off + col * sm_stride + row] with reciprocal diagonals.
    if valid_b && tx < n {
        if comptime!(lower) {
            let mut c = 0usize;
            while c < tx {
                let val = a[a_base + tx + c * lda];
                if comptime!(!trans) {
                    s_a[a_off + c * sm_stride + tx] = val;
                } else {
                    s_a[a_off + tx * sm_stride + c] = val;
                }
                c += 1;
            }
        } else {
            let mut c = tx + 1;
            while c < n {
                let val = a[a_base + tx + c * lda];
                if comptime!(!trans) {
                    s_a[a_off + c * sm_stride + tx] = val;
                } else {
                    s_a[a_off + tx * sm_stride + c] = val;
                }
                c += 1;
            }
        }
        if comptime!(!unit) {
            s_a[a_off + tx * sm_stride + tx] = F::new(1.0_f32) / a[a_base + tx + tx * lda];
        }
    }

    // For X * op(A) = alpha * B: forward sweep when op(A) is upper, backward when op(A) is lower.
    let forward = comptime!((!lower && !trans) || (lower && trans));

    let mut r0 = 0usize;
    while r0 < m {
        let mut h = m - r0;
        if h > row_tile {
            h = row_tile;
        }

        if valid_b && tx < h {
            let mut c = 0usize;
            while c < n {
                s_b[b_off + c * b_stride + tx] = alpha * b[b_base + (r0 + tx) + c * ldb];
                c += 1;
            }
        }
        sync_cube();

        if valid_b && tx < h {
            if comptime!(forward) {
                let mut j = 0usize;
                while j < n {
                    let mut sum = s_b[b_off + j * b_stride + tx];
                    let mut k = 0usize;
                    while k < j {
                        sum -= s_b[b_off + k * b_stride + tx] * s_a[a_off + j * sm_stride + k];
                        k += 1;
                    }
                    if comptime!(!unit) {
                        sum *= s_a[a_off + j * sm_stride + j];
                    }
                    s_b[b_off + j * b_stride + tx] = sum;
                    j += 1;
                }
            } else {
                let mut step = 0usize;
                while step < n {
                    let j = n - 1 - step;
                    let mut sum = s_b[b_off + j * b_stride + tx];
                    let mut k = j + 1;
                    while k < n {
                        sum -= s_b[b_off + k * b_stride + tx] * s_a[a_off + j * sm_stride + k];
                        k += 1;
                    }
                    if comptime!(!unit) {
                        sum *= s_a[a_off + j * sm_stride + j];
                    }
                    s_b[b_off + j * b_stride + tx] = sum;
                    step += 1;
                }
            }
        }
        sync_cube();

        if valid_b && tx < h {
            let mut c = 0usize;
            while c < n {
                b[b_base + (r0 + tx) + c * ldb] = s_b[b_off + c * b_stride + tx];
                c += 1;
            }
        }
        r0 += row_tile;
        if r0 < m {
            sync_cube();
        }
    }
}

/// Strided-batched triangular matrix equation solver (`TRSM`) supporting all 16
/// `Side × Uplo × Transpose × Diag` combinations, overwriting `b` in-place with `X`:
/// - [`Side::Left`]: solves `op(A_b) X_b = α B_b` where `A_b` is `m × m` and `B_b` is `m × n`.
/// - [`Side::Right`]: solves `X_b op(A_b) = α B_b` where `A_b` is `n × n` and `B_b` is `m × n`.
///
/// Here `op(A_b) = A_b` when `trans == Transpose::NoTrans` and `op(A_b) = A_bᵀ` when
/// `trans == Transpose::Trans`.
///
/// # Algorithm & GPU Dispatch
/// Uses compile-time specialization on `(uplo, trans, diag)` to select forward vs. backward
/// substitution with zero runtime branching inside the inner loop:
/// - **Small triangular systems (`m <= 32 && n >= 2` for Left, or `n <= 32 && m >= 2` for Right)**:
///   cooperative multi-matrix-per-CTA shared-memory kernels that load `op(A_b)` once into
///   bank-conflict-free SMEM (pre-inverting non-unit diagonals `1 / A_b[i, i]`) and stream strips
///   of RHS columns (Left) or rows (Right) coalesced through SMEM with zero inner-loop barriers.
/// - **Single-vector or larger systems**: 1-thread-per-`(batch, rhs_col)` (Left) or
///   1-thread-per-`(batch, lhs_row)` (Right) triangular substitution kernels.
///
/// # References
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.1. Johns Hopkins
///   University Press.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the TRSM kernel.
/// - `side`: [`Side::Left`] for `op(A_b) X_b = α B_b`, or [`Side::Right`] for `X_b op(A_b) = α B_b`.
/// - `uplo`: [`Uplo::Lower`] if `A_b` is stored in the lower triangle, or [`Uplo::Upper`] if stored
///   in the upper triangle. The opposite triangle is never referenced.
/// - `trans`: [`Transpose::NoTrans`] to use `A_b`, or [`Transpose::Trans`] to use `A_bᵀ`.
/// - `diag`: [`Diag::Unit`] to assume unit diagonal (`1.0`, diagonal entries of `A_b` not read),
///   or [`Diag::NonUnit`] to divide by the stored diagonal entries `A_b[i, i]`.
/// - `alpha`: Scalar multiplier `α` applied to `B_b` prior to triangular substitution.
/// - `a`: Triangular coefficient batch of shape `batch_count × m × m` (Left) or
///   `batch_count × n × n` (Right).
/// - `b`: Mutable `batch_count × m × n` right-hand-side batch. **Overwritten in-place** with the
///   solution `X_b`.
///
/// # Returns
/// `Ok(())` once the GPU kernel has been queued (no-op when `batch_count == 0`, `m == 0`, or
/// `n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `b.batch_count() != a.batch_count()`, or if `a`
///   is not square with order matching `b.nrows()` ([`Side::Left`]) or `b.ncols()`
///   ([`Side::Right`]).
#[allow(clippy::too_many_arguments)]
pub fn trsm_strided_batched<F: Float + CubeElement>(
    client: &Client,
    side: Side,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    alpha: F,
    a: &BatchedDenseMatrix<F>,
    b: &mut BatchedDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "trsm_strided_batched")?;
    let batch = a.batch_count();
    if b.batch_count() != batch {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsm_strided_batched batch_count",
            expected: batch,
            actual: b.batch_count(),
        });
    }
    let m = b.nrows();
    let n = b.ncols();
    let expected_a = match side {
        Side::Left => m,
        Side::Right => n,
    };
    if a.nrows() != expected_a || a.ncols() != expected_a {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsm_strided_batched triangular matrix A size",
            expected: expected_a,
            actual: a.nrows(),
        });
    }
    if batch == 0 || m == 0 || n == 0 {
        return Ok(());
    }

    let lower = uplo == Uplo::Lower;
    let is_trans = trans == Transpose::Trans;
    let unit = diag == Diag::Unit;

    match side {
        Side::Left => {
            if m <= 32 && n >= 2 {
                let (tile, col_tile, m_per_cta) = if m <= 8 {
                    if size_of::<F>() <= 4 {
                        (8usize, 8usize, 16usize)
                    } else {
                        (8usize, 8usize, 8usize)
                    }
                } else if m <= 16 {
                    if size_of::<F>() <= 4 {
                        (16usize, 16usize, 4usize)
                    } else {
                        (16usize, 16usize, 2usize)
                    }
                } else if size_of::<F>() <= 4 {
                    (32usize, 32usize, 1usize)
                } else {
                    (32usize, 16usize, 1usize)
                };
                let num_blocks = batch.div_ceil(m_per_cta);
                let (cc, gx) = grid_2d_blocks(num_blocks);
                unsafe {
                    trsm_left_batched_smem_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(tile as u32, m_per_cta as u32),
                        a.as_array_arg(),
                        b.as_array_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        m as u32,
                        n as u32,
                        a.ld() as u32,
                        b.ld() as u32,
                        a.stride() as u32,
                        b.stride() as u32,
                        batch as u32,
                        gx,
                        tile,
                        col_tile,
                        m_per_cta,
                        lower,
                        is_trans,
                        unit,
                    );
                }
            } else {
                let total = batch * n;
                let (cc, cd) = launch_config_1d(total);
                unsafe {
                    trsm_left_batched_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        a.as_array_arg(),
                        b.as_array_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        m as u32,
                        n as u32,
                        a.ld() as u32,
                        b.ld() as u32,
                        a.stride() as u32,
                        b.stride() as u32,
                        batch as u32,
                        lower,
                        is_trans,
                        unit,
                    );
                }
            }
        }
        Side::Right => {
            if n <= 32 && m >= 2 {
                let (tile, row_tile, m_per_cta) = if n <= 8 {
                    if size_of::<F>() <= 4 {
                        (8usize, 8usize, 16usize)
                    } else {
                        (8usize, 8usize, 8usize)
                    }
                } else if n <= 16 {
                    if size_of::<F>() <= 4 {
                        (16usize, 16usize, 4usize)
                    } else {
                        (16usize, 16usize, 2usize)
                    }
                } else if size_of::<F>() <= 4 {
                    (32usize, 32usize, 1usize)
                } else {
                    (32usize, 16usize, 1usize)
                };
                let num_blocks = batch.div_ceil(m_per_cta);
                let (cc, gx) = grid_2d_blocks(num_blocks);
                unsafe {
                    trsm_right_batched_smem_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(tile as u32, m_per_cta as u32),
                        a.as_array_arg(),
                        b.as_array_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        m as u32,
                        n as u32,
                        a.ld() as u32,
                        b.ld() as u32,
                        a.stride() as u32,
                        b.stride() as u32,
                        batch as u32,
                        gx,
                        tile,
                        row_tile,
                        m_per_cta,
                        lower,
                        is_trans,
                        unit,
                    );
                }
            } else {
                let total = batch * m;
                let (cc, cd) = launch_config_1d(total);
                unsafe {
                    trsm_right_batched_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        a.as_array_arg(),
                        b.as_array_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        m as u32,
                        n as u32,
                        a.ld() as u32,
                        b.ld() as u32,
                        a.stride() as u32,
                        b.stride() as u32,
                        batch as u32,
                        lower,
                        is_trans,
                        unit,
                    );
                }
            }
        }
    }
    Ok(())
}

/// Cooperative SMEM fused batched Cholesky solve (`L_b * L_b^T * X_b = B_b`) for `n <= 32`.
///
/// Loads `L_b` once into bank-conflict-free SMEM with pre-inverted diagonals (`1 / L[i, i]`),
/// streams strips of `col_tile` RHS columns coalesced into SMEM, and solves all columns in
/// parallel with zero inner-loop barriers and zero global traffic during triangular substitution.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn potrs_batched_smem_kernel<F: Float>(
    l: &[F],
    b: &mut [F],
    n_u32: u32,
    nrhs_u32: u32,
    ldl_u32: u32,
    ldb_u32: u32,
    stride_l_u32: u32,
    stride_b_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] tile: usize,
    #[comptime] col_tile: usize,
    #[comptime] m_per_cta: usize,
) {
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let n = n_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let ldl = ldl_u32 as usize;
    let ldb = ldb_u32 as usize;
    let batch = bid * m_per_cta + ty;
    let valid_b = batch < batch_u32 as usize;
    let l_base = batch * (stride_l_u32 as usize);
    let b_base = batch * (stride_b_u32 as usize);

    let sm_stride = comptime!(tile + 1);
    let l_elems = comptime!(tile * (tile + 1));
    let b_elems = comptime!(col_tile * (tile + 1));
    let mut s_l = Shared::<[F]>::new_slice(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_b = Shared::<[F]>::new_slice(comptime!(m_per_cta * col_tile * (tile + 1)));
    let l_off = ty * l_elems;
    let b_off = ty * b_elems;

    // Coalesced load of lower triangle L into SMEM; store reciprocal 1/L[i,i] on the diagonal.
    if valid_b && tx < n {
        let mut c = 0usize;
        while c < tx {
            s_l[l_off + c * sm_stride + tx] = l[l_base + tx + c * ldl];
            c += 1;
        }
        s_l[l_off + tx * sm_stride + tx] = F::new(1.0_f32) / l[l_base + tx + tx * ldl];
    }

    let mut c0 = 0usize;
    while c0 < nrhs {
        let mut w = nrhs - c0;
        if w > col_tile {
            w = col_tile;
        }

        // Coalesced load of RHS strip B[:, c0..c0+w] into SMEM.
        if valid_b && tx < n {
            let mut lc = 0usize;
            while lc < w {
                s_b[b_off + lc * sm_stride + tx] = b[b_base + tx + (c0 + lc) * ldb];
                lc += 1;
            }
        }
        sync_cube();

        // Each thread tx < w solves one full RHS column in SMEM (zero barriers, zero bank conflicts).
        if valid_b && tx < w {
            let col_off = b_off + tx * sm_stride;

            // Forward solve: L * y = b.
            let mut i = 0usize;
            while i < n {
                let mut sum = s_b[col_off + i];
                let mut k = 0usize;
                while k < i {
                    let lik = s_l[l_off + k * sm_stride + i];
                    let yk = s_b[col_off + k];
                    sum -= lik * yk;
                    k += 1;
                }
                let inv_d = s_l[l_off + i * sm_stride + i];
                s_b[col_off + i] = sum * inv_d;
                i += 1;
            }

            // Backward solve: L^T * x = y.
            let mut step = 0usize;
            while step < n {
                let i = n - 1 - step;
                let mut sum = s_b[col_off + i];
                let mut k = i + 1;
                while k < n {
                    let lki = s_l[l_off + i * sm_stride + k];
                    let xk = s_b[col_off + k];
                    sum -= lki * xk;
                    k += 1;
                }
                let inv_d = s_l[l_off + i * sm_stride + i];
                s_b[col_off + i] = sum * inv_d;
                step += 1;
            }
        }
        sync_cube();

        // Coalesced store of solved strip back to B[:, c0..c0+w].
        if valid_b && tx < n {
            let mut lc = 0usize;
            while lc < w {
                b[b_base + tx + (c0 + lc) * ldb] = s_b[b_off + lc * sm_stride + tx];
                lc += 1;
            }
        }
        c0 += col_tile;
        if c0 < nrhs {
            sync_cube();
        }
    }
}

/// Fused strided-batched Cholesky triangular solve (`L_b L_bᵀ X_b = B_b`), overwriting `b`
/// in-place with the solution `X_b` for every batch `b` in `0..batch_count`.
///
/// # Algorithm & GPU Dispatch
/// Fuses forward substitution (`L_b Y_b = B_b`) and backward substitution (`L_bᵀ X_b = Y_b`) into
/// a single GPU kernel launch to halve kernel dispatch overhead and global memory traffic:
/// - **Small multi-RHS matrices (`n <= 32 && nrhs >= 2`)**: cooperative multi-matrix-per-CTA SMEM
///   kernel that loads `L_b` once into bank-conflict-free SMEM with pre-inverted diagonals
///   (`1 / L_b[i, i]`), then streams strips of `col_tile` RHS columns coalesced through SMEM and
///   solves columns in parallel with zero inner-loop barriers.
/// - **Single-RHS or larger matrices (`n > 32 || nrhs == 1`)**: 1-thread-per-`(batch, rhs_col)`
///   fused forward/backward substitution kernel across a 1D grid.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2.5. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the fused Cholesky solve kernel.
/// - `l`: Factored square `batch_count × n × n` lower-triangular Cholesky batch produced by
///   [`potrf_strided_batched`] or [`potrf_strided_batched_device_status`]. Only the lower triangle
///   (including diagonal) is read.
/// - `b`: Mutable `batch_count × n × nrhs` right-hand-side batch. **Overwritten in-place** with
///   the solution batch `X`.
///
/// # Returns
/// `Ok(())` once the solve kernel has been queued (no-op when `batch_count == 0`, `n == 0`, or
/// `nrhs == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `b.batch_count() != l.batch_count()`, `l` is not
///   square (`l.nrows() != l.ncols()`), or `b.nrows() != l.nrows()`.
pub fn potrs_strided_batched<F: Float + CubeElement>(
    client: &Client,
    l: &BatchedDenseMatrix<F>,
    b: &mut BatchedDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrs_strided_batched")?;
    let batch = l.batch_count();
    if b.batch_count() != batch {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs_strided_batched batch_count",
            expected: batch,
            actual: b.batch_count(),
        });
    }
    if l.nrows() != l.ncols() || b.nrows() != l.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs_strided_batched matrix dimensions",
            expected: l.nrows(),
            actual: b.nrows(),
        });
    }
    let n = l.nrows();
    let nrhs = b.ncols();
    if batch == 0 || n == 0 || nrhs == 0 {
        return Ok(());
    }

    if n <= 32 && nrhs >= 2 {
        let (tile, col_tile, m_per_cta) = if n <= 8 {
            (8usize, 8usize, 8usize)
        } else if n <= 16 {
            if size_of::<F>() <= 4 {
                (16usize, 16usize, 4usize)
            } else {
                (16usize, 16usize, 2usize)
            }
        } else if size_of::<F>() <= 4 {
            (32usize, 32usize, 1usize)
        } else {
            (32usize, 16usize, 1usize)
        };
        let num_blocks = batch.div_ceil(m_per_cta);
        let (cc, gx) = grid_2d_blocks(num_blocks);
        unsafe {
            potrs_batched_smem_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(tile as u32, m_per_cta as u32),
                l.as_array_arg(),
                b.as_array_arg(),
                n as u32,
                nrhs as u32,
                l.ld() as u32,
                b.ld() as u32,
                l.stride() as u32,
                b.stride() as u32,
                batch as u32,
                gx,
                tile,
                col_tile,
                m_per_cta,
            );
        }
    } else {
        let total = batch * nrhs;
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            potrs_batched_fused_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                l.as_array_arg(),
                b.as_array_arg(),
                n as u32,
                nrhs as u32,
                l.ld() as u32,
                b.ld() as u32,
                l.stride() as u32,
                b.stride() as u32,
                batch as u32,
            );
        }
    }
    Ok(())
}

/// Out-of-place strided-batched Cholesky vector solve (`L_b L_bᵀ z_b = r_b`) on flat
/// concatenated device vectors (`r.len() == z.len() == batch_count * n`) in a single GPU launch.
///
/// Tailored for symmetric positive definite Block-Jacobi preconditioners inside Conjugate Gradient
/// (PCG) or MINRES loops: each GPU thread owns one batch block `b`, performs forward substitution
/// `L_b y_b = r_b` directly into `z_b`, and immediately follows with backward substitution
/// `L_bᵀ z_b = y_b` in one fused kernel launch (eliminating intermediate memory traffic and extra
/// kernel dispatch latency).
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2.5. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the fused out-of-place vector solve kernel.
/// - `l`: Factored square `batch_count × n × n` lower-triangular Cholesky batch produced by
///   [`potrf_strided_batched`] or [`potrf_strided_batched_device_status`]. Only the lower triangle
///   (including diagonal) is read.
/// - `r`: Input concatenated right-hand-side vector of length `batch_count * n` (unmodified).
/// - `z`: Output concatenated solution vector of length `batch_count * n` (**overwritten in-place**).
///
/// # Returns
/// `Ok(())` once the solve kernel has been queued (no-op when `batch_count * n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `l` is not square (`l.nrows() != l.ncols()`), or
///   if `r.len() != batch_count * n` or `z.len() != batch_count * n`.
pub fn potrs_vec_strided_batched<F: Float + CubeElement>(
    client: &Client,
    l: &BatchedDenseMatrix<F>,
    r: &DeviceVec<F>,
    z: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrs_vec_strided_batched")?;
    let batch = l.batch_count();
    let n = l.nrows();
    if l.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs_vec_strided_batched L must be square",
            expected: n,
            actual: l.ncols(),
        });
    }
    let expected = batch * n;
    if r.len() != expected || z.len() != expected {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs_vec_strided_batched vector length",
            expected,
            actual: if r.len() != expected {
                r.len()
            } else {
                z.len()
            },
        });
    }
    if expected == 0 {
        return Ok(());
    }
    let (cc, cd) = launch_config_1d(batch);
    unsafe {
        potrs_vec_batched_out_of_place_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            l.as_array_arg(),
            r.as_array_arg(),
            z.as_array_arg(),
            n as u32,
            l.ld() as u32,
            l.stride() as u32,
            batch as u32,
        );
    }
    Ok(())
}

// =================================================================================================
// Strided-Batched Dense LU with Partial Pivoting (`getrf`, `getrs`, `getrs_vec`)
// =================================================================================================

/// Device-resident partial-pivoting permutation arrays produced by [`getrf_strided_batched`] and
/// [`getrf_strided_batched_device_status`].
///
/// For batch `b` in `0..batch_count` and elimination step `k` in `0..dim`, entry
/// `pivots[b * dim + k]` stores the 0-based row index swapped with row `k` during step `k`.
///
/// # Common Uses
/// Stays entirely on device between batched LU factorization and repeated triangular solves
/// ([`getrs_strided_batched`], [`getrs_vec_strided_batched`]) in non-symmetric Block-Jacobi
/// preconditioners, batched Newton/SQP steps, and batched FEM local linear solves.
pub struct BatchedLuPivots {
    pub(crate) pivots: DeviceVec<u32>,
    batch_count: usize,
    n: usize,
}

impl BatchedLuPivots {
    /// Return the number of matrices (`batch_count`) represented in this pivot buffer.
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.batch_count
    }

    /// Return the square matrix dimension `n` of each batch matrix.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Borrow the flat device pivot vector (length `batch_count * dim`, 0-based row swap indices).
    #[inline]
    pub fn pivots_vec(&self) -> &DeviceVec<u32> {
        &self.pivots
    }

    /// Download all packed 0-based pivot indices from device to host (`batch_count * dim` elements).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for the device-to-host readback.
    ///
    /// # Returns
    /// A `Vec<u32>` of length `batch_count * dim` containing the concatenated per-batch pivot
    /// arrays.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if reading the device buffer fails.
    pub fn to_vec(&self, client: &Client) -> Result<Vec<u32>> {
        self.pivots.to_vec(client)
    }
}

/// Device-resident per-batch singularity status buffer produced by
/// [`getrf_strided_batched_device_status`].
///
/// Entry `b` (`0 <= b < batch_count`) is `0` when matrix `b` was nonsingular, or the 1-based
/// column index `k` of the first exact zero pivot encountered in matrix `b`.
///
/// # Common Uses
/// Enables zero-sync GPU pipelines for batched LU factorization (e.g., Block-Jacobi setup or
/// batched non-symmetric linear solves) where singularity checking can be deferred or performed
/// per-block without stalling the host stream immediately after `getrf`.
pub struct BatchedLuStatus {
    info: DeviceVec<u32>,
}

impl BatchedLuStatus {
    /// Borrow the underlying device vector of per-batch status codes (length `batch_count`).
    #[inline]
    pub fn info_vec(&self) -> &DeviceVec<u32> {
        &self.info
    }

    /// Download all per-batch singularity status codes from device to host (`0` = nonsingular,
    /// `k > 0` = 1-based column of the first zero pivot).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for the device-to-host readback.
    ///
    /// # Returns
    /// A `Vec<u32>` of length `batch_count` with one status code per matrix.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if reading the device buffer fails.
    pub fn to_vec(&self, client: &Client) -> Result<Vec<u32>> {
        self.info.to_vec(client)
    }

    /// Download status codes to host and verify that every matrix in the batch was nonsingular.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to read the status buffer.
    ///
    /// # Returns
    /// `Ok(())` if every matrix in the batch has status code `0`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if reading the device buffer fails.
    /// - [`LibreSparseError::SingularMatrix`]: for the first singular matrix encountered, carrying
    ///   its 1-based failing pivot column index `pivot`.
    pub fn check(&self, client: &Client) -> Result<()> {
        let host = self.info.to_vec(client)?;
        for &code in &host {
            if code != 0 {
                return Err(LibreSparseError::SingularMatrix {
                    pivot: code as usize,
                });
            }
        }
        Ok(())
    }
}

/// Multi-matrix-per-CTA bank-conflict-free SMEM batched LU factorization with partial pivoting
/// (`n <= 32`). Every thread hits all `sync_cube()` barriers unconditionally.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn getrf_batched_smem_kernel<F: Float>(
    a: &mut [F],
    pivots: &mut [u32],
    info: &mut [u32],
    n_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] tile: usize,
    #[comptime] m_per_cta: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let cta_idx = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let b = cta_idx * m_per_cta + ty;
    let batch = batch_u32 as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let stride_a = stride_a_u32 as usize;
    let valid_b = b < batch;
    let mut a_base = 0usize;
    if valid_b {
        a_base = b * stride_a;
    }

    let sm_stride = comptime!(tile + 1);
    let mut s_a = Shared::<[F]>::new_slice(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_piv_row = Shared::<[u32]>::new_slice(comptime!(m_per_cta));
    let mut s_inv_diag = Shared::<[F]>::new_slice(comptime!(m_per_cta));
    let mut s_fail = Shared::<[u32]>::new_slice(comptime!(m_per_cta));
    let a_off = ty * tile * sm_stride;

    // Coalesced load of n x n matrix into SMEM (column-major with sm_stride = tile + 1).
    if valid_b && tx < n {
        let mut c = 0usize;
        while c < n {
            s_a[a_off + c * sm_stride + tx] = a[a_base + tx + c * lda];
            c += 1;
        }
    }
    if tx == 0 {
        s_fail[ty] = 0u32;
    }
    sync_cube();

    let mut k = 0usize;
    while k < n {
        // Thread 0 selects partial pivot in column k over rows k..n (in-SMEM, <= 32 elems).
        if tx == 0 {
            let mut piv = k;
            let mut best = F::new(-1.0_f32);
            if valid_b {
                let mut i = k;
                while i < n {
                    let v = F::abs(s_a[a_off + k * sm_stride + i]);
                    if v > best {
                        best = v;
                        piv = i;
                    }
                    i += 1;
                }
                pivots[b * n + k] = piv as u32;
            }
            s_piv_row[ty] = piv as u32;
            if valid_b && best == F::new(0.0_f32) {
                if s_fail[ty] == 0u32 {
                    s_fail[ty] = (k + 1) as u32;
                }
                s_inv_diag[ty] = F::new(0.0_f32);
            } else if valid_b {
                let diag = s_a[a_off + k * sm_stride + piv];
                s_inv_diag[ty] = F::new(1.0_f32) / diag;
            } else {
                s_inv_diag[ty] = F::new(0.0_f32);
            }
        }
        sync_cube();

        let piv = s_piv_row[ty] as usize;
        let inv_diag = s_inv_diag[ty];

        // Parallel row swap across all n columns (thread tx swaps column tx).
        if valid_b && piv != k && tx < n {
            let tmp = s_a[a_off + tx * sm_stride + k];
            s_a[a_off + tx * sm_stride + k] = s_a[a_off + tx * sm_stride + piv];
            s_a[a_off + tx * sm_stride + piv] = tmp;
        }
        sync_cube();

        // Scale sub-diagonal column k and perform rank-1 trailing update.
        if valid_b && inv_diag != F::new(0.0_f32) && tx > k && tx < n {
            let l_ik = s_a[a_off + k * sm_stride + tx] * inv_diag;
            s_a[a_off + k * sm_stride + tx] = l_ik;
            let mut c = k + 1;
            while c < n {
                let u_kc = s_a[a_off + c * sm_stride + k];
                s_a[a_off + c * sm_stride + tx] -= l_ik * u_kc;
                c += 1;
            }
        }
        sync_cube();
        k += 1;
    }

    // Coalesced store back to global memory.
    if valid_b && tx < n {
        let mut c = 0usize;
        while c < n {
            a[a_base + tx + c * lda] = s_a[a_off + c * sm_stride + tx];
            c += 1;
        }
    }
    if valid_b && tx == 0 {
        info[b] = s_fail[ty];
    }
}

/// General global-memory cooperative-CTA batched LU factorization for `n > 32` (1 CTA per batch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn getrf_batched_general_kernel<F: Float>(
    a: &mut [F],
    pivots: &mut [u32],
    info: &mut [u32],
    n_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X as usize;
    let b = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let batch = batch_u32 as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let stride_a = stride_a_u32 as usize;
    let valid_b = b < batch;
    let mut a_base = 0usize;
    if valid_b {
        a_base = b * stride_a;
    }

    let mut s_val = Shared::<[F]>::new_slice(block_size);
    let mut s_idx = Shared::<[u32]>::new_slice(block_size);
    let mut s_meta_piv = Shared::<[u32]>::new_slice(2usize);
    let mut s_meta_inv = Shared::<[F]>::new_slice(1usize);

    if tid == 0 {
        s_meta_piv[1] = 0u32; // first singular 1-based column
    }
    sync_cube();

    let mut k = 0usize;
    while k < n {
        // Parallel argmax over rows k..n in column k.
        let mut local_best = F::new(-1.0_f32);
        let mut local_idx = k as u32;
        if valid_b {
            let mut r = k + tid;
            while r < n {
                let v = F::abs(a[a_base + r + k * lda]);
                if v > local_best {
                    local_best = v;
                    local_idx = r as u32;
                }
                r += block_size;
            }
        }
        s_val[tid] = local_best;
        s_idx[tid] = local_idx;
        sync_cube();

        let mut step = (CUBE_DIM_X as usize) / 2;
        while step > 0 {
            if tid < step {
                let v_other = s_val[tid + step];
                let i_other = s_idx[tid + step];
                let v_self = s_val[tid];
                let i_self = s_idx[tid];
                if v_other > v_self || (v_other == v_self && i_other < i_self) {
                    s_val[tid] = v_other;
                    s_idx[tid] = i_other;
                }
            }
            sync_cube();
            step /= 2;
        }

        if tid == 0 {
            let piv = s_idx[0] as usize;
            let best = s_val[0];
            s_meta_piv[0] = piv as u32;
            if valid_b {
                pivots[b * n + k] = piv as u32;
                if best == F::new(0.0_f32) {
                    if s_meta_piv[1] == 0u32 {
                        s_meta_piv[1] = (k + 1) as u32;
                    }
                    s_meta_inv[0] = F::new(0.0_f32);
                } else {
                    s_meta_inv[0] = F::new(1.0_f32) / a[a_base + piv + k * lda];
                }
            } else {
                s_meta_inv[0] = F::new(0.0_f32);
            }
        }
        sync_cube();

        let piv = s_meta_piv[0] as usize;
        let inv_diag = s_meta_inv[0];

        // Parallel row swap across all n columns.
        if valid_b && piv != k {
            let mut c = tid;
            while c < n {
                let tmp = a[a_base + k + c * lda];
                a[a_base + k + c * lda] = a[a_base + piv + c * lda];
                a[a_base + piv + c * lda] = tmp;
                c += block_size;
            }
        }
        sync_cube();

        // Scale sub-diagonal column k.
        if valid_b && inv_diag != F::new(0.0_f32) {
            let mut r = k + 1 + tid;
            while r < n {
                a[a_base + r + k * lda] *= inv_diag;
                r += block_size;
            }
        }
        sync_cube();

        // Trailing rank-1 update: A[k+1..n, k+1..n] -= L[k+1..n, k] * U[k, k+1..n].
        let rem = n - k - 1;
        if valid_b && inv_diag != F::new(0.0_f32) && rem > 0 {
            let total = rem * rem;
            let mut idx = tid;
            while idx < total {
                let lr = idx % rem;
                let lc = idx / rem;
                let r = k + 1 + lr;
                let c = k + 1 + lc;
                let l_rk = a[a_base + r + k * lda];
                let u_kc = a[a_base + k + c * lda];
                a[a_base + r + c * lda] -= l_rk * u_kc;
                idx += block_size;
            }
        }
        sync_cube();
        k += 1;
    }

    if valid_b && tid == 0 {
        info[b] = s_meta_piv[1];
    }
}

/// Strided-batched LU factorization with partial pivoting (`P_b A_b = L_b U_b`) returning
/// device-resident pivots and per-batch singularity status codes with zero host synchronization.
///
/// # Algorithm & GPU Dispatch
/// Computes `O(2/3 n³)` right-looking Gaussian elimination with partial pivoting per batch matrix:
/// - **Small matrices (`n <= 32`)**: multi-matrix-per-CTA shared-memory kernel (`tile` = 8, 16, or
///   32 threads along `x` and `m_per_cta` independent matrices packed along `y`, with `tile + 1`
///   bank-conflict-free SMEM stride). Loads each `n × n` matrix into SMEM once, selects the
///   maximum-magnitude pivot in column `k`, swaps rows in parallel across columns, scales column
///   `k`, and applies the rank-1 trailing update entirely in SMEM.
/// - **Larger matrices (`n > 32`)**: cooperative 1-CTA-per-batch global-memory kernel (`64`,
///   `128`, or `256` threads per CTA) using shared-memory tree argmax reductions for partial
///   pivoting followed by parallel row swaps, multiplier scaling, and flattened trailing updates.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the factorization kernel.
/// - `a`: Mutable square `batch_count × n × n` matrix batch. **Overwritten in-place** with the
///   strictly lower-triangular entries of unit-diagonal `L_b` and the upper-triangular factor `U_b`.
///
/// # Returns
/// A tuple `(BatchedLuPivots<R>, BatchedLuStatus<R>)` containing:
/// - `BatchedLuPivots<R>`: device-resident 0-based pivot indices for subsequent solves via
///   [`getrs_strided_batched`] or [`getrs_vec_strided_batched`].
/// - `BatchedLuStatus<R>`: device-resident per-batch singularity codes (`0` = nonsingular,
///   `k > 0` = 1-based column of the first zero pivot).
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`]: if `a` is not square (`a.nrows() != a.ncols()`).
pub fn getrf_strided_batched_device_status<F: Float + CubeElement>(
    client: &Client,
    a: &mut BatchedDenseMatrix<F>,
) -> Result<(BatchedLuPivots, BatchedLuStatus)> {
    crate::context::require_float_support::<F>(client, "getrf_strided_batched_device_status")?;
    let batch = a.batch_count();
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "getrf_strided_batched requires square matrices, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    let pivots = DeviceVec::<u32>::zeros(client, batch * n);
    let info = DeviceVec::<u32>::zeros(client, batch);
    if batch == 0 || n == 0 {
        return Ok((
            BatchedLuPivots {
                pivots,
                batch_count: batch,
                n,
            },
            BatchedLuStatus { info },
        ));
    }

    if n <= 32 {
        let (tile, m_per_cta) = if n <= 8 {
            (8usize, 8usize)
        } else if n <= 16 {
            if size_of::<F>() <= 4 {
                (16usize, 4usize)
            } else {
                (16usize, 2usize)
            }
        } else if size_of::<F>() <= 4 {
            (32usize, 2usize)
        } else {
            (32usize, 1usize)
        };
        let num_blocks = batch.div_ceil(m_per_cta);
        let (cc, gx) = grid_2d_blocks(num_blocks);
        unsafe {
            getrf_batched_smem_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(tile as u32, m_per_cta as u32),
                a.as_array_arg(),
                pivots.as_array_arg(),
                info.as_array_arg(),
                n as u32,
                a.ld() as u32,
                a.stride() as u32,
                batch as u32,
                gx,
                tile,
                m_per_cta,
            );
        }
    } else {
        let block_size = if n <= 64 {
            64usize
        } else if n <= 128 {
            128usize
        } else {
            256usize
        };
        let (cc, gx) = grid_2d_blocks(batch);
        unsafe {
            getrf_batched_general_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_1d(block_size as u32),
                a.as_array_arg(),
                pivots.as_array_arg(),
                info.as_array_arg(),
                n as u32,
                a.ld() as u32,
                a.stride() as u32,
                batch as u32,
                gx,
                block_size,
            );
        }
    }

    Ok((
        BatchedLuPivots {
            pivots,
            batch_count: batch,
            n,
        },
        BatchedLuStatus { info },
    ))
}

/// Strided-batched LU factorization with partial pivoting (`P_b A_b = L_b U_b`) with host-side
/// singularity verification.
///
/// Convenience wrapper around [`getrf_strided_batched_device_status`] that runs the batched LU
/// factorization on GPU and immediately calls [`BatchedLuStatus::check`] to read per-batch status
/// codes back to the host. Use [`getrf_strided_batched_device_status`] directly if you want a
/// zero-synchronization pipeline.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the factorization and status readback.
/// - `a`: Mutable square `batch_count × n × n` matrix batch. **Overwritten in-place** with the
///   strictly lower-triangular multipliers of unit-diagonal `L_b` below the diagonal and the
///   upper-triangular factor `U_b` on and above the diagonal.
///
/// # Returns
/// [`BatchedLuPivots`] storing the 0-based partial-pivoting row swaps for every batch `b`.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`]: if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::DeviceError`]: if reading the device status buffer fails.
/// - [`LibreSparseError::SingularMatrix`]: if any matrix in the batch encounters an exact zero
///   pivot (`pivot` reports the 1-based failing column index of the first singular batch).
pub fn getrf_strided_batched<F: Float + CubeElement>(
    client: &Client,
    a: &mut BatchedDenseMatrix<F>,
) -> Result<BatchedLuPivots> {
    crate::context::require_float_support::<F>(client, "getrf_strided_batched")?;
    let (pivots, status) = getrf_strided_batched_device_status(client, a)?;
    status.check(client)?;
    Ok(pivots)
}

/// Multi-matrix-per-CTA SMEM batched LU solve for `n <= 32` supporting `NoTrans` and `Trans`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn getrs_batched_smem_kernel<F: Float>(
    lu: &[F],
    pivots: &[u32],
    b: &mut [F],
    n_u32: u32,
    nrhs_u32: u32,
    ldlu_u32: u32,
    ldb_u32: u32,
    stride_lu_u32: u32,
    stride_b_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] is_trans: bool,
    #[comptime] tile: usize,
    #[comptime] col_tile: usize,
    #[comptime] m_per_cta: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let cta_idx = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let batch_id = cta_idx * m_per_cta + ty;
    let batch = batch_u32 as usize;
    let n = n_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let ldlu = ldlu_u32 as usize;
    let ldb = ldb_u32 as usize;
    let stride_lu = stride_lu_u32 as usize;
    let stride_b = stride_b_u32 as usize;
    let valid_b = batch_id < batch;
    let mut lu_base = 0usize;
    let mut b_base = 0usize;
    if valid_b {
        lu_base = batch_id * stride_lu;
        b_base = batch_id * stride_b;
    }

    let sm_stride = comptime!(tile + 1);
    let mut s_lu = Shared::<[F]>::new_slice(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_b = Shared::<[F]>::new_slice(comptime!(m_per_cta * col_tile * (tile + 1)));
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(m_per_cta * tile));
    let lu_off = ty * tile * sm_stride;
    let b_off = ty * col_tile * sm_stride;
    let piv_off = ty * tile;

    if valid_b && tx < n {
        s_piv[piv_off + tx] = pivots[batch_id * n + tx];
        let mut c = 0usize;
        while c < n {
            let mut val = lu[lu_base + tx + c * ldlu];
            if tx == c {
                val = F::new(1.0_f32) / val;
            }
            s_lu[lu_off + c * sm_stride + tx] = val;
            c += 1;
        }
    }
    sync_cube();

    let mut c0 = 0usize;
    while c0 < nrhs {
        let mut w = nrhs - c0;
        if w > col_tile {
            w = col_tile;
        }
        if valid_b && tx < n {
            let mut lc = 0usize;
            while lc < w {
                s_b[b_off + lc * sm_stride + tx] = b[b_base + tx + (c0 + lc) * ldb];
                lc += 1;
            }
        }
        sync_cube();

        // Thread tx solves column lc = tx in strip (0..w).
        if valid_b && tx < w {
            let col_off = b_off + tx * sm_stride;
            if comptime!(!is_trans) {
                // Apply forward row swaps P * b.
                let mut k = 0usize;
                while k < n {
                    let p = s_piv[piv_off + k] as usize;
                    if p != k {
                        let tmp = s_b[col_off + k];
                        s_b[col_off + k] = s_b[col_off + p];
                        s_b[col_off + p] = tmp;
                    }
                    k += 1;
                }
                // Forward unit-lower solve: L * y = P * b.
                let mut i = 0usize;
                while i < n {
                    let mut sum = s_b[col_off + i];
                    let mut k = 0usize;
                    while k < i {
                        sum -= s_lu[lu_off + k * sm_stride + i] * s_b[col_off + k];
                        k += 1;
                    }
                    s_b[col_off + i] = sum;
                    i += 1;
                }
                // Backward non-unit upper solve: U * x = y (diag stores 1/U[i,i]).
                let mut step = 0usize;
                while step < n {
                    let i = n - 1 - step;
                    let mut sum = s_b[col_off + i];
                    let mut k = i + 1;
                    while k < n {
                        sum -= s_lu[lu_off + k * sm_stride + i] * s_b[col_off + k];
                        k += 1;
                    }
                    s_b[col_off + i] = sum * s_lu[lu_off + i * sm_stride + i];
                    step += 1;
                }
            } else {
                // Forward non-unit solve: U^T * y = b.
                let mut i = 0usize;
                while i < n {
                    let mut sum = s_b[col_off + i];
                    let mut k = 0usize;
                    while k < i {
                        sum -= s_lu[lu_off + i * sm_stride + k] * s_b[col_off + k];
                        k += 1;
                    }
                    s_b[col_off + i] = sum * s_lu[lu_off + i * sm_stride + i];
                    i += 1;
                }
                // Backward unit solve: L^T * z = y.
                let mut step = 0usize;
                while step < n {
                    let i = n - 1 - step;
                    let mut sum = s_b[col_off + i];
                    let mut k = i + 1;
                    while k < n {
                        sum -= s_lu[lu_off + i * sm_stride + k] * s_b[col_off + k];
                        k += 1;
                    }
                    s_b[col_off + i] = sum;
                    step += 1;
                }
                // Apply inverse row swaps x = P^T * z.
                let mut step = 0usize;
                while step < n {
                    let k = n - 1 - step;
                    let p = s_piv[piv_off + k] as usize;
                    if p != k {
                        let tmp = s_b[col_off + k];
                        s_b[col_off + k] = s_b[col_off + p];
                        s_b[col_off + p] = tmp;
                    }
                    step += 1;
                }
            }
        }
        sync_cube();

        if valid_b && tx < n {
            let mut lc = 0usize;
            while lc < w {
                b[b_base + tx + (c0 + lc) * ldb] = s_b[b_off + lc * sm_stride + tx];
                lc += 1;
            }
        }
        c0 += col_tile;
        if c0 < nrhs {
            sync_cube();
        }
    }
}

/// Apply batched row pivot permutations forward (`P * B`) or backward (`P^T * B`) across all
/// `(batch, col)` pairs in parallel.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn laswp_strided_batched_kernel<F: Float>(
    pivots: &[u32],
    b: &mut [F],
    n_u32: u32,
    nrhs_u32: u32,
    ldb_u32: u32,
    stride_b_u32: u32,
    batch_u32: u32,
    #[comptime] reverse: bool,
) {
    let idx = ABSOLUTE_POS;
    let n = n_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let total = (batch_u32 as usize) * nrhs;
    if idx >= total {
        terminate!();
    }
    let batch_id = idx / nrhs;
    let col = idx % nrhs;
    let ldb = ldb_u32 as usize;
    let b_col = batch_id * (stride_b_u32 as usize) + col * ldb;
    let piv_base = batch_id * n;

    let mut step = 0usize;
    while step < n {
        let k = if comptime!(reverse) {
            n - 1 - step
        } else {
            step
        };
        let p = pivots[piv_base + k] as usize;
        if p != k {
            let tmp = b[b_col + k];
            b[b_col + k] = b[b_col + p];
            b[b_col + p] = tmp;
        }
        step += 1;
    }
}

/// Out-of-place single-RHS strided-batched LU vector solve on flat concatenated vectors
/// (`r.len() == z.len() == batch_count * n`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn getrs_vec_batched_kernel<F: Float>(
    lu: &[F],
    pivots: &[u32],
    r: &[F],
    z: &mut [F],
    n_u32: u32,
    ldlu_u32: u32,
    stride_lu_u32: u32,
    batch_u32: u32,
    #[comptime] is_trans: bool,
) {
    let batch_id = ABSOLUTE_POS;
    if batch_id >= batch_u32 as usize {
        terminate!();
    }
    let n = n_u32 as usize;
    let ldlu = ldlu_u32 as usize;
    let lu_base = batch_id * (stride_lu_u32 as usize);
    let vec_base = batch_id * n;

    // Copy r into z first.
    let mut i = 0usize;
    while i < n {
        z[vec_base + i] = r[vec_base + i];
        i += 1;
    }

    if comptime!(!is_trans) {
        let mut k = 0usize;
        while k < n {
            let p = pivots[vec_base + k] as usize;
            if p != k {
                let tmp = z[vec_base + k];
                z[vec_base + k] = z[vec_base + p];
                z[vec_base + p] = tmp;
            }
            k += 1;
        }
        let mut i = 0usize;
        while i < n {
            let mut sum = z[vec_base + i];
            let mut k = 0usize;
            while k < i {
                sum -= lu[lu_base + i + k * ldlu] * z[vec_base + k];
                k += 1;
            }
            z[vec_base + i] = sum;
            i += 1;
        }
        let mut step = 0usize;
        while step < n {
            let i = n - 1 - step;
            let mut sum = z[vec_base + i];
            let mut k = i + 1;
            while k < n {
                sum -= lu[lu_base + i + k * ldlu] * z[vec_base + k];
                k += 1;
            }
            z[vec_base + i] = sum / lu[lu_base + i + i * ldlu];
            step += 1;
        }
    } else {
        let mut i = 0usize;
        while i < n {
            let mut sum = z[vec_base + i];
            let mut k = 0usize;
            while k < i {
                sum -= lu[lu_base + k + i * ldlu] * z[vec_base + k];
                k += 1;
            }
            z[vec_base + i] = sum / lu[lu_base + i + i * ldlu];
            i += 1;
        }
        let mut step = 0usize;
        while step < n {
            let i = n - 1 - step;
            let mut sum = z[vec_base + i];
            let mut k = i + 1;
            while k < n {
                sum -= lu[lu_base + k + i * ldlu] * z[vec_base + k];
                k += 1;
            }
            z[vec_base + i] = sum;
            step += 1;
        }
        let mut step = 0usize;
        while step < n {
            let k = n - 1 - step;
            let p = pivots[vec_base + k] as usize;
            if p != k {
                let tmp = z[vec_base + k];
                z[vec_base + k] = z[vec_base + p];
                z[vec_base + p] = tmp;
            }
            step += 1;
        }
    }
}

/// Strided-batched LU triangular solve (`op(A_b) X_b = B_b`), overwriting `b` in-place with
/// the solution `X_b` for every batch `b` in `0..batch_count`.
///
/// # Algorithm & GPU Dispatch
/// Given the partial-pivoting LU factorization `P_b A_b = L_b U_b` from [`getrf_strided_batched`]
/// or [`getrf_strided_batched_device_status`], solves:
/// - [`Transpose::NoTrans`]: `P_b B_b → L_b Y_b = P_b B_b → U_b X_b = Y_b`.
/// - [`Transpose::Trans`]: `U_bᵀ Y_b = B_b → L_bᵀ Z_b = Y_b → X_b = P_bᵀ Z_b`.
///
/// Two GPU paths are dispatched automatically based on matrix order `n`:
/// - **Small matrices (`n <= 32`)**: multi-matrix-per-CTA shared-memory kernel loading `L_b`/`U_b`
///   (with pre-inverted diagonal `1 / U_b[i, i]`) and pivot indices once into bank-conflict-free
///   SMEM, then streaming strips of `col_tile` RHS columns through SMEM to apply row swaps and
///   both triangular solves in a single kernel launch.
/// - **Larger matrices (`n > 32`)**: launches a dedicated parallel row-permutation kernel
///   (`laswp`) plus two [`trsm_strided_batched`] calls (unit lower `L_b`, non-unit upper `U_b`).
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the solve kernels.
/// - `trans`: [`Transpose::NoTrans`] to solve `A_b X_b = B_b`, or [`Transpose::Trans`] to solve
///   `A_bᵀ X_b = B_b`.
/// - `lu`: Factored square `batch_count × n × n` LU batch produced by [`getrf_strided_batched`]
///   or [`getrf_strided_batched_device_status`].
/// - `pivots`: Matching [`BatchedLuPivots`] storing the 0-based pivot swaps for each batch.
/// - `b`: Mutable `batch_count × n × nrhs` right-hand-side batch. **Overwritten in-place** with
///   the solution batch `X`.
///
/// # Returns
/// `Ok(())` once all solve kernels have been queued (no-op when `batch_count == 0`, `n == 0`, or
/// `nrhs == 0`).
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`]: if `lu` is not square (`lu.nrows() != lu.ncols()`).
/// - [`LibreSparseError::DimensionMismatch`]: if `pivots.batch_count()` or `b.batch_count()` does
///   not match `lu.batch_count()`, or if `pivots.dim() != n` or `b.nrows() != n`.
pub fn getrs_strided_batched<F: Float + CubeElement>(
    client: &Client,
    trans: Transpose,
    lu: &BatchedDenseMatrix<F>,
    pivots: &BatchedLuPivots,
    b: &mut BatchedDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "getrs_strided_batched")?;
    let batch = lu.batch_count();
    let n = lu.nrows();
    if lu.ncols() != n {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "getrs_strided_batched requires square LU factors, got {}x{}",
            lu.nrows(),
            lu.ncols()
        )));
    }
    if pivots.batch_count() != batch || b.batch_count() != batch {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs_strided_batched batch_count",
            expected: batch,
            actual: if pivots.batch_count() != batch {
                pivots.batch_count()
            } else {
                b.batch_count()
            },
        });
    }
    if pivots.dim() != n || b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs_strided_batched matrix dimension",
            expected: n,
            actual: if pivots.dim() != n {
                pivots.dim()
            } else {
                b.nrows()
            },
        });
    }
    let nrhs = b.ncols();
    if batch == 0 || n == 0 || nrhs == 0 {
        return Ok(());
    }

    let is_trans = trans == Transpose::Trans;
    if n <= 32 {
        let (tile, col_tile, m_per_cta) = if n <= 8 {
            (8usize, 8usize, 8usize)
        } else if n <= 16 {
            if size_of::<F>() <= 4 {
                (16usize, 16usize, 4usize)
            } else {
                (16usize, 16usize, 2usize)
            }
        } else if size_of::<F>() <= 4 {
            (32usize, 32usize, 1usize)
        } else {
            (32usize, 16usize, 1usize)
        };
        let num_blocks = batch.div_ceil(m_per_cta);
        let (cc, gx) = grid_2d_blocks(num_blocks);
        unsafe {
            getrs_batched_smem_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(tile as u32, m_per_cta as u32),
                lu.as_array_arg(),
                pivots.pivots.as_array_arg(),
                b.as_array_arg(),
                n as u32,
                nrhs as u32,
                lu.ld() as u32,
                b.ld() as u32,
                lu.stride() as u32,
                b.stride() as u32,
                batch as u32,
                gx,
                is_trans,
                tile,
                col_tile,
                m_per_cta,
            );
        }
    } else {
        let total = batch * nrhs;
        let (cc, cd) = launch_config_1d(total);
        if !is_trans {
            unsafe {
                laswp_strided_batched_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    pivots.pivots.as_array_arg(),
                    b.as_array_arg(),
                    n as u32,
                    nrhs as u32,
                    b.ld() as u32,
                    b.stride() as u32,
                    batch as u32,
                    false,
                );
            }
            trsm_strided_batched(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::Unit,
                F::new(1.0),
                lu,
                b,
            )?;
            trsm_strided_batched(
                client,
                Side::Left,
                Uplo::Upper,
                Transpose::NoTrans,
                Diag::NonUnit,
                F::new(1.0),
                lu,
                b,
            )?;
        } else {
            trsm_strided_batched(
                client,
                Side::Left,
                Uplo::Upper,
                Transpose::Trans,
                Diag::NonUnit,
                F::new(1.0),
                lu,
                b,
            )?;
            trsm_strided_batched(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::Trans,
                Diag::Unit,
                F::new(1.0),
                lu,
                b,
            )?;
            unsafe {
                laswp_strided_batched_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    pivots.pivots.as_array_arg(),
                    b.as_array_arg(),
                    n as u32,
                    nrhs as u32,
                    b.ld() as u32,
                    b.stride() as u32,
                    batch as u32,
                    true,
                );
            }
        }
    }
    Ok(())
}

/// Out-of-place strided-batched LU vector solve (`op(A_b) z_b = r_b`) on flat concatenated
/// vectors (`r.len() == z.len() == batch_count * n`) in a single GPU launch.
///
/// Designed for non-symmetric Block-Jacobi preconditioner applications inside Krylov solvers
/// (GMRES, BiCGSTAB) where the global residual vector `r` is viewed as `batch_count` contiguous
/// blocks of length `n`. Each GPU thread owns one batch block `b`, copies `r_b` into `z_b`, and
/// performs the fused permutation + forward/backward triangular solves completely in-place in `z`:
/// - [`Transpose::NoTrans`]: applies forward row swaps `P_b r_b`, unit lower solve `L_b y_b = P_b r_b`,
///   and upper solve `U_b z_b = y_b`.
/// - [`Transpose::Trans`]: solves `U_bᵀ y_b = r_b`, unit upper-transposed solve `L_bᵀ w_b = y_b`,
///   and applies inverse row swaps `z_b = P_bᵀ w_b`.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the fused vector solve kernel.
/// - `trans`: [`Transpose::NoTrans`] to solve `A_b z_b = r_b`, or [`Transpose::Trans`] to solve
///   `A_bᵀ z_b = r_b`.
/// - `lu`: Factored square `batch_count × n × n` LU batch produced by [`getrf_strided_batched`]
///   or [`getrf_strided_batched_device_status`].
/// - `pivots`: Matching [`BatchedLuPivots`] returned by the LU factorization.
/// - `r`: Input concatenated right-hand-side vector of length `batch_count * n` (unmodified).
/// - `z`: Output concatenated solution vector of length `batch_count * n` (**overwritten in-place**).
///
/// # Returns
/// `Ok(())` once the solve kernel has been queued (no-op when `batch_count * n == 0`).
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`]: if `lu` is not square (`lu.nrows() != lu.ncols()`).
/// - [`LibreSparseError::DimensionMismatch`]: if `pivots` does not match `(batch_count, n)`, or if
///   `r.len() != batch_count * n` or `z.len() != batch_count * n`.
pub fn getrs_vec_strided_batched<F: Float + CubeElement>(
    client: &Client,
    trans: Transpose,
    lu: &BatchedDenseMatrix<F>,
    pivots: &BatchedLuPivots,
    r: &DeviceVec<F>,
    z: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "getrs_vec_strided_batched")?;
    let batch = lu.batch_count();
    let n = lu.nrows();
    if lu.ncols() != n {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "getrs_vec_strided_batched requires square LU factors, got {}x{}",
            lu.nrows(),
            lu.ncols()
        )));
    }
    if pivots.batch_count() != batch || pivots.dim() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs_vec_strided_batched pivots",
            expected: batch * n,
            actual: pivots.batch_count() * pivots.dim(),
        });
    }
    let expected = batch * n;
    if r.len() != expected || z.len() != expected {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs_vec_strided_batched vector length",
            expected,
            actual: if r.len() != expected {
                r.len()
            } else {
                z.len()
            },
        });
    }
    if expected == 0 {
        return Ok(());
    }
    let (cc, cd) = launch_config_1d(batch);
    unsafe {
        getrs_vec_batched_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            lu.as_array_arg(),
            pivots.pivots.as_array_arg(),
            r.as_array_arg(),
            z.as_array_arg(),
            n as u32,
            lu.ld() as u32,
            lu.stride() as u32,
            batch as u32,
            trans == Transpose::Trans,
        );
    }
    Ok(())
}

// =================================================================================================
// Strided-Batched Dense Householder QR (`geqrf`, `ormqr`, `qr_solve`)
// =================================================================================================

/// Multi-matrix-per-CTA bank-conflict-free SMEM batched Householder QR (`m <= 32 && n <= 32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn geqrf_batched_smem_kernel<F: Float>(
    a: &mut [F],
    tau: &mut [F],
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] tile: usize,
    #[comptime] m_per_cta: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let cta_idx = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let b = cta_idx * m_per_cta + ty;
    let batch = batch_u32 as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k_dim = k_u32 as usize;
    let lda = lda_u32 as usize;
    let stride_a = stride_a_u32 as usize;
    let valid_b = b < batch;
    let mut a_base = 0usize;
    if valid_b {
        a_base = b * stride_a;
    }

    let sm_stride = comptime!(tile + 1);
    let mut s_a = Shared::<[F]>::new_slice(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_tau = Shared::<[F]>::new_slice(comptime!(m_per_cta));
    let mut s_scale = Shared::<[F]>::new_slice(comptime!(m_per_cta));
    let a_off = ty * tile * sm_stride;

    // Coalesced load of m x n matrix into SMEM.
    if valid_b && tx < m {
        let mut c = 0usize;
        while c < n {
            s_a[a_off + c * sm_stride + tx] = a[a_base + tx + c * lda];
            c += 1;
        }
    }
    sync_cube();

    let mut j = 0usize;
    while j < k_dim {
        if tx == 0 {
            if valid_b {
                let alpha = s_a[a_off + j * sm_stride + j];
                let mut sigma = F::new(0.0_f32);
                let mut i = j + 1;
                while i < m {
                    let v = s_a[a_off + j * sm_stride + i];
                    sigma += v * v;
                    i += 1;
                }
                if sigma == F::new(0.0_f32) {
                    s_tau[ty] = F::new(0.0_f32);
                    s_scale[ty] = F::new(0.0_f32);
                    tau[b * k_dim + j] = F::new(0.0_f32);
                } else {
                    let norm = F::sqrt(alpha * alpha + sigma);
                    let beta = if alpha >= F::new(0.0_f32) {
                        -norm
                    } else {
                        norm
                    };
                    let tau_j = (beta - alpha) / beta;
                    let scale = F::new(1.0_f32) / (alpha - beta);
                    s_a[a_off + j * sm_stride + j] = beta;
                    s_tau[ty] = tau_j;
                    s_scale[ty] = scale;
                    tau[b * k_dim + j] = tau_j;
                }
            } else {
                s_tau[ty] = F::new(0.0_f32);
                s_scale[ty] = F::new(0.0_f32);
            }
        }
        sync_cube();

        let tau_j = s_tau[ty];
        let scale = s_scale[ty];

        // Scale reflector tail v[j+1..m] in parallel.
        if valid_b && tau_j != F::new(0.0_f32) && tx > j && tx < m {
            s_a[a_off + j * sm_stride + tx] *= scale;
        }
        sync_cube();

        // Update trailing columns c = tx (j < c < n) in parallel with zero inner syncs.
        if valid_b && tau_j != F::new(0.0_f32) && tx > j && tx < n {
            let mut dot = s_a[a_off + tx * sm_stride + j];
            let mut i = j + 1;
            while i < m {
                dot += s_a[a_off + j * sm_stride + i] * s_a[a_off + tx * sm_stride + i];
                i += 1;
            }
            let w = tau_j * dot;
            s_a[a_off + tx * sm_stride + j] -= w;
            let mut i = j + 1;
            while i < m {
                let vj = s_a[a_off + j * sm_stride + i];
                s_a[a_off + tx * sm_stride + i] -= w * vj;
                i += 1;
            }
        }
        sync_cube();
        j += 1;
    }

    if valid_b && tx < m {
        let mut c = 0usize;
        while c < n {
            a[a_base + tx + c * lda] = s_a[a_off + c * sm_stride + tx];
            c += 1;
        }
    }
}

/// General global-memory cooperative-CTA batched Householder QR for `m > 32 || n > 32`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn geqrf_batched_general_kernel<F: Float>(
    a: &mut [F],
    tau: &mut [F],
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X as usize;
    let b = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let batch = batch_u32 as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k_dim = k_u32 as usize;
    let lda = lda_u32 as usize;
    let stride_a = stride_a_u32 as usize;
    let valid_b = b < batch;
    let mut a_base = 0usize;
    if valid_b {
        a_base = b * stride_a;
    }

    let mut s_red = Shared::<[F]>::new_slice(block_size);
    let mut s_meta = Shared::<[F]>::new_slice(2usize);

    let mut j = 0usize;
    while j < k_dim {
        // Parallel sum of squares of sub-diagonal entries a[j+1..m, j].
        let mut local_sq = F::new(0.0_f32);
        if valid_b {
            let mut i = j + 1 + tid;
            while i < m {
                let v = a[a_base + i + j * lda];
                local_sq += v * v;
                i += block_size;
            }
        }
        s_red[tid] = local_sq;
        sync_cube();

        let mut step = (CUBE_DIM_X as usize) / 2;
        while step > 0 {
            if tid < step {
                let other = s_red[tid + step];
                s_red[tid] += other;
            }
            sync_cube();
            step /= 2;
        }

        if tid == 0 {
            if valid_b {
                let sigma = s_red[0];
                let alpha = a[a_base + j + j * lda];
                if sigma == F::new(0.0_f32) {
                    s_meta[0] = F::new(0.0_f32);
                    s_meta[1] = F::new(0.0_f32);
                    tau[b * k_dim + j] = F::new(0.0_f32);
                } else {
                    let norm = F::sqrt(alpha * alpha + sigma);
                    let beta = if alpha >= F::new(0.0_f32) {
                        -norm
                    } else {
                        norm
                    };
                    let tau_j = (beta - alpha) / beta;
                    let scale = F::new(1.0_f32) / (alpha - beta);
                    a[a_base + j + j * lda] = beta;
                    s_meta[0] = tau_j;
                    s_meta[1] = scale;
                    tau[b * k_dim + j] = tau_j;
                }
            } else {
                s_meta[0] = F::new(0.0_f32);
                s_meta[1] = F::new(0.0_f32);
            }
        }
        sync_cube();

        let tau_j = s_meta[0];
        let scale = s_meta[1];

        if valid_b && tau_j != F::new(0.0_f32) {
            let mut i = j + 1 + tid;
            while i < m {
                a[a_base + i + j * lda] *= scale;
                i += block_size;
            }
        }
        sync_cube();

        // Update trailing columns c in (j+1)..n (1 thread per column in stride loop).
        if valid_b && tau_j != F::new(0.0_f32) {
            let mut c = j + 1 + tid;
            while c < n {
                let mut dot = a[a_base + j + c * lda];
                let mut i = j + 1;
                while i < m {
                    dot += a[a_base + i + j * lda] * a[a_base + i + c * lda];
                    i += 1;
                }
                let w = tau_j * dot;
                a[a_base + j + c * lda] -= w;
                let mut i = j + 1;
                while i < m {
                    let vj = a[a_base + i + j * lda];
                    a[a_base + i + c * lda] -= w * vj;
                    i += 1;
                }
                c += block_size;
            }
        }
        sync_cube();
        j += 1;
    }
}

/// Strided-batched Householder QR factorization (`A_b = Q_b R_b`) for `batch_count` rectangular
/// `m × n` matrices, overwriting `a` in-place with upper-trapezoidal `R_b` and compact
/// Householder reflector vectors below the diagonal.
///
/// # Algorithm & GPU Dispatch
/// Uses LAPACK `GEQRF` conventions (`H_{b,j} = I - τ_{b,j} v_{b,j} v_{b,j}ᵀ` with implicit unit
/// diagonal `v_{b,j}[j] = 1` and sub-diagonal entries stored in `A_b[j+1..m, j]`). Dispatches
/// across two GPU paths based on matrix size:
/// - **Small matrices (`m <= 32 && n <= 32`)**: multi-matrix-per-CTA shared-memory kernel
///   (`8`, `16`, or `32` threads per matrix, bank-conflict-free `tile + 1` SMEM padding) that
///   loads each `m × n` matrix into SMEM once, computes reflector parameters, scales tails, and
///   updates trailing columns in parallel before writing back coalesced.
/// - **Larger matrices (`m > 32 || n > 32`)**: cooperative 1-CTA-per-batch 128-thread kernel
///   computing parallel shared-memory norm reductions and strided trailing-column updates directly
///   in global memory.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §5.2.1. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the factorization kernel.
/// - `a`: Mutable `batch_count × m × n` input batch. **Overwritten in-place**: on return, the
///   upper-trapezoidal part (`row <= col`) holds `R_b`, and the strictly lower part (`row > col`)
///   holds the scaled Householder vectors `v_{b,j}[j+1..m]`.
///
/// # Returns
/// A device-resident `DeviceVec<R, F>` of length `batch_count * min(m, n)` containing the
/// Householder reflector scalars `τ`, with batch `b`, reflector `j` stored at
/// `tau[b * min(m, n) + j]`. Pass `a` and `tau` to [`ormqr_strided_batched`] to apply `Q_b` or
/// `Q_bᵀ`.
///
/// # Errors
/// Currently infallible for all valid [`BatchedDenseMatrix`] dimensions (returns `Ok` with a
/// zero-length `tau` vector when `batch_count == 0`, `m == 0`, or `n == 0`).
pub fn geqrf_strided_batched<F: Float + CubeElement>(
    client: &Client,
    a: &mut BatchedDenseMatrix<F>,
) -> Result<DeviceVec<F>> {
    crate::context::require_float_support::<F>(client, "geqrf_strided_batched")?;
    let batch = a.batch_count();
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);
    let tau = DeviceVec::<F>::zeros(client, batch * k);
    if batch == 0 || k == 0 {
        return Ok(tau);
    }

    if m <= 32 && n <= 32 {
        let dim_max = m.max(n);
        let (tile, m_per_cta) = if dim_max <= 8 {
            (8usize, 8usize)
        } else if dim_max <= 16 {
            if size_of::<F>() <= 4 {
                (16usize, 4usize)
            } else {
                (16usize, 2usize)
            }
        } else if size_of::<F>() <= 4 {
            (32usize, 2usize)
        } else {
            (32usize, 1usize)
        };
        let num_blocks = batch.div_ceil(m_per_cta);
        let (cc, gx) = grid_2d_blocks(num_blocks);
        unsafe {
            geqrf_batched_smem_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(tile as u32, m_per_cta as u32),
                a.as_array_arg(),
                tau.as_array_arg(),
                m as u32,
                n as u32,
                k as u32,
                a.ld() as u32,
                a.stride() as u32,
                batch as u32,
                gx,
                tile,
                m_per_cta,
            );
        }
    } else {
        let block_size = 128usize;
        let (cc, gx) = grid_2d_blocks(batch);
        unsafe {
            geqrf_batched_general_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_1d(block_size as u32),
                a.as_array_arg(),
                tau.as_array_arg(),
                m as u32,
                n as u32,
                k as u32,
                a.ld() as u32,
                a.stride() as u32,
                batch as u32,
                gx,
                block_size,
            );
        }
    }

    Ok(tau)
}

/// Apply batched Householder reflectors `Q_b` or `Q_b^T` from `Side::Left` or `Side::Right` onto
/// `C_b` (1 thread per independent `(batch, column)` for Left or `(batch, row)` for Right).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ormqr_strided_batched_kernel<F: Float>(
    qr: &[F],
    tau: &[F],
    c: &mut [F],
    m_c_u32: u32,
    n_c_u32: u32,
    k_u32: u32,
    ldqr_u32: u32,
    ldc_u32: u32,
    stride_qr_u32: u32,
    stride_c_u32: u32,
    batch_u32: u32,
    #[comptime] is_left: bool,
    #[comptime] forward: bool,
) {
    let idx = ABSOLUTE_POS;
    let m_c = m_c_u32 as usize;
    let n_c = n_c_u32 as usize;
    let k_dim = k_u32 as usize;
    let lines_per_batch = if comptime!(is_left) { n_c } else { m_c };
    let total = (batch_u32 as usize) * lines_per_batch;
    if idx >= total {
        terminate!();
    }
    let batch_id = idx / lines_per_batch;
    let line = idx % lines_per_batch;
    let ldqr = ldqr_u32 as usize;
    let ldc = ldc_u32 as usize;
    let qr_base = batch_id * (stride_qr_u32 as usize);
    let c_base = batch_id * (stride_c_u32 as usize);
    let tau_base = batch_id * k_dim;
    let q_dim = if comptime!(is_left) { m_c } else { n_c };

    let mut step = 0usize;
    while step < k_dim {
        let j = if comptime!(forward) {
            step
        } else {
            k_dim - 1 - step
        };
        let tau_j = tau[tau_base + j];
        if tau_j != F::new(0.0_f32) {
            if comptime!(is_left) {
                let col_off = c_base + line * ldc;
                let mut dot = c[col_off + j];
                let mut i = j + 1;
                while i < q_dim {
                    dot += qr[qr_base + i + j * ldqr] * c[col_off + i];
                    i += 1;
                }
                let w = tau_j * dot;
                c[col_off + j] -= w;
                let mut i = j + 1;
                while i < q_dim {
                    c[col_off + i] -= w * qr[qr_base + i + j * ldqr];
                    i += 1;
                }
            } else {
                // Right: row `line` of C_b multiplied by (I - tau_j v v^T).
                let mut dot = c[c_base + line + j * ldc];
                let mut i = j + 1;
                while i < q_dim {
                    dot += c[c_base + line + i * ldc] * qr[qr_base + i + j * ldqr];
                    i += 1;
                }
                let w = tau_j * dot;
                c[c_base + line + j * ldc] -= w;
                let mut i = j + 1;
                while i < q_dim {
                    c[c_base + line + i * ldc] -= w * qr[qr_base + i + j * ldqr];
                    i += 1;
                }
            }
        }
        step += 1;
    }
}

/// Apply strided-batched orthogonal Householder factors `Q_b` or `Q_bᵀ` produced by
/// [`geqrf_strided_batched`] onto `c` in-place.
///
/// Each orthogonal factor `Q_b` is represented implicitly as a product of `k = min(m_qr, n_qr)`
/// elementary Householder reflectors `Q_b = H_{b,0} H_{b,1} ... H_{b,k-1}`, where
/// `H_{b,j} = I - τ_{b,j} v_{b,j} v_{b,j}ᵀ` with `v_{b,j}[j] = 1` and `v_{b,j}[j+1..m_qr]` stored
/// below the diagonal of column `j` in `qr`.
///
/// Dispatches one GPU thread per independent `(batch, column)` for [`Side::Left`] or `(batch, row)`
/// for [`Side::Right`], applying the reflectors sequentially in forward order (`j = 0..k`) for
/// `Qᵀ C` or `C Q` and in reverse order (`j = k-1..=0`) for `Q C` or `C Qᵀ`:
/// - [`Side::Left`]: `C_b ← op(Q_b) C_b` (requires `qr.nrows() == c.nrows()`).
/// - [`Side::Right`]: `C_b ← C_b op(Q_b)` (requires `qr.nrows() == c.ncols()`).
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §5.1.6. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the reflector application kernel.
/// - `side`: Whether to multiply `c` by `op(Q_b)` from the left ([`Side::Left`]) or right
///   ([`Side::Right`]).
/// - `trans`: [`Transpose::NoTrans`] to apply `Q_b`, or [`Transpose::Trans`] to apply `Q_bᵀ`.
/// - `qr`: Factored `batch_count × m_qr × n_qr` batch returned in-place by
///   [`geqrf_strided_batched`], storing the compact Householder vectors below the diagonal.
/// - `tau`: Flat device vector of length `batch_count * min(m_qr, n_qr)` holding the Householder
///   scalar factors `τ_{b,j}` returned by [`geqrf_strided_batched`].
/// - `c`: Mutable target batch **overwritten in-place** with `op(Q_b) C_b` or `C_b op(Q_b)`.
///
/// # Returns
/// `Ok(())` once the GPU kernel has been queued (no-op when any dimension or `batch_count` is `0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `c.batch_count() != qr.batch_count()`,
///   `tau.len() != batch_count * min(qr.nrows(), qr.ncols())`, or the matching dimension of `c`
///   (`c.nrows()` for [`Side::Left`], `c.ncols()` for [`Side::Right`]) does not equal `qr.nrows()`.
pub fn ormqr_strided_batched<F: Float + CubeElement>(
    client: &Client,
    side: Side,
    trans: Transpose,
    qr: &BatchedDenseMatrix<F>,
    tau: &DeviceVec<F>,
    c: &mut BatchedDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "ormqr_strided_batched")?;
    let batch = qr.batch_count();
    if c.batch_count() != batch {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr_strided_batched batch_count",
            expected: batch,
            actual: c.batch_count(),
        });
    }
    let m_qr = qr.nrows();
    let k = qr.nrows().min(qr.ncols());
    if tau.len() != batch * k {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr_strided_batched tau length",
            expected: batch * k,
            actual: tau.len(),
        });
    }
    let is_left = side == Side::Left;
    let expected_c_dim = if is_left { c.nrows() } else { c.ncols() };
    if expected_c_dim != m_qr {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr_strided_batched C dimension",
            expected: m_qr,
            actual: expected_c_dim,
        });
    }
    if batch == 0 || k == 0 || c.nrows() == 0 || c.ncols() == 0 {
        return Ok(());
    }

    let forward =
        (is_left && trans == Transpose::Trans) || (!is_left && trans == Transpose::NoTrans);
    let lines = batch * if is_left { c.ncols() } else { c.nrows() };
    let (cc, cd) = launch_config_1d(lines);
    unsafe {
        ormqr_strided_batched_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            qr.as_array_arg(),
            tau.as_array_arg(),
            c.as_array_arg(),
            c.nrows() as u32,
            c.ncols() as u32,
            k as u32,
            qr.ld() as u32,
            c.ld() as u32,
            qr.stride() as u32,
            c.stride() as u32,
            batch as u32,
            is_left,
            forward,
        );
    }
    Ok(())
}

/// Extract the top `n` rows of each `m x nrhs` matrix in `src` into `dst` (`n x nrhs`) and solve
/// the upper-triangular system `R_b * X_b = Y_b[0..n, :]` where `R_b` sits in the top `n x n`
/// upper triangle of `qr` (`m x n`, `ld = ldqr`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_qr_backsolve_kernel<F: Float>(
    qr: &[F],
    qty: &[F],
    x: &mut [F],
    n_u32: u32,
    nrhs_u32: u32,
    ldqr_u32: u32,
    ldqty_u32: u32,
    ldx_u32: u32,
    stride_qr_u32: u32,
    stride_qty_u32: u32,
    stride_x_u32: u32,
    batch_u32: u32,
) {
    let idx = ABSOLUTE_POS;
    let n = n_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let total = (batch_u32 as usize) * nrhs;
    if idx >= total {
        terminate!();
    }
    let batch_id = idx / nrhs;
    let col = idx % nrhs;
    let ldqr = ldqr_u32 as usize;
    let qr_base = batch_id * (stride_qr_u32 as usize);
    let qty_col = batch_id * (stride_qty_u32 as usize) + col * (ldqty_u32 as usize);
    let x_col = batch_id * (stride_x_u32 as usize) + col * (ldx_u32 as usize);

    // Copy top n rows first.
    let mut i = 0usize;
    while i < n {
        x[x_col + i] = qty[qty_col + i];
        i += 1;
    }
    // Backward substitution: R_b * x = qty[0..n].
    let mut step = 0usize;
    while step < n {
        let i = n - 1 - step;
        let mut sum = x[x_col + i];
        let mut k = i + 1;
        while k < n {
            sum -= qr[qr_base + i + k * ldqr] * x[x_col + k];
            k += 1;
        }
        x[x_col + i] = sum / qr[qr_base + i + i * ldqr];
        step += 1;
    }
}

/// Strided-batched linear least-squares and square QR solver: computes
/// `X_b = argmin_X ‖A_b X - B_b‖_F` for every batch `b` in `0..batch_count` (`m >= n`).
///
/// Executes a three-stage GPU pipeline with zero host synchronization:
/// 1. Computes the in-place Householder QR factorization `A_b = Q_b R_b` via
///    [`geqrf_strided_batched`], overwriting `a` with upper-trapezoidal `R_b` and compact
///    Householder vectors below the diagonal.
/// 2. Clones `b` on device and applies `Q_bᵀ` from the left via [`ormqr_strided_batched`]
///    to form `Y_b = Q_bᵀ B_b`.
/// 3. Extracts the top `n` rows of each `Y_b` and solves the upper-triangular system
///    `R_b X_b = Y_b[0..n, :]` via backward substitution (one thread per `(batch, rhs_col)`).
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §5.3.3. Johns Hopkins
///   University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the batched QR pipeline.
/// - `a`: Mutable `batch_count × m × n` coefficient batch (`m >= n`). **Overwritten in-place**
///   with the upper-trapezoidal factors `R_b` and sub-diagonal Householder reflector vectors.
/// - `b`: Right-hand-side batch of shape `batch_count × m × nrhs` (left unmodified).
///
/// # Returns
/// A freshly allocated `batch_count × n × nrhs` [`BatchedDenseMatrix`] containing the least-squares
/// (or exact square) solution `X_b` for every batch `b`.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`]: if `a.nrows() < a.ncols()` (underdetermined systems are
///   not supported by this routine).
/// - [`LibreSparseError::DimensionMismatch`]: if `b.batch_count() != a.batch_count()` or
///   `b.nrows() != a.nrows()`.
pub fn qr_solve_strided_batched<F: Float + CubeElement>(
    client: &Client,
    a: &mut BatchedDenseMatrix<F>,
    b: &BatchedDenseMatrix<F>,
) -> Result<BatchedDenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "qr_solve_strided_batched")?;
    let batch = a.batch_count();
    let m = a.nrows();
    let n = a.ncols();
    if m < n {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "qr_solve_strided_batched requires m >= n, got {}x{}",
            m, n
        )));
    }
    if b.batch_count() != batch || b.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_solve_strided_batched B dimensions",
            expected: m,
            actual: if b.batch_count() != batch {
                b.batch_count()
            } else {
                b.nrows()
            },
        });
    }
    let nrhs = b.ncols();
    let x = BatchedDenseMatrix::<F>::zeros(client, batch, n, nrhs);
    if batch == 0 || n == 0 || nrhs == 0 {
        return Ok(x);
    }

    let tau = geqrf_strided_batched(client, a)?;
    let mut qty = b.clone_device(client);
    ormqr_strided_batched(client, Side::Left, Transpose::Trans, a, &tau, &mut qty)?;

    let total = batch * nrhs;
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        batched_qr_backsolve_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            qty.as_array_arg(),
            x.as_array_arg(),
            n as u32,
            nrhs as u32,
            a.ld() as u32,
            qty.ld() as u32,
            x.ld() as u32,
            a.stride() as u32,
            qty.stride() as u32,
            x.stride() as u32,
            batch as u32,
        );
    }
    Ok(x)
}
