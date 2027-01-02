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

/// Multi-tile-per-CTA `16×16` batched GEMM with `4×4` register blocking (`16` threads per
/// `16×16` tile × `m_per_cta` tiles per CTA = `64` threads/CTA for `f32`, 1 exact AMD wavefront
/// or 2 Apple/NVIDIA warps; SMEM `<= 8.7 KB`, WGSL-safe).
///
/// Reduces SMEM/LDS reads per FMA by `4×` (`0.5` vs `2.0`) compared to `1×1` per thread, uses
/// coalesced loads for all 4 transpose modes, and executes a single `sync_cube()` when `k <= 16`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_batched_reg16_kernel<F: Float + CubeElement>(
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
    #[comptime] single_k_tile: bool,
    #[comptime] full_tile: bool,
    #[comptime] m_per_cta: usize,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let lane = UNIT_POS_X as usize; // 0..16
    let ty = UNIT_POS_Y as usize; // 0..m_per_cta
    let cta_id = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let bid = cta_id * m_per_cta + ty;
    let valid_t = bid < total_blocks_u32 as usize;

    let tm = tiles_m_u32 as usize;
    let tn = tiles_n_u32 as usize;
    let tiles_per_batch = tm * tn;
    let mut batch = 0usize;
    let mut tile_r = 0usize;
    let mut tile_c = 0usize;
    if valid_t {
        batch = bid / tiles_per_batch;
        let local_tile = bid - batch * tiles_per_batch;
        tile_c = local_tile / tm;
        tile_r = local_tile - tile_c * tm;
    }

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;

    let row_base = tile_r * 16usize;
    let col_base = tile_c * 16usize;
    let a_base = batch * (stride_a_u32 as usize);
    let b_base = batch * (stride_b_u32 as usize);

    let tile_smem = comptime!(BATCH_TILE * BATCH_SMEM_STRIDE);
    let mut sa = Shared::<[F]>::new_slice(comptime!(m_per_cta * BATCH_TILE * BATCH_SMEM_STRIDE));
    let mut sb = Shared::<[F]>::new_slice(comptime!(m_per_cta * BATCH_TILE * BATCH_SMEM_STRIDE));
    let mat_off = ty * tile_smem;

    let tr = lane & 3usize;
    let tc = lane >> 2usize;
    let r0 = tr * 4usize;
    let c0 = tc;

    let mut acc00 = F::new(0.0_f32);
    let mut acc10 = F::new(0.0_f32);
    let mut acc20 = F::new(0.0_f32);
    let mut acc30 = F::new(0.0_f32);
    let mut acc01 = F::new(0.0_f32);
    let mut acc11 = F::new(0.0_f32);
    let mut acc21 = F::new(0.0_f32);
    let mut acc31 = F::new(0.0_f32);
    let mut acc02 = F::new(0.0_f32);
    let mut acc12 = F::new(0.0_f32);
    let mut acc22 = F::new(0.0_f32);
    let mut acc32 = F::new(0.0_f32);
    let mut acc03 = F::new(0.0_f32);
    let mut acc13 = F::new(0.0_f32);
    let mut acc23 = F::new(0.0_f32);
    let mut acc33 = F::new(0.0_f32);

    if comptime!(single_k_tile) {
        // Single k-tile fast path (k <= 16): only 1 sync_cube() in the entire kernel.
        if comptime!(full_tile) {
            if valid_t {
                if comptime!(!trans_a) {
                    let row = row_base + lane;
                    #[unroll]
                    for p in 0..16usize {
                        sa[mat_off + p * BATCH_SMEM_STRIDE + lane] = a[a_base + row + p * lda];
                    }
                } else {
                    #[unroll]
                    for r in 0..16usize {
                        sa[mat_off + lane * BATCH_SMEM_STRIDE + r] =
                            a[a_base + lane + (row_base + r) * lda];
                    }
                }
                if comptime!(!trans_b) {
                    #[unroll]
                    for j in 0..16usize {
                        sb[mat_off + j * BATCH_SMEM_STRIDE + lane] =
                            b[b_base + lane + (col_base + j) * ldb];
                    }
                } else {
                    let col = col_base + lane;
                    #[unroll]
                    for p in 0..16usize {
                        sb[mat_off + lane * BATCH_SMEM_STRIDE + p] = b[b_base + col + p * ldb];
                    }
                }
            }
        } else {
            if comptime!(!trans_a) {
                let row = row_base + lane;
                let row_ok = valid_t && row < m;
                #[unroll]
                for p in 0..16usize {
                    let mut av = F::new(0.0_f32);
                    if row_ok && p < k {
                        av = a[a_base + row + p * lda];
                    }
                    sa[mat_off + p * BATCH_SMEM_STRIDE + lane] = av;
                }
            } else {
                let k_ok = valid_t && lane < k;
                #[unroll]
                for r in 0..16usize {
                    let mut av = F::new(0.0_f32);
                    if k_ok && row_base + r < m {
                        av = a[a_base + lane + (row_base + r) * lda];
                    }
                    sa[mat_off + lane * BATCH_SMEM_STRIDE + r] = av;
                }
            }
            if comptime!(!trans_b) {
                let k_ok = valid_t && lane < k;
                #[unroll]
                for j in 0..16usize {
                    let mut bv = F::new(0.0_f32);
                    if k_ok && col_base + j < n {
                        bv = b[b_base + lane + (col_base + j) * ldb];
                    }
                    sb[mat_off + j * BATCH_SMEM_STRIDE + lane] = bv;
                }
            } else {
                let col = col_base + lane;
                let col_ok = valid_t && col < n;
                #[unroll]
                for p in 0..16usize {
                    let mut bv = F::new(0.0_f32);
                    if col_ok && p < k {
                        bv = b[b_base + col + p * ldb];
                    }
                    sb[mat_off + lane * BATCH_SMEM_STRIDE + p] = bv;
                }
            }
        }
        sync_cube();

        #[unroll]
        for p in 0..16usize {
            let a_idx = mat_off + p * BATCH_SMEM_STRIDE + r0;
            let a0 = sa[a_idx];
            let a1 = sa[a_idx + 1usize];
            let a2 = sa[a_idx + 2usize];
            let a3 = sa[a_idx + 3usize];

            let b0 = sb[mat_off + c0 * BATCH_SMEM_STRIDE + p];
            let b1 = sb[mat_off + (c0 + 4usize) * BATCH_SMEM_STRIDE + p];
            let b2 = sb[mat_off + (c0 + 8usize) * BATCH_SMEM_STRIDE + p];
            let b3 = sb[mat_off + (c0 + 12usize) * BATCH_SMEM_STRIDE + p];

            acc00 = fma(a0, b0, acc00);
            acc10 = fma(a1, b0, acc10);
            acc20 = fma(a2, b0, acc20);
            acc30 = fma(a3, b0, acc30);
            acc01 = fma(a0, b1, acc01);
            acc11 = fma(a1, b1, acc11);
            acc21 = fma(a2, b1, acc21);
            acc31 = fma(a3, b1, acc31);
            acc02 = fma(a0, b2, acc02);
            acc12 = fma(a1, b2, acc12);
            acc22 = fma(a2, b2, acc22);
            acc32 = fma(a3, b2, acc32);
            acc03 = fma(a0, b3, acc03);
            acc13 = fma(a1, b3, acc13);
            acc23 = fma(a2, b3, acc23);
            acc33 = fma(a3, b3, acc33);
        }
    } else {
        let mut k0 = 0usize;
        while k0 < k {
            if comptime!(full_tile) {
                if valid_t {
                    if comptime!(!trans_a) {
                        let row = row_base + lane;
                        #[unroll]
                        for p in 0..16usize {
                            sa[mat_off + p * BATCH_SMEM_STRIDE + lane] =
                                a[a_base + row + (k0 + p) * lda];
                        }
                    } else {
                        let a_col = k0 + lane;
                        #[unroll]
                        for r in 0..16usize {
                            sa[mat_off + lane * BATCH_SMEM_STRIDE + r] =
                                a[a_base + a_col + (row_base + r) * lda];
                        }
                    }
                    if comptime!(!trans_b) {
                        let b_row = k0 + lane;
                        #[unroll]
                        for j in 0..16usize {
                            sb[mat_off + j * BATCH_SMEM_STRIDE + lane] =
                                b[b_base + b_row + (col_base + j) * ldb];
                        }
                    } else {
                        let col = col_base + lane;
                        #[unroll]
                        for p in 0..16usize {
                            sb[mat_off + lane * BATCH_SMEM_STRIDE + p] =
                                b[b_base + col + (k0 + p) * ldb];
                        }
                    }
                }
            } else {
                if comptime!(!trans_a) {
                    let row = row_base + lane;
                    let row_ok = valid_t && row < m;
                    #[unroll]
                    for p in 0..16usize {
                        let mut av = F::new(0.0_f32);
                        if row_ok && k0 + p < k {
                            av = a[a_base + row + (k0 + p) * lda];
                        }
                        sa[mat_off + p * BATCH_SMEM_STRIDE + lane] = av;
                    }
                } else {
                    let a_col = k0 + lane;
                    let k_ok = valid_t && a_col < k;
                    #[unroll]
                    for r in 0..16usize {
                        let mut av = F::new(0.0_f32);
                        if k_ok && row_base + r < m {
                            av = a[a_base + a_col + (row_base + r) * lda];
                        }
                        sa[mat_off + lane * BATCH_SMEM_STRIDE + r] = av;
                    }
                }
                if comptime!(!trans_b) {
                    let b_row = k0 + lane;
                    let k_ok = valid_t && b_row < k;
                    #[unroll]
                    for j in 0..16usize {
                        let mut bv = F::new(0.0_f32);
                        if k_ok && col_base + j < n {
                            bv = b[b_base + b_row + (col_base + j) * ldb];
                        }
                        sb[mat_off + j * BATCH_SMEM_STRIDE + lane] = bv;
                    }
                } else {
                    let col = col_base + lane;
                    let col_ok = valid_t && col < n;
                    #[unroll]
                    for p in 0..16usize {
                        let mut bv = F::new(0.0_f32);
                        if col_ok && k0 + p < k {
                            bv = b[b_base + col + (k0 + p) * ldb];
                        }
                        sb[mat_off + lane * BATCH_SMEM_STRIDE + p] = bv;
                    }
                }
            }
            sync_cube();

            #[unroll]
            for p in 0..16usize {
                let a_idx = mat_off + p * BATCH_SMEM_STRIDE + r0;
                let a0 = sa[a_idx];
                let a1 = sa[a_idx + 1usize];
                let a2 = sa[a_idx + 2usize];
                let a3 = sa[a_idx + 3usize];

                let b0 = sb[mat_off + c0 * BATCH_SMEM_STRIDE + p];
                let b1 = sb[mat_off + (c0 + 4usize) * BATCH_SMEM_STRIDE + p];
                let b2 = sb[mat_off + (c0 + 8usize) * BATCH_SMEM_STRIDE + p];
                let b3 = sb[mat_off + (c0 + 12usize) * BATCH_SMEM_STRIDE + p];

                acc00 = fma(a0, b0, acc00);
                acc10 = fma(a1, b0, acc10);
                acc20 = fma(a2, b0, acc20);
                acc30 = fma(a3, b0, acc30);
                acc01 = fma(a0, b1, acc01);
                acc11 = fma(a1, b1, acc11);
                acc21 = fma(a2, b1, acc21);
                acc31 = fma(a3, b1, acc31);
                acc02 = fma(a0, b2, acc02);
                acc12 = fma(a1, b2, acc12);
                acc22 = fma(a2, b2, acc22);
                acc32 = fma(a3, b2, acc32);
                acc03 = fma(a0, b3, acc03);
                acc13 = fma(a1, b3, acc13);
                acc23 = fma(a2, b3, acc23);
                acc33 = fma(a3, b3, acc33);
            }

            sync_cube();
            k0 += 16usize;
        }
    }

    if valid_t {
        let c_base = batch * (stride_c_u32 as usize);
        let gr0 = row_base + r0;
        let gc0 = col_base + c0;
        let gc1 = gc0 + 4usize;
        let gc2 = gc0 + 8usize;
        let gc3 = gc0 + 12usize;

        if comptime!(full_tile) {
            let off0 = c_base + gr0 + gc0 * ldc;
            let off1 = c_base + gr0 + gc1 * ldc;
            let off2 = c_base + gr0 + gc2 * ldc;
            let off3 = c_base + gr0 + gc3 * ldc;
            if comptime!(beta_is_zero) {
                c[off0] = alpha * acc00;
                c[off0 + 1usize] = alpha * acc10;
                c[off0 + 2usize] = alpha * acc20;
                c[off0 + 3usize] = alpha * acc30;
                c[off1] = alpha * acc01;
                c[off1 + 1usize] = alpha * acc11;
                c[off1 + 2usize] = alpha * acc21;
                c[off1 + 3usize] = alpha * acc31;
                c[off2] = alpha * acc02;
                c[off2 + 1usize] = alpha * acc12;
                c[off2 + 2usize] = alpha * acc22;
                c[off2 + 3usize] = alpha * acc32;
                c[off3] = alpha * acc03;
                c[off3 + 1usize] = alpha * acc13;
                c[off3 + 2usize] = alpha * acc23;
                c[off3 + 3usize] = alpha * acc33;
            } else {
                let o00 = c[off0];
                let o10 = c[off0 + 1usize];
                let o20 = c[off0 + 2usize];
                let o30 = c[off0 + 3usize];
                c[off0] = fma(alpha, acc00, beta * o00);
                c[off0 + 1usize] = fma(alpha, acc10, beta * o10);
                c[off0 + 2usize] = fma(alpha, acc20, beta * o20);
                c[off0 + 3usize] = fma(alpha, acc30, beta * o30);
                let o01 = c[off1];
                let o11 = c[off1 + 1usize];
                let o21 = c[off1 + 2usize];
                let o31 = c[off1 + 3usize];
                c[off1] = fma(alpha, acc01, beta * o01);
                c[off1 + 1usize] = fma(alpha, acc11, beta * o11);
                c[off1 + 2usize] = fma(alpha, acc21, beta * o21);
                c[off1 + 3usize] = fma(alpha, acc31, beta * o31);
                let o02 = c[off2];
                let o12 = c[off2 + 1usize];
                let o22 = c[off2 + 2usize];
                let o32 = c[off2 + 3usize];
                c[off2] = fma(alpha, acc02, beta * o02);
                c[off2 + 1usize] = fma(alpha, acc12, beta * o12);
                c[off2 + 2usize] = fma(alpha, acc22, beta * o22);
                c[off2 + 3usize] = fma(alpha, acc32, beta * o32);
                let o03 = c[off3];
                let o13 = c[off3 + 1usize];
                let o23 = c[off3 + 2usize];
                let o33 = c[off3 + 3usize];
                c[off3] = fma(alpha, acc03, beta * o03);
                c[off3 + 1usize] = fma(alpha, acc13, beta * o13);
                c[off3 + 2usize] = fma(alpha, acc23, beta * o23);
                c[off3 + 3usize] = fma(alpha, acc33, beta * o33);
            }
        } else {
            if gc0 < n {
                let off = c_base + gr0 + gc0 * ldc;
                if gr0 < m {
                    c[off] = if comptime!(beta_is_zero) {
                        alpha * acc00
                    } else {
                        fma(alpha, acc00, beta * c[off])
                    };
                }
                if gr0 + 1usize < m {
                    c[off + 1usize] = if comptime!(beta_is_zero) {
                        alpha * acc10
                    } else {
                        fma(alpha, acc10, beta * c[off + 1usize])
                    };
                }
                if gr0 + 2usize < m {
                    c[off + 2usize] = if comptime!(beta_is_zero) {
                        alpha * acc20
                    } else {
                        fma(alpha, acc20, beta * c[off + 2usize])
                    };
                }
                if gr0 + 3usize < m {
                    c[off + 3usize] = if comptime!(beta_is_zero) {
                        alpha * acc30
                    } else {
                        fma(alpha, acc30, beta * c[off + 3usize])
                    };
                }
            }
            if gc1 < n {
                let off = c_base + gr0 + gc1 * ldc;
                if gr0 < m {
                    c[off] = if comptime!(beta_is_zero) {
                        alpha * acc01
                    } else {
                        fma(alpha, acc01, beta * c[off])
                    };
                }
                if gr0 + 1usize < m {
                    c[off + 1usize] = if comptime!(beta_is_zero) {
                        alpha * acc11
                    } else {
                        fma(alpha, acc11, beta * c[off + 1usize])
                    };
                }
                if gr0 + 2usize < m {
                    c[off + 2usize] = if comptime!(beta_is_zero) {
                        alpha * acc21
                    } else {
                        fma(alpha, acc21, beta * c[off + 2usize])
                    };
                }
                if gr0 + 3usize < m {
                    c[off + 3usize] = if comptime!(beta_is_zero) {
                        alpha * acc31
                    } else {
                        fma(alpha, acc31, beta * c[off + 3usize])
                    };
                }
            }
            if gc2 < n {
                let off = c_base + gr0 + gc2 * ldc;
                if gr0 < m {
                    c[off] = if comptime!(beta_is_zero) {
                        alpha * acc02
                    } else {
                        fma(alpha, acc02, beta * c[off])
                    };
                }
                if gr0 + 1usize < m {
                    c[off + 1usize] = if comptime!(beta_is_zero) {
                        alpha * acc12
                    } else {
                        fma(alpha, acc12, beta * c[off + 1usize])
                    };
                }
                if gr0 + 2usize < m {
                    c[off + 2usize] = if comptime!(beta_is_zero) {
                        alpha * acc22
                    } else {
                        fma(alpha, acc22, beta * c[off + 2usize])
                    };
                }
                if gr0 + 3usize < m {
                    c[off + 3usize] = if comptime!(beta_is_zero) {
                        alpha * acc32
                    } else {
                        fma(alpha, acc32, beta * c[off + 3usize])
                    };
                }
            }
            if gc3 < n {
                let off = c_base + gr0 + gc3 * ldc;
                if gr0 < m {
                    c[off] = if comptime!(beta_is_zero) {
                        alpha * acc03
                    } else {
                        fma(alpha, acc03, beta * c[off])
                    };
                }
                if gr0 + 1usize < m {
                    c[off + 1usize] = if comptime!(beta_is_zero) {
                        alpha * acc13
                    } else {
                        fma(alpha, acc13, beta * c[off + 1usize])
                    };
                }
                if gr0 + 2usize < m {
                    c[off + 2usize] = if comptime!(beta_is_zero) {
                        alpha * acc23
                    } else {
                        fma(alpha, acc23, beta * c[off + 2usize])
                    };
                }
                if gr0 + 3usize < m {
                    c[off + 3usize] = if comptime!(beta_is_zero) {
                        alpha * acc33
                    } else {
                        fma(alpha, acc33, beta * c[off + 3usize])
                    };
                }
            }
        }
    }
}

/// `32×32` output-tiled batched GEMM with `4×4` register blocking (`8×8 = 64` threads/CTA,
/// `k_tile = 16`, SMEM `= 4.3 KB` `f32` / `8.6 KB` `f64`, WGSL-safe) for medium/large matrices
/// (`m >= 32 && n >= 32`). Halves global memory traffic vs `16×16` tiles and cuts SMEM reads per
/// FMA by `4×`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::if_same_then_else)]
fn gemm_batched_reg32_kernel<F: Float + CubeElement>(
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
    #[comptime] full_tile: bool,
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

    let tx = UNIT_POS_X as usize; // 0..8
    let ty = UNIT_POS_Y as usize; // 0..8
    let tid = ty * 8usize + tx; // 0..64

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;

    let row_base = tile_r * 32usize;
    let col_base = tile_c * 32usize;
    let a_base = batch * (stride_a_u32 as usize);
    let b_base = batch * (stride_b_u32 as usize);

    let mut sa = Shared::<[F]>::new_slice(comptime!(16usize * 33usize));
    let mut sb = Shared::<[F]>::new_slice(comptime!(32usize * 17usize));

    let r0 = tx * 4usize;

    let mut acc00 = F::new(0.0_f32);
    let mut acc10 = F::new(0.0_f32);
    let mut acc20 = F::new(0.0_f32);
    let mut acc30 = F::new(0.0_f32);
    let mut acc01 = F::new(0.0_f32);
    let mut acc11 = F::new(0.0_f32);
    let mut acc21 = F::new(0.0_f32);
    let mut acc31 = F::new(0.0_f32);
    let mut acc02 = F::new(0.0_f32);
    let mut acc12 = F::new(0.0_f32);
    let mut acc22 = F::new(0.0_f32);
    let mut acc32 = F::new(0.0_f32);
    let mut acc03 = F::new(0.0_f32);
    let mut acc13 = F::new(0.0_f32);
    let mut acc23 = F::new(0.0_f32);
    let mut acc33 = F::new(0.0_f32);

    let mut k0 = 0usize;
    while k0 < k {
        if comptime!(!trans_a) {
            let lr = tid & 31usize;
            let lc0 = tid >> 5usize; // 0 or 1
            let gr = row_base + lr;
            #[unroll]
            for s in 0..8usize {
                let lc = lc0 + s * 2usize;
                let av = if comptime!(full_tile) {
                    a[a_base + gr + (k0 + lc) * lda]
                } else if gr < m && k0 + lc < k {
                    a[a_base + gr + (k0 + lc) * lda]
                } else {
                    F::new(0.0_f32)
                };
                sa[lc * 33usize + lr] = av;
            }
        } else {
            let lk = tid & 15usize;
            let lr0 = tid >> 4usize; // 0..4
            let gk = k0 + lk;
            #[unroll]
            for s in 0..8usize {
                let lr = lr0 + s * 4usize;
                let gr = row_base + lr;
                let av = if comptime!(full_tile) {
                    a[a_base + gk + gr * lda]
                } else if gr < m && gk < k {
                    a[a_base + gk + gr * lda]
                } else {
                    F::new(0.0_f32)
                };
                sa[lk * 33usize + lr] = av;
            }
        }

        if comptime!(!trans_b) {
            let lk = tid & 15usize;
            let lc0 = tid >> 4usize; // 0..4
            let gk = k0 + lk;
            #[unroll]
            for s in 0..8usize {
                let lc = lc0 + s * 4usize;
                let gc = col_base + lc;
                let bv = if comptime!(full_tile) {
                    b[b_base + gk + gc * ldb]
                } else if gk < k && gc < n {
                    b[b_base + gk + gc * ldb]
                } else {
                    F::new(0.0_f32)
                };
                sb[lc * 17usize + lk] = bv;
            }
        } else {
            let lc = tid & 31usize;
            let lk0 = tid >> 5usize; // 0 or 1
            let gc = col_base + lc;
            #[unroll]
            for s in 0..8usize {
                let lk = lk0 + s * 2usize;
                let gk = k0 + lk;
                let bv = if comptime!(full_tile) {
                    b[b_base + gc + gk * ldb]
                } else if gk < k && gc < n {
                    b[b_base + gc + gk * ldb]
                } else {
                    F::new(0.0_f32)
                };
                sb[lc * 17usize + lk] = bv;
            }
        }

        sync_cube();

        #[unroll]
        for p in 0..16usize {
            let a_idx = p * 33usize + r0;
            let a0 = sa[a_idx];
            let a1 = sa[a_idx + 1usize];
            let a2 = sa[a_idx + 2usize];
            let a3 = sa[a_idx + 3usize];

            let b0 = sb[ty * 17usize + p];
            let b1 = sb[(ty + 8usize) * 17usize + p];
            let b2 = sb[(ty + 16usize) * 17usize + p];
            let b3 = sb[(ty + 24usize) * 17usize + p];

            acc00 = fma(a0, b0, acc00);
            acc10 = fma(a1, b0, acc10);
            acc20 = fma(a2, b0, acc20);
            acc30 = fma(a3, b0, acc30);
            acc01 = fma(a0, b1, acc01);
            acc11 = fma(a1, b1, acc11);
            acc21 = fma(a2, b1, acc21);
            acc31 = fma(a3, b1, acc31);
            acc02 = fma(a0, b2, acc02);
            acc12 = fma(a1, b2, acc12);
            acc22 = fma(a2, b2, acc22);
            acc32 = fma(a3, b2, acc32);
            acc03 = fma(a0, b3, acc03);
            acc13 = fma(a1, b3, acc13);
            acc23 = fma(a2, b3, acc23);
            acc33 = fma(a3, b3, acc33);
        }

        sync_cube();
        k0 += 16usize;
    }

    let c_base = batch * (stride_c_u32 as usize);
    let gr0 = row_base + r0;
    let gc0 = col_base + ty;
    let gc1 = gc0 + 8usize;
    let gc2 = gc0 + 16usize;
    let gc3 = gc0 + 24usize;

    if comptime!(full_tile) {
        let off0 = c_base + gr0 + gc0 * ldc;
        let off1 = c_base + gr0 + gc1 * ldc;
        let off2 = c_base + gr0 + gc2 * ldc;
        let off3 = c_base + gr0 + gc3 * ldc;
        if comptime!(beta_is_zero) {
            c[off0] = alpha * acc00;
            c[off0 + 1usize] = alpha * acc10;
            c[off0 + 2usize] = alpha * acc20;
            c[off0 + 3usize] = alpha * acc30;
            c[off1] = alpha * acc01;
            c[off1 + 1usize] = alpha * acc11;
            c[off1 + 2usize] = alpha * acc21;
            c[off1 + 3usize] = alpha * acc31;
            c[off2] = alpha * acc02;
            c[off2 + 1usize] = alpha * acc12;
            c[off2 + 2usize] = alpha * acc22;
            c[off2 + 3usize] = alpha * acc32;
            c[off3] = alpha * acc03;
            c[off3 + 1usize] = alpha * acc13;
            c[off3 + 2usize] = alpha * acc23;
            c[off3 + 3usize] = alpha * acc33;
        } else {
            let o00 = c[off0];
            let o10 = c[off0 + 1usize];
            let o20 = c[off0 + 2usize];
            let o30 = c[off0 + 3usize];
            c[off0] = fma(alpha, acc00, beta * o00);
            c[off0 + 1usize] = fma(alpha, acc10, beta * o10);
            c[off0 + 2usize] = fma(alpha, acc20, beta * o20);
            c[off0 + 3usize] = fma(alpha, acc30, beta * o30);
            let o01 = c[off1];
            let o11 = c[off1 + 1usize];
            let o21 = c[off1 + 2usize];
            let o31 = c[off1 + 3usize];
            c[off1] = fma(alpha, acc01, beta * o01);
            c[off1 + 1usize] = fma(alpha, acc11, beta * o11);
            c[off1 + 2usize] = fma(alpha, acc21, beta * o21);
            c[off1 + 3usize] = fma(alpha, acc31, beta * o31);
            let o02 = c[off2];
            let o12 = c[off2 + 1usize];
            let o22 = c[off2 + 2usize];
            let o32 = c[off2 + 3usize];
            c[off2] = fma(alpha, acc02, beta * o02);
            c[off2 + 1usize] = fma(alpha, acc12, beta * o12);
            c[off2 + 2usize] = fma(alpha, acc22, beta * o22);
            c[off2 + 3usize] = fma(alpha, acc32, beta * o32);
            let o03 = c[off3];
            let o13 = c[off3 + 1usize];
            let o23 = c[off3 + 2usize];
            let o33 = c[off3 + 3usize];
            c[off3] = fma(alpha, acc03, beta * o03);
            c[off3 + 1usize] = fma(alpha, acc13, beta * o13);
            c[off3 + 2usize] = fma(alpha, acc23, beta * o23);
            c[off3 + 3usize] = fma(alpha, acc33, beta * o33);
        }
    } else {
        if gc0 < n {
            let off = c_base + gr0 + gc0 * ldc;
            if gr0 < m {
                c[off] = if comptime!(beta_is_zero) {
                    alpha * acc00
                } else {
                    fma(alpha, acc00, beta * c[off])
                };
            }
            if gr0 + 1usize < m {
                c[off + 1usize] = if comptime!(beta_is_zero) {
                    alpha * acc10
                } else {
                    fma(alpha, acc10, beta * c[off + 1usize])
                };
            }
            if gr0 + 2usize < m {
                c[off + 2usize] = if comptime!(beta_is_zero) {
                    alpha * acc20
                } else {
                    fma(alpha, acc20, beta * c[off + 2usize])
                };
            }
            if gr0 + 3usize < m {
                c[off + 3usize] = if comptime!(beta_is_zero) {
                    alpha * acc30
                } else {
                    fma(alpha, acc30, beta * c[off + 3usize])
                };
            }
        }
        if gc1 < n {
            let off = c_base + gr0 + gc1 * ldc;
            if gr0 < m {
                c[off] = if comptime!(beta_is_zero) {
                    alpha * acc01
                } else {
                    fma(alpha, acc01, beta * c[off])
                };
            }
            if gr0 + 1usize < m {
                c[off + 1usize] = if comptime!(beta_is_zero) {
                    alpha * acc11
                } else {
                    fma(alpha, acc11, beta * c[off + 1usize])
                };
            }
            if gr0 + 2usize < m {
                c[off + 2usize] = if comptime!(beta_is_zero) {
                    alpha * acc21
                } else {
                    fma(alpha, acc21, beta * c[off + 2usize])
                };
            }
            if gr0 + 3usize < m {
                c[off + 3usize] = if comptime!(beta_is_zero) {
                    alpha * acc31
                } else {
                    fma(alpha, acc31, beta * c[off + 3usize])
                };
            }
        }
        if gc2 < n {
            let off = c_base + gr0 + gc2 * ldc;
            if gr0 < m {
                c[off] = if comptime!(beta_is_zero) {
                    alpha * acc02
                } else {
                    fma(alpha, acc02, beta * c[off])
                };
            }
            if gr0 + 1usize < m {
                c[off + 1usize] = if comptime!(beta_is_zero) {
                    alpha * acc12
                } else {
                    fma(alpha, acc12, beta * c[off + 1usize])
                };
            }
            if gr0 + 2usize < m {
                c[off + 2usize] = if comptime!(beta_is_zero) {
                    alpha * acc22
                } else {
                    fma(alpha, acc22, beta * c[off + 2usize])
                };
            }
            if gr0 + 3usize < m {
                c[off + 3usize] = if comptime!(beta_is_zero) {
                    alpha * acc32
                } else {
                    fma(alpha, acc32, beta * c[off + 3usize])
                };
            }
        }
        if gc3 < n {
            let off = c_base + gr0 + gc3 * ldc;
            if gr0 < m {
                c[off] = if comptime!(beta_is_zero) {
                    alpha * acc03
                } else {
                    fma(alpha, acc03, beta * c[off])
                };
            }
            if gr0 + 1usize < m {
                c[off + 1usize] = if comptime!(beta_is_zero) {
                    alpha * acc13
                } else {
                    fma(alpha, acc13, beta * c[off + 1usize])
                };
            }
            if gr0 + 2usize < m {
                c[off + 2usize] = if comptime!(beta_is_zero) {
                    alpha * acc23
                } else {
                    fma(alpha, acc23, beta * c[off + 2usize])
                };
            }
            if gr0 + 3usize < m {
                c[off + 3usize] = if comptime!(beta_is_zero) {
                    alpha * acc33
                } else {
                    fma(alpha, acc33, beta * c[off + 3usize])
                };
            }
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
/// Selects between three GPU scheduling strategies based on output dimensions `(m, n)`:
/// - **Tiny matrices (`m <= 12 && n <= 12`)**: 1D thread-per-output-element kernel packing many
///   independent batches into each 256-thread workgroup for 100% lane utilization and zero
///   synchronization barriers (ideal for `3×3`, `6×6`, `9×9` Bundle Adjustment and robotics
///   batches).
/// - **Small matrices (`(m > 12 || n > 12) && (m < 32 || n < 32)`)**: multi-tile-per-CTA `16×16`
///   SMEM kernel with `4×4` register blocking (`16` threads per tile, `2`–`4` tiles per CTA =
///   `32`–`64` threads/CTA, `<= 8.7 KB` SMEM) cutting SMEM/LDS reads per FMA by `4×` and using a
///   single barrier when `k <= 16`.
/// - **Medium/large matrices (`m >= 32 && n >= 32`)**: `32×32` output-tiled SMEM kernel with
///   `4×4` register blocking (`8×8 = 64` threads/CTA, `k_tile = 16`, `<= 8.6 KB` SMEM) halving
///   global memory traffic vs `16×16` tiles.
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
    } else if m >= 32 && n >= 32 {
        let tm = m.div_ceil(32);
        let tn = n.div_ceil(32);
        let total_blocks = batch * tm * tn;
        let (cc, gx) = grid_2d_blocks(total_blocks);
        let full_tile =
            m.is_multiple_of(32) && n.is_multiple_of(32) && ka > 0 && ka.is_multiple_of(16);
        unsafe {
            gemm_batched_reg32_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(8, 8),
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
                full_tile,
            );
        }
    } else {
        let tm = m.div_ceil(BATCH_TILE);
        let tn = n.div_ceil(BATCH_TILE);
        let total_blocks = batch * tm * tn;
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let m_per_cta = if size_of::<F>() <= 4 || max_smem >= 20 * 1024 {
            4usize
        } else {
            2usize
        };
        let num_ctas = total_blocks.div_ceil(m_per_cta);
        let (cc, gx) = grid_2d_blocks(num_ctas);
        let single_k_tile = ka > 0 && ka <= BATCH_TILE;
        let full_tile = m.is_multiple_of(BATCH_TILE)
            && n.is_multiple_of(BATCH_TILE)
            && ka > 0
            && ka.is_multiple_of(BATCH_TILE);
        unsafe {
            gemm_batched_reg16_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(16, m_per_cta as u32),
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
                single_k_tile,
                full_tile,
                m_per_cta,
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
/// (`n <= 32`). When `use_plane` is true (`plane_dim >= tile`), pivot argmax uses zero-barrier
/// butterfly `plane_shuffle_xor` across all `tile` lanes, cutting barriers from 3 to 2 per column.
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
    #[comptime] use_plane: bool,
) {
    let tid = UNIT_POS_X as usize;
    let tx = tid % tile;
    let ty = tid / tile;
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
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(m_per_cta * tile));
    let mut s_piv_row =
        Shared::<[u32]>::new_slice(comptime!(if use_plane { 1 } else { m_per_cta }));
    let mut s_inv_diag = Shared::<[F]>::new_slice(comptime!(if use_plane { 1 } else { m_per_cta }));
    let a_off = ty * tile * sm_stride;
    let piv_off = ty * tile;

    // Coalesced load of n x n matrix into SMEM (column-major with sm_stride = tile + 1).
    if valid_b && tx < n {
        let mut c = 0usize;
        while c < n {
            s_a[a_off + c * sm_stride + tx] = a[a_base + tx + c * lda];
            c += 1;
        }
    }
    let mut fail_col = 0u32;
    if comptime!(use_plane) {
        sync_plane();
    } else {
        sync_cube();
    }

    let mut k = 0usize;
    while k < n {
        #[allow(unused_assignments)]
        let mut piv = k;
        let mut inv_diag = F::new(0.0_f32);

        if comptime!(use_plane) {
            let lane_base = UNIT_POS_PLANE - (tx as u32);
            let mut col_k_val = F::new(0.0_f32);
            let mut best_v = F::new(-1.0_f32);
            let mut best_i = tx as u32;
            if valid_b && tx < n {
                col_k_val = s_a[a_off + k * sm_stride + tx];
                if tx >= k {
                    best_v = F::abs(col_k_val);
                }
            }
            if comptime!(tile >= 32) {
                let ov = plane_shuffle_xor(best_v, 16u32);
                let oi = plane_shuffle_xor(best_i, 16u32);
                if ov > best_v || (ov == best_v && oi < best_i) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if comptime!(tile >= 16) {
                let ov = plane_shuffle_xor(best_v, 8u32);
                let oi = plane_shuffle_xor(best_i, 8u32);
                if ov > best_v || (ov == best_v && oi < best_i) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            let ov4 = plane_shuffle_xor(best_v, 4u32);
            let oi4 = plane_shuffle_xor(best_i, 4u32);
            if ov4 > best_v || (ov4 == best_v && oi4 < best_i) {
                best_v = ov4;
                best_i = oi4;
            }
            let ov2 = plane_shuffle_xor(best_v, 2u32);
            let oi2 = plane_shuffle_xor(best_i, 2u32);
            if ov2 > best_v || (ov2 == best_v && oi2 < best_i) {
                best_v = ov2;
                best_i = oi2;
            }
            let ov1 = plane_shuffle_xor(best_v, 1u32);
            let oi1 = plane_shuffle_xor(best_i, 1u32);
            if ov1 > best_v || (ov1 == best_v && oi1 < best_i) {
                best_v = ov1;
                best_i = oi1;
            }
            let diag = plane_shuffle(col_k_val, lane_base + best_i);
            piv = best_i as usize;
            if valid_b {
                if best_v == F::new(0.0_f32) {
                    if tx == 0 && fail_col == 0u32 {
                        fail_col = (k + 1) as u32;
                    }
                    inv_diag = F::new(0.0_f32);
                } else {
                    inv_diag = F::new(1.0_f32) / diag;
                }
                if tx == 0 {
                    s_piv[piv_off + k] = best_i;
                }
            }
        } else {
            // Portable serial pivot selection on thread 0 (no plane ops required).
            if tx == 0 {
                let mut best_p = k;
                let mut best = F::new(-1.0_f32);
                if valid_b {
                    let mut i = k;
                    while i < n {
                        let v = F::abs(s_a[a_off + k * sm_stride + i]);
                        if v > best {
                            best = v;
                            best_p = i;
                        }
                        i += 1;
                    }
                    s_piv[piv_off + k] = best_p as u32;
                }
                s_piv_row[ty] = best_p as u32;
                if valid_b && best == F::new(0.0_f32) {
                    if fail_col == 0u32 {
                        fail_col = (k + 1) as u32;
                    }
                    s_inv_diag[ty] = F::new(0.0_f32);
                } else if valid_b {
                    let diag = s_a[a_off + k * sm_stride + best_p];
                    s_inv_diag[ty] = F::new(1.0_f32) / diag;
                } else {
                    s_inv_diag[ty] = F::new(0.0_f32);
                }
            }
            sync_cube();
            piv = s_piv_row[ty] as usize;
            inv_diag = s_inv_diag[ty];
        }

        // Parallel row swap across all n columns (thread tx swaps column tx).
        if valid_b && piv != k && tx < n {
            let tmp = s_a[a_off + tx * sm_stride + k];
            let v_piv = s_a[a_off + tx * sm_stride + piv];
            s_a[a_off + tx * sm_stride + k] = v_piv;
            s_a[a_off + tx * sm_stride + piv] = tmp;
        }
        if comptime!(use_plane) {
            sync_plane();
        } else {
            sync_cube();
        }

        // Scale sub-diagonal column k and perform rank-1 trailing update.
        if valid_b && inv_diag != F::new(0.0_f32) && tx > k && tx < n {
            let l_ik = s_a[a_off + k * sm_stride + tx] * inv_diag;
            s_a[a_off + k * sm_stride + tx] = l_ik;
            let mut c = k + 1;
            while c < n {
                let u_kc = s_a[a_off + c * sm_stride + k];
                let cur = s_a[a_off + c * sm_stride + tx];
                s_a[a_off + c * sm_stride + tx] = fma(-l_ik, u_kc, cur);
                c += 1;
            }
        }
        if comptime!(use_plane) {
            sync_plane();
        } else {
            sync_cube();
        }
        k += 1;
    }

    // Coalesced store of LU factor, pivots, and status back to global memory.
    if valid_b && tx < n {
        pivots[b * n + tx] = s_piv[piv_off + tx];
        let mut c = 0usize;
        while c < n {
            a[a_base + tx + c * lda] = s_a[a_off + c * sm_stride + tx];
            c += 1;
        }
    }
    if valid_b && tx == 0 {
        info[b] = fail_col;
    }
}

/// Broadcast element at row `idx` (`0..tile`) from a column `(v0, v1)` distributed across 32 lanes
/// (`rows_per_lane` in `{1, 2}`).
#[cube]
fn lu_warp_read_row<F: Float>(
    v0: F,
    v1: F,
    idx: usize,
    lane_base: u32,
    #[comptime] rows_per_lane: usize,
) -> F {
    let idx_lane = (idx & 31usize) as u32;
    let r0 = plane_shuffle(v0, lane_base + idx_lane);
    if comptime!(rows_per_lane == 2) {
        let r1 = plane_shuffle(v1, lane_base + idx_lane);
        if idx < 32usize { r0 } else { r1 }
    } else {
        r0
    }
}

/// Swap rows `k` and `piv` inside a 32-lane register column `(v0, v1)` and return
/// `(new_v0, new_v1, val_piv)` where `val_piv` is the element moved into row `k` (`U[k, c]`).
#[cube]
fn lu_warp_swap_col<F: Float>(
    v0: F,
    v1: F,
    k: usize,
    piv: usize,
    tx: usize,
    lane_base: u32,
    #[comptime] rows_per_lane: usize,
) -> (F, F, F) {
    let val_piv = lu_warp_read_row::<F>(v0, v1, piv, lane_base, rows_per_lane);
    let val_k = lu_warp_read_row::<F>(v0, v1, k, lane_base, rows_per_lane);
    let mut nv0 = v0;
    let mut nv1 = v1;
    if piv != k {
        if tx == k {
            nv0 = val_piv;
        } else if tx == piv {
            nv0 = val_k;
        }
        if comptime!(rows_per_lane == 2) {
            let r1 = tx + 32usize;
            if r1 == k {
                nv1 = val_piv;
            } else if r1 == piv {
                nv1 = val_k;
            }
        }
    }
    (nv0, nv1, val_piv)
}

/// 32-lane butterfly argmax on register column `(v0, v1)` over rows `k..n`.
/// Returns `(max_abs, pivot_row_u32, raw_pivot_val)` identically across all 32 lanes.
#[cube]
#[allow(clippy::too_many_arguments)]
fn lu_warp_argmax_col<F: Float>(
    v0: F,
    v1: F,
    k: usize,
    n: usize,
    tx: usize,
    valid_b: bool,
    lane_base: u32,
    #[comptime] rows_per_lane: usize,
) -> (F, u32, F) {
    let mut best_v = F::new(-1.0_f32);
    let mut best_i = tx as u32;
    let mut best_raw = F::new(0.0_f32);
    if valid_b && tx >= k && tx < n {
        best_v = F::abs(v0);
        best_i = tx as u32;
        best_raw = v0;
    }
    if comptime!(rows_per_lane == 2) {
        let r1 = tx + 32usize;
        if valid_b && r1 >= k && r1 < n {
            let av1 = F::abs(v1);
            if av1 > best_v {
                best_v = av1;
                best_i = r1 as u32;
                best_raw = v1;
            }
        }
    }

    let mut win_lane = tx as u32;
    let ov16 = plane_shuffle_xor(best_v, 16u32);
    let oi16 = plane_shuffle_xor(best_i, 16u32);
    let ow16 = plane_shuffle_xor(win_lane, 16u32);
    if ov16 > best_v || (ov16 == best_v && oi16 < best_i) {
        best_v = ov16;
        best_i = oi16;
        win_lane = ow16;
    }
    let ov8 = plane_shuffle_xor(best_v, 8u32);
    let oi8 = plane_shuffle_xor(best_i, 8u32);
    let ow8 = plane_shuffle_xor(win_lane, 8u32);
    if ov8 > best_v || (ov8 == best_v && oi8 < best_i) {
        best_v = ov8;
        best_i = oi8;
        win_lane = ow8;
    }
    let ov4 = plane_shuffle_xor(best_v, 4u32);
    let oi4 = plane_shuffle_xor(best_i, 4u32);
    let ow4 = plane_shuffle_xor(win_lane, 4u32);
    if ov4 > best_v || (ov4 == best_v && oi4 < best_i) {
        best_v = ov4;
        best_i = oi4;
        win_lane = ow4;
    }
    let ov2 = plane_shuffle_xor(best_v, 2u32);
    let oi2 = plane_shuffle_xor(best_i, 2u32);
    let ow2 = plane_shuffle_xor(win_lane, 2u32);
    if ov2 > best_v || (ov2 == best_v && oi2 < best_i) {
        best_v = ov2;
        best_i = oi2;
        win_lane = ow2;
    }
    let ov1 = plane_shuffle_xor(best_v, 1u32);
    let oi1 = plane_shuffle_xor(best_i, 1u32);
    let ow1 = plane_shuffle_xor(win_lane, 1u32);
    if ov1 > best_v || (ov1 == best_v && oi1 < best_i) {
        best_v = ov1;
        best_i = oi1;
        win_lane = ow1;
    }

    let diag = plane_shuffle(best_raw, lane_base + win_lane);
    (best_v, best_i, diag)
}

/// High-occupancy right-looking blocked SMEM batched LU factorization (`16 < n <= 64`, `tile` in
/// `{32, 64}`) using `CubeDim = (32, col_workers)` with `rows_per_lane = tile / 32`.
///
/// When `use_plane` is enabled (`plane_dim >= 32`), processes `nb = 4` columns per block:
/// 1. **Register-resident 4-column panel** (`ty == 0`): factors 4 columns entirely in registers
///    via `plane_shuffle_xor` / `plane_shuffle` with **0 barriers** inside the panel and
///    single-thread `1.0 / diag` reciprocals, then writes the factored `n × 4` panel to `s_a`.
/// 2. **Parallel row swaps + 4×4 forward TRSM** (`tid < n`): every non-panel column applies the
///    4 row swaps and (for `c >= k0 + 4`) solves `L_panel \ A[k0..k0+4, c]` in parallel.
/// 3. **Rank-4 GEMM trailing update** (all `col_workers` warps): loads `L[:, k0..k0+4]` into
///    registers and performs 4 back-to-back FMAs per SMEM read-modify-write (`4×` less SMEM
///    traffic and `2.67×` fewer CTA barriers than unblocked LU).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn getrf_batched_smem_wide_kernel<F: Float>(
    a: &mut [F],
    pivots: &mut [u32],
    info: &mut [u32],
    n_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] tile: usize,
    #[comptime] rows_per_lane: usize,
    #[comptime] col_workers: usize,
    #[comptime] use_plane: bool,
) {
    let tid = UNIT_POS_X as usize;
    let tx = tid & 31usize; // 0..32
    let ty = tid >> 5usize; // 0..col_workers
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

    let sm_stride = comptime!(tile + 1);
    let red_len = comptime!(if use_plane { 1usize } else { 32usize });
    let mut s_a = Shared::<[F]>::new_slice(comptime!(tile * (tile + 1)));
    let mut s_piv = Shared::<[u32]>::new_slice(tile);
    let mut s_blk_piv = Shared::<[u32]>::new_slice(4usize);
    let mut s_ok = Shared::<[u32]>::new_slice(1usize);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);
    let mut s_red_v = Shared::<[F]>::new_slice(red_len);
    let mut s_red_raw = Shared::<[F]>::new_slice(red_len);
    let mut s_red_i = Shared::<[u32]>::new_slice(red_len);

    // Parallel coalesced load of n x n matrix into bank-conflict-free SMEM.
    if valid_b {
        let mut c = ty;
        while c < n {
            if tx < n {
                s_a[c * sm_stride + tx] = a[a_base + tx + c * lda];
            }
            if comptime!(rows_per_lane == 2) {
                let r1 = tx + 32usize;
                if r1 < n {
                    s_a[c * sm_stride + r1] = a[a_base + r1 + c * lda];
                }
            }
            c += col_workers;
        }
    }
    if tx == 0 && ty == 0 {
        s_ok[0] = 0u32;
    }
    let mut fail_col = 0u32;
    sync_cube();

    let mut k = 0usize;

    // Right-looking nb = 4 blocked fast path on plane-capable GPUs (zero barriers inside panel).
    if comptime!(use_plane) {
        while k + 4usize <= n {
            let k0 = k;
            let k1 = k + 1usize;
            let k2 = k + 2usize;
            let k3 = k + 3usize;

            // Step 1: Register-resident 4-column panel factorization on warp ty == 0.
            if ty == 0 {
                let lane_base = UNIT_POS_PLANE - (tx as u32);
                let mut p0 = F::new(0.0_f32);
                let mut p1 = F::new(0.0_f32);
                let mut p2 = F::new(0.0_f32);
                let mut p3 = F::new(0.0_f32);
                let mut q0 = F::new(0.0_f32);
                let mut q1 = F::new(0.0_f32);
                let mut q2 = F::new(0.0_f32);
                let mut q3 = F::new(0.0_f32);
                if valid_b && tx < n {
                    p0 = s_a[k0 * sm_stride + tx];
                    p1 = s_a[k1 * sm_stride + tx];
                    p2 = s_a[k2 * sm_stride + tx];
                    p3 = s_a[k3 * sm_stride + tx];
                }
                if comptime!(rows_per_lane == 2) {
                    let r1 = tx + 32usize;
                    if valid_b && r1 < n {
                        q0 = s_a[k0 * sm_stride + r1];
                        q1 = s_a[k1 * sm_stride + r1];
                        q2 = s_a[k2 * sm_stride + r1];
                        q3 = s_a[k3 * sm_stride + r1];
                    }
                }

                // Panel column 0 (k0)
                let (bv0, bi0, d0) =
                    lu_warp_argmax_col::<F>(p0, q0, k0, n, tx, valid_b, lane_base, rows_per_lane);
                let piv0 = bi0 as usize;
                let ok0 = bv0 > F::new(0.0_f32);
                let mut inv0 = F::new(0.0_f32);
                if valid_b && tx == 0 {
                    s_piv[k0] = bi0;
                    s_blk_piv[0] = bi0;
                    if ok0 {
                        inv0 = F::new(1.0_f32) / d0;
                    } else if fail_col == 0u32 {
                        fail_col = (k0 + 1) as u32;
                    }
                }
                inv0 = plane_shuffle(inv0, lane_base);
                let (np0, nq0, _) =
                    lu_warp_swap_col::<F>(p0, q0, k0, piv0, tx, lane_base, rows_per_lane);
                let (np1, nq1, u01) =
                    lu_warp_swap_col::<F>(p1, q1, k0, piv0, tx, lane_base, rows_per_lane);
                let (np2, nq2, u02) =
                    lu_warp_swap_col::<F>(p2, q2, k0, piv0, tx, lane_base, rows_per_lane);
                let (np3, nq3, u03) =
                    lu_warp_swap_col::<F>(p3, q3, k0, piv0, tx, lane_base, rows_per_lane);
                p0 = np0;
                q0 = nq0;
                p1 = np1;
                q1 = nq1;
                p2 = np2;
                q2 = nq2;
                p3 = np3;
                q3 = nq3;
                if valid_b && ok0 {
                    if tx > k0 && tx < n {
                        p0 = p0 * inv0;
                        p1 = fma(-p0, u01, p1);
                        p2 = fma(-p0, u02, p2);
                        p3 = fma(-p0, u03, p3);
                    }
                    if comptime!(rows_per_lane == 2) {
                        let r1 = tx + 32usize;
                        if r1 > k0 && r1 < n {
                            q0 = q0 * inv0;
                            q1 = fma(-q0, u01, q1);
                            q2 = fma(-q0, u02, q2);
                            q3 = fma(-q0, u03, q3);
                        }
                    }
                }

                // Panel column 1 (k1)
                let (bv1, bi1, d1) =
                    lu_warp_argmax_col::<F>(p1, q1, k1, n, tx, valid_b, lane_base, rows_per_lane);
                let piv1 = bi1 as usize;
                let ok1 = bv1 > F::new(0.0_f32);
                let mut inv1 = F::new(0.0_f32);
                if valid_b && tx == 0 {
                    s_piv[k1] = bi1;
                    s_blk_piv[1] = bi1;
                    if ok1 {
                        inv1 = F::new(1.0_f32) / d1;
                    } else if fail_col == 0u32 {
                        fail_col = (k1 + 1) as u32;
                    }
                }
                inv1 = plane_shuffle(inv1, lane_base);
                let (np0, nq0, _) =
                    lu_warp_swap_col::<F>(p0, q0, k1, piv1, tx, lane_base, rows_per_lane);
                let (np1, nq1, _) =
                    lu_warp_swap_col::<F>(p1, q1, k1, piv1, tx, lane_base, rows_per_lane);
                let (np2, nq2, u12) =
                    lu_warp_swap_col::<F>(p2, q2, k1, piv1, tx, lane_base, rows_per_lane);
                let (np3, nq3, u13) =
                    lu_warp_swap_col::<F>(p3, q3, k1, piv1, tx, lane_base, rows_per_lane);
                p0 = np0;
                q0 = nq0;
                p1 = np1;
                q1 = nq1;
                p2 = np2;
                q2 = nq2;
                p3 = np3;
                q3 = nq3;
                if valid_b && ok1 {
                    if tx > k1 && tx < n {
                        p1 = p1 * inv1;
                        p2 = fma(-p1, u12, p2);
                        p3 = fma(-p1, u13, p3);
                    }
                    if comptime!(rows_per_lane == 2) {
                        let r1 = tx + 32usize;
                        if r1 > k1 && r1 < n {
                            q1 = q1 * inv1;
                            q2 = fma(-q1, u12, q2);
                            q3 = fma(-q1, u13, q3);
                        }
                    }
                }

                // Panel column 2 (k2)
                let (bv2, bi2, d2) =
                    lu_warp_argmax_col::<F>(p2, q2, k2, n, tx, valid_b, lane_base, rows_per_lane);
                let piv2 = bi2 as usize;
                let ok2 = bv2 > F::new(0.0_f32);
                let mut inv2 = F::new(0.0_f32);
                if valid_b && tx == 0 {
                    s_piv[k2] = bi2;
                    s_blk_piv[2] = bi2;
                    if ok2 {
                        inv2 = F::new(1.0_f32) / d2;
                    } else if fail_col == 0u32 {
                        fail_col = (k2 + 1) as u32;
                    }
                }
                inv2 = plane_shuffle(inv2, lane_base);
                let (np0, nq0, _) =
                    lu_warp_swap_col::<F>(p0, q0, k2, piv2, tx, lane_base, rows_per_lane);
                let (np1, nq1, _) =
                    lu_warp_swap_col::<F>(p1, q1, k2, piv2, tx, lane_base, rows_per_lane);
                let (np2, nq2, _) =
                    lu_warp_swap_col::<F>(p2, q2, k2, piv2, tx, lane_base, rows_per_lane);
                let (np3, nq3, u23) =
                    lu_warp_swap_col::<F>(p3, q3, k2, piv2, tx, lane_base, rows_per_lane);
                p0 = np0;
                q0 = nq0;
                p1 = np1;
                q1 = nq1;
                p2 = np2;
                q2 = nq2;
                p3 = np3;
                q3 = nq3;
                if valid_b && ok2 {
                    if tx > k2 && tx < n {
                        p2 = p2 * inv2;
                        p3 = fma(-p2, u23, p3);
                    }
                    if comptime!(rows_per_lane == 2) {
                        let r1 = tx + 32usize;
                        if r1 > k2 && r1 < n {
                            q2 = q2 * inv2;
                            q3 = fma(-q2, u23, q3);
                        }
                    }
                }

                // Panel column 3 (k3)
                let (bv3, bi3, d3) =
                    lu_warp_argmax_col::<F>(p3, q3, k3, n, tx, valid_b, lane_base, rows_per_lane);
                let piv3 = bi3 as usize;
                let ok3 = bv3 > F::new(0.0_f32);
                let mut inv3 = F::new(0.0_f32);
                if valid_b && tx == 0 {
                    s_piv[k3] = bi3;
                    s_blk_piv[3] = bi3;
                    if ok3 {
                        inv3 = F::new(1.0_f32) / d3;
                    } else if fail_col == 0u32 {
                        fail_col = (k3 + 1) as u32;
                    }
                }
                inv3 = plane_shuffle(inv3, lane_base);
                let (np0, nq0, _) =
                    lu_warp_swap_col::<F>(p0, q0, k3, piv3, tx, lane_base, rows_per_lane);
                let (np1, nq1, _) =
                    lu_warp_swap_col::<F>(p1, q1, k3, piv3, tx, lane_base, rows_per_lane);
                let (np2, nq2, _) =
                    lu_warp_swap_col::<F>(p2, q2, k3, piv3, tx, lane_base, rows_per_lane);
                let (np3, nq3, _) =
                    lu_warp_swap_col::<F>(p3, q3, k3, piv3, tx, lane_base, rows_per_lane);
                p0 = np0;
                q0 = nq0;
                p1 = np1;
                q1 = nq1;
                p2 = np2;
                q2 = nq2;
                p3 = np3;
                q3 = nq3;
                if valid_b && ok3 {
                    if tx > k3 && tx < n {
                        p3 = p3 * inv3;
                    }
                    if comptime!(rows_per_lane == 2) {
                        let r1 = tx + 32usize;
                        if r1 > k3 && r1 < n {
                            q3 = q3 * inv3;
                        }
                    }
                }

                // Store factored 4-column panel back to SMEM.
                if valid_b && tx < n {
                    s_a[k0 * sm_stride + tx] = p0;
                    s_a[k1 * sm_stride + tx] = p1;
                    s_a[k2 * sm_stride + tx] = p2;
                    s_a[k3 * sm_stride + tx] = p3;
                }
                if comptime!(rows_per_lane == 2) {
                    let r1 = tx + 32usize;
                    if valid_b && r1 < n {
                        s_a[k0 * sm_stride + r1] = q0;
                        s_a[k1 * sm_stride + r1] = q1;
                        s_a[k2 * sm_stride + r1] = q2;
                        s_a[k3 * sm_stride + r1] = q3;
                    }
                }
            }
            sync_cube(); // Barrier #1: panel + s_blk_piv ready

            // Step 2a: Apply 4 sequential row swaps to all non-panel columns + 4x4 forward TRSM.
            let k_next = k0 + 4usize;
            if valid_b && tid < n && (tid < k0 || tid >= k_next) {
                let col_off = tid * sm_stride;
                let piv0 = s_blk_piv[0] as usize;
                let piv1 = s_blk_piv[1] as usize;
                let piv2 = s_blk_piv[2] as usize;
                let piv3 = s_blk_piv[3] as usize;
                if piv0 != k0 {
                    let t = s_a[col_off + k0];
                    let v = s_a[col_off + piv0];
                    s_a[col_off + k0] = v;
                    s_a[col_off + piv0] = t;
                }
                if piv1 != k1 {
                    let t = s_a[col_off + k1];
                    let v = s_a[col_off + piv1];
                    s_a[col_off + k1] = v;
                    s_a[col_off + piv1] = t;
                }
                if piv2 != k2 {
                    let t = s_a[col_off + k2];
                    let v = s_a[col_off + piv2];
                    s_a[col_off + k2] = v;
                    s_a[col_off + piv2] = t;
                }
                if piv3 != k3 {
                    let t = s_a[col_off + k3];
                    let v = s_a[col_off + piv3];
                    s_a[col_off + k3] = v;
                    s_a[col_off + piv3] = t;
                }
                if tid >= k_next {
                    let u0 = s_a[col_off + k0];
                    let mut u1 = s_a[col_off + k1];
                    let mut u2 = s_a[col_off + k2];
                    let mut u3 = s_a[col_off + k3];
                    u1 = fma(-s_a[k0 * sm_stride + k1], u0, u1);
                    u2 = fma(-s_a[k0 * sm_stride + k2], u0, u2);
                    u3 = fma(-s_a[k0 * sm_stride + k3], u0, u3);
                    u2 = fma(-s_a[k1 * sm_stride + k2], u1, u2);
                    u3 = fma(-s_a[k1 * sm_stride + k3], u1, u3);
                    u3 = fma(-s_a[k2 * sm_stride + k3], u2, u3);
                    s_a[col_off + k1] = u1;
                    s_a[col_off + k2] = u2;
                    s_a[col_off + k3] = u3;
                }
            }
            sync_cube(); // Barrier #2: swaps & U_panel ready

            // Step 2b: Parallel rank-4 GEMM trailing Schur update across all col_workers warps.
            if k_next < n {
                if valid_b {
                    let active0 = tx >= k_next && tx < n;
                    let mut l0_0 = F::new(0.0_f32);
                    let mut l0_1 = F::new(0.0_f32);
                    let mut l0_2 = F::new(0.0_f32);
                    let mut l0_3 = F::new(0.0_f32);
                    if active0 {
                        l0_0 = s_a[k0 * sm_stride + tx];
                        l0_1 = s_a[k1 * sm_stride + tx];
                        l0_2 = s_a[k2 * sm_stride + tx];
                        l0_3 = s_a[k3 * sm_stride + tx];
                    }
                    if comptime!(rows_per_lane == 2) {
                        let r1 = tx + 32usize;
                        let active1 = r1 >= k_next && r1 < n;
                        let mut l1_0 = F::new(0.0_f32);
                        let mut l1_1 = F::new(0.0_f32);
                        let mut l1_2 = F::new(0.0_f32);
                        let mut l1_3 = F::new(0.0_f32);
                        if active1 {
                            l1_0 = s_a[k0 * sm_stride + r1];
                            l1_1 = s_a[k1 * sm_stride + r1];
                            l1_2 = s_a[k2 * sm_stride + r1];
                            l1_3 = s_a[k3 * sm_stride + r1];
                        }
                        if active0 || active1 {
                            let mut c = k_next + ty;
                            while c < n {
                                let c_off = c * sm_stride;
                                let u0 = s_a[c_off + k0];
                                let u1 = s_a[c_off + k1];
                                let u2 = s_a[c_off + k2];
                                let u3 = s_a[c_off + k3];
                                if active0 {
                                    let mut a0 = s_a[c_off + tx];
                                    a0 = fma(-l0_0, u0, a0);
                                    a0 = fma(-l0_1, u1, a0);
                                    a0 = fma(-l0_2, u2, a0);
                                    a0 = fma(-l0_3, u3, a0);
                                    s_a[c_off + tx] = a0;
                                }
                                if active1 {
                                    let mut a1 = s_a[c_off + r1];
                                    a1 = fma(-l1_0, u0, a1);
                                    a1 = fma(-l1_1, u1, a1);
                                    a1 = fma(-l1_2, u2, a1);
                                    a1 = fma(-l1_3, u3, a1);
                                    s_a[c_off + r1] = a1;
                                }
                                c += col_workers;
                            }
                        }
                    } else if active0 {
                        let mut c = k_next + ty;
                        while c < n {
                            let c_off = c * sm_stride;
                            let u0 = s_a[c_off + k0];
                            let u1 = s_a[c_off + k1];
                            let u2 = s_a[c_off + k2];
                            let u3 = s_a[c_off + k3];
                            let mut a0 = s_a[c_off + tx];
                            a0 = fma(-l0_0, u0, a0);
                            a0 = fma(-l0_1, u1, a0);
                            a0 = fma(-l0_2, u2, a0);
                            a0 = fma(-l0_3, u3, a0);
                            s_a[c_off + tx] = a0;
                            c += col_workers;
                        }
                    }
                }
                sync_cube(); // Barrier #3: trailing update visible for next panel
            }

            k += 4usize;
        }
    }

    // Remainder loop (n % 4 columns for plane path, or full 0..n portable SMEM path).
    while k < n {
        if comptime!(use_plane) {
            if ty == 0 {
                let lane_base = UNIT_POS_PLANE - (tx as u32);
                let mut v0 = F::new(0.0_f32);
                let mut v1 = F::new(0.0_f32);
                if valid_b && tx < n {
                    v0 = s_a[k * sm_stride + tx];
                }
                if comptime!(rows_per_lane == 2) {
                    let r1 = tx + 32usize;
                    if valid_b && r1 < n {
                        v1 = s_a[k * sm_stride + r1];
                    }
                }
                let (best_v, best_i, diag) =
                    lu_warp_argmax_col::<F>(v0, v1, k, n, tx, valid_b, lane_base, rows_per_lane);
                let a_kk_old = lu_warp_read_row::<F>(v0, v1, k, lane_base, rows_per_lane);
                let is_ok = best_v > F::new(0.0_f32);
                let mut inv_d = F::new(0.0_f32);
                if valid_b && tx == 0 {
                    s_piv[k] = best_i;
                    if is_ok {
                        inv_d = F::new(1.0_f32) / diag;
                        s_ok[0] = 1u32;
                    } else {
                        if fail_col == 0u32 {
                            fail_col = (k + 1) as u32;
                        }
                        s_ok[0] = 0u32;
                    }
                }
                inv_d = plane_shuffle(inv_d, lane_base);

                let piv = best_i as usize;
                if valid_b {
                    if piv != k {
                        if tx < n && tx != k {
                            let tmp = s_a[tx * sm_stride + k];
                            let vp = s_a[tx * sm_stride + piv];
                            s_a[tx * sm_stride + k] = vp;
                            s_a[tx * sm_stride + piv] = tmp;
                        }
                        if comptime!(rows_per_lane == 2) {
                            let c1 = tx + 32usize;
                            if c1 < n && c1 != k {
                                let tmp = s_a[c1 * sm_stride + k];
                                let vp = s_a[c1 * sm_stride + piv];
                                s_a[c1 * sm_stride + k] = vp;
                                s_a[c1 * sm_stride + piv] = tmp;
                            }
                        }
                    }
                    if is_ok {
                        if tx == k {
                            s_a[k * sm_stride + k] = diag;
                        } else if tx > k && tx < n {
                            let a_ik = if tx == piv { a_kk_old } else { v0 };
                            s_a[k * sm_stride + tx] = a_ik * inv_d;
                        }
                        if comptime!(rows_per_lane == 2) {
                            let r1 = tx + 32usize;
                            if r1 == k {
                                s_a[k * sm_stride + k] = diag;
                            } else if r1 > k && r1 < n {
                                let a_ik = if r1 == piv { a_kk_old } else { v1 };
                                s_a[k * sm_stride + r1] = a_ik * inv_d;
                            }
                        }
                    }
                }
            }
            sync_cube();
        } else {
            // Portable SMEM tree reduction + swap + L scale on ty == 0 (no subgroup ops required).
            if ty == 0 {
                let mut best_v = F::new(-1.0_f32);
                let mut best_i = tx as u32;
                let mut best_raw = F::new(0.0_f32);
                if valid_b && tx >= k && tx < n {
                    let v0 = s_a[k * sm_stride + tx];
                    best_v = F::abs(v0);
                    best_i = tx as u32;
                    best_raw = v0;
                }
                if comptime!(rows_per_lane == 2) {
                    let r1 = tx + 32usize;
                    if valid_b && r1 >= k && r1 < n {
                        let v1 = s_a[k * sm_stride + r1];
                        let av1 = F::abs(v1);
                        if av1 > best_v {
                            best_v = av1;
                            best_i = r1 as u32;
                            best_raw = v1;
                        }
                    }
                }
                s_red_v[tx] = best_v;
                s_red_i[tx] = best_i;
                s_red_raw[tx] = best_raw;
            }
            sync_cube();

            let mut step = 16usize;
            while step > 0 {
                if ty == 0 && tx < step {
                    let vo = s_red_v[tx + step];
                    let io = s_red_i[tx + step];
                    let vs = s_red_v[tx];
                    let is = s_red_i[tx];
                    if vo > vs || (vo == vs && io < is) {
                        s_red_v[tx] = vo;
                        s_red_i[tx] = io;
                        let ro = s_red_raw[tx + step];
                        s_red_raw[tx] = ro;
                    }
                }
                sync_cube();
                step /= 2;
            }

            if valid_b && ty == 0 && tx == 0 {
                let bv = s_red_v[0];
                let bi = s_red_i[0];
                s_piv[k] = bi;
                if bv > F::new(0.0_f32) {
                    s_inv[0] = F::new(1.0_f32) / s_red_raw[0];
                    s_ok[0] = 1u32;
                } else {
                    if fail_col == 0u32 {
                        fail_col = (k + 1) as u32;
                    }
                    s_inv[0] = F::new(0.0_f32);
                    s_ok[0] = 0u32;
                }
            }
            sync_cube();

            let piv = s_red_i[0] as usize;
            if valid_b && ty == 0 && piv != k {
                if tx < n {
                    let tmp = s_a[tx * sm_stride + k];
                    let vp = s_a[tx * sm_stride + piv];
                    s_a[tx * sm_stride + k] = vp;
                    s_a[tx * sm_stride + piv] = tmp;
                }
                if comptime!(rows_per_lane == 2) {
                    let c1 = tx + 32usize;
                    if c1 < n {
                        let tmp = s_a[c1 * sm_stride + k];
                        let vp = s_a[c1 * sm_stride + piv];
                        s_a[c1 * sm_stride + k] = vp;
                        s_a[c1 * sm_stride + piv] = tmp;
                    }
                }
            }
            sync_cube();

            if valid_b && ty == 0 && s_ok[0] != 0u32 {
                let inv_d = s_inv[0];
                if tx > k && tx < n {
                    s_a[k * sm_stride + tx] = s_a[k * sm_stride + tx] * inv_d;
                }
                if comptime!(rows_per_lane == 2) {
                    let r1 = tx + 32usize;
                    if r1 > k && r1 < n {
                        s_a[k * sm_stride + r1] = s_a[k * sm_stride + r1] * inv_d;
                    }
                }
            }
            sync_cube();
        }

        if valid_b && s_ok[0] != 0u32 {
            let active0 = tx > k && tx < n;
            let mut l0 = F::new(0.0_f32);
            if active0 {
                l0 = s_a[k * sm_stride + tx];
            }
            if comptime!(rows_per_lane == 2) {
                let r1 = tx + 32usize;
                let active1 = r1 > k && r1 < n;
                let mut l1 = F::new(0.0_f32);
                if active1 {
                    l1 = s_a[k * sm_stride + r1];
                }
                if active0 || active1 {
                    let mut c = k + 1 + ty;
                    while c < n {
                        let u_kc = s_a[c * sm_stride + k];
                        if active0 {
                            let cur0 = s_a[c * sm_stride + tx];
                            s_a[c * sm_stride + tx] = fma(-l0, u_kc, cur0);
                        }
                        if active1 {
                            let cur1 = s_a[c * sm_stride + r1];
                            s_a[c * sm_stride + r1] = fma(-l1, u_kc, cur1);
                        }
                        c += col_workers;
                    }
                }
            } else if active0 {
                let mut c = k + 1 + ty;
                while c < n {
                    let u_kc = s_a[c * sm_stride + k];
                    let cur0 = s_a[c * sm_stride + tx];
                    s_a[c * sm_stride + tx] = fma(-l0, u_kc, cur0);
                    c += col_workers;
                }
            }
        }
        sync_cube();
        k += 1;
    }

    // Parallel coalesced store of LU factor, pivots, and status back to global memory.
    if valid_b {
        if ty == 0 {
            if tx < n {
                pivots[b * n + tx] = s_piv[tx];
            }
            if comptime!(rows_per_lane == 2) {
                let r1 = tx + 32usize;
                if r1 < n {
                    pivots[b * n + r1] = s_piv[r1];
                }
            }
        }
        let mut c = ty;
        while c < n {
            if tx < n {
                a[a_base + tx + c * lda] = s_a[c * sm_stride + tx];
            }
            if comptime!(rows_per_lane == 2) {
                let r1 = tx + 32usize;
                if r1 < n {
                    a[a_base + r1 + c * lda] = s_a[c * sm_stride + r1];
                }
            }
            c += col_workers;
        }
    }
    if valid_b && tx == 0 && ty == 0 {
        info[b] = fail_col;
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
    // Every `getrf` kernel branch unconditionally writes all `batch * n` pivot entries and all
    // `batch` status entries, so uninitialized buffers avoid two redundant zero-fill launches.
    let pivots = DeviceVec::<u32>::uninit(client, batch * n);
    let info = DeviceVec::<u32>::uninit(client, batch);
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

    let plane_dim = plane_reduction_dim(client);
    let max_smem = client.properties().hardware.max_shared_memory_size;
    if n <= 16 {
        let (tile, m_per_cta) = if n <= 8 {
            (8usize, 8usize)
        } else if size_of::<F>() <= 4 || max_smem >= 12 * 1024 {
            (16usize, 4usize)
        } else {
            (16usize, 2usize)
        };
        let use_plane = plane_dim.is_some_and(|p| p >= tile as u32);
        let num_blocks = batch.div_ceil(m_per_cta);
        let (cc, gx) = grid_2d_blocks(num_blocks);
        unsafe {
            getrf_batched_smem_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_1d((tile * m_per_cta) as u32),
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
                use_plane,
            );
        }
    } else if n <= 64 {
        let tile = if n <= 32 { 32usize } else { 64usize };
        let rows_per_lane = tile / 32usize;
        let use_plane = plane_dim.is_some_and(|p| p >= 32);
        let red_len = if use_plane { 1usize } else { 32usize };
        let smem_need = tile * (tile + 1) * size_of::<F>()
            + (tile + 5) * size_of::<u32>()
            + size_of::<F>()
            + red_len * (2 * size_of::<F>() + size_of::<u32>())
            + 512;
        if max_smem >= smem_need {
            let col_workers = if tile == 64 { 8usize } else { 4usize };
            let (cc, gx) = grid_2d_blocks(batch);
            unsafe {
                getrf_batched_smem_wide_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    CubeDim::new_1d((32 * col_workers) as u32),
                    a.as_array_arg(),
                    pivots.as_array_arg(),
                    info.as_array_arg(),
                    n as u32,
                    a.ld() as u32,
                    a.stride() as u32,
                    batch as u32,
                    gx,
                    tile,
                    rows_per_lane,
                    col_workers,
                    use_plane,
                );
            }
        } else {
            let block_size = 64usize;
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
    } else {
        let block_size = if n <= 128 { 128usize } else { 256usize };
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

/// Sub-warp parallel-row batched LU solve (`n <= 64`, `rows_per_lane` in `{1, 2}`) using
/// register-resident RHS strips (`col_tile` in `{1, 4}`), coalesced column loads of `LU`,
/// and zero-barrier `plane_shuffle` / `plane_shuffle_xor` triangular solves.
///
/// Works on both 32-lane warps (CUDA, Metal, NVIDIA Vulkan) and 64-lane wavefronts (AMD HIP)
/// via `lane_base = UNIT_POS_PLANE - tx`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn getrs_batched_warp_kernel<F: Float>(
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
    #[comptime] rows_per_lane: usize,
    #[comptime] col_tile: usize,
    #[comptime] m_per_cta: usize,
) {
    let tid = UNIT_POS_X as usize;
    let tx = tid % tile;
    let ty = tid / tile;
    let lane_base = UNIT_POS_PLANE - (tx as u32);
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

    let r0 = tx;
    let r1 = tx + tile;
    let max_n = comptime!(tile * rows_per_lane);
    let sm_n = comptime!(tile * rows_per_lane + 1);
    let mut s_b =
        Shared::<[F]>::new_slice(comptime!(m_per_cta * col_tile * (tile * rows_per_lane + 1)));
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(m_per_cta * tile * rows_per_lane));
    let b_off = ty * col_tile * sm_n;
    let piv_off = ty * max_n;

    // Load pivots into SMEM and precompute diagonal reciprocals in registers.
    let mut inv_d0 = F::new(0.0_f32);
    let mut inv_d1 = F::new(0.0_f32);
    if valid_b && r0 < n {
        s_piv[piv_off + r0] = pivots[batch_id * n + r0];
        inv_d0 = F::new(1.0_f32) / lu[lu_base + r0 + r0 * ldlu];
    }
    if comptime!(rows_per_lane == 2) {
        if valid_b && r1 < n {
            s_piv[piv_off + r1] = pivots[batch_id * n + r1];
            inv_d1 = F::new(1.0_f32) / lu[lu_base + r1 + r1 * ldlu];
        }
    }

    let k_lim = if n < tile { n } else { tile };

    let mut c0 = 0usize;
    while c0 < nrhs {
        let mut w = nrhs - c0;
        if w > col_tile {
            w = col_tile;
        }

        let mut y0_0 = F::new(0.0_f32);
        let mut y0_1 = F::new(0.0_f32);
        let mut y0_2 = F::new(0.0_f32);
        let mut y0_3 = F::new(0.0_f32);
        let mut y1_0 = F::new(0.0_f32);
        let mut y1_1 = F::new(0.0_f32);
        let mut y1_2 = F::new(0.0_f32);
        let mut y1_3 = F::new(0.0_f32);

        if comptime!(!is_trans) {
            // Coalesced load of RHS strip into SMEM for P * B row permutation.
            if valid_b && r0 < n {
                let mut lc = 0usize;
                while lc < w {
                    s_b[b_off + lc * sm_n + r0] = b[b_base + r0 + (c0 + lc) * ldb];
                    lc += 1;
                }
            }
            if comptime!(rows_per_lane == 2) {
                if valid_b && r1 < n {
                    let mut lc = 0usize;
                    while lc < w {
                        s_b[b_off + lc * sm_n + r1] = b[b_base + r1 + (c0 + lc) * ldb];
                        lc += 1;
                    }
                }
            }
            sync_plane();

            // Parallel across columns 0..w: apply forward row swaps P * B in SMEM.
            if valid_b && tx < w {
                let col_off = b_off + tx * sm_n;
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
            }
            sync_plane();

            // Load permuted rows into registers.
            if valid_b && r0 < n {
                y0_0 = s_b[b_off + r0];
                if comptime!(col_tile == 4) {
                    if w > 1 {
                        y0_1 = s_b[b_off + sm_n + r0];
                    }
                    if w > 2 {
                        y0_2 = s_b[b_off + 2 * sm_n + r0];
                    }
                    if w > 3 {
                        y0_3 = s_b[b_off + 3 * sm_n + r0];
                    }
                }
            }
            if comptime!(rows_per_lane == 2) {
                if valid_b && r1 < n {
                    y1_0 = s_b[b_off + r1];
                    if comptime!(col_tile == 4) {
                        if w > 1 {
                            y1_1 = s_b[b_off + sm_n + r1];
                        }
                        if w > 2 {
                            y1_2 = s_b[b_off + 2 * sm_n + r1];
                        }
                        if w > 3 {
                            y1_3 = s_b[b_off + 3 * sm_n + r1];
                        }
                    }
                }
            }

            // Forward unit-lower solve L * y = P * b (zero barriers).
            let mut k = 0usize;
            while k < k_lim {
                let src_lane = lane_base + (k as u32);
                let yk0 = plane_shuffle(y0_0, src_lane);
                let yk1 = if comptime!(col_tile == 4) {
                    plane_shuffle(y0_1, src_lane)
                } else {
                    F::new(0.0_f32)
                };
                let yk2 = if comptime!(col_tile == 4) {
                    plane_shuffle(y0_2, src_lane)
                } else {
                    F::new(0.0_f32)
                };
                let yk3 = if comptime!(col_tile == 4) {
                    plane_shuffle(y0_3, src_lane)
                } else {
                    F::new(0.0_f32)
                };
                if valid_b && r0 > k && r0 < n {
                    let l0 = lu[lu_base + r0 + k * ldlu];
                    y0_0 = fma(-l0, yk0, y0_0);
                    if comptime!(col_tile == 4) {
                        y0_1 = fma(-l0, yk1, y0_1);
                        y0_2 = fma(-l0, yk2, y0_2);
                        y0_3 = fma(-l0, yk3, y0_3);
                    }
                }
                if comptime!(rows_per_lane == 2) {
                    if valid_b && r1 < n {
                        let l1 = lu[lu_base + r1 + k * ldlu];
                        y1_0 = fma(-l1, yk0, y1_0);
                        if comptime!(col_tile == 4) {
                            y1_1 = fma(-l1, yk1, y1_1);
                            y1_2 = fma(-l1, yk2, y1_2);
                            y1_3 = fma(-l1, yk3, y1_3);
                        }
                    }
                }
                k += 1;
            }
            if comptime!(rows_per_lane == 2) {
                let mut k_hi = 0usize;
                while tile + k_hi < n {
                    let k = tile + k_hi;
                    let src_lane = lane_base + (k_hi as u32);
                    let yk0 = plane_shuffle(y1_0, src_lane);
                    let yk1 = if comptime!(col_tile == 4) {
                        plane_shuffle(y1_1, src_lane)
                    } else {
                        F::new(0.0_f32)
                    };
                    let yk2 = if comptime!(col_tile == 4) {
                        plane_shuffle(y1_2, src_lane)
                    } else {
                        F::new(0.0_f32)
                    };
                    let yk3 = if comptime!(col_tile == 4) {
                        plane_shuffle(y1_3, src_lane)
                    } else {
                        F::new(0.0_f32)
                    };
                    if valid_b && r1 > k && r1 < n {
                        let l1 = lu[lu_base + r1 + k * ldlu];
                        y1_0 = fma(-l1, yk0, y1_0);
                        if comptime!(col_tile == 4) {
                            y1_1 = fma(-l1, yk1, y1_1);
                            y1_2 = fma(-l1, yk2, y1_2);
                            y1_3 = fma(-l1, yk3, y1_3);
                        }
                    }
                    k_hi += 1;
                }
            }

            // Backward non-unit upper solve U * x = y (zero barriers).
            if comptime!(rows_per_lane == 2) {
                let mut k = n;
                while k > tile {
                    k -= 1;
                    if r1 == k {
                        y1_0 *= inv_d1;
                        if comptime!(col_tile == 4) {
                            y1_1 *= inv_d1;
                            y1_2 *= inv_d1;
                            y1_3 *= inv_d1;
                        }
                    }
                    let src_lane = lane_base + ((k - tile) as u32);
                    let xk0 = plane_shuffle(y1_0, src_lane);
                    let xk1 = if comptime!(col_tile == 4) {
                        plane_shuffle(y1_1, src_lane)
                    } else {
                        F::new(0.0_f32)
                    };
                    let xk2 = if comptime!(col_tile == 4) {
                        plane_shuffle(y1_2, src_lane)
                    } else {
                        F::new(0.0_f32)
                    };
                    let xk3 = if comptime!(col_tile == 4) {
                        plane_shuffle(y1_3, src_lane)
                    } else {
                        F::new(0.0_f32)
                    };
                    if valid_b && r0 < n {
                        let u0 = lu[lu_base + r0 + k * ldlu];
                        y0_0 = fma(-u0, xk0, y0_0);
                        if comptime!(col_tile == 4) {
                            y0_1 = fma(-u0, xk1, y0_1);
                            y0_2 = fma(-u0, xk2, y0_2);
                            y0_3 = fma(-u0, xk3, y0_3);
                        }
                    }
                    if valid_b && r1 < k {
                        let u1 = lu[lu_base + r1 + k * ldlu];
                        y1_0 = fma(-u1, xk0, y1_0);
                        if comptime!(col_tile == 4) {
                            y1_1 = fma(-u1, xk1, y1_1);
                            y1_2 = fma(-u1, xk2, y1_2);
                            y1_3 = fma(-u1, xk3, y1_3);
                        }
                    }
                }
            }
            let mut k = k_lim;
            while k > 0 {
                k -= 1;
                if r0 == k {
                    y0_0 *= inv_d0;
                    if comptime!(col_tile == 4) {
                        y0_1 *= inv_d0;
                        y0_2 *= inv_d0;
                        y0_3 *= inv_d0;
                    }
                }
                let src_lane = lane_base + (k as u32);
                let xk0 = plane_shuffle(y0_0, src_lane);
                let xk1 = if comptime!(col_tile == 4) {
                    plane_shuffle(y0_1, src_lane)
                } else {
                    F::new(0.0_f32)
                };
                let xk2 = if comptime!(col_tile == 4) {
                    plane_shuffle(y0_2, src_lane)
                } else {
                    F::new(0.0_f32)
                };
                let xk3 = if comptime!(col_tile == 4) {
                    plane_shuffle(y0_3, src_lane)
                } else {
                    F::new(0.0_f32)
                };
                if valid_b && r0 < k {
                    let u0 = lu[lu_base + r0 + k * ldlu];
                    y0_0 = fma(-u0, xk0, y0_0);
                    if comptime!(col_tile == 4) {
                        y0_1 = fma(-u0, xk1, y0_1);
                        y0_2 = fma(-u0, xk2, y0_2);
                        y0_3 = fma(-u0, xk3, y0_3);
                    }
                }
            }

            // Direct coalesced store from registers to global B.
            if valid_b && r0 < n {
                b[b_base + r0 + c0 * ldb] = y0_0;
                if comptime!(col_tile == 4) {
                    if w > 1 {
                        b[b_base + r0 + (c0 + 1) * ldb] = y0_1;
                    }
                    if w > 2 {
                        b[b_base + r0 + (c0 + 2) * ldb] = y0_2;
                    }
                    if w > 3 {
                        b[b_base + r0 + (c0 + 3) * ldb] = y0_3;
                    }
                }
            }
            if comptime!(rows_per_lane == 2) {
                if valid_b && r1 < n {
                    b[b_base + r1 + c0 * ldb] = y1_0;
                    if comptime!(col_tile == 4) {
                        if w > 1 {
                            b[b_base + r1 + (c0 + 1) * ldb] = y1_1;
                        }
                        if w > 2 {
                            b[b_base + r1 + (c0 + 2) * ldb] = y1_2;
                        }
                        if w > 3 {
                            b[b_base + r1 + (c0 + 3) * ldb] = y1_3;
                        }
                    }
                }
            }
        } else {
            // Transpose::Trans: U^T y = b -> L^T z = y -> x = P^T z.
            if valid_b && r0 < n {
                y0_0 = b[b_base + r0 + c0 * ldb];
                if comptime!(col_tile == 4) {
                    if w > 1 {
                        y0_1 = b[b_base + r0 + (c0 + 1) * ldb];
                    }
                    if w > 2 {
                        y0_2 = b[b_base + r0 + (c0 + 2) * ldb];
                    }
                    if w > 3 {
                        y0_3 = b[b_base + r0 + (c0 + 3) * ldb];
                    }
                }
            }
            if comptime!(rows_per_lane == 2) {
                if valid_b && r1 < n {
                    y1_0 = b[b_base + r1 + c0 * ldb];
                    if comptime!(col_tile == 4) {
                        if w > 1 {
                            y1_1 = b[b_base + r1 + (c0 + 1) * ldb];
                        }
                        if w > 2 {
                            y1_2 = b[b_base + r1 + (c0 + 2) * ldb];
                        }
                        if w > 3 {
                            y1_3 = b[b_base + r1 + (c0 + 3) * ldb];
                        }
                    }
                }
            }

            // Forward non-unit U^T * y = b (coalesced column loads of U, butterfly dot reduction).
            let mut i = 0usize;
            while i < n {
                let mut s0 = F::new(0.0_f32);
                let mut s1 = F::new(0.0_f32);
                let mut s2 = F::new(0.0_f32);
                let mut s3 = F::new(0.0_f32);
                if valid_b && r0 < i {
                    let u0 = lu[lu_base + r0 + i * ldlu];
                    s0 = fma(u0, y0_0, s0);
                    if comptime!(col_tile == 4) {
                        s1 = fma(u0, y0_1, s1);
                        s2 = fma(u0, y0_2, s2);
                        s3 = fma(u0, y0_3, s3);
                    }
                }
                if comptime!(rows_per_lane == 2) {
                    if valid_b && r1 < i {
                        let u1 = lu[lu_base + r1 + i * ldlu];
                        s0 = fma(u1, y1_0, s0);
                        if comptime!(col_tile == 4) {
                            s1 = fma(u1, y1_1, s1);
                            s2 = fma(u1, y1_2, s2);
                            s3 = fma(u1, y1_3, s3);
                        }
                    }
                }
                if comptime!(tile >= 32) {
                    s0 += plane_shuffle_xor(s0, 16u32);
                    if comptime!(col_tile == 4) {
                        s1 += plane_shuffle_xor(s1, 16u32);
                        s2 += plane_shuffle_xor(s2, 16u32);
                        s3 += plane_shuffle_xor(s3, 16u32);
                    }
                }
                if comptime!(tile >= 16) {
                    s0 += plane_shuffle_xor(s0, 8u32);
                    if comptime!(col_tile == 4) {
                        s1 += plane_shuffle_xor(s1, 8u32);
                        s2 += plane_shuffle_xor(s2, 8u32);
                        s3 += plane_shuffle_xor(s3, 8u32);
                    }
                }
                s0 += plane_shuffle_xor(s0, 4u32);
                s0 += plane_shuffle_xor(s0, 2u32);
                s0 += plane_shuffle_xor(s0, 1u32);
                if comptime!(col_tile == 4) {
                    s1 += plane_shuffle_xor(s1, 4u32);
                    s1 += plane_shuffle_xor(s1, 2u32);
                    s1 += plane_shuffle_xor(s1, 1u32);
                    s2 += plane_shuffle_xor(s2, 4u32);
                    s2 += plane_shuffle_xor(s2, 2u32);
                    s2 += plane_shuffle_xor(s2, 1u32);
                    s3 += plane_shuffle_xor(s3, 4u32);
                    s3 += plane_shuffle_xor(s3, 2u32);
                    s3 += plane_shuffle_xor(s3, 1u32);
                }
                if r0 == i {
                    y0_0 = (y0_0 - s0) * inv_d0;
                    if comptime!(col_tile == 4) {
                        y0_1 = (y0_1 - s1) * inv_d0;
                        y0_2 = (y0_2 - s2) * inv_d0;
                        y0_3 = (y0_3 - s3) * inv_d0;
                    }
                }
                if comptime!(rows_per_lane == 2) {
                    if r1 == i {
                        y1_0 = (y1_0 - s0) * inv_d1;
                        if comptime!(col_tile == 4) {
                            y1_1 = (y1_1 - s1) * inv_d1;
                            y1_2 = (y1_2 - s2) * inv_d1;
                            y1_3 = (y1_3 - s3) * inv_d1;
                        }
                    }
                }
                i += 1;
            }

            // Backward unit L^T * z = y (coalesced column loads of L, butterfly dot reduction).
            let mut i = n;
            while i > 0 {
                i -= 1;
                let mut s0 = F::new(0.0_f32);
                let mut s1 = F::new(0.0_f32);
                let mut s2 = F::new(0.0_f32);
                let mut s3 = F::new(0.0_f32);
                if valid_b && r0 > i && r0 < n {
                    let l0 = lu[lu_base + r0 + i * ldlu];
                    s0 = fma(l0, y0_0, s0);
                    if comptime!(col_tile == 4) {
                        s1 = fma(l0, y0_1, s1);
                        s2 = fma(l0, y0_2, s2);
                        s3 = fma(l0, y0_3, s3);
                    }
                }
                if comptime!(rows_per_lane == 2) {
                    if valid_b && r1 > i && r1 < n {
                        let l1 = lu[lu_base + r1 + i * ldlu];
                        s0 = fma(l1, y1_0, s0);
                        if comptime!(col_tile == 4) {
                            s1 = fma(l1, y1_1, s1);
                            s2 = fma(l1, y1_2, s2);
                            s3 = fma(l1, y1_3, s3);
                        }
                    }
                }
                if comptime!(tile >= 32) {
                    s0 += plane_shuffle_xor(s0, 16u32);
                    if comptime!(col_tile == 4) {
                        s1 += plane_shuffle_xor(s1, 16u32);
                        s2 += plane_shuffle_xor(s2, 16u32);
                        s3 += plane_shuffle_xor(s3, 16u32);
                    }
                }
                if comptime!(tile >= 16) {
                    s0 += plane_shuffle_xor(s0, 8u32);
                    if comptime!(col_tile == 4) {
                        s1 += plane_shuffle_xor(s1, 8u32);
                        s2 += plane_shuffle_xor(s2, 8u32);
                        s3 += plane_shuffle_xor(s3, 8u32);
                    }
                }
                s0 += plane_shuffle_xor(s0, 4u32);
                s0 += plane_shuffle_xor(s0, 2u32);
                s0 += plane_shuffle_xor(s0, 1u32);
                if comptime!(col_tile == 4) {
                    s1 += plane_shuffle_xor(s1, 4u32);
                    s1 += plane_shuffle_xor(s1, 2u32);
                    s1 += plane_shuffle_xor(s1, 1u32);
                    s2 += plane_shuffle_xor(s2, 4u32);
                    s2 += plane_shuffle_xor(s2, 2u32);
                    s2 += plane_shuffle_xor(s2, 1u32);
                    s3 += plane_shuffle_xor(s3, 4u32);
                    s3 += plane_shuffle_xor(s3, 2u32);
                    s3 += plane_shuffle_xor(s3, 1u32);
                }
                if r0 == i {
                    y0_0 -= s0;
                    if comptime!(col_tile == 4) {
                        y0_1 -= s1;
                        y0_2 -= s2;
                        y0_3 -= s3;
                    }
                }
                if comptime!(rows_per_lane == 2) {
                    if r1 == i {
                        y1_0 -= s0;
                        if comptime!(col_tile == 4) {
                            y1_1 -= s1;
                            y1_2 -= s2;
                            y1_3 -= s3;
                        }
                    }
                }
            }

            // Stage z into SMEM, apply reverse swaps P^T * z, and store coalesced to global B.
            if valid_b && r0 < n {
                s_b[b_off + r0] = y0_0;
                if comptime!(col_tile == 4) {
                    if w > 1 {
                        s_b[b_off + sm_n + r0] = y0_1;
                    }
                    if w > 2 {
                        s_b[b_off + 2 * sm_n + r0] = y0_2;
                    }
                    if w > 3 {
                        s_b[b_off + 3 * sm_n + r0] = y0_3;
                    }
                }
            }
            if comptime!(rows_per_lane == 2) {
                if valid_b && r1 < n {
                    s_b[b_off + r1] = y1_0;
                    if comptime!(col_tile == 4) {
                        if w > 1 {
                            s_b[b_off + sm_n + r1] = y1_1;
                        }
                        if w > 2 {
                            s_b[b_off + 2 * sm_n + r1] = y1_2;
                        }
                        if w > 3 {
                            s_b[b_off + 3 * sm_n + r1] = y1_3;
                        }
                    }
                }
            }
            sync_plane();

            if valid_b && tx < w {
                let col_off = b_off + tx * sm_n;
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
            sync_plane();

            if valid_b && r0 < n {
                let mut lc = 0usize;
                while lc < w {
                    b[b_base + r0 + (c0 + lc) * ldb] = s_b[b_off + lc * sm_n + r0];
                    lc += 1;
                }
            }
            if comptime!(rows_per_lane == 2) {
                if valid_b && r1 < n {
                    let mut lc = 0usize;
                    while lc < w {
                        b[b_base + r1 + (c0 + lc) * ldb] = s_b[b_off + lc * sm_n + r1];
                        lc += 1;
                    }
                }
            }
        }

        c0 += col_tile;
        if c0 < nrhs {
            sync_plane();
        }
    }
}

/// Portable cooperative-CTA parallel-row batched LU solve (`32 < n <= 128`, 1 matrix per CTA)
/// using tiny SMEM (`s_b` + `s_piv` + broadcast/reduction scratch <= 6 KB, WGSL-safe) and
/// coalesced column loads of `LU` in a single kernel launch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn getrs_batched_coop_kernel<F: Float>(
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
) {
    let tx = UNIT_POS_X as usize;
    let batch_id = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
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

    let sm_n = comptime!(tile + 1);
    let mut s_b = Shared::<[F]>::new_slice(comptime!(col_tile * (tile + 1)));
    let mut s_piv = Shared::<[u32]>::new_slice(tile);
    let mut s_yk = Shared::<[F]>::new_slice(col_tile);
    let mut s_red = Shared::<[F]>::new_slice(comptime!(if is_trans { tile * col_tile } else { 1 }));

    let mut inv_d = F::new(0.0_f32);
    if valid_b && tx < n {
        s_piv[tx] = pivots[batch_id * n + tx];
        inv_d = F::new(1.0_f32) / lu[lu_base + tx + tx * ldlu];
    }

    let mut c0 = 0usize;
    while c0 < nrhs {
        let mut w = nrhs - c0;
        if w > col_tile {
            w = col_tile;
        }

        let mut y0 = F::new(0.0_f32);
        let mut y1 = F::new(0.0_f32);
        let mut y2 = F::new(0.0_f32);
        let mut y3 = F::new(0.0_f32);

        if comptime!(!is_trans) {
            if valid_b && tx < n {
                let mut lc = 0usize;
                while lc < w {
                    s_b[lc * sm_n + tx] = b[b_base + tx + (c0 + lc) * ldb];
                    lc += 1;
                }
            }
            sync_cube();

            if valid_b && tx < w {
                let col_off = tx * sm_n;
                let mut k = 0usize;
                while k < n {
                    let p = s_piv[k] as usize;
                    if p != k {
                        let tmp = s_b[col_off + k];
                        s_b[col_off + k] = s_b[col_off + p];
                        s_b[col_off + p] = tmp;
                    }
                    k += 1;
                }
            }
            sync_cube();

            if valid_b && tx < n {
                y0 = s_b[tx];
                if comptime!(col_tile == 4) {
                    if w > 1 {
                        y1 = s_b[sm_n + tx];
                    }
                    if w > 2 {
                        y2 = s_b[2 * sm_n + tx];
                    }
                    if w > 3 {
                        y3 = s_b[3 * sm_n + tx];
                    }
                }
            }

            // Forward L * y = P * b.
            let mut k = 0usize;
            while k < n {
                if tx == k {
                    s_yk[0] = y0;
                    if comptime!(col_tile == 4) {
                        s_yk[1] = y1;
                        s_yk[2] = y2;
                        s_yk[3] = y3;
                    }
                }
                sync_cube();
                if valid_b && tx > k && tx < n {
                    let l_ik = lu[lu_base + tx + k * ldlu];
                    y0 = fma(-l_ik, s_yk[0], y0);
                    if comptime!(col_tile == 4) {
                        y1 = fma(-l_ik, s_yk[1], y1);
                        y2 = fma(-l_ik, s_yk[2], y2);
                        y3 = fma(-l_ik, s_yk[3], y3);
                    }
                }
                sync_cube();
                k += 1;
            }

            // Backward U * x = y.
            let mut k = n;
            while k > 0 {
                k -= 1;
                if tx == k {
                    y0 *= inv_d;
                    s_yk[0] = y0;
                    if comptime!(col_tile == 4) {
                        y1 *= inv_d;
                        y2 *= inv_d;
                        y3 *= inv_d;
                        s_yk[1] = y1;
                        s_yk[2] = y2;
                        s_yk[3] = y3;
                    }
                }
                sync_cube();
                if valid_b && tx < k {
                    let u_ik = lu[lu_base + tx + k * ldlu];
                    y0 = fma(-u_ik, s_yk[0], y0);
                    if comptime!(col_tile == 4) {
                        y1 = fma(-u_ik, s_yk[1], y1);
                        y2 = fma(-u_ik, s_yk[2], y2);
                        y3 = fma(-u_ik, s_yk[3], y3);
                    }
                }
                sync_cube();
            }

            if valid_b && tx < n {
                b[b_base + tx + c0 * ldb] = y0;
                if comptime!(col_tile == 4) {
                    if w > 1 {
                        b[b_base + tx + (c0 + 1) * ldb] = y1;
                    }
                    if w > 2 {
                        b[b_base + tx + (c0 + 2) * ldb] = y2;
                    }
                    if w > 3 {
                        b[b_base + tx + (c0 + 3) * ldb] = y3;
                    }
                }
            }
        } else {
            if valid_b && tx < n {
                y0 = b[b_base + tx + c0 * ldb];
                if comptime!(col_tile == 4) {
                    if w > 1 {
                        y1 = b[b_base + tx + (c0 + 1) * ldb];
                    }
                    if w > 2 {
                        y2 = b[b_base + tx + (c0 + 2) * ldb];
                    }
                    if w > 3 {
                        y3 = b[b_base + tx + (c0 + 3) * ldb];
                    }
                }
            }

            // Forward U^T * y = b.
            let mut i = 0usize;
            while i < n {
                let mut p0 = F::new(0.0_f32);
                let mut p1 = F::new(0.0_f32);
                let mut p2 = F::new(0.0_f32);
                let mut p3 = F::new(0.0_f32);
                if valid_b && tx < i {
                    let u_ti = lu[lu_base + tx + i * ldlu];
                    p0 = u_ti * y0;
                    if comptime!(col_tile == 4) {
                        p1 = u_ti * y1;
                        p2 = u_ti * y2;
                        p3 = u_ti * y3;
                    }
                }
                s_red[tx] = p0;
                if comptime!(col_tile == 4) {
                    s_red[tile + tx] = p1;
                    s_red[2 * tile + tx] = p2;
                    s_red[3 * tile + tx] = p3;
                }
                sync_cube();
                let mut stride = (CUBE_DIM_X as usize) / 2;
                while stride > 0 {
                    if tx < stride {
                        let v0 = s_red[tx + stride];
                        s_red[tx] += v0;
                        if comptime!(col_tile == 4) {
                            let v1 = s_red[tile + tx + stride];
                            let v2 = s_red[2 * tile + tx + stride];
                            let v3 = s_red[3 * tile + tx + stride];
                            s_red[tile + tx] += v1;
                            s_red[2 * tile + tx] += v2;
                            s_red[3 * tile + tx] += v3;
                        }
                    }
                    sync_cube();
                    stride /= 2;
                }
                if tx == i {
                    y0 = (y0 - s_red[0]) * inv_d;
                    if comptime!(col_tile == 4) {
                        y1 = (y1 - s_red[tile]) * inv_d;
                        y2 = (y2 - s_red[2 * tile]) * inv_d;
                        y3 = (y3 - s_red[3 * tile]) * inv_d;
                    }
                }
                sync_cube();
                i += 1;
            }

            // Backward L^T * z = y.
            let mut i = n;
            while i > 0 {
                i -= 1;
                let mut p0 = F::new(0.0_f32);
                let mut p1 = F::new(0.0_f32);
                let mut p2 = F::new(0.0_f32);
                let mut p3 = F::new(0.0_f32);
                if valid_b && tx > i && tx < n {
                    let l_ti = lu[lu_base + tx + i * ldlu];
                    p0 = l_ti * y0;
                    if comptime!(col_tile == 4) {
                        p1 = l_ti * y1;
                        p2 = l_ti * y2;
                        p3 = l_ti * y3;
                    }
                }
                s_red[tx] = p0;
                if comptime!(col_tile == 4) {
                    s_red[tile + tx] = p1;
                    s_red[2 * tile + tx] = p2;
                    s_red[3 * tile + tx] = p3;
                }
                sync_cube();
                let mut stride = (CUBE_DIM_X as usize) / 2;
                while stride > 0 {
                    if tx < stride {
                        let v0 = s_red[tx + stride];
                        s_red[tx] += v0;
                        if comptime!(col_tile == 4) {
                            let v1 = s_red[tile + tx + stride];
                            let v2 = s_red[2 * tile + tx + stride];
                            let v3 = s_red[3 * tile + tx + stride];
                            s_red[tile + tx] += v1;
                            s_red[2 * tile + tx] += v2;
                            s_red[3 * tile + tx] += v3;
                        }
                    }
                    sync_cube();
                    stride /= 2;
                }
                if tx == i {
                    y0 -= s_red[0];
                    if comptime!(col_tile == 4) {
                        y1 -= s_red[tile];
                        y2 -= s_red[2 * tile];
                        y3 -= s_red[3 * tile];
                    }
                }
                sync_cube();
            }

            if valid_b && tx < n {
                s_b[tx] = y0;
                if comptime!(col_tile == 4) {
                    if w > 1 {
                        s_b[sm_n + tx] = y1;
                    }
                    if w > 2 {
                        s_b[2 * sm_n + tx] = y2;
                    }
                    if w > 3 {
                        s_b[3 * sm_n + tx] = y3;
                    }
                }
            }
            sync_cube();

            if valid_b && tx < w {
                let col_off = tx * sm_n;
                let mut step = 0usize;
                while step < n {
                    let k = n - 1 - step;
                    let p = s_piv[k] as usize;
                    if p != k {
                        let tmp = s_b[col_off + k];
                        s_b[col_off + k] = s_b[col_off + p];
                        s_b[col_off + p] = tmp;
                    }
                    step += 1;
                }
            }
            sync_cube();

            if valid_b && tx < n {
                let mut lc = 0usize;
                while lc < w {
                    b[b_base + tx + (c0 + lc) * ldb] = s_b[lc * sm_n + tx];
                    lc += 1;
                }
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
    let plane_dim = plane_reduction_dim(client);
    let col_tile_par = if nrhs == 1 { 1usize } else { 4usize };
    let warp_tile = if n <= 8 {
        8usize
    } else if n <= 16 {
        16usize
    } else {
        32usize
    };
    if n <= 64 && plane_dim.is_some_and(|p| p >= warp_tile as u32) {
        let (rows_per_lane, m_per_cta) = if n <= 8 {
            (1usize, 8usize)
        } else if n <= 16 {
            (1usize, 4usize)
        } else if n <= 32 {
            if size_of::<F>() <= 4 {
                (1usize, 4usize)
            } else {
                (1usize, 2usize)
            }
        } else if batch >= 256 {
            (2usize, 2usize)
        } else {
            (2usize, 1usize)
        };
        let num_blocks = batch.div_ceil(m_per_cta);
        let (cc, gx) = grid_2d_blocks(num_blocks);
        unsafe {
            getrs_batched_warp_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_1d((warp_tile * m_per_cta) as u32),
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
                warp_tile,
                rows_per_lane,
                col_tile_par,
                m_per_cta,
            );
        }
    } else if n <= 32 {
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
    } else if n <= 128 {
        let tile = if n <= 64 { 64usize } else { 128usize };
        let (cc, gx) = grid_2d_blocks(batch);
        unsafe {
            getrs_batched_coop_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_1d(tile as u32),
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
                col_tile_par,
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
