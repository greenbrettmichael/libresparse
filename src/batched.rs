//! Strided-batched small/medium dense BLAS & LAPACK operations on GPU.
//!
//! Designed for structured nonlinear least-squares / Bundle Adjustment Schur complements
//! ($3{\times}3$, $6{\times}6$, $9{\times}9$), Block-Jacobi preconditioners, and batched MPC /
//! Riccati recursions (`batch_count` up to hundreds of thousands):
//! - [`BatchedDenseMatrix`] (column-major strided-batched device container)
//! - [`gemm_strided_batched`] ($C_b \leftarrow \alpha \operatorname{op}(A_b) \operatorname{op}(B_b) + \beta C_b$)
//! - [`syrk_strided_batched`] ($C_b \leftarrow \alpha \operatorname{op}(A_b) \operatorname{op}(A_b)^T + \beta C_b$)
//! - [`potrf_strided_batched`] & [`potrf_strided_batched_device_status`] (lower-triangular Cholesky)
//! - [`trsm_strided_batched`] (all 16 `Side × Uplo × Transpose × Diag` modes)
//! - [`potrs_strided_batched`] & [`potrs_vec_strided_batched`] (fused Cholesky solves)
//! - [`getrf_strided_batched`], [`getrf_strided_batched_device_status`], [`getrs_strided_batched`],
//!   & [`getrs_vec_strided_batched`] (partial-pivoting batched LU)
//! - [`geqrf_strided_batched`], [`ormqr_strided_batched`], & [`qr_solve_strided_batched`]
//!   (batched Householder QR and least-squares solves)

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
fn batched_copy_kernel<F: Float, N: Size>(
    src: &Array<Vector<F, N>>,
    dst: &mut Array<Vector<F, N>>,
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

/// Device-resident strided-batched column-major dense matrix collection.
///
/// Batch `b in 0..batch_count` entry `(row, col)` resides at linear offset
/// `b * stride + row + col * ld`.
pub struct BatchedDenseMatrix<R: Runtime, F: Float> {
    pub(crate) handle: Handle,
    batch_count: usize,
    nrows: usize,
    ncols: usize,
    ld: usize,
    stride: usize,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement> BatchedDenseMatrix<R, F> {
    /// Allocate an uninitialized tightly packed (`ld = nrows`, `stride = nrows * ncols`) batch.
    pub fn uninit(
        client: &ComputeClient<R>,
        batch_count: usize,
        nrows: usize,
        ncols: usize,
    ) -> Self {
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

    /// Allocate a zero-initialized tightly packed strided batch on device.
    pub fn zeros(
        client: &ComputeClient<R>,
        batch_count: usize,
        nrows: usize,
        ncols: usize,
    ) -> Self {
        let mat = Self::uninit(client, batch_count, nrows, ncols);
        let total = batch_count * mat.stride;
        if total > 0 {
            let vec_size = best_vector_size::<F>(total);
            let n_vecs = total / vec_size;
            let (cc, cd) = launch_config_1d(n_vecs);
            unsafe {
                batched_fill_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    vec_size,
                    mat.as_array_arg(),
                    F::new(0.0),
                    n_vecs as u32,
                );
            }
        }
        mat
    }

    /// Upload a tightly packed host slice of length `batch_count * nrows * ncols` where each
    /// consecutive `nrows * ncols` block is stored in column-major order.
    pub fn from_col_major(
        client: &ComputeClient<R>,
        batch_count: usize,
        nrows: usize,
        ncols: usize,
        data: &[F],
    ) -> Result<Self> {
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

    /// Wrap an existing device handle with explicit `ld` and `stride`.
    #[allow(dead_code)]
    pub(crate) fn from_raw_parts(
        handle: Handle,
        batch_count: usize,
        nrows: usize,
        ncols: usize,
        ld: usize,
        stride: usize,
    ) -> Self {
        Self {
            handle,
            batch_count,
            nrows,
            ncols,
            ld,
            stride,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn batch_count(&self) -> usize {
        self.batch_count
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    pub fn ld(&self) -> usize {
        self.ld
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub fn total_storage(&self) -> usize {
        self.batch_count * self.stride
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.batch_count == 0 || self.nrows == 0 || self.ncols == 0
    }

    #[inline]
    pub(crate) fn as_array_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), self.total_storage().max(1)) }
    }

    /// Download all batches to host in tightly packed column-major order (`batch_count * nrows * ncols`).
    pub fn to_col_major_vec(&self, client: &ComputeClient<R>) -> Result<Vec<F>> {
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

    /// Allocate a fresh device copy of this batch.
    pub fn clone_device(&self, client: &ComputeClient<R>) -> Self {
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
            let vec_size = best_vector_size::<F>(total);
            let n_vecs = total / vec_size;
            let (cc, cd) = launch_config_1d(n_vecs);
            unsafe {
                batched_copy_kernel::launch_unchecked::<F, R>(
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

    /// Copy elements from `src` into `self` on device (requires matching dimensions & strides).
    pub fn copy_from(&mut self, client: &ComputeClient<R>, src: &Self) -> Result<()> {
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
                batched_copy_kernel::launch_unchecked::<F, R>(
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

/// Device-resident per-batch status buffer returned by [`potrf_strided_batched_device_status`].
pub struct BatchedCholeskyStatus<R: Runtime> {
    pub(crate) handle: Handle,
    batch_count: usize,
    _marker: PhantomData<R>,
}

impl<R: Runtime> BatchedCholeskyStatus<R> {
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.batch_count
    }

    /// Read all per-batch LAPACK `info` codes to host (`0` = SPD, `k > 0` = 1-based non-SPD pivot).
    pub fn to_host(&self, client: &ComputeClient<R>) -> Result<Vec<i32>> {
        if self.batch_count == 0 {
            return Ok(Vec::new());
        }
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        Ok(i32::from_bytes(&bytes)[..self.batch_count].to_vec())
    }

    /// Read all per-batch status codes from device and return
    /// [`LibreSparseError::BatchedNotPositiveDefinite`] for the first failing batch.
    pub fn check(&self, client: &ComputeClient<R>) -> Result<()> {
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
    a: &Array<F>,
    b: &Array<F>,
    c: &mut Array<F>,
    alpha: F,
    beta: F,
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
        let mut acc = F::new(0.0);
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
    a: &Array<F>,
    b: &Array<F>,
    c: &mut Array<F>,
    alpha: F,
    beta: F,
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

    let mut sa = SharedMemory::<F>::new(BATCH_TILE * BATCH_SMEM_STRIDE);
    let mut sb = SharedMemory::<F>::new(BATCH_TILE * BATCH_SMEM_STRIDE);

    let mut acc = F::new(0.0);
    let mut k0 = 0usize;
    while k0 < k {
        let a_col = k0 + ty;
        let mut av = F::new(0.0);
        if row < m && a_col < k {
            av = if comptime!(trans_a) {
                a[a_base + a_col + row * lda]
            } else {
                a[a_base + row + a_col * lda]
            };
        }
        sa[ty * BATCH_SMEM_STRIDE + tx] = av;

        let b_row = k0 + tx;
        let mut bv = F::new(0.0);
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

/// Strided-batched GEMM: for every `b in 0..batch_count`,
/// `C_b <- alpha * op(A_b) * op(B_b) + beta * C_b`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_strided_batched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: F,
    a: &BatchedDenseMatrix<R, F>,
    b: &BatchedDenseMatrix<R, F>,
    beta: F,
    c: &mut BatchedDenseMatrix<R, F>,
) -> Result<()> {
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
            gemm_batched_tiny_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a.as_array_arg(),
                b.as_array_arg(),
                c.as_array_arg(),
                alpha,
                beta,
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
            gemm_batched_tiled_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                CubeDim::new_2d(BATCH_TILE as u32, BATCH_TILE as u32),
                a.as_array_arg(),
                b.as_array_arg(),
                c.as_array_arg(),
                alpha,
                beta,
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
    a: &Array<F>,
    c: &mut Array<F>,
    alpha: F,
    beta: F,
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
            let mut acc = F::new(0.0);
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
    a: &Array<F>,
    c: &mut Array<F>,
    alpha: F,
    beta: F,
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

    let mut sa = SharedMemory::<F>::new(BATCH_TILE * BATCH_SMEM_STRIDE);
    let mut sb = SharedMemory::<F>::new(BATCH_TILE * BATCH_SMEM_STRIDE);

    let mut acc = F::new(0.0);
    let mut k0 = 0usize;
    while k0 < k {
        let pk_a = k0 + ty;
        let mut av = F::new(0.0);
        if row < n && pk_a < k {
            av = if comptime!(trans) {
                a[a_base + pk_a + row * lda]
            } else {
                a[a_base + row + pk_a * lda]
            };
        }
        sa[ty * BATCH_SMEM_STRIDE + tx] = av;

        let pk_b = k0 + tx;
        let mut bv = F::new(0.0);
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

/// Strided-batched symmetric rank-k update:
/// `C_b <- alpha * op(A_b) * op(A_b)^T + beta * C_b` (`op(A) = A` for `NoTrans`, `A^T` for `Trans`).
#[allow(clippy::too_many_arguments)]
pub fn syrk_strided_batched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    trans: Transpose,
    alpha: F,
    a: &BatchedDenseMatrix<R, F>,
    beta: F,
    c: &mut BatchedDenseMatrix<R, F>,
) -> Result<()> {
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
            syrk_batched_tiny_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a.as_array_arg(),
                c.as_array_arg(),
                alpha,
                beta,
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
            syrk_batched_tiled_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                CubeDim::new_2d(BATCH_TILE as u32, BATCH_TILE as u32),
                a.as_array_arg(),
                c.as_array_arg(),
                alpha,
                beta,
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
    a: &mut Array<F>,
    info: &mut Array<i32>,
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
        let mut fail: i32 = 0;

        let mut j = 0usize;
        while j < n {
            // Left-looking dot product for diagonal (j, j): A[j, j] - sum_{k < j} L[j, k]^2.
            let mut sum_d = a[base + j + j * ld];
            let mut k = 0usize;
            while k < j {
                let ljk = a[base + j + k * ld];
                sum_d -= ljk * ljk;
                k += 1;
            }
            let is_pos = sum_d > F::new(0.0);
            if !is_pos {
                fail = (j + 1) as i32;
                break;
            }
            let diag = F::sqrt(sum_d);
            let inv = F::new(1.0) / diag;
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
    a: &mut Array<F>,
    info: &mut Array<i32>,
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
    let mut s_mat = SharedMemory::<F>::new(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_inv = SharedMemory::<F>::new(m_per_cta);
    let mut s_fail = SharedMemory::<i32>::new(m_per_cta);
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
        s_inv[ty] = F::new(0.0);
    }
    sync_cube();

    // Right-looking in-SMEM Cholesky: 2 workgroup-uniform barriers per column k.
    let mut k = 0usize;
    while k < n {
        if valid_b && tx == k && s_fail[ty] == 0i32 {
            let diag_val = s_mat[mat_off + k * sm_stride + k];
            if diag_val > F::new(0.0) {
                let d = F::sqrt(diag_val);
                s_mat[mat_off + k * sm_stride + k] = d;
                s_inv[ty] = F::new(1.0) / d;
            } else {
                s_fail[ty] = (k + 1) as i32;
            }
        }
        sync_cube();

        let failed = s_fail[ty] != 0i32;
        let mut l_ik = F::new(0.0);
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
    a: &mut Array<F>,
    info: &mut Array<i32>,
    n_u32: u32,
    ld_u32: u32,
    stride_u32: u32,
    batch_u32: u32,
    grid_x_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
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
    );
}

#[cube(launch_unchecked)]
fn zero_i32_kernel(out: &mut Array<i32>, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        out[i] = 0i32;
        i += stride;
    }
}

/// Strided-batched lower-triangular Cholesky factorization ($A_b = L_b L_b^T$) with zero-sync
/// device-resident per-batch status reporting.
pub fn potrf_strided_batched_device_status<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &mut BatchedDenseMatrix<R, F>,
) -> Result<BatchedCholeskyStatus<R>> {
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
            potrf_batched_small_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a.as_array_arg(),
                ArrayArg::from_raw_parts(info_handle.clone(), batch),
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
            potrf_batched_smem_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                CubeDim::new_2d(tile as u32, m_per_cta as u32),
                a.as_array_arg(),
                ArrayArg::from_raw_parts(info_handle.clone(), batch),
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
            zero_i32_kernel::launch_unchecked::<R>(
                client,
                cc_z,
                cd_z,
                ArrayArg::from_raw_parts(info_handle.clone(), batch),
                batch as u32,
            );
        }
        let use_plane = plane_reduction_dim(client) == Some(POTRF_BLOCK_SIZE as u32);
        let is_f32 = core::mem::size_of::<F>() == 4;
        let (cc, gx) = grid_2d_blocks(batch);
        unsafe {
            potrf_batched_cta_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                a.as_array_arg(),
                ArrayArg::from_raw_parts(info_handle.clone(), batch),
                n as u32,
                a.ld() as u32,
                a.stride() as u32,
                batch as u32,
                gx,
                use_plane,
                is_f32,
            );
        }
    }

    Ok(BatchedCholeskyStatus {
        handle: info_handle,
        batch_count: batch,
        _marker: PhantomData,
    })
}

/// Strided-batched lower-triangular Cholesky factorization, checking all batch status codes on host.
pub fn potrf_strided_batched<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &mut BatchedDenseMatrix<R, F>,
) -> Result<()> {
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
    a: &Array<F>,
    b: &mut Array<F>,
    alpha: F,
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
    a: &Array<F>,
    b: &mut Array<F>,
    alpha: F,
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
    l: &Array<F>,
    b: &mut Array<F>,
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
    l: &Array<F>,
    r: &Array<F>,
    z: &mut Array<F>,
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
    a: &Array<F>,
    b: &mut Array<F>,
    alpha: F,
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
    let mut s_a = SharedMemory::<F>::new(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_b = SharedMemory::<F>::new(comptime!(m_per_cta * col_tile * (tile + 1)));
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
            s_a[a_off + tx * sm_stride + tx] = F::new(1.0) / a[a_base + tx + tx * lda];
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
    a: &Array<F>,
    b: &mut Array<F>,
    alpha: F,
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
    let mut s_a = SharedMemory::<F>::new(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_b = SharedMemory::<F>::new(comptime!(m_per_cta * tile * (row_tile + 1)));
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
            s_a[a_off + tx * sm_stride + tx] = F::new(1.0) / a[a_base + tx + tx * lda];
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

/// Strided-batched triangular solve (`trsm`):
/// - `Side::Left`: solves `op(A_b) * X_b = alpha * B_b`
/// - `Side::Right`: solves `X_b * op(A_b) = alpha * B_b`
#[allow(clippy::too_many_arguments)]
pub fn trsm_strided_batched<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    side: Side,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    alpha: F,
    a: &BatchedDenseMatrix<R, F>,
    b: &mut BatchedDenseMatrix<R, F>,
) -> Result<()> {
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
                    trsm_left_batched_smem_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_2d(tile as u32, m_per_cta as u32),
                        a.as_array_arg(),
                        b.as_array_arg(),
                        alpha,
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
                    trsm_left_batched_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        a.as_array_arg(),
                        b.as_array_arg(),
                        alpha,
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
                    trsm_right_batched_smem_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_2d(tile as u32, m_per_cta as u32),
                        a.as_array_arg(),
                        b.as_array_arg(),
                        alpha,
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
                    trsm_right_batched_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        a.as_array_arg(),
                        b.as_array_arg(),
                        alpha,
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
    l: &Array<F>,
    b: &mut Array<F>,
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
    let mut s_l = SharedMemory::<F>::new(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_b = SharedMemory::<F>::new(comptime!(m_per_cta * col_tile * (tile + 1)));
    let l_off = ty * l_elems;
    let b_off = ty * b_elems;

    // Coalesced load of lower triangle L into SMEM; store reciprocal 1/L[i,i] on the diagonal.
    if valid_b && tx < n {
        let mut c = 0usize;
        while c < tx {
            s_l[l_off + c * sm_stride + tx] = l[l_base + tx + c * ldl];
            c += 1;
        }
        s_l[l_off + tx * sm_stride + tx] = F::new(1.0) / l[l_base + tx + tx * ldl];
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

/// Strided-batched Cholesky solve (`L_b * L_b^T * X_b = B_b`), overwriting `b` in-place.
pub fn potrs_strided_batched<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    l: &BatchedDenseMatrix<R, F>,
    b: &mut BatchedDenseMatrix<R, F>,
) -> Result<()> {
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
            potrs_batched_smem_kernel::launch_unchecked::<F, R>(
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
            potrs_batched_fused_kernel::launch_unchecked::<F, R>(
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

/// Out-of-place strided-batched Cholesky vector solve on flat concatenated vectors
/// (`r.len() == z.len() == batch_count * n`): solves `L_b * L_b^T * z_b = r_b` in one launch.
pub fn potrs_vec_strided_batched<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    l: &BatchedDenseMatrix<R, F>,
    r: &DeviceVec<R, F>,
    z: &mut DeviceVec<R, F>,
) -> Result<()> {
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
            actual: if r.len() != expected { r.len() } else { z.len() },
        });
    }
    if expected == 0 {
        return Ok(());
    }
    let (cc, cd) = launch_config_1d(batch);
    unsafe {
        potrs_vec_batched_out_of_place_kernel::launch_unchecked::<F, R>(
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

/// Device-resident pivot arrays produced by [`getrf_strided_batched`] and
/// [`getrf_strided_batched_device_status`].
///
/// For batch `b in 0..batch_count` and elimination step `k in 0..dim`, `pivots[b * dim + k]`
/// stores the 0-based row swapped with row `k`.
pub struct BatchedLuPivots<R: Runtime> {
    pub(crate) pivots: DeviceVec<R, u32>,
    batch_count: usize,
    n: usize,
}

impl<R: Runtime> BatchedLuPivots<R> {
    /// Number of matrices in the batch.
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.batch_count
    }

    /// Square matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Borrow the flat device pivot array (length `batch_count * dim`).
    #[inline]
    pub fn pivots_vec(&self) -> &DeviceVec<R, u32> {
        &self.pivots
    }

    /// Copy all pivot indices to host (`batch_count * dim` elements).
    pub fn to_vec(&self, client: &ComputeClient<R>) -> Result<Vec<u32>> {
        self.pivots.to_vec(client)
    }
}

/// Device-resident per-batch singularity status produced by
/// [`getrf_strided_batched_device_status`].
///
/// Entry `b` is `0` when matrix `b` is nonsingular, or the 1-based column index `k` of the first
/// zero pivot encountered in matrix `b`.
pub struct BatchedLuStatus<R: Runtime> {
    info: DeviceVec<R, u32>,
}

impl<R: Runtime> BatchedLuStatus<R> {
    /// Borrow the raw device vector of per-batch status codes.
    #[inline]
    pub fn info_vec(&self) -> &DeviceVec<R, u32> {
        &self.info
    }

    /// Copy per-batch status codes to host.
    pub fn to_vec(&self, client: &ComputeClient<R>) -> Result<Vec<u32>> {
        self.info.to_vec(client)
    }

    /// Read status codes to host and return [`LibreSparseError::SingularMatrix`] for the first
    /// singular batch encountered, or `Ok(())` if every matrix in the batch succeeded.
    pub fn check(&self, client: &ComputeClient<R>) -> Result<()> {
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
    a: &mut Array<F>,
    pivots: &mut Array<u32>,
    info: &mut Array<u32>,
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
    let mut s_a = SharedMemory::<F>::new(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_piv_row = SharedMemory::<u32>::new(comptime!(m_per_cta));
    let mut s_inv_diag = SharedMemory::<F>::new(comptime!(m_per_cta));
    let mut s_fail = SharedMemory::<u32>::new(comptime!(m_per_cta));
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
            let mut best = F::new(-1.0);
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
            if valid_b && best == F::new(0.0) {
                if s_fail[ty] == 0u32 {
                    s_fail[ty] = (k + 1) as u32;
                }
                s_inv_diag[ty] = F::new(0.0);
            } else if valid_b {
                let diag = s_a[a_off + k * sm_stride + piv];
                s_inv_diag[ty] = F::new(1.0) / diag;
            } else {
                s_inv_diag[ty] = F::new(0.0);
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
        if valid_b && inv_diag != F::new(0.0) && tx > k && tx < n {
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
    a: &mut Array<F>,
    pivots: &mut Array<u32>,
    info: &mut Array<u32>,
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

    let mut s_val = SharedMemory::<F>::new(block_size);
    let mut s_idx = SharedMemory::<u32>::new(block_size);
    let mut s_meta_piv = SharedMemory::<u32>::new(2usize);
    let mut s_meta_inv = SharedMemory::<F>::new(1usize);

    if tid == 0 {
        s_meta_piv[1] = 0u32; // first singular 1-based column
    }
    sync_cube();

    let mut k = 0usize;
    while k < n {
        // Parallel argmax over rows k..n in column k.
        let mut local_best = F::new(-1.0);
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
                if best == F::new(0.0) {
                    if s_meta_piv[1] == 0u32 {
                        s_meta_piv[1] = (k + 1) as u32;
                    }
                    s_meta_inv[0] = F::new(0.0);
                } else {
                    s_meta_inv[0] = F::new(1.0) / a[a_base + piv + k * lda];
                }
            } else {
                s_meta_inv[0] = F::new(0.0);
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
        if valid_b && inv_diag != F::new(0.0) {
            let mut r = k + 1 + tid;
            while r < n {
                a[a_base + r + k * lda] *= inv_diag;
                r += block_size;
            }
        }
        sync_cube();

        // Trailing rank-1 update: A[k+1..n, k+1..n] -= L[k+1..n, k] * U[k, k+1..n].
        let rem = n - k - 1;
        if valid_b && inv_diag != F::new(0.0) && rem > 0 {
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
/// device-resident pivots and status codes with zero host synchronization.
pub fn getrf_strided_batched_device_status<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &mut BatchedDenseMatrix<R, F>,
) -> Result<(BatchedLuPivots<R>, BatchedLuStatus<R>)> {
    let batch = a.batch_count();
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "getrf_strided_batched requires square matrices, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    let pivots = DeviceVec::<R, u32>::zeros(client, batch * n);
    let info = DeviceVec::<R, u32>::zeros(client, batch);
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
            getrf_batched_smem_kernel::launch_unchecked::<F, R>(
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
            getrf_batched_general_kernel::launch_unchecked::<F, R>(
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

/// Strided-batched LU factorization with partial pivoting (`P_b A_b = L_b U_b`).
///
/// Overwrites each batch matrix in-place with unit lower $L_b$ and upper $U_b$ and checks for
/// singular pivots, returning [`LibreSparseError::SingularMatrix`] if any batch is singular.
pub fn getrf_strided_batched<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &mut BatchedDenseMatrix<R, F>,
) -> Result<BatchedLuPivots<R>> {
    let (pivots, status) = getrf_strided_batched_device_status(client, a)?;
    status.check(client)?;
    Ok(pivots)
}

/// Multi-matrix-per-CTA SMEM batched LU solve for `n <= 32` supporting `NoTrans` and `Trans`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn getrs_batched_smem_kernel<F: Float>(
    lu: &Array<F>,
    pivots: &Array<u32>,
    b: &mut Array<F>,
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
    let mut s_lu = SharedMemory::<F>::new(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_b = SharedMemory::<F>::new(comptime!(m_per_cta * col_tile * (tile + 1)));
    let mut s_piv = SharedMemory::<u32>::new(comptime!(m_per_cta * tile));
    let lu_off = ty * tile * sm_stride;
    let b_off = ty * col_tile * sm_stride;
    let piv_off = ty * tile;

    if valid_b && tx < n {
        s_piv[piv_off + tx] = pivots[batch_id * n + tx];
        let mut c = 0usize;
        while c < n {
            let mut val = lu[lu_base + tx + c * ldlu];
            if tx == c {
                val = F::new(1.0) / val;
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
    pivots: &Array<u32>,
    b: &mut Array<F>,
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
    lu: &Array<F>,
    pivots: &Array<u32>,
    r: &Array<F>,
    z: &mut Array<F>,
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

/// Strided-batched LU solve (`op(A_b) * X_b = B_b`), overwriting `b` in-place.
pub fn getrs_strided_batched<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    trans: Transpose,
    lu: &BatchedDenseMatrix<R, F>,
    pivots: &BatchedLuPivots<R>,
    b: &mut BatchedDenseMatrix<R, F>,
) -> Result<()> {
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
            getrs_batched_smem_kernel::launch_unchecked::<F, R>(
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
                laswp_strided_batched_kernel::launch_unchecked::<F, R>(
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
                laswp_strided_batched_kernel::launch_unchecked::<F, R>(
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

/// Out-of-place strided-batched LU vector solve on flat concatenated vectors
/// (`r.len() == z.len() == batch_count * n`): solves `op(A_b) * z_b = r_b` in one launch.
pub fn getrs_vec_strided_batched<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    trans: Transpose,
    lu: &BatchedDenseMatrix<R, F>,
    pivots: &BatchedLuPivots<R>,
    r: &DeviceVec<R, F>,
    z: &mut DeviceVec<R, F>,
) -> Result<()> {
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
            actual: if r.len() != expected { r.len() } else { z.len() },
        });
    }
    if expected == 0 {
        return Ok(());
    }
    let (cc, cd) = launch_config_1d(batch);
    unsafe {
        getrs_vec_batched_kernel::launch_unchecked::<F, R>(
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
    a: &mut Array<F>,
    tau: &mut Array<F>,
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
    let mut s_a = SharedMemory::<F>::new(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_tau = SharedMemory::<F>::new(comptime!(m_per_cta));
    let mut s_scale = SharedMemory::<F>::new(comptime!(m_per_cta));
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
                let mut sigma = F::new(0.0);
                let mut i = j + 1;
                while i < m {
                    let v = s_a[a_off + j * sm_stride + i];
                    sigma += v * v;
                    i += 1;
                }
                if sigma == F::new(0.0) {
                    s_tau[ty] = F::new(0.0);
                    s_scale[ty] = F::new(0.0);
                    tau[b * k_dim + j] = F::new(0.0);
                } else {
                    let norm = F::sqrt(alpha * alpha + sigma);
                    let beta = if alpha >= F::new(0.0) { -norm } else { norm };
                    let tau_j = (beta - alpha) / beta;
                    let scale = F::new(1.0) / (alpha - beta);
                    s_a[a_off + j * sm_stride + j] = beta;
                    s_tau[ty] = tau_j;
                    s_scale[ty] = scale;
                    tau[b * k_dim + j] = tau_j;
                }
            } else {
                s_tau[ty] = F::new(0.0);
                s_scale[ty] = F::new(0.0);
            }
        }
        sync_cube();

        let tau_j = s_tau[ty];
        let scale = s_scale[ty];

        // Scale reflector tail v[j+1..m] in parallel.
        if valid_b && tau_j != F::new(0.0) && tx > j && tx < m {
            s_a[a_off + j * sm_stride + tx] *= scale;
        }
        sync_cube();

        // Update trailing columns c = tx (j < c < n) in parallel with zero inner syncs.
        if valid_b && tau_j != F::new(0.0) && tx > j && tx < n {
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
    a: &mut Array<F>,
    tau: &mut Array<F>,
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

    let mut s_red = SharedMemory::<F>::new(block_size);
    let mut s_meta = SharedMemory::<F>::new(2usize);

    let mut j = 0usize;
    while j < k_dim {
        // Parallel sum of squares of sub-diagonal entries a[j+1..m, j].
        let mut local_sq = F::new(0.0);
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
                if sigma == F::new(0.0) {
                    s_meta[0] = F::new(0.0);
                    s_meta[1] = F::new(0.0);
                    tau[b * k_dim + j] = F::new(0.0);
                } else {
                    let norm = F::sqrt(alpha * alpha + sigma);
                    let beta = if alpha >= F::new(0.0) { -norm } else { norm };
                    let tau_j = (beta - alpha) / beta;
                    let scale = F::new(1.0) / (alpha - beta);
                    a[a_base + j + j * lda] = beta;
                    s_meta[0] = tau_j;
                    s_meta[1] = scale;
                    tau[b * k_dim + j] = tau_j;
                }
            } else {
                s_meta[0] = F::new(0.0);
                s_meta[1] = F::new(0.0);
            }
        }
        sync_cube();

        let tau_j = s_meta[0];
        let scale = s_meta[1];

        if valid_b && tau_j != F::new(0.0) {
            let mut i = j + 1 + tid;
            while i < m {
                a[a_base + i + j * lda] *= scale;
                i += block_size;
            }
        }
        sync_cube();

        // Update trailing columns c in (j+1)..n (1 thread per column in stride loop).
        if valid_b && tau_j != F::new(0.0) {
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

/// Strided-batched Householder QR factorization (`A_b = Q_b * R_b`) overwriting `a` in-place
/// with upper-trapezoidal $R_b$ and compact Householder vectors below the diagonal.
///
/// Returns `tau` of length `batch_count * min(m, n)` where batch `b`, reflector `j` is stored at
/// `tau[b * min(m, n) + j]`.
pub fn geqrf_strided_batched<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &mut BatchedDenseMatrix<R, F>,
) -> Result<DeviceVec<R, F>> {
    let batch = a.batch_count();
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);
    let tau = DeviceVec::<R, F>::zeros(client, batch * k);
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
            geqrf_batched_smem_kernel::launch_unchecked::<F, R>(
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
            geqrf_batched_general_kernel::launch_unchecked::<F, R>(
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
    qr: &Array<F>,
    tau: &Array<F>,
    c: &mut Array<F>,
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
        if tau_j != F::new(0.0) {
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

/// Apply strided-batched orthogonal Householder factors $Q_b$ or $Q_b^T$ from [`geqrf_strided_batched`]
/// onto `c`:
/// - `Side::Left`: `C_b <- op(Q_b) * C_b` (`qr.nrows() == c.nrows()`)
/// - `Side::Right`: `C_b <- C_b * op(Q_b)` (`qr.nrows() == c.ncols()`)
pub fn ormqr_strided_batched<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    side: Side,
    trans: Transpose,
    qr: &BatchedDenseMatrix<R, F>,
    tau: &DeviceVec<R, F>,
    c: &mut BatchedDenseMatrix<R, F>,
) -> Result<()> {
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

    let forward = (is_left && trans == Transpose::Trans) || (!is_left && trans == Transpose::NoTrans);
    let lines = batch * if is_left { c.ncols() } else { c.nrows() };
    let (cc, cd) = launch_config_1d(lines);
    unsafe {
        ormqr_strided_batched_kernel::launch_unchecked::<F, R>(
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
    qr: &Array<F>,
    qty: &Array<F>,
    x: &mut Array<F>,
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

/// Strided-batched linear least-squares / square QR solver: solves
/// $\min_{X_b} \|A_b X_b - B_b\|_F$ for every batch `b in 0..batch_count` (`m >= n`).
///
/// Overwrites `a` in-place with its Householder QR factors and returns the `batch_count × n × nrhs`
/// solution batch `X`.
pub fn qr_solve_strided_batched<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &mut BatchedDenseMatrix<R, F>,
    b: &BatchedDenseMatrix<R, F>,
) -> Result<BatchedDenseMatrix<R, F>> {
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
    let x = BatchedDenseMatrix::<R, F>::zeros(client, batch, n, nrhs);
    if batch == 0 || n == 0 || nrhs == 0 {
        return Ok(x);
    }

    let tau = geqrf_strided_batched(client, a)?;
    let mut qty = b.clone_device(client);
    ormqr_strided_batched(client, Side::Left, Transpose::Trans, a, &tau, &mut qty)?;

    let total = batch * nrhs;
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        batched_qr_backsolve_kernel::launch_unchecked::<F, R>(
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
