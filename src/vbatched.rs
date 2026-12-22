//! Variable-size batched dense BLAS/LAPACK (`*_vbatched`) and strided-batched small
//! spectral solvers (`syevd_strided_batched`, `gesvd_strided_batched`).
//!
//! - [`VariableBatchedMatrix`]: packed contiguous device container for heterogeneous matrix
//!   dimensions `(m_b, n_b)` across a batch.
//! - Variable-dimension batched BLAS & LAPACK:
//!   - [`gemm_vbatched`] (flat tile-mapped 2D tiled GEMM with zero idle CTAs across mixed sizes)
//!   - [`trsm_vbatched`] (all 16 `Side x Uplo x Transpose x Diag` modes)
//!   - [`potrf_vbatched`], [`potrf_vbatched_device_status`], [`potrs_vbatched`]
//!   - [`getrf_vbatched`], [`getrf_vbatched_device_status`], [`getrs_vbatched`]
//!   - [`geqrf_vbatched`], [`ormqr_vbatched`], [`qr_solve_vbatched`]
//! - Strided-batched small spectral solvers (FEM elasticity / polar decomposition, robotics,
//!   computer vision, batched PCA):
//!   - [`syevd_strided_batched`] (1-thread-per-matrix fast path for `n <= 4`, parallel
//!     Brent–Luk round-robin SMEM Jacobi for `5 <= n <= 32`, `syevd` fallback for `n > 32`)
//!   - [`gesvd_strided_batched`] (1-thread-per-matrix fast path for `m, n <= 4`, parallel
//!     Brent–Luk round-robin one-sided SMEM Jacobi for `<= 32`, `gesvd` fallback for `> 32`)
//!
//! Every kernel uses size-bucketed uniform loop bounds so all `sync_cube()` barriers are
//! 100% WGSL-uniform across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.

use core::marker::PhantomData;
use core::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::batched::BatchedDenseMatrix;
use crate::dense::DenseMatrix;
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::eigen::{EigJob, syevd};
use crate::error::{LibreSparseError, Result};
use crate::svd::{SvdJob, gesvd};
use crate::types::{DeviceVec, MAX_GRID_BLOCKS, launch_config_1d};

const VGEMM_SMALL_TILE: usize = 16;
const VGEMM_SMALL_STRIDE: usize = 17;
const VGEMM_TILE: usize = 32;
const VGEMM_BK: usize = 16;
const VGEMM_SMEM_STRIDE: usize = 33;

static NEXT_VBAT_LAYOUT_ID: AtomicU64 = AtomicU64::new(1);

/// Compute a 2D `CubeCount` `(gx, gy, 1)` covering `num_blocks` logical blocks while staying
/// strictly below WebGPU's 65,535 per-dimension limit.
#[inline]
fn grid_2d(num_blocks: usize) -> (CubeCount, u32) {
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

// ============================================================================
// VariableBatchedMatrix Container & Pivots / Tau Metadata
// ============================================================================

struct VbatGemmBucket {
    tile_start: usize,
    num_tiles: usize,
    max_k_tiles: usize,
}

struct VbatGemmPlan<R: Runtime> {
    a_layout_id: u64,
    b_layout_id: u64,
    trans_a: bool,
    trans_b: bool,
    small16_bids_dev: Option<DeviceVec<R, u32>>,
    small16_count: usize,
    tile_meta_dev: Option<DeviceVec<R, u32>>,
    buckets: Vec<VbatGemmBucket>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VbatLuTier {
    Smem16,
    Smem32,
    Smem48,
    Smem64,
    L2Panel64,
    General,
}

struct VbatLuBucket<R: Runtime> {
    tier: VbatLuTier,
    max_k: usize,
    count: usize,
    bids_dev: DeviceVec<R, u32>,
}

struct VbatLuSchedule<R: Runtime> {
    piv_offsets: Vec<usize>,
    min_dims: Vec<usize>,
    total_piv: usize,
    has_empty: bool,
    piv_offsets_dev: DeviceVec<R, u32>,
    min_dims_dev: DeviceVec<R, u32>,
    allow_tile48: bool,
    allow_tile64: bool,
    elem_bytes: usize,
    buckets: Vec<VbatLuBucket<R>>,
}

struct VariableBatchedLayout<R: Runtime> {
    id: u64,
    dims: Vec<(usize, usize)>,
    lds: Vec<usize>,
    offsets: Vec<usize>,
    max_nrows: usize,
    max_ncols: usize,
    total_elements: usize,
    nrows_dev: DeviceVec<R, u32>,
    ncols_dev: DeviceVec<R, u32>,
    lds_dev: DeviceVec<R, u32>,
    offsets_dev: DeviceVec<R, u32>,
    gemm_plan: Mutex<Option<Arc<VbatGemmPlan<R>>>>,
    lu_schedule: Mutex<Option<Arc<VbatLuSchedule<R>>>>,
}

impl<R: Runtime> VariableBatchedLayout<R> {
    fn new(client: &ComputeClient<R>, dims: &[(usize, usize)]) -> Arc<Self> {
        let mut lds = Vec::with_capacity(dims.len());
        let mut offsets = Vec::with_capacity(dims.len());
        let mut nr_u32 = Vec::with_capacity(dims.len());
        let mut nc_u32 = Vec::with_capacity(dims.len());
        let mut ld_u32 = Vec::with_capacity(dims.len());
        let mut off_u32 = Vec::with_capacity(dims.len());
        let mut max_nr = 0usize;
        let mut max_nc = 0usize;
        let mut cur_off = 0usize;
        for &(m, n) in dims {
            lds.push(m);
            offsets.push(cur_off);
            nr_u32.push(m as u32);
            nc_u32.push(n as u32);
            ld_u32.push(m as u32);
            off_u32.push(cur_off as u32);
            max_nr = max_nr.max(m);
            max_nc = max_nc.max(n);
            cur_off += m * n;
        }
        let nrows_dev = DeviceVec::from_slice(client, &nr_u32);
        let ncols_dev = DeviceVec::from_slice(client, &nc_u32);
        let lds_dev = DeviceVec::from_slice(client, &ld_u32);
        let offsets_dev = DeviceVec::from_slice(client, &off_u32);
        Arc::new(Self {
            id: NEXT_VBAT_LAYOUT_ID.fetch_add(1, Ordering::Relaxed),
            dims: dims.to_vec(),
            lds,
            offsets,
            max_nrows: max_nr,
            max_ncols: max_nc,
            total_elements: cur_off,
            nrows_dev,
            ncols_dev,
            lds_dev,
            offsets_dev,
            gemm_plan: Mutex::new(None),
            lu_schedule: Mutex::new(None),
        })
    }
}

/// Packed contiguous device container holding `batch_count` column-major dense matrices with
/// heterogeneous dimensions `(nrows_b, ncols_b)`.
pub struct VariableBatchedMatrix<R: Runtime, F: Float> {
    handle: Handle,
    layout: Arc<VariableBatchedLayout<R>>,
    _marker: PhantomData<(R, F)>,
}

/// Device-resident partial-pivoting LU pivot indices for [`getrf_vbatched`] / [`getrs_vbatched`].
pub struct VariableBatchedPivots<R: Runtime> {
    pivots_dev: DeviceVec<R, i32>,
    schedule: Arc<VbatLuSchedule<R>>,
}

impl<R: Runtime> VariableBatchedPivots<R> {
    /// Number of matrices in the batch.
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.schedule.piv_offsets.len()
    }

    /// Download all packed 1-based pivot arrays to host (one `Vec<i32>` per batch matrix).
    pub fn to_host_vecs(&self, client: &ComputeClient<R>) -> Result<Vec<Vec<i32>>> {
        let raw = self.pivots_dev.to_vec(client)?;
        let mut out = Vec::with_capacity(self.schedule.piv_offsets.len());
        for (&off, &k) in self
            .schedule
            .piv_offsets
            .iter()
            .zip(self.schedule.min_dims.iter())
        {
            out.push(raw[off..off + k].to_vec());
        }
        Ok(out)
    }
}

/// Device-resident Householder reflector scalar factors $\tau$ for [`geqrf_vbatched`] / [`ormqr_vbatched`].
pub struct VariableBatchedTau<R: Runtime, F: Float> {
    tau_dev: DeviceVec<R, F>,
    offsets: Vec<usize>,
    offsets_dev: DeviceVec<R, u32>,
    min_dims: Vec<usize>,
    min_dims_dev: DeviceVec<R, u32>,
}

impl<R: Runtime, F: Float + CubeElement> VariableBatchedTau<R, F> {
    /// Number of matrices in the batch.
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.offsets.len()
    }

    /// Download all packed $\tau$ vectors to host (one `Vec<F>` per batch matrix).
    pub fn to_host_vecs(&self, client: &ComputeClient<R>) -> Result<Vec<Vec<F>>> {
        let raw = self.tau_dev.to_vec(client)?;
        let mut out = Vec::with_capacity(self.offsets.len());
        for (&off, &k) in self.offsets.iter().zip(self.min_dims.iter()) {
            out.push(raw[off..off + k].to_vec());
        }
        Ok(out)
    }
}

/// Device-resident per-matrix status codes (`0` = ok, `> 0` = 1-based failing pivot index)
/// for [`potrf_vbatched_device_status`] and [`getrf_vbatched_device_status`].
pub struct VariableBatchedStatus<R: Runtime> {
    info_dev: DeviceVec<R, i32>,
}

impl<R: Runtime> VariableBatchedStatus<R> {
    /// Read all per-matrix status codes (`0` = success, `> 0` = 1-based failing pivot).
    pub fn read_info(&self, client: &ComputeClient<R>) -> Result<Vec<i32>> {
        self.info_dev.to_vec(client)
    }

    /// Verify that every matrix in the batch succeeded, returning the first failure if any.
    pub fn check_spd(&self, client: &ComputeClient<R>) -> Result<()> {
        let info = self.read_info(client)?;
        for (b, &code) in info.iter().enumerate() {
            if code != 0 {
                return Err(LibreSparseError::BatchedNotPositiveDefinite {
                    batch: b,
                    pivot: code as usize,
                });
            }
        }
        Ok(())
    }

    /// Verify that every matrix in the batch was nonsingular in LU.
    pub fn check_nonsingular(&self, client: &ComputeClient<R>) -> Result<()> {
        let info = self.read_info(client)?;
        for &code in &info {
            if code != 0 {
                return Err(LibreSparseError::SingularMatrix {
                    pivot: code as usize,
                });
            }
        }
        Ok(())
    }
}

#[cube(launch_unchecked)]
fn vbatch_fill_kernel<F: Float + CubeElement>(out: &mut Array<F>, val: F, len_u32: u32) {
    let len = len_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < len {
        out[i] = val;
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn vbatch_copy_kernel<F: Float>(src: &Array<F>, dst: &mut Array<F>, len_u32: u32) {
    let len = len_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < len {
        dst[i] = src[i];
        i += stride;
    }
}

impl<R: Runtime, F: Float + CubeElement> VariableBatchedMatrix<R, F> {
    /// Allocate an uninitialized packed variable-size batch with dimensions `dims[b] = (m_b, n_b)`.
    pub fn uninit(client: &ComputeClient<R>, dims: &[(usize, usize)]) -> Self {
        let layout = VariableBatchedLayout::new(client, dims);
        let bytes = layout.total_elements.max(1) * size_of::<F>();
        Self {
            handle: client.empty(bytes),
            layout,
            _marker: PhantomData,
        }
    }

    /// Allocate a zero-initialized packed variable-size batch.
    pub fn zeros(client: &ComputeClient<R>, dims: &[(usize, usize)]) -> Self {
        let mat = Self::uninit(client, dims);
        if mat.layout.total_elements > 0 {
            let (cc, cd) = launch_config_1d(mat.layout.total_elements);
            unsafe {
                vbatch_fill_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    mat.as_array_arg(),
                    F::new(0.0),
                    mat.layout.total_elements as u32,
                );
            }
        }
        mat
    }

    /// Upload heterogeneous column-major host blocks `(nrows, ncols, col_major_slice)` into one
    /// packed contiguous device buffer.
    pub fn from_host_blocks(
        client: &ComputeClient<R>,
        blocks: &[(usize, usize, &[F])],
    ) -> Result<Self> {
        let mut dims = Vec::with_capacity(blocks.len());
        let mut total = 0usize;
        for (b, &(m, n, slice)) in blocks.iter().enumerate() {
            if slice.len() != m * n {
                return Err(LibreSparseError::InvalidMatrix(format!(
                    "VariableBatchedMatrix block {b}: expected {} elements ({m}x{n}), got {}",
                    m * n,
                    slice.len()
                )));
            }
            dims.push((m, n));
            total += m * n;
        }
        let mut packed = Vec::with_capacity(total);
        for &(_, _, slice) in blocks {
            packed.extend_from_slice(slice);
        }
        let layout = VariableBatchedLayout::new(client, &dims);
        let handle = if packed.is_empty() {
            client.empty(size_of::<F>())
        } else {
            client.create_from_slice(F::as_bytes(&packed))
        };
        Ok(Self {
            handle,
            layout,
            _marker: PhantomData,
        })
    }

    /// Clone this variable-size batch on device, sharing immutable layout metadata and cached
    /// execution schedules with zero H2D uploads.
    pub fn clone_device(&self, client: &ComputeClient<R>) -> Self {
        let bytes = self.layout.total_elements.max(1) * size_of::<F>();
        let dst = Self {
            handle: client.empty(bytes),
            layout: Arc::clone(&self.layout),
            _marker: PhantomData,
        };
        if self.layout.total_elements > 0 {
            let (cc, cd) = launch_config_1d(self.layout.total_elements);
            unsafe {
                vbatch_copy_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    self.as_array_arg(),
                    dst.as_array_arg(),
                    self.layout.total_elements as u32,
                );
            }
        }
        dst
    }

    /// Download all heterogeneous blocks back to host as `(nrows, ncols, col_major_vec)`.
    pub fn to_host_blocks(&self, client: &ComputeClient<R>) -> Result<Vec<(usize, usize, Vec<F>)>> {
        if self.layout.dims.is_empty() {
            return Ok(Vec::new());
        }
        if self.layout.total_elements == 0 {
            return Ok(self
                .layout
                .dims
                .iter()
                .map(|&(m, n)| (m, n, Vec::new()))
                .collect());
        }
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let slice = F::from_bytes(&bytes);
        if slice.len() < self.layout.total_elements {
            return Err(LibreSparseError::DeviceError(format!(
                "short read in VariableBatchedMatrix: expected {}, got {}",
                self.layout.total_elements,
                slice.len()
            )));
        }
        let mut out = Vec::with_capacity(self.layout.dims.len());
        for (&(m, n), &off) in self.layout.dims.iter().zip(self.layout.offsets.iter()) {
            out.push((m, n, slice[off..off + m * n].to_vec()));
        }
        Ok(out)
    }

    #[inline]
    pub fn batch_count(&self) -> usize {
        self.layout.dims.len()
    }

    #[inline]
    pub fn dims(&self) -> &[(usize, usize)] {
        &self.layout.dims
    }

    #[inline]
    pub fn nrows(&self, batch: usize) -> usize {
        self.layout.dims[batch].0
    }

    #[inline]
    pub fn ncols(&self, batch: usize) -> usize {
        self.layout.dims[batch].1
    }

    #[inline]
    pub fn ld(&self, batch: usize) -> usize {
        self.layout.lds[batch]
    }

    #[inline]
    pub fn offset(&self, batch: usize) -> usize {
        self.layout.offsets[batch]
    }

    #[inline]
    pub fn max_nrows(&self) -> usize {
        self.layout.max_nrows
    }

    #[inline]
    pub fn max_ncols(&self) -> usize {
        self.layout.max_ncols
    }

    #[inline]
    pub fn total_elements(&self) -> usize {
        self.layout.total_elements
    }

    #[inline]
    pub(crate) fn as_array_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), self.layout.total_elements.max(1)) }
    }
}

/// Partition batch indices `0..batch_count` by a size metric into power-of-two upper buckets
/// (`<= 8`, `<= 16`, `<= 32`, `<= 64`, `> 64`) so every bucket uses a tight uniform loop bound
/// (zero wasted iterations on tiny blocks AND 100% WGSL-uniform barriers!).
fn partition_size_buckets<F: Fn(usize) -> usize>(
    batch_count: usize,
    metric: F,
) -> Vec<(usize, Vec<u32>)> {
    let mut b8 = Vec::new();
    let mut b16 = Vec::new();
    let mut b32 = Vec::new();
    let mut b64 = Vec::new();
    let mut b_big = Vec::new();
    let mut max_big = 0usize;

    for b in 0..batch_count {
        let s = metric(b);
        if s == 0 {
            continue;
        }
        if s <= 8 {
            b8.push(b as u32);
        } else if s <= 16 {
            b16.push(b as u32);
        } else if s <= 32 {
            b32.push(b as u32);
        } else if s <= 64 {
            b64.push(b as u32);
        } else {
            b_big.push(b as u32);
            max_big = max_big.max(s);
        }
    }

    let mut out = Vec::new();
    if !b8.is_empty() {
        out.push((8, b8));
    }
    if !b16.is_empty() {
        out.push((16, b16));
    }
    if !b32.is_empty() {
        out.push((32, b32));
    }
    if !b64.is_empty() {
        out.push((64, b64));
    }
    if !b_big.is_empty() {
        out.push((max_big, b_big));
    }
    out
}

// ============================================================================
// 1. Variable-Size Batched GEMM (`gemm_vbatched`)
// ============================================================================

/// Fast single-barrier variable-size batched GEMM kernel for small blocks (`m, n, k <= 16`).
/// Uses `8x8` (64) threads with `2x2` register blocking, bank-conflict-free `16x17` SMEM,
/// and 1 single `sync_cube()` barrier (zero k-loop).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemm_vbatched_small16_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &Array<F>,
    c: &mut Array<F>,
    a_off: &Array<u32>,
    a_ld: &Array<u32>,
    b_off: &Array<u32>,
    b_ld: &Array<u32>,
    c_off: &Array<u32>,
    c_ld: &Array<u32>,
    m_arr: &Array<u32>,
    n_arr: &Array<u32>,
    k_arr: &Array<u32>,
    batch_ids: &Array<u32>,
    num_batches_u32: u32,
    grid_x_u32: u32,
    alpha: F,
    beta: F,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 8 + tx;

    let mut sa = SharedMemory::<F>::new(VGEMM_SMALL_TILE * VGEMM_SMALL_STRIDE);
    let mut sb = SharedMemory::<F>::new(VGEMM_SMALL_TILE * VGEMM_SMALL_STRIDE);

    let mut batch = 0usize;
    if valid {
        batch = batch_ids[bid] as usize;
    }
    let mut m = 0usize;
    if valid {
        m = m_arr[batch] as usize;
    }
    let mut n = 0usize;
    if valid {
        n = n_arr[batch] as usize;
    }
    let mut k = 0usize;
    if valid {
        k = k_arr[batch] as usize;
    }
    let mut ao = 0usize;
    if valid {
        ao = a_off[batch] as usize;
    }
    let mut lda = 1usize;
    if valid {
        lda = a_ld[batch] as usize;
    }
    let mut bo = 0usize;
    if valid {
        bo = b_off[batch] as usize;
    }
    let mut ldb = 1usize;
    if valid {
        ldb = b_ld[batch] as usize;
    }
    let mut co = 0usize;
    if valid {
        co = c_off[batch] as usize;
    }
    let mut ldc = 1usize;
    if valid {
        ldc = c_ld[batch] as usize;
    }

    // Coalesced load of A (up to 16x16) into sa[p * 17 + r].
    if comptime!(!trans_a) {
        let ar = tid & 15usize;
        let ac0 = (tid >> 4usize) * 4usize;
        #[unroll]
        for j in 0..4usize {
            let p = ac0 + j;
            if valid && ar < m && p < k {
                sa[p * VGEMM_SMALL_STRIDE + ar] = a[ao + ar + p * lda];
            } else {
                sa[p * VGEMM_SMALL_STRIDE + ar] = F::new(0.0);
            }
        }
    } else {
        let ak = tid & 15usize;
        let ar0 = (tid >> 4usize) * 4usize;
        #[unroll]
        for j in 0..4usize {
            let ar = ar0 + j;
            if valid && ar < m && ak < k {
                sa[ak * VGEMM_SMALL_STRIDE + ar] = a[ao + ak + ar * lda];
            } else {
                sa[ak * VGEMM_SMALL_STRIDE + ar] = F::new(0.0);
            }
        }
    }

    // Coalesced load of B (up to 16x16) into sb[p * 17 + c].
    if comptime!(!trans_b) {
        let bk = tid & 15usize;
        let bc0 = (tid >> 4usize) * 4usize;
        #[unroll]
        for j in 0..4usize {
            let bc = bc0 + j;
            if valid && bk < k && bc < n {
                sb[bk * VGEMM_SMALL_STRIDE + bc] = b[bo + bk + bc * ldb];
            } else {
                sb[bk * VGEMM_SMALL_STRIDE + bc] = F::new(0.0);
            }
        }
    } else {
        let bc = tid & 15usize;
        let bk0 = (tid >> 4usize) * 4usize;
        #[unroll]
        for j in 0..4usize {
            let p = bk0 + j;
            if valid && p < k && bc < n {
                sb[p * VGEMM_SMALL_STRIDE + bc] = b[bo + bc + p * ldb];
            } else {
                sb[p * VGEMM_SMALL_STRIDE + bc] = F::new(0.0);
            }
        }
    }

    sync_cube();

    let mut c00 = F::new(0.0);
    let mut c10 = F::new(0.0);
    let mut c01 = F::new(0.0);
    let mut c11 = F::new(0.0);

    if valid {
        #[unroll]
        for p in 0..16usize {
            let base = p * VGEMM_SMALL_STRIDE;
            let a0 = sa[base + tx];
            let a1 = sa[base + tx + 8];
            let b0 = sb[base + ty];
            let b1 = sb[base + ty + 8];
            c00 += a0 * b0;
            c10 += a1 * b0;
            c01 += a0 * b1;
            c11 += a1 * b1;
        }

        let r0 = tx;
        let r1 = tx + 8;
        let col0 = ty;
        let col1 = ty + 8;
        if col0 < n {
            let c_base = co + col0 * ldc;
            if r0 < m {
                let idx = c_base + r0;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c00;
                } else {
                    c[idx] = alpha * c00 + beta * c[idx];
                }
            }
            if r1 < m {
                let idx = c_base + r1;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c10;
                } else {
                    c[idx] = alpha * c10 + beta * c[idx];
                }
            }
        }
        if col1 < n {
            let c_base = co + col1 * ldc;
            if r0 < m {
                let idx = c_base + r0;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c01;
                } else {
                    c[idx] = alpha * c01 + beta * c[idx];
                }
            }
            if r1 < m {
                let idx = c_base + r1;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c11;
                } else {
                    c[idx] = alpha * c11 + beta * c[idx];
                }
            }
        }
    }
}

/// Register-blocked `32x32x16` flat tile-mapped variable-size batched GEMM kernel.
/// Uses `8x8` (64) threads computing `4x4` outputs per thread (16 register accumulators),
/// warp-coalesced global loads, bank-conflict-free `16x33` SMEM tiles, and a single packed
/// tile table `[batch, tm, tn]` with uniform `max_k_tiles_u32` loop bound.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemm_vbatched_tile32_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &Array<F>,
    c: &mut Array<F>,
    a_off: &Array<u32>,
    a_ld: &Array<u32>,
    b_off: &Array<u32>,
    b_ld: &Array<u32>,
    c_off: &Array<u32>,
    c_ld: &Array<u32>,
    m_arr: &Array<u32>,
    n_arr: &Array<u32>,
    k_arr: &Array<u32>,
    tile_meta: &Array<u32>,
    tile_start_u32: u32,
    num_tiles_u32: u32,
    grid_x_u32: u32,
    max_k_tiles_u32: u32,
    alpha: F,
    beta: F,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid_tile = bid < num_tiles_u32 as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 8 + tx;

    let mut sa = SharedMemory::<F>::new(VGEMM_BK * VGEMM_SMEM_STRIDE);
    let mut sb = SharedMemory::<F>::new(VGEMM_BK * VGEMM_SMEM_STRIDE);

    let mut batch = 0usize;
    let mut tm = 0usize;
    let mut tn = 0usize;
    if valid_tile {
        let meta_idx = (tile_start_u32 as usize + bid) * 3;
        batch = tile_meta[meta_idx] as usize;
        tm = tile_meta[meta_idx + 1] as usize;
        tn = tile_meta[meta_idx + 2] as usize;
    }

    let mut m = 0usize;
    if valid_tile {
        m = m_arr[batch] as usize;
    }
    let mut n = 0usize;
    if valid_tile {
        n = n_arr[batch] as usize;
    }
    let mut k = 0usize;
    if valid_tile {
        k = k_arr[batch] as usize;
    }
    let mut ao = 0usize;
    if valid_tile {
        ao = a_off[batch] as usize;
    }
    let mut lda = 1usize;
    if valid_tile {
        lda = a_ld[batch] as usize;
    }
    let mut bo = 0usize;
    if valid_tile {
        bo = b_off[batch] as usize;
    }
    let mut ldb = 1usize;
    if valid_tile {
        ldb = b_ld[batch] as usize;
    }
    let mut co = 0usize;
    if valid_tile {
        co = c_off[batch] as usize;
    }
    let mut ldc = 1usize;
    if valid_tile {
        ldc = c_ld[batch] as usize;
    }

    let r0 = tm * VGEMM_TILE;
    let c0 = tn * VGEMM_TILE;

    let mut c00 = F::new(0.0);
    let mut c10 = F::new(0.0);
    let mut c20 = F::new(0.0);
    let mut c30 = F::new(0.0);
    let mut c01 = F::new(0.0);
    let mut c11 = F::new(0.0);
    let mut c21 = F::new(0.0);
    let mut c31 = F::new(0.0);
    let mut c02 = F::new(0.0);
    let mut c12 = F::new(0.0);
    let mut c22 = F::new(0.0);
    let mut c32 = F::new(0.0);
    let mut c03 = F::new(0.0);
    let mut c13 = F::new(0.0);
    let mut c23 = F::new(0.0);
    let mut c33 = F::new(0.0);

    let max_kt = max_k_tiles_u32 as usize;
    let mut kt = 0usize;
    while kt < max_kt {
        let k0 = kt * VGEMM_BK;
        let active_k = valid_tile && k0 < k;

        // Warp-coalesced load of 32x16 A tile into sa[p * 33 + r].
        if comptime!(!trans_a) {
            let ar = tid & 31usize;
            let ac0 = (tid >> 5usize) * 8usize;
            let row_a = r0 + ar;
            #[unroll]
            for j in 0..8usize {
                let p = ac0 + j;
                let ak = k0 + p;
                if active_k && row_a < m && ak < k {
                    sa[p * VGEMM_SMEM_STRIDE + ar] = a[ao + row_a + ak * lda];
                } else {
                    sa[p * VGEMM_SMEM_STRIDE + ar] = F::new(0.0);
                }
            }
        } else {
            let ak_l = tid & 15usize;
            let ar0 = (tid >> 4usize) * 8usize;
            let ak = k0 + ak_l;
            #[unroll]
            for j in 0..8usize {
                let ar = ar0 + j;
                let row_a = r0 + ar;
                if active_k && row_a < m && ak < k {
                    sa[ak_l * VGEMM_SMEM_STRIDE + ar] = a[ao + ak + row_a * lda];
                } else {
                    sa[ak_l * VGEMM_SMEM_STRIDE + ar] = F::new(0.0);
                }
            }
        }

        // Warp-coalesced load of 16x32 B tile into sb[p * 33 + c].
        if comptime!(!trans_b) {
            let bk_l = tid & 15usize;
            let bc0 = (tid >> 4usize) * 8usize;
            let bk = k0 + bk_l;
            #[unroll]
            for j in 0..8usize {
                let bc = bc0 + j;
                let col_b = c0 + bc;
                if active_k && bk < k && col_b < n {
                    sb[bk_l * VGEMM_SMEM_STRIDE + bc] = b[bo + bk + col_b * ldb];
                } else {
                    sb[bk_l * VGEMM_SMEM_STRIDE + bc] = F::new(0.0);
                }
            }
        } else {
            let bc = tid & 31usize;
            let bk0 = (tid >> 5usize) * 8usize;
            let col_b = c0 + bc;
            #[unroll]
            for j in 0..8usize {
                let p = bk0 + j;
                let bk = k0 + p;
                if active_k && bk < k && col_b < n {
                    sb[p * VGEMM_SMEM_STRIDE + bc] = b[bo + col_b + bk * ldb];
                } else {
                    sb[p * VGEMM_SMEM_STRIDE + bc] = F::new(0.0);
                }
            }
        }

        sync_cube();

        if active_k {
            let full_m = r0 + 16 < m;
            let full_n = c0 + 16 < n;
            if full_m && full_n {
                #[unroll]
                for p in 0..16usize {
                    let base = p * VGEMM_SMEM_STRIDE;
                    let a0 = sa[base + tx];
                    let a1 = sa[base + tx + 8];
                    let a2 = sa[base + tx + 16];
                    let a3 = sa[base + tx + 24];
                    let b0 = sb[base + ty];
                    let b1 = sb[base + ty + 8];
                    let b2 = sb[base + ty + 16];
                    let b3 = sb[base + ty + 24];

                    c00 += a0 * b0;
                    c10 += a1 * b0;
                    c20 += a2 * b0;
                    c30 += a3 * b0;

                    c01 += a0 * b1;
                    c11 += a1 * b1;
                    c21 += a2 * b1;
                    c31 += a3 * b1;

                    c02 += a0 * b2;
                    c12 += a1 * b2;
                    c22 += a2 * b2;
                    c32 += a3 * b2;

                    c03 += a0 * b3;
                    c13 += a1 * b3;
                    c23 += a2 * b3;
                    c33 += a3 * b3;
                }
            } else if full_n {
                #[unroll]
                for p in 0..16usize {
                    let base = p * VGEMM_SMEM_STRIDE;
                    let a0 = sa[base + tx];
                    let a1 = sa[base + tx + 8];
                    let b0 = sb[base + ty];
                    let b1 = sb[base + ty + 8];
                    let b2 = sb[base + ty + 16];
                    let b3 = sb[base + ty + 24];

                    c00 += a0 * b0;
                    c10 += a1 * b0;
                    c01 += a0 * b1;
                    c11 += a1 * b1;
                    c02 += a0 * b2;
                    c12 += a1 * b2;
                    c03 += a0 * b3;
                    c13 += a1 * b3;
                }
            } else if full_m {
                #[unroll]
                for p in 0..16usize {
                    let base = p * VGEMM_SMEM_STRIDE;
                    let a0 = sa[base + tx];
                    let a1 = sa[base + tx + 8];
                    let a2 = sa[base + tx + 16];
                    let a3 = sa[base + tx + 24];
                    let b0 = sb[base + ty];
                    let b1 = sb[base + ty + 8];

                    c00 += a0 * b0;
                    c10 += a1 * b0;
                    c20 += a2 * b0;
                    c30 += a3 * b0;
                    c01 += a0 * b1;
                    c11 += a1 * b1;
                    c21 += a2 * b1;
                    c31 += a3 * b1;
                }
            } else {
                #[unroll]
                for p in 0..16usize {
                    let base = p * VGEMM_SMEM_STRIDE;
                    let a0 = sa[base + tx];
                    let a1 = sa[base + tx + 8];
                    let b0 = sb[base + ty];
                    let b1 = sb[base + ty + 8];

                    c00 += a0 * b0;
                    c10 += a1 * b0;
                    c01 += a0 * b1;
                    c11 += a1 * b1;
                }
            }
        }

        if kt + 1 < max_kt {
            sync_cube();
        }
        kt += 1;
    }

    if valid_tile {
        let rr0 = r0 + tx;
        let rr1 = rr0 + 8;
        let rr2 = rr0 + 16;
        let rr3 = rr0 + 24;

        let col0 = c0 + ty;
        if col0 < n {
            let c_base = co + col0 * ldc;
            if rr0 < m {
                let idx = c_base + rr0;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c00;
                } else {
                    c[idx] = alpha * c00 + beta * c[idx];
                }
            }
            if rr1 < m {
                let idx = c_base + rr1;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c10;
                } else {
                    c[idx] = alpha * c10 + beta * c[idx];
                }
            }
            if rr2 < m {
                let idx = c_base + rr2;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c20;
                } else {
                    c[idx] = alpha * c20 + beta * c[idx];
                }
            }
            if rr3 < m {
                let idx = c_base + rr3;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c30;
                } else {
                    c[idx] = alpha * c30 + beta * c[idx];
                }
            }
        }

        let col1 = col0 + 8;
        if col1 < n {
            let c_base = co + col1 * ldc;
            if rr0 < m {
                let idx = c_base + rr0;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c01;
                } else {
                    c[idx] = alpha * c01 + beta * c[idx];
                }
            }
            if rr1 < m {
                let idx = c_base + rr1;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c11;
                } else {
                    c[idx] = alpha * c11 + beta * c[idx];
                }
            }
            if rr2 < m {
                let idx = c_base + rr2;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c21;
                } else {
                    c[idx] = alpha * c21 + beta * c[idx];
                }
            }
            if rr3 < m {
                let idx = c_base + rr3;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c31;
                } else {
                    c[idx] = alpha * c31 + beta * c[idx];
                }
            }
        }

        let col2 = col0 + 16;
        if col2 < n {
            let c_base = co + col2 * ldc;
            if rr0 < m {
                let idx = c_base + rr0;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c02;
                } else {
                    c[idx] = alpha * c02 + beta * c[idx];
                }
            }
            if rr1 < m {
                let idx = c_base + rr1;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c12;
                } else {
                    c[idx] = alpha * c12 + beta * c[idx];
                }
            }
            if rr2 < m {
                let idx = c_base + rr2;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c22;
                } else {
                    c[idx] = alpha * c22 + beta * c[idx];
                }
            }
            if rr3 < m {
                let idx = c_base + rr3;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c32;
                } else {
                    c[idx] = alpha * c32 + beta * c[idx];
                }
            }
        }

        let col3 = col0 + 24;
        if col3 < n {
            let c_base = co + col3 * ldc;
            if rr0 < m {
                let idx = c_base + rr0;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c03;
                } else {
                    c[idx] = alpha * c03 + beta * c[idx];
                }
            }
            if rr1 < m {
                let idx = c_base + rr1;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c13;
                } else {
                    c[idx] = alpha * c13 + beta * c[idx];
                }
            }
            if rr2 < m {
                let idx = c_base + rr2;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c23;
                } else {
                    c[idx] = alpha * c23 + beta * c[idx];
                }
            }
            if rr3 < m {
                let idx = c_base + rr3;
                if comptime!(beta_is_zero) {
                    c[idx] = alpha * c33;
                } else {
                    c[idx] = alpha * c33 + beta * c[idx];
                }
            }
        }
    }
}

fn get_or_build_gemm_plan<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &VariableBatchedMatrix<R, F>,
    b: &VariableBatchedMatrix<R, F>,
    c: &VariableBatchedMatrix<R, F>,
    ta: bool,
    tb: bool,
) -> Result<Arc<VbatGemmPlan<R>>> {
    if let Ok(guard) = c.layout.gemm_plan.lock()
        && let Some(ref plan) = *guard
        && plan.a_layout_id == a.layout.id
        && plan.b_layout_id == b.layout.id
        && plan.trans_a == ta
        && plan.trans_b == tb
    {
        return Ok(Arc::clone(plan));
    }

    let nb = c.batch_count();
    let mut small16_bids: Vec<u32> = Vec::new();
    let mut k64_bids: Vec<u32> = Vec::new();
    let mut k64_max = 0usize;
    let mut k256_bids: Vec<u32> = Vec::new();
    let mut k256_max = 0usize;
    let mut kbig_bids: Vec<u32> = Vec::new();
    let mut kbig_max = 0usize;

    for idx in 0..nb {
        let (am, ak) = if ta {
            (a.ncols(idx), a.nrows(idx))
        } else {
            (a.nrows(idx), a.ncols(idx))
        };
        let (bk, bn) = if tb {
            (b.ncols(idx), b.nrows(idx))
        } else {
            (b.nrows(idx), b.ncols(idx))
        };
        let cm = c.nrows(idx);
        let cn = c.ncols(idx);
        if am != cm || bn != cn || ak != bk {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "gemm_vbatched dimension mismatch at batch {idx}: op(A) is {am}x{ak}, op(B) is {bk}x{bn}, C is {cm}x{cn}"
            )));
        }
        if cm == 0 || cn == 0 {
            continue;
        }
        if cm <= VGEMM_SMALL_TILE && cn <= VGEMM_SMALL_TILE && ak <= VGEMM_SMALL_TILE {
            small16_bids.push(idx as u32);
        } else if ak <= 64 {
            k64_bids.push(idx as u32);
            k64_max = k64_max.max(ak);
        } else if ak <= 256 {
            k256_bids.push(idx as u32);
            k256_max = k256_max.max(ak);
        } else {
            kbig_bids.push(idx as u32);
            kbig_max = kbig_max.max(ak);
        }
    }

    let small16_count = small16_bids.len();
    let small16_bids_dev = if small16_count > 0 {
        Some(DeviceVec::from_slice(client, &small16_bids))
    } else {
        None
    };

    let mut tile_meta: Vec<u32> = Vec::new();
    let mut buckets: Vec<VbatGemmBucket> = Vec::new();
    for (max_k, bids) in [
        (k64_max, k64_bids),
        (k256_max, k256_bids),
        (kbig_max, kbig_bids),
    ] {
        if bids.is_empty() {
            continue;
        }
        let tile_start = tile_meta.len() / 3;
        for &bid_u32 in &bids {
            let idx = bid_u32 as usize;
            let ntm = c.nrows(idx).div_ceil(VGEMM_TILE);
            let ntn = c.ncols(idx).div_ceil(VGEMM_TILE);
            for tn in 0..ntn {
                for tm in 0..ntm {
                    tile_meta.push(bid_u32);
                    tile_meta.push(tm as u32);
                    tile_meta.push(tn as u32);
                }
            }
        }
        let num_tiles = tile_meta.len() / 3 - tile_start;
        if num_tiles > 0 {
            buckets.push(VbatGemmBucket {
                tile_start,
                num_tiles,
                max_k_tiles: max_k.div_ceil(VGEMM_BK),
            });
        }
    }

    let tile_meta_dev = if !tile_meta.is_empty() {
        Some(DeviceVec::from_slice(client, &tile_meta))
    } else {
        None
    };

    let plan = Arc::new(VbatGemmPlan {
        a_layout_id: a.layout.id,
        b_layout_id: b.layout.id,
        trans_a: ta,
        trans_b: tb,
        small16_bids_dev,
        small16_count,
        tile_meta_dev,
        buckets,
    });
    if let Ok(mut guard) = c.layout.gemm_plan.lock() {
        *guard = Some(Arc::clone(&plan));
    }
    Ok(plan)
}

/// Variable-dimension batched matrix multiplication:
/// $C_b \leftarrow \alpha \operatorname{op}(A_b) \operatorname{op}(B_b) + \beta C_b$
/// for every matrix `b in 0..batch_count` with heterogeneous dimensions `(m_b, n_b, k_b)`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_vbatched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: F,
    a: &VariableBatchedMatrix<R, F>,
    b: &VariableBatchedMatrix<R, F>,
    beta: F,
    c: &mut VariableBatchedMatrix<R, F>,
) -> Result<()> {
    let nb = c.batch_count();
    if a.batch_count() != nb || b.batch_count() != nb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemm_vbatched (batch_count)",
            expected: nb,
            actual: if a.batch_count() != nb {
                a.batch_count()
            } else {
                b.batch_count()
            },
        });
    }
    if nb == 0 {
        return Ok(());
    }

    let ta = trans_a == Transpose::Trans;
    let tb = trans_b == Transpose::Trans;
    let beta_is_zero = beta == F::new(0.0);
    let plan = get_or_build_gemm_plan(client, a, b, c, ta, tb)?;

    // `k` is already device-resident on `a` (ncols when NoTrans, nrows when Trans) -> 0 H2D uploads!
    let k_dev = if ta {
        &a.layout.nrows_dev
    } else {
        &a.layout.ncols_dev
    };

    if let Some(ref small_bids) = plan.small16_bids_dev {
        let (cc, gx) = grid_2d(plan.small16_count);
        unsafe {
            gemm_vbatched_small16_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                CubeDim::new_2d(8, 8),
                a.as_array_arg(),
                b.as_array_arg(),
                c.as_array_arg(),
                a.layout.offsets_dev.as_array_arg(),
                a.layout.lds_dev.as_array_arg(),
                b.layout.offsets_dev.as_array_arg(),
                b.layout.lds_dev.as_array_arg(),
                c.layout.offsets_dev.as_array_arg(),
                c.layout.lds_dev.as_array_arg(),
                c.layout.nrows_dev.as_array_arg(),
                c.layout.ncols_dev.as_array_arg(),
                k_dev.as_array_arg(),
                small_bids.as_array_arg(),
                plan.small16_count as u32,
                gx,
                alpha,
                beta,
                ta,
                tb,
                beta_is_zero,
            );
        }
    }

    if let Some(ref tile_meta_dev) = plan.tile_meta_dev {
        for bucket in &plan.buckets {
            let (cc, gx) = grid_2d(bucket.num_tiles);
            unsafe {
                gemm_vbatched_tile32_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    CubeDim::new_2d(8, 8),
                    a.as_array_arg(),
                    b.as_array_arg(),
                    c.as_array_arg(),
                    a.layout.offsets_dev.as_array_arg(),
                    a.layout.lds_dev.as_array_arg(),
                    b.layout.offsets_dev.as_array_arg(),
                    b.layout.lds_dev.as_array_arg(),
                    c.layout.offsets_dev.as_array_arg(),
                    c.layout.lds_dev.as_array_arg(),
                    c.layout.nrows_dev.as_array_arg(),
                    c.layout.ncols_dev.as_array_arg(),
                    k_dev.as_array_arg(),
                    tile_meta_dev.as_array_arg(),
                    bucket.tile_start as u32,
                    bucket.num_tiles as u32,
                    gx,
                    bucket.max_k_tiles as u32,
                    alpha,
                    beta,
                    ta,
                    tb,
                    beta_is_zero,
                );
            }
        }
    }

    Ok(())
}

// ============================================================================
// 2. Variable-Size Batched TRSM (`trsm_vbatched`)
// ============================================================================

/// Variable-size batched `Side::Left` TRSM kernel (`16 x 16` threads per CTA: `tx` = row worker,
/// `ty` = RHS column inside a 16-column strip). All 8 Left modes (`Uplo x Transpose x Diag`),
/// strictly WGSL-uniform via uniform `max_m_u32`.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::assign_op_pattern
)]
fn trsm_vbatched_left_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &mut Array<F>,
    a_off: &Array<u32>,
    a_ld: &Array<u32>,
    b_off: &Array<u32>,
    b_ld: &Array<u32>,
    m_arr: &Array<u32>,
    n_arr: &Array<u32>,
    tile_batch: &Array<u32>,
    tile_c0: &Array<u32>,
    num_tiles_u32: u32,
    grid_x_u32: u32,
    max_m_u32: u32,
    alpha: F,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let num_tiles = num_tiles_u32 as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;

    let mut s_bk = SharedMemory::<F>::new(16usize);
    let mut s_red = SharedMemory::<F>::new(256usize);

    let valid = bid < num_tiles;
    let mut batch = 0usize;
    if valid {
        batch = tile_batch[bid] as usize;
    }
    let mut c0 = 0usize;
    if valid {
        c0 = tile_c0[bid] as usize;
    }
    let mut m = 0usize;
    if valid {
        m = m_arr[batch] as usize;
    }
    let mut n = 0usize;
    if valid {
        n = n_arr[batch] as usize;
    }
    let mut ao = 0usize;
    if valid {
        ao = a_off[batch] as usize;
    }
    let mut lda = 1usize;
    if valid {
        lda = a_ld[batch] as usize;
    }
    let mut bo = 0usize;
    if valid {
        bo = b_off[batch] as usize;
    }
    let mut ldb = 1usize;
    if valid {
        ldb = b_ld[batch] as usize;
    }
    let col = c0 + ty;
    let col_ok = valid && col < n;

    // Scale B[:, col] by alpha.
    if col_ok && alpha != F::new(1.0) {
        let mut r = tx;
        while r < m {
            b[bo + r + col * ldb] = b[bo + r + col * ldb] * alpha;
            r += 16;
        }
    }
    sync_cube();

    let max_m = max_m_u32 as usize;
    let forward = comptime!((is_lower && !is_trans) || (!is_lower && is_trans));

    let mut step = 0usize;
    while step < max_m {
        let active = col_ok && step < m;
        let mut k = 0usize;
        if comptime!(forward) {
            k = step;
        } else if step < m {
            k = m - 1 - step;
        }

        if comptime!(!is_trans) {
            // Right-looking column sweep (NoTrans: Lower forward or Upper backward).
            if active && tx == 0 {
                let idx = bo + k + col * ldb;
                let mut val = b[idx];
                if comptime!(!is_unit) {
                    val = val / a[ao + k + k * lda];
                    b[idx] = val;
                }
                s_bk[ty] = val;
            }
            sync_cube();

            if active {
                let bk = s_bk[ty];
                if comptime!(is_lower) {
                    let mut r = k + 1 + tx;
                    while r < m {
                        b[bo + r + col * ldb] -= a[ao + r + k * lda] * bk;
                        r += 16;
                    }
                } else {
                    let mut r = tx;
                    while r < k {
                        b[bo + r + col * ldb] -= a[ao + r + k * lda] * bk;
                        r += 16;
                    }
                }
            }
            sync_cube();
        } else {
            // Left-looking dot-product sweep (Trans: Upper forward or Lower backward).
            let mut partial = F::new(0.0);
            if active {
                if comptime!(!is_lower) {
                    // Upper Trans: dot(A[0..k, k], B[0..k, col]).
                    let mut r = tx;
                    while r < k {
                        partial += a[ao + r + k * lda] * b[bo + r + col * ldb];
                        r += 16;
                    }
                } else {
                    // Lower Trans: dot(A[k+1..m, k], B[k+1..m, col]).
                    let mut r = k + 1 + tx;
                    while r < m {
                        partial += a[ao + r + k * lda] * b[bo + r + col * ldb];
                        r += 16;
                    }
                }
            }
            s_red[tx + ty * 16] = partial;
            sync_cube();

            if active && tx == 0 {
                let mut dot = F::new(0.0);
                let mut i = 0usize;
                while i < 16 {
                    dot += s_red[i + ty * 16];
                    i += 1;
                }
                let idx = bo + k + col * ldb;
                let mut val = b[idx] - dot;
                if comptime!(!is_unit) {
                    val = val / a[ao + k + k * lda];
                }
                b[idx] = val;
            }
            sync_cube();
        }

        step += 1;
    }
}

/// Variable-size batched `Side::Right` TRSM kernel (`16 x 16` threads per CTA: `tx` = row inside
/// a 16-row strip of `B`, `ty` = column worker). All 8 Right modes (`Uplo x Transpose x Diag`),
/// strictly WGSL-uniform via uniform `max_n_u32`.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::assign_op_pattern
)]
fn trsm_vbatched_right_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &mut Array<F>,
    a_off: &Array<u32>,
    a_ld: &Array<u32>,
    b_off: &Array<u32>,
    b_ld: &Array<u32>,
    m_arr: &Array<u32>,
    n_arr: &Array<u32>,
    tile_batch: &Array<u32>,
    tile_r0: &Array<u32>,
    num_tiles_u32: u32,
    grid_x_u32: u32,
    max_n_u32: u32,
    alpha: F,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let num_tiles = num_tiles_u32 as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;

    let mut s_bk = SharedMemory::<F>::new(16usize);
    let mut s_red = SharedMemory::<F>::new(256usize);

    let valid = bid < num_tiles;
    let mut batch = 0usize;
    if valid {
        batch = tile_batch[bid] as usize;
    }
    let mut r0 = 0usize;
    if valid {
        r0 = tile_r0[bid] as usize;
    }
    let mut m = 0usize;
    if valid {
        m = m_arr[batch] as usize;
    }
    let mut n = 0usize;
    if valid {
        n = n_arr[batch] as usize;
    }
    let mut ao = 0usize;
    if valid {
        ao = a_off[batch] as usize;
    }
    let mut lda = 1usize;
    if valid {
        lda = a_ld[batch] as usize;
    }
    let mut bo = 0usize;
    if valid {
        bo = b_off[batch] as usize;
    }
    let mut ldb = 1usize;
    if valid {
        ldb = b_ld[batch] as usize;
    }
    let row = r0 + tx;
    let row_ok = valid && row < m;

    if row_ok && alpha != F::new(1.0) {
        let mut c = ty;
        while c < n {
            b[bo + row + c * ldb] = b[bo + row + c * ldb] * alpha;
            c += 16;
        }
    }
    sync_cube();

    let max_n = max_n_u32 as usize;
    // Right solve order:
    // - Upper NoTrans: X * U = B -> k = 0..n (forward)
    // - Lower NoTrans: X * L = B -> k = n-1..0 (backward)
    // - Lower Trans:   X * L^T = B -> k = 0..n (forward)
    // - Upper Trans:   X * U^T = B -> k = n-1..0 (backward)
    let forward = comptime!((!is_lower && !is_trans) || (is_lower && is_trans));

    let mut step = 0usize;
    while step < max_n {
        let active = row_ok && step < n;
        let mut k = 0usize;
        if comptime!(forward) {
            k = step;
        } else if step < n {
            k = n - 1 - step;
        }

        if comptime!(!is_trans) {
            // Left-looking dot product along column k of A:
            // X[:, k] * A[k, k] = B[:, k] - sum_j X[:, j] * A[j, k]
            let mut partial = F::new(0.0);
            if active {
                if comptime!(!is_lower) {
                    // Upper NoTrans: j in 0..k.
                    let mut j = ty;
                    while j < k {
                        partial += b[bo + row + j * ldb] * a[ao + j + k * lda];
                        j += 16;
                    }
                } else {
                    // Lower NoTrans: j in k+1..n.
                    let mut j = k + 1 + ty;
                    while j < n {
                        partial += b[bo + row + j * ldb] * a[ao + j + k * lda];
                        j += 16;
                    }
                }
            }
            s_red[tx + ty * 16] = partial;
            sync_cube();

            if active && ty == 0 {
                let mut dot = F::new(0.0);
                let mut i = 0usize;
                while i < 16 {
                    dot += s_red[tx + i * 16];
                    i += 1;
                }
                let idx = bo + row + k * ldb;
                let mut val = b[idx] - dot;
                if comptime!(!is_unit) {
                    val = val / a[ao + k + k * lda];
                }
                b[idx] = val;
            }
            sync_cube();
        } else {
            // Right-looking update (Trans: X * A^T = B => sum_j X[:, j] A[k, j] = B[:, k]):
            if active && ty == 0 {
                let idx = bo + row + k * ldb;
                let mut val = b[idx];
                if comptime!(!is_unit) {
                    val = val / a[ao + k + k * lda];
                    b[idx] = val;
                }
                s_bk[tx] = val;
            }
            sync_cube();

            if active {
                let bk = s_bk[tx];
                if comptime!(is_lower) {
                    // Lower Trans: update cols c > k using A[c, k].
                    let mut c = k + 1 + ty;
                    while c < n {
                        b[bo + row + c * ldb] -= bk * a[ao + c + k * lda];
                        c += 16;
                    }
                } else {
                    // Upper Trans: update cols c < k using A[c, k].
                    let mut c = ty;
                    while c < k {
                        b[bo + row + c * ldb] -= bk * a[ao + c + k * lda];
                        c += 16;
                    }
                }
            }
            sync_cube();
        }

        step += 1;
    }
}

/// Variable-dimension batched triangular solve (`trsm_vbatched`) supporting all 16
/// `Side x Uplo x Transpose x Diag` modes.
#[allow(clippy::too_many_arguments)]
pub fn trsm_vbatched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    side: Side,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    alpha: F,
    a: &VariableBatchedMatrix<R, F>,
    b: &mut VariableBatchedMatrix<R, F>,
) -> Result<()> {
    let nb = b.batch_count();
    if a.batch_count() != nb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsm_vbatched (batch_count)",
            expected: nb,
            actual: a.batch_count(),
        });
    }
    if nb == 0 {
        return Ok(());
    }

    for idx in 0..nb {
        let (am, an) = (a.nrows(idx), a.ncols(idx));
        let (bm, bn) = (b.nrows(idx), b.ncols(idx));
        let expected_a = match side {
            Side::Left => bm,
            Side::Right => bn,
        };
        if am != an || am != expected_a {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "trsm_vbatched dimension mismatch at batch {idx}: A is {am}x{an}, B is {bm}x{bn}, side={side:?}"
            )));
        }
    }

    let is_lower = uplo == Uplo::Lower;
    let is_trans = trans == Transpose::Trans;
    let is_unit = diag == Diag::Unit;

    match side {
        Side::Left => {
            let buckets = partition_size_buckets(nb, |idx| b.nrows(idx));
            for (max_m, batch_ids) in buckets {
                let mut t_batch = Vec::new();
                let mut t_c0 = Vec::new();
                for &bid_u32 in &batch_ids {
                    let idx = bid_u32 as usize;
                    let bn = b.ncols(idx);
                    let mut c0 = 0usize;
                    while c0 < bn {
                        t_batch.push(bid_u32);
                        t_c0.push(c0 as u32);
                        c0 += 16;
                    }
                }
                if t_batch.is_empty() {
                    continue;
                }
                let num_tiles = t_batch.len();
                let tb_dev = DeviceVec::from_slice(client, &t_batch);
                let tc_dev = DeviceVec::from_slice(client, &t_c0);
                let (cc, gx) = grid_2d(num_tiles);
                unsafe {
                    trsm_vbatched_left_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_2d(16, 16),
                        a.as_array_arg(),
                        b.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        b.layout.offsets_dev.as_array_arg(),
                        b.layout.lds_dev.as_array_arg(),
                        b.layout.nrows_dev.as_array_arg(),
                        b.layout.ncols_dev.as_array_arg(),
                        tb_dev.as_array_arg(),
                        tc_dev.as_array_arg(),
                        num_tiles as u32,
                        gx,
                        max_m as u32,
                        alpha,
                        is_lower,
                        is_trans,
                        is_unit,
                    );
                }
            }
        }
        Side::Right => {
            let buckets = partition_size_buckets(nb, |idx| b.ncols(idx));
            for (max_n, batch_ids) in buckets {
                let mut t_batch = Vec::new();
                let mut t_r0 = Vec::new();
                for &bid_u32 in &batch_ids {
                    let idx = bid_u32 as usize;
                    let bm = b.nrows(idx);
                    let mut r0 = 0usize;
                    while r0 < bm {
                        t_batch.push(bid_u32);
                        t_r0.push(r0 as u32);
                        r0 += 16;
                    }
                }
                if t_batch.is_empty() {
                    continue;
                }
                let num_tiles = t_batch.len();
                let tb_dev = DeviceVec::from_slice(client, &t_batch);
                let tr_dev = DeviceVec::from_slice(client, &t_r0);
                let (cc, gx) = grid_2d(num_tiles);
                unsafe {
                    trsm_vbatched_right_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_2d(16, 16),
                        a.as_array_arg(),
                        b.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        b.layout.offsets_dev.as_array_arg(),
                        b.layout.lds_dev.as_array_arg(),
                        b.layout.nrows_dev.as_array_arg(),
                        b.layout.ncols_dev.as_array_arg(),
                        tb_dev.as_array_arg(),
                        tr_dev.as_array_arg(),
                        num_tiles as u32,
                        gx,
                        max_n as u32,
                        alpha,
                        is_lower,
                        is_trans,
                        is_unit,
                    );
                }
            }
        }
    }

    Ok(())
}

// ============================================================================
// 3. Variable-Size Batched Cholesky (`potrf_vbatched` / `potrs_vbatched`)
// ============================================================================

/// 1-CTA-per-matrix variable-size batched Cholesky kernel (`Uplo::Lower` and `Uplo::Upper`),
/// right-looking parallel trailing update, strictly WGSL-uniform via uniform `max_n_u32`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn potrf_vbatched_kernel<F: Float>(
    a: &mut Array<F>,
    offsets: &Array<u32>,
    lds: &Array<u32>,
    n_arr: &Array<u32>,
    batch_ids: &Array<u32>,
    info_out: &mut Array<i32>,
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_n_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] is_lower: bool,
) {
    let tid = UNIT_POS_X as usize;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;

    let mut s_diag = SharedMemory::<F>::new(2usize);
    let mut s_fail = SharedMemory::<i32>::new(2usize);
    if tid == 0 {
        s_fail[0] = 0i32;
        s_diag[0] = F::new(1.0);
    }
    sync_cube();

    let mut batch = 0usize;
    if valid {
        batch = batch_ids[bid] as usize;
    }
    let mut n = 0usize;
    if valid {
        n = n_arr[batch] as usize;
    }
    let mut ao = 0usize;
    if valid {
        ao = offsets[batch] as usize;
    }
    let mut lda = 1usize;
    if valid {
        lda = lds[batch] as usize;
    }

    let max_n = max_n_u32 as usize;
    let mut k = 0usize;
    while k < max_n {
        let active = valid && k < n && s_fail[0] == 0i32;
        if active && tid == 0 {
            let d = a[ao + k + k * lda];
            if d <= F::new(0.0) {
                s_fail[0] = (k + 1) as i32;
                s_diag[0] = F::new(0.0);
            } else {
                let r = F::sqrt(d);
                a[ao + k + k * lda] = r;
                s_diag[0] = F::new(1.0) / r;
            }
        }
        sync_cube();

        let ok = valid && k < n && s_fail[0] == 0i32;
        let inv_r = s_diag[0];
        if ok {
            // Scale pivot column (Lower) or pivot row (Upper).
            let mut idx = k + 1 + tid;
            while idx < n {
                if comptime!(is_lower) {
                    a[ao + idx + k * lda] = a[ao + idx + k * lda] * inv_r;
                } else {
                    a[ao + k + idx * lda] = a[ao + k + idx * lda] * inv_r;
                }
                idx += block_size;
            }
        }
        sync_cube();

        if ok {
            // Parallel rank-1 update of trailing `(n - k - 1)` triangle.
            let rem = n - k - 1;
            let total_pairs = rem * rem;
            let mut p = tid;
            while p < total_pairs {
                let r_off = p % rem;
                let c_off = p / rem;
                if comptime!(is_lower) {
                    if r_off >= c_off {
                        let r = k + 1 + r_off;
                        let c = k + 1 + c_off;
                        let ark = a[ao + r + k * lda]; let ack = a[ao + c + k * lda]; a[ao + r + c * lda] -= ark * ack;
                    }
                } else if r_off <= c_off {
                    let r = k + 1 + r_off;
                    let c = k + 1 + c_off;
                    let akr = a[ao + k + r * lda]; let akc = a[ao + k + c * lda]; a[ao + r + c * lda] -= akr * akc;
                }
                p += block_size;
            }
        }
        sync_cube();
        k += 1;
    }

    if valid && tid == 0 {
        info_out[batch] = s_fail[0];
    }
}

/// Variable-dimension batched Cholesky factorization returning device-resident per-matrix status
/// without blocking the host.
pub fn potrf_vbatched_device_status<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    a: &mut VariableBatchedMatrix<R, F>,
) -> Result<VariableBatchedStatus<R>> {
    let nb = a.batch_count();
    for idx in 0..nb {
        if a.nrows(idx) != a.ncols(idx) {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "potrf_vbatched requires square matrices, batch {idx} is {}x{}",
                a.nrows(idx),
                a.ncols(idx)
            )));
        }
    }
    let info_dev = DeviceVec::<R, i32>::zeros(client, nb.max(1));
    if nb == 0 {
        return Ok(VariableBatchedStatus { info_dev });
    }

    let is_lower = uplo == Uplo::Lower;
    let buckets = partition_size_buckets(nb, |idx| a.nrows(idx));
    for (max_n, batch_ids) in buckets {
        let count = batch_ids.len();
        let bids_dev = DeviceVec::from_slice(client, &batch_ids);
        let (cc, gx) = grid_2d(count);
        let bs = if max_n <= 16 {
            64usize
        } else if max_n <= 32 {
            128usize
        } else {
            256usize
        };
        unsafe {
            potrf_vbatched_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                CubeDim::new_1d(bs as u32),
                a.as_array_arg(),
                a.layout.offsets_dev.as_array_arg(),
                a.layout.lds_dev.as_array_arg(),
                a.layout.nrows_dev.as_array_arg(),
                bids_dev.as_array_arg(),
                info_dev.as_array_arg(),
                count as u32,
                gx,
                max_n as u32,
                bs,
                is_lower,
            );
        }
    }
    Ok(VariableBatchedStatus { info_dev })
}

/// Variable-dimension batched Cholesky factorization (`potrf_vbatched`).
pub fn potrf_vbatched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    a: &mut VariableBatchedMatrix<R, F>,
) -> Result<()> {
    let status = potrf_vbatched_device_status(client, uplo, a)?;
    status.check_spd(client)
}

/// Variable-dimension batched Cholesky solve (`potrs_vbatched`), solving $A_b X_b = B_b$
/// in-place in `b` using factors from [`potrf_vbatched`].
pub fn potrs_vbatched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    factor: &VariableBatchedMatrix<R, F>,
    b: &mut VariableBatchedMatrix<R, F>,
) -> Result<()> {
    let one = F::new(1.0);
    match uplo {
        Uplo::Lower => {
            trsm_vbatched(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::NonUnit,
                one,
                factor,
                b,
            )?;
            trsm_vbatched(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::Trans,
                Diag::NonUnit,
                one,
                factor,
                b,
            )
        }
        Uplo::Upper => {
            trsm_vbatched(
                client,
                Side::Left,
                Uplo::Upper,
                Transpose::Trans,
                Diag::NonUnit,
                one,
                factor,
                b,
            )?;
            trsm_vbatched(
                client,
                Side::Left,
                Uplo::Upper,
                Transpose::NoTrans,
                Diag::NonUnit,
                one,
                factor,
                b,
            )
        }
    }
}

// ============================================================================
// 4. Variable-Size Batched Partial-Pivoting LU (`getrf_vbatched` / `getrs_vbatched`)
// ============================================================================

/// WGSL-uniform argmax reduction across `block_size` threads (supports 1D or 2D cubes via `tid`).
#[cube]
fn vbatch_reduce_argmax_tid<F: Float>(
    val: F,
    idx: u32,
    tid: usize,
    #[comptime] block_size: usize,
) -> (F, u32) {
    let mut sv = SharedMemory::<F>::new(block_size);
    let mut si = SharedMemory::<u32>::new(block_size);
    sv[tid] = val;
    si[tid] = idx;
    sync_cube();
    #[unroll]
    for shift in 0..8usize {
        let step = comptime!(block_size >> (shift + 1));
        if comptime!(step > 0) {
            if tid < step {
                let vo = sv[tid + step];
                let io = si[tid + step];
                let vs = sv[tid];
                let is_ = si[tid];
                if vo > vs || (vo == vs && io < is_) {
                    sv[tid] = vo;
                    si[tid] = io;
                }
            }
            sync_cube();
        }
    }
    (sv[0], si[0])
}

/// Multi-matrix-per-CTA shared-memory partial-pivoting LU kernel for small blocks
/// (`max(m, n) <= tile`, e.g. `tile = 16`, `m_per_cta = 2` -> 32 threads = 1 warp/CTA).
/// Loads full blocks into bank-conflict-free padded SMEM, executes 3 `sync_cube()` barriers per
/// step (SMEM pivot scan, parallel row swap, fused column scale + trailing rank-1 update),
/// and writes back once. 100% WGSL-uniform.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn getrf_vbatched_smem_multi_kernel<F: Float>(
    a: &mut Array<F>,
    offsets: &Array<u32>,
    lds: &Array<u32>,
    m_arr: &Array<u32>,
    n_arr: &Array<u32>,
    piv_out: &mut Array<i32>,
    piv_off: &Array<u32>,
    batch_ids: &Array<u32>,
    info_out: &mut Array<i32>,
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_k_u32: u32,
    #[comptime] tile: usize,
    #[comptime] m_per_cta: usize,
) {
    let tx = UNIT_POS_X as usize;
    let sub = UNIT_POS_Y as usize;
    let cta_id = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let bid = cta_id * m_per_cta + sub;
    let valid = bid < num_batches_u32 as usize;

    let ld_s = comptime!(tile + 1);
    let mat_stride = comptime!(tile * (tile + 1));
    let mut s_a = SharedMemory::<F>::new(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_piv_inv = SharedMemory::<F>::new(m_per_cta);
    let mut s_meta = SharedMemory::<u32>::new(comptime!(m_per_cta * 2));

    let a_base = sub * mat_stride;
    if tx == 0 {
        s_meta[sub * 2] = 0u32;
        s_meta[sub * 2 + 1] = 0u32;
        s_piv_inv[sub] = F::new(0.0);
    }

    let mut batch = 0usize;
    if valid {
        batch = batch_ids[bid] as usize;
    }
    let mut m = 0usize;
    if valid {
        m = m_arr[batch] as usize;
    }
    let mut n = 0usize;
    if valid {
        n = n_arr[batch] as usize;
    }
    let k_dim = if m < n { m } else { n };
    let mut ao = 0usize;
    if valid {
        ao = offsets[batch] as usize;
    }
    let mut lda = 1usize;
    if valid {
        lda = lds[batch] as usize;
    }
    let mut po = 0usize;
    if valid {
        po = piv_off[batch] as usize;
    }

    // Coalesced load of full matrix into padded SMEM.
    if valid && tx < m {
        let mut c = 0usize;
        while c < n {
            s_a[a_base + c * ld_s + tx] = a[ao + tx + c * lda];
            c += 1;
        }
    }
    sync_cube();

    let max_k = max_k_u32 as usize;
    let mut k = 0usize;
    while k < max_k {
        let active = valid && k < k_dim;
        // Phase 1: SMEM pivot scan by lane 0 of each sub-matrix.
        if active && tx == 0 {
            let col_off = a_base + k * ld_s;
            let mut pmax = F::new(-1.0);
            let mut prow = k as u32;
            let mut r = k;
            while r < m {
                let av = F::abs(s_a[col_off + r]);
                if av > pmax {
                    pmax = av;
                    prow = r as u32;
                }
                r += 1;
            }
            piv_out[po + k] = (prow + 1u32) as i32;
            s_meta[sub * 2] = prow;
            if pmax == F::new(0.0) {
                if s_meta[sub * 2 + 1] == 0u32 {
                    s_meta[sub * 2 + 1] = (k + 1) as u32;
                }
                s_piv_inv[sub] = F::new(0.0);
            } else {
                s_piv_inv[sub] = F::new(1.0) / s_a[col_off + (prow as usize)];
            }
        }
        sync_cube();

        // Phase 2: Parallel row swap across all `n <= tile` columns.
        let piv_r = s_meta[sub * 2] as usize;
        if active && piv_r != k && tx < n {
            let c_off = a_base + tx * ld_s;
            let tmp = s_a[c_off + k];
            s_a[c_off + k] = s_a[c_off + piv_r];
            s_a[c_off + piv_r] = tmp;
        }
        sync_cube();

        // Phase 3: Fused column k scale + trailing rank-1 update (thread tx owns row tx).
        let inv_p = s_piv_inv[sub];
        if active && inv_p != F::new(0.0) && tx > k && tx < m {
            let l_ik = s_a[a_base + k * ld_s + tx] * inv_p;
            s_a[a_base + k * ld_s + tx] = l_ik;
            let mut c = k + 1;
            while c < n {
                let c_off = a_base + c * ld_s;
                let u_kc = s_a[c_off + k];
                s_a[c_off + tx] -= l_ik * u_kc;
                c += 1;
            }
        }
        sync_cube();
        k += 1;
    }

    // Coalesced writeback from SMEM to global memory.
    if valid && tx < m {
        let mut c = 0usize;
        while c < n {
            a[ao + tx + c * lda] = s_a[a_base + c * ld_s + tx];
            c += 1;
        }
    }
    if valid && tx == 0 {
        info_out[batch] = s_meta[sub * 2 + 1] as i32;
    }
}

/// 2D shared-memory partial-pivoting LU kernel for medium blocks (`max(m, n) <= tile`,
/// `tile in {32, 48, 64}`, `CubeDim::new_2d(tile, 4)`).
/// Uses an overlapped 3-barrier-per-step schedule:
/// 1) Parallel row swap across all columns -> `sync_cube()`
/// 2) 2D parallel trailing rank-1 update (`ty` strides columns by 4, col `k` read-only) -> `sync_cube()`
/// 3) Overlapped col `k` scale (`ty == 0`) + next-step `k+1` pivot scan (`ty == 1, tx == 0`) -> `sync_cube()`
/// Zero global traffic during factorization, zero integer div/mod, 100% WGSL-uniform.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn getrf_vbatched_smem_2d_kernel<F: Float>(
    a: &mut Array<F>,
    offsets: &Array<u32>,
    lds: &Array<u32>,
    m_arr: &Array<u32>,
    n_arr: &Array<u32>,
    piv_out: &mut Array<i32>,
    piv_off: &Array<u32>,
    batch_ids: &Array<u32>,
    info_out: &mut Array<i32>,
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_k_u32: u32,
    #[comptime] tile: usize,
    #[comptime] col_workers: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;

    let ld_s = comptime!(tile + 1);
    let mut s_a = SharedMemory::<F>::new(comptime!(tile * (tile + 1)));
    let mut s_piv_inv = SharedMemory::<F>::new(2usize);
    let mut s_meta = SharedMemory::<u32>::new(4usize); // [0]=piv_row, [1]=first_zero_1based

    if tx == 0 && ty == 0 {
        s_meta[0] = 0u32;
        s_meta[1] = 0u32;
        s_piv_inv[0] = F::new(0.0);
    }

    let mut batch = 0usize;
    if valid {
        batch = batch_ids[bid] as usize;
    }
    let mut m = 0usize;
    if valid {
        m = m_arr[batch] as usize;
    }
    let mut n = 0usize;
    if valid {
        n = n_arr[batch] as usize;
    }
    let k_dim = if m < n { m } else { n };
    let mut ao = 0usize;
    if valid {
        ao = offsets[batch] as usize;
    }
    let mut lda = 1usize;
    if valid {
        lda = lds[batch] as usize;
    }
    let mut po = 0usize;
    if valid {
        po = piv_off[batch] as usize;
    }

    // Coalesced 2D load of A into padded SMEM.
    if valid && tx < m {
        let mut c = ty;
        while c < n {
            s_a[c * ld_s + tx] = a[ao + tx + c * lda];
            c += col_workers;
        }
    }
    sync_cube();

    // Pre-loop: find pivot for k = 0.
    if valid && k_dim > 0 && tx == 0 && ty == 0 {
        let mut pmax = F::new(-1.0);
        let mut prow = 0u32;
        let mut r = 0usize;
        while r < m {
            let av = F::abs(s_a[r]);
            if av > pmax {
                pmax = av;
                prow = r as u32;
            }
            r += 1;
        }
        piv_out[po] = (prow + 1u32) as i32;
        s_meta[0] = prow;
        if pmax == F::new(0.0) {
            s_meta[1] = 1u32;
            s_piv_inv[0] = F::new(0.0);
        } else {
            s_piv_inv[0] = F::new(1.0) / s_a[prow as usize];
        }
    }
    sync_cube();

    let max_k = max_k_u32 as usize;
    let mut k = 0usize;
    while k < max_k {
        let active = valid && k < k_dim;
        let piv_r = s_meta[0] as usize;
        let inv_p = s_piv_inv[0];

        // Phase A: Parallel row swap across all columns `0..n`.
        if active && piv_r != k && ty == 0 && tx < n {
            let c_off = tx * ld_s;
            let tmp = s_a[c_off + k];
            s_a[c_off + k] = s_a[c_off + piv_r];
            s_a[c_off + piv_r] = tmp;
        }
        sync_cube();

        // Phase B: 2D parallel trailing rank-1 update (col `k` is read-only here).
        if active && inv_p != F::new(0.0) && tx > k && tx < m {
            let l_ik = s_a[k * ld_s + tx] * inv_p;
            let mut c = k + 1 + ty;
            while c < n {
                let c_off = c * ld_s;
                let u_kc = s_a[c_off + k];
                s_a[c_off + tx] -= l_ik * u_kc;
                c += col_workers;
            }
        }
        sync_cube();

        // Phase C (overlapped): scale col `k` (ty == 0) + scan pivot for `k + 1` (ty == 1, tx == 0).
        if active && inv_p != F::new(0.0) && ty == 0 && tx > k && tx < m {
            s_a[k * ld_s + tx] = s_a[k * ld_s + tx] * inv_p;
        }
        let k_next = k + 1;
        if valid && k_next < k_dim && ty == 1 && tx == 0 {
            let col_off = k_next * ld_s;
            let mut pmax = F::new(-1.0);
            let mut prow = k_next as u32;
            let mut r = k_next;
            while r < m {
                let av = F::abs(s_a[col_off + r]);
                if av > pmax {
                    pmax = av;
                    prow = r as u32;
                }
                r += 1;
            }
            piv_out[po + k_next] = (prow + 1u32) as i32;
            s_meta[0] = prow;
            if pmax == F::new(0.0) {
                if s_meta[1] == 0u32 {
                    s_meta[1] = (k_next + 1) as u32;
                }
                s_piv_inv[0] = F::new(0.0);
            } else {
                s_piv_inv[0] = F::new(1.0) / s_a[col_off + (prow as usize)];
            }
        }
        sync_cube();
        k += 1;
    }

    // Coalesced 2D writeback from SMEM to global memory.
    if valid && tx < m {
        let mut c = ty;
        while c < n {
            a[ao + tx + c * lda] = s_a[c * ld_s + tx];
            c += col_workers;
        }
    }
    if valid && tx == 0 && ty == 0 {
        info_out[batch] = s_meta[1] as i32;
    }
}

/// L2-resident panel-cached 2D partial-pivoting LU kernel (`max(m, n) <= 64`,
/// `CubeDim::new_2d(64, 4)` = 256 threads). Uses only ~1.5 KB SMEM (`s_col`, `s_l`, `s_row`)
/// so `f64` sustains 6+ CTAs/SM in L2 (vs 1 CTA/SM for full-matrix 33 KB SMEM) and WebGPU
/// handles `49..64` well under its 16 KB workgroup storage limit, with only 3 `sync_cube()`
/// barriers per step `k`. 100% WGSL-uniform.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn getrf_vbatched_l2_2d_kernel<F: Float>(
    a: &mut Array<F>,
    offsets: &Array<u32>,
    lds: &Array<u32>,
    m_arr: &Array<u32>,
    n_arr: &Array<u32>,
    piv_out: &mut Array<i32>,
    piv_off: &Array<u32>,
    batch_ids: &Array<u32>,
    info_out: &mut Array<i32>,
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_k_u32: u32,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;

    let mut s_col = SharedMemory::<F>::new(64usize);
    let mut s_l = SharedMemory::<F>::new(64usize);
    let mut s_row = SharedMemory::<F>::new(64usize);
    let mut s_piv_inv = SharedMemory::<F>::new(2usize);
    let mut s_meta = SharedMemory::<u32>::new(4usize); // [0]=piv_row, [1]=first_zero_1based

    if tx == 0 && ty == 0 {
        s_meta[0] = 0u32;
        s_meta[1] = 0u32;
        s_piv_inv[0] = F::new(0.0);
    }

    let mut batch = 0usize;
    if valid {
        batch = batch_ids[bid] as usize;
    }
    let mut m = 0usize;
    if valid {
        m = m_arr[batch] as usize;
    }
    let mut n = 0usize;
    if valid {
        n = n_arr[batch] as usize;
    }
    let k_dim = if m < n { m } else { n };
    let mut ao = 0usize;
    if valid {
        ao = offsets[batch] as usize;
    }
    let mut lda = 1usize;
    if valid {
        lda = lds[batch] as usize;
    }
    let mut po = 0usize;
    if valid {
        po = piv_off[batch] as usize;
    }

    // Pre-loop: cache column 0 in s_col.
    if valid && k_dim > 0 && ty == 0 && tx < m {
        s_col[tx] = a[ao + tx];
    }
    sync_cube();

    let max_k = max_k_u32 as usize;
    let mut k = 0usize;
    while k < max_k {
        let active = valid && k < k_dim;

        // Phase 1: SMEM pivot scan on s_col[k..m].
        if active && ty == 0 && tx == 0 {
            let mut pmax = F::new(-1.0);
            let mut prow = k as u32;
            let mut r = k;
            while r < m {
                let av = F::abs(s_col[r]);
                if av > pmax {
                    pmax = av;
                    prow = r as u32;
                }
                r += 1;
            }
            piv_out[po + k] = (prow + 1u32) as i32;
            s_meta[0] = prow;
            if pmax == F::new(0.0) {
                if s_meta[1] == 0u32 {
                    s_meta[1] = (k + 1) as u32;
                }
                s_piv_inv[0] = F::new(0.0);
            } else {
                s_piv_inv[0] = F::new(1.0) / s_col[prow as usize];
            }
        }
        sync_cube();

        // Phase 2 (overlapped, race-free):
        // - ty == 0: swap rows k and piv_r in global A across cols != k (populating s_row[c]),
        //   and for tx == k write A[k, k] = s_col[piv_r] (does NOT touch A[piv_r, k]).
        // - ty == 1: scale column k (rows > k) from s_col into s_l and global A[:, k], or
        //   if singular (inv_p == 0, so no swap occurred), preload col k+1 into s_col.
        let piv_r = s_meta[0] as usize;
        let inv_p = s_piv_inv[0];
        if active && ty == 0 && tx < n {
            if tx == k {
                if piv_r != k {
                    a[ao + k + k * lda] = s_col[piv_r];
                }
            } else {
                let col_off = ao + tx * lda;
                let vp = a[col_off + piv_r];
                if piv_r != k {
                    let vk = a[col_off + k];
                    a[col_off + k] = vp;
                    a[col_off + piv_r] = vk;
                }
                s_row[tx] = vp;
            }
        }
        if active && ty == 1 {
            if inv_p != F::new(0.0) {
                if tx > k && tx < m {
                    let v = if tx == piv_r { s_col[k] } else { s_col[tx] };
                    let l_ik = v * inv_p;
                    s_l[tx] = l_ik;
                    a[ao + tx + k * lda] = l_ik;
                }
            } else if k + 1 < k_dim && tx > k && tx < m {
                s_col[tx] = a[ao + tx + (k + 1) * lda];
            }
        }
        sync_cube();

        // Phase 3: 2D coalesced trailing rank-1 update in L1/L2, capturing next pivot col k+1
        // directly into s_col[tx] with zero extra loads or barriers.
        if active && inv_p != F::new(0.0) && tx > k && tx < m {
            let l_ik = s_l[tx];
            let mut c = k + 1 + ty;
            while c < n {
                let idx = ao + tx + c * lda;
                let nv = a[idx] - l_ik * s_row[c];
                a[idx] = nv;
                if c == k + 1 {
                    s_col[tx] = nv;
                }
                c += 4;
            }
        }
        sync_cube();
        k += 1;
    }

    if valid && tx == 0 && ty == 0 {
        info_out[batch] = s_meta[1] as i32;
    }
}

/// 2D division-free general fallback variable-size batched partial-pivoting LU kernel
/// (`CubeDim::new_2d(32, 8)` = 256 threads) for blocks with `max(m, n) > 64`.
/// Strictly WGSL-uniform via `max_k_u32`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn getrf_vbatched_general_kernel<F: Float>(
    a: &mut Array<F>,
    offsets: &Array<u32>,
    lds: &Array<u32>,
    m_arr: &Array<u32>,
    n_arr: &Array<u32>,
    piv_out: &mut Array<i32>,
    piv_off: &Array<u32>,
    batch_ids: &Array<u32>,
    info_out: &mut Array<i32>,
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_k_u32: u32,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32 + tx;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;

    let mut s_piv_inv = SharedMemory::<F>::new(2usize);
    let mut s_meta = SharedMemory::<u32>::new(4usize);
    if tid == 0 {
        s_meta[0] = 0u32;
        s_meta[1] = 0u32;
        s_piv_inv[0] = F::new(0.0);
    }
    sync_cube();

    let mut batch = 0usize;
    if valid {
        batch = batch_ids[bid] as usize;
    }
    let mut m = 0usize;
    if valid {
        m = m_arr[batch] as usize;
    }
    let mut n = 0usize;
    if valid {
        n = n_arr[batch] as usize;
    }
    let k_dim = if m < n { m } else { n };
    let mut ao = 0usize;
    if valid {
        ao = offsets[batch] as usize;
    }
    let mut lda = 1usize;
    if valid {
        lda = lds[batch] as usize;
    }
    let mut po = 0usize;
    if valid {
        po = piv_off[batch] as usize;
    }

    let max_k = max_k_u32 as usize;
    let mut k = 0usize;
    while k < max_k {
        let active = valid && k < k_dim;
        let mut lmax = F::new(-1.0);
        let mut lidx = k as u32;
        if active {
            let mut r = k + tid;
            while r < m {
                let av = F::abs(a[ao + r + k * lda]);
                if av > lmax {
                    lmax = av;
                    lidx = r as u32;
                }
                r += 256;
            }
        }
        let (pmax, prow) = vbatch_reduce_argmax_tid::<F>(lmax, lidx, tid, 256usize);
        if active && tid == 0 {
            s_meta[0] = prow;
            piv_out[po + k] = (prow + 1u32) as i32;
            if pmax == F::new(0.0) {
                if s_meta[1] == 0u32 {
                    s_meta[1] = (k + 1) as u32;
                }
                s_piv_inv[0] = F::new(0.0);
            } else {
                s_piv_inv[0] = F::new(1.0) / a[ao + (prow as usize) + k * lda];
            }
        }
        sync_cube();

        let piv_r = s_meta[0] as usize;
        if active && piv_r != k {
            let mut c = tid;
            while c < n {
                let col_off = ao + c * lda;
                let tmp = a[col_off + k];
                a[col_off + k] = a[col_off + piv_r];
                a[col_off + piv_r] = tmp;
                c += 256;
            }
        }
        sync_cube();

        let inv_p = s_piv_inv[0];
        if active && inv_p != F::new(0.0) {
            let mut r = k + 1 + tid;
            while r < m {
                a[ao + r + k * lda] = a[ao + r + k * lda] * inv_p;
                r += 256;
            }
        }
        sync_cube();

        // Coalesced 2D trailing rank-1 update with register-cached `ark` and zero integer div/mod.
        if active && inv_p != F::new(0.0) {
            let mut r = k + 1 + tx;
            while r < m {
                let ark = a[ao + r + k * lda];
                let mut c = k + 1 + ty;
                while c < n {
                    let akc = a[ao + k + c * lda];
                    a[ao + r + c * lda] -= ark * akc;
                    c += 8;
                }
                r += 32;
            }
        }
        sync_cube();
        k += 1;
    }

    if valid && tid == 0 {
        info_out[batch] = s_meta[1] as i32;
    }
}

/// Apply 1-based partial-pivoting LU row swaps (`laswp_vbatched`) across a variable-size batch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn laswp_vbatched_kernel<F: Float>(
    b: &mut Array<F>,
    b_off: &Array<u32>,
    b_ld: &Array<u32>,
    n_arr: &Array<u32>,
    piv: &Array<i32>,
    piv_off: &Array<u32>,
    k_arr: &Array<u32>,
    tile_batch: &Array<u32>,
    tile_col: &Array<u32>,
    num_cols_u32: u32,
    grid_x_u32: u32,
    #[comptime] forward: bool,
) {
    let tid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize * (CUBE_DIM_X as usize)
        + (UNIT_POS_X as usize);
    if tid >= num_cols_u32 as usize {
        terminate!();
    }
    let batch = tile_batch[tid] as usize;
    let col = tile_col[tid] as usize;
    let n = n_arr[batch] as usize;
    if col >= n {
        terminate!();
    }
    let bo = b_off[batch] as usize;
    let ldb = b_ld[batch] as usize;
    let po = piv_off[batch] as usize;
    let k_dim = k_arr[batch] as usize;

    if comptime!(forward) {
        let mut k = 0usize;
        while k < k_dim {
            let p = (piv[po + k] - 1) as usize;
            if p != k {
                let tmp = b[bo + k + col * ldb];
                b[bo + k + col * ldb] = b[bo + p + col * ldb];
                b[bo + p + col * ldb] = tmp;
            }
            k += 1;
        }
    } else {
        let mut k = k_dim;
        while k > 0 {
            let idx = k - 1;
            let p = (piv[po + idx] - 1) as usize;
            if p != idx {
                let tmp = b[bo + idx + col * ldb];
                b[bo + idx + col * ldb] = b[bo + p + col * ldb];
                b[bo + p + col * ldb] = tmp;
            }
            k -= 1;
        }
    }
}

fn get_or_build_lu_schedule<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &VariableBatchedMatrix<R, F>,
) -> Arc<VbatLuSchedule<R>> {
    let hw = &client.properties().hardware;
    let max_smem = hw.max_shared_memory_size;
    let elem_bytes = size_of::<F>();
    // Full-matrix SMEM is a huge win when >= 2 CTAs/SM fit (`f32`: 9.4 KB for 48, 16.6 KB for 64).
    // For `f64`, full 64x65 SMEM is 33.3 KB (only 1 CTA/SM), whereas L2Panel64 uses 1.5 KB SMEM
    // (6+ CTAs/SM in L2 cache!) and also handles 49..64 on 16 KB WebGPU.
    let allow_tile48 = elem_bytes <= 4 && max_smem >= 48 * 49 * elem_bytes + 1024;
    let allow_tile64 = elem_bytes <= 4 && max_smem >= 64 * 65 * elem_bytes + 1024;

    if let Ok(guard) = a.layout.lu_schedule.lock()
        && let Some(ref sched) = *guard
        && sched.allow_tile48 == allow_tile48
        && sched.allow_tile64 == allow_tile64
        && sched.elem_bytes == elem_bytes
    {
        return Arc::clone(sched);
    }

    let nb = a.batch_count();
    let mut piv_offsets = Vec::with_capacity(nb);
    let mut off_u32 = Vec::with_capacity(nb);
    let mut min_dims = Vec::with_capacity(nb);
    let mut md_u32 = Vec::with_capacity(nb);
    let mut total_piv = 0usize;
    let mut has_empty = false;

    let mut b16: Vec<u32> = Vec::new();
    let mut max_k16 = 0usize;
    let mut b32: Vec<u32> = Vec::new();
    let mut max_k32 = 0usize;
    let mut b48: Vec<u32> = Vec::new();
    let mut max_k48 = 0usize;
    let mut b64: Vec<u32> = Vec::new();
    let mut max_k64 = 0usize;
    let mut b_l2_64: Vec<u32> = Vec::new();
    let mut max_kl2 = 0usize;
    let mut b_gen_k64: Vec<u32> = Vec::new();
    let mut max_kg64 = 0usize;
    let mut b_gen_big: Vec<u32> = Vec::new();
    let mut max_kgbig = 0usize;

    for idx in 0..nb {
        let m = a.nrows(idx);
        let n = a.ncols(idx);
        let k = m.min(n);
        let mx = m.max(n);
        piv_offsets.push(total_piv);
        off_u32.push(total_piv as u32);
        min_dims.push(k);
        md_u32.push(k as u32);
        total_piv += k;
        if k == 0 {
            has_empty = true;
            continue;
        }
        if mx <= 16 {
            b16.push(idx as u32);
            max_k16 = max_k16.max(k);
        } else if mx <= 32 {
            b32.push(idx as u32);
            max_k32 = max_k32.max(k);
        } else if mx <= 48 && allow_tile48 {
            b48.push(idx as u32);
            max_k48 = max_k48.max(k);
        } else if mx <= 64 && allow_tile64 {
            b64.push(idx as u32);
            max_k64 = max_k64.max(k);
        } else if mx <= 64 {
            b_l2_64.push(idx as u32);
            max_kl2 = max_kl2.max(k);
        } else if k <= 64 {
            b_gen_k64.push(idx as u32);
            max_kg64 = max_kg64.max(k);
        } else {
            b_gen_big.push(idx as u32);
            max_kgbig = max_kgbig.max(k);
        }
    }

    // For f32 on CUDA/Vulkan, merge 33..48 into Smem64 to halve launch overhead and improve
    // SM wave balance.
    if allow_tile64 && !b48.is_empty() && !b64.is_empty() {
        b64.extend_from_slice(&b48);
        max_k64 = max_k64.max(max_k48);
        b48.clear();
        max_k48 = 0;
    }

    let mut buckets = Vec::new();
    let mut push_bucket = |tier: VbatLuTier, max_k: usize, bids: Vec<u32>| {
        if !bids.is_empty() {
            let count = bids.len();
            let bids_dev = DeviceVec::from_slice(client, &bids);
            buckets.push(VbatLuBucket {
                tier,
                max_k,
                count,
                bids_dev,
            });
        }
    };
    push_bucket(VbatLuTier::Smem16, max_k16, b16);
    push_bucket(VbatLuTier::Smem32, max_k32, b32);
    push_bucket(VbatLuTier::Smem48, max_k48, b48);
    push_bucket(VbatLuTier::Smem64, max_k64, b64);
    push_bucket(VbatLuTier::L2Panel64, max_kl2, b_l2_64);
    push_bucket(VbatLuTier::General, max_kg64, b_gen_k64);
    push_bucket(VbatLuTier::General, max_kgbig, b_gen_big);

    let piv_offsets_dev = DeviceVec::from_slice(client, &off_u32);
    let min_dims_dev = DeviceVec::from_slice(client, &md_u32);

    let sched = Arc::new(VbatLuSchedule {
        piv_offsets,
        min_dims,
        total_piv,
        has_empty,
        piv_offsets_dev,
        min_dims_dev,
        allow_tile48,
        allow_tile64,
        elem_bytes,
        buckets,
    });
    if let Ok(mut guard) = a.layout.lu_schedule.lock() {
        *guard = Some(Arc::clone(&sched));
    }
    sched
}

/// Variable-dimension batched partial-pivoting LU returning `(pivots, device_status)` without
/// blocking the host.
pub fn getrf_vbatched_device_status<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut VariableBatchedMatrix<R, F>,
) -> Result<(VariableBatchedPivots<R>, VariableBatchedStatus<R>)> {
    let nb = a.batch_count();
    let schedule = get_or_build_lu_schedule(client, a);

    let pivots_dev = DeviceVec::<R, i32>::uninit(client, schedule.total_piv.max(1));
    let info_dev = if nb == 0 || schedule.has_empty {
        DeviceVec::<R, i32>::zeros(client, nb.max(1))
    } else {
        DeviceVec::<R, i32>::uninit(client, nb)
    };

    let hw = &client.properties().hardware;
    let choose_col_workers = |tile: u32| -> usize {
        if size_of::<F>() <= 4 && hw.max_units_per_cube >= tile * 8 && hw.max_cube_dim.1 >= 8 {
            8usize
        } else {
            4usize
        }
    };

    for bucket in &schedule.buckets {
        match bucket.tier {
            VbatLuTier::Smem16 => {
                let m_per_cta = 2usize;
                let num_ctas = bucket.count.div_ceil(m_per_cta);
                let (cc, gx) = grid_2d(num_ctas);
                unsafe {
                    getrf_vbatched_smem_multi_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_2d(16, m_per_cta as u32),
                        a.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        a.layout.nrows_dev.as_array_arg(),
                        a.layout.ncols_dev.as_array_arg(),
                        pivots_dev.as_array_arg(),
                        schedule.piv_offsets_dev.as_array_arg(),
                        bucket.bids_dev.as_array_arg(),
                        info_dev.as_array_arg(),
                        bucket.count as u32,
                        gx,
                        bucket.max_k as u32,
                        16usize,
                        m_per_cta,
                    );
                }
            }
            VbatLuTier::Smem32 => {
                let cw = choose_col_workers(32);
                let (cc, gx) = grid_2d(bucket.count);
                unsafe {
                    getrf_vbatched_smem_2d_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_2d(32, cw as u32),
                        a.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        a.layout.nrows_dev.as_array_arg(),
                        a.layout.ncols_dev.as_array_arg(),
                        pivots_dev.as_array_arg(),
                        schedule.piv_offsets_dev.as_array_arg(),
                        bucket.bids_dev.as_array_arg(),
                        info_dev.as_array_arg(),
                        bucket.count as u32,
                        gx,
                        bucket.max_k as u32,
                        32usize,
                        cw,
                    );
                }
            }
            VbatLuTier::Smem48 => {
                let cw = choose_col_workers(48);
                let (cc, gx) = grid_2d(bucket.count);
                unsafe {
                    getrf_vbatched_smem_2d_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_2d(48, cw as u32),
                        a.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        a.layout.nrows_dev.as_array_arg(),
                        a.layout.ncols_dev.as_array_arg(),
                        pivots_dev.as_array_arg(),
                        schedule.piv_offsets_dev.as_array_arg(),
                        bucket.bids_dev.as_array_arg(),
                        info_dev.as_array_arg(),
                        bucket.count as u32,
                        gx,
                        bucket.max_k as u32,
                        48usize,
                        cw,
                    );
                }
            }
            VbatLuTier::Smem64 => {
                let cw = choose_col_workers(64);
                let (cc, gx) = grid_2d(bucket.count);
                unsafe {
                    getrf_vbatched_smem_2d_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_2d(64, cw as u32),
                        a.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        a.layout.nrows_dev.as_array_arg(),
                        a.layout.ncols_dev.as_array_arg(),
                        pivots_dev.as_array_arg(),
                        schedule.piv_offsets_dev.as_array_arg(),
                        bucket.bids_dev.as_array_arg(),
                        info_dev.as_array_arg(),
                        bucket.count as u32,
                        gx,
                        bucket.max_k as u32,
                        64usize,
                        cw,
                    );
                }
            }
            VbatLuTier::L2Panel64 => {
                let (cc, gx) = grid_2d(bucket.count);
                unsafe {
                    getrf_vbatched_l2_2d_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_2d(64, 4),
                        a.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        a.layout.nrows_dev.as_array_arg(),
                        a.layout.ncols_dev.as_array_arg(),
                        pivots_dev.as_array_arg(),
                        schedule.piv_offsets_dev.as_array_arg(),
                        bucket.bids_dev.as_array_arg(),
                        info_dev.as_array_arg(),
                        bucket.count as u32,
                        gx,
                        bucket.max_k as u32,
                    );
                }
            }
            VbatLuTier::General => {
                let (cc, gx) = grid_2d(bucket.count);
                unsafe {
                    getrf_vbatched_general_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_2d(32, 8),
                        a.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        a.layout.nrows_dev.as_array_arg(),
                        a.layout.ncols_dev.as_array_arg(),
                        pivots_dev.as_array_arg(),
                        schedule.piv_offsets_dev.as_array_arg(),
                        bucket.bids_dev.as_array_arg(),
                        info_dev.as_array_arg(),
                        bucket.count as u32,
                        gx,
                        bucket.max_k as u32,
                    );
                }
            }
        }
    }

    Ok((
        VariableBatchedPivots {
            pivots_dev,
            schedule,
        },
        VariableBatchedStatus { info_dev },
    ))
}

/// Variable-dimension batched partial-pivoting LU factorization (`getrf_vbatched`).
pub fn getrf_vbatched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut VariableBatchedMatrix<R, F>,
) -> Result<VariableBatchedPivots<R>> {
    let (piv, status) = getrf_vbatched_device_status(client, a)?;
    status.check_nonsingular(client)?;
    Ok(piv)
}

/// Variable-dimension batched LU solve (`getrs_vbatched`), solving $\operatorname{op}(A_b) X_b = B_b$
/// in-place in `b` using factors & pivots from [`getrf_vbatched`].
pub fn getrs_vbatched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    factor: &VariableBatchedMatrix<R, F>,
    pivots: &VariableBatchedPivots<R>,
    b: &mut VariableBatchedMatrix<R, F>,
) -> Result<()> {
    let nb = b.batch_count();
    if factor.batch_count() != nb || pivots.batch_count() != nb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs_vbatched (batch_count)",
            expected: nb,
            actual: factor.batch_count(),
        });
    }
    if nb == 0 {
        return Ok(());
    }
    for idx in 0..nb {
        let n = factor.nrows(idx);
        if factor.ncols(idx) != n || b.nrows(idx) != n {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "getrs_vbatched mismatch at batch {idx}: factor is {}x{}, B is {}x{}",
                factor.nrows(idx),
                factor.ncols(idx),
                b.nrows(idx),
                b.ncols(idx)
            )));
        }
    }

    let mut t_batch = Vec::new();
    let mut t_col = Vec::new();
    for idx in 0..nb {
        for c in 0..b.ncols(idx) {
            t_batch.push(idx as u32);
            t_col.push(c as u32);
        }
    }
    if t_batch.is_empty() {
        return Ok(());
    }
    let num_cols = t_batch.len();
    let tb_dev = DeviceVec::from_slice(client, &t_batch);
    let tc_dev = DeviceVec::from_slice(client, &t_col);
    let num_blocks = num_cols.div_ceil(128);
    let (cc, gx) = grid_2d(num_blocks);
    let one = F::new(1.0);

    match trans {
        Transpose::NoTrans => {
            unsafe {
                laswp_vbatched_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    CubeDim::new_1d(128),
                    b.as_array_arg(),
                    b.layout.offsets_dev.as_array_arg(),
                    b.layout.lds_dev.as_array_arg(),
                    b.layout.ncols_dev.as_array_arg(),
                    pivots.pivots_dev.as_array_arg(),
                    pivots.schedule.piv_offsets_dev.as_array_arg(),
                    pivots.schedule.min_dims_dev.as_array_arg(),
                    tb_dev.as_array_arg(),
                    tc_dev.as_array_arg(),
                    num_cols as u32,
                    gx,
                    true,
                );
            }
            trsm_vbatched(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::Unit,
                one,
                factor,
                b,
            )?;
            trsm_vbatched(
                client,
                Side::Left,
                Uplo::Upper,
                Transpose::NoTrans,
                Diag::NonUnit,
                one,
                factor,
                b,
            )
        }
        Transpose::Trans => {
            trsm_vbatched(
                client,
                Side::Left,
                Uplo::Upper,
                Transpose::Trans,
                Diag::NonUnit,
                one,
                factor,
                b,
            )?;
            trsm_vbatched(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::Trans,
                Diag::Unit,
                one,
                factor,
                b,
            )?;
            unsafe {
                laswp_vbatched_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    CubeDim::new_1d(128),
                    b.as_array_arg(),
                    b.layout.offsets_dev.as_array_arg(),
                    b.layout.lds_dev.as_array_arg(),
                    b.layout.ncols_dev.as_array_arg(),
                    pivots.pivots_dev.as_array_arg(),
                    pivots.schedule.piv_offsets_dev.as_array_arg(),
                    pivots.schedule.min_dims_dev.as_array_arg(),
                    tb_dev.as_array_arg(),
                    tc_dev.as_array_arg(),
                    num_cols as u32,
                    gx,
                    false,
                );
            }
            Ok(())
        }
    }
}

// ============================================================================
// 5. Variable-Size Batched Householder QR (`geqrf_vbatched` / `ormqr_vbatched` / `qr_solve_vbatched`)
// ============================================================================

/// WGSL-uniform block sum reduction across `block_size` threads.
#[cube]
fn vbatch_reduce_sum<F: Float>(val: F, #[comptime] block_size: usize) -> F {
    let tid = UNIT_POS_X as usize;
    let mut s = SharedMemory::<F>::new(block_size);
    s[tid] = val;
    sync_cube();
    #[unroll]
    for shift in 0..8usize {
        let step = comptime!(block_size >> (shift + 1));
        if comptime!(step > 0) {
            if tid < step {
                s[tid] = s[tid] + s[tid + step];
            }
            sync_cube();
        }
    }
    s[0]
}

/// WGSL-uniform block max reduction across `block_size` threads.
#[cube]
fn vbatch_reduce_max<F: Float>(val: F, #[comptime] block_size: usize) -> F {
    let tid = UNIT_POS_X as usize;
    let mut s = SharedMemory::<F>::new(block_size);
    s[tid] = val;
    sync_cube();
    #[unroll]
    for shift in 0..8usize {
        let step = comptime!(block_size >> (shift + 1));
        if comptime!(step > 0) {
            if tid < step {
                let o = s[tid + step];
                if o > s[tid] {
                    s[tid] = o;
                }
            }
            sync_cube();
        }
    }
    s[0]
}

/// 1-CTA-per-matrix variable-size batched Householder QR (`geqrf_vbatched`),
/// strictly WGSL-uniform via uniform `max_k_u32`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn geqrf_vbatched_kernel<F: Float>(
    a: &mut Array<F>,
    offsets: &Array<u32>,
    lds: &Array<u32>,
    m_arr: &Array<u32>,
    n_arr: &Array<u32>,
    tau_out: &mut Array<F>,
    tau_off: &Array<u32>,
    batch_ids: &Array<u32>,
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_k_u32: u32,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X as usize;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;

    let mut s_sc = SharedMemory::<F>::new(8usize);
    let mut batch = 0usize;
    if valid {
        batch = batch_ids[bid] as usize;
    }
    let mut m = 0usize;
    if valid {
        m = m_arr[batch] as usize;
    }
    let mut n = 0usize;
    if valid {
        n = n_arr[batch] as usize;
    }
    let k_dim = if m < n { m } else { n };
    let mut ao = 0usize;
    if valid {
        ao = offsets[batch] as usize;
    }
    let mut lda = 1usize;
    if valid {
        lda = lds[batch] as usize;
    }
    let mut to = 0usize;
    if valid {
        to = tau_off[batch] as usize;
    }

    let max_k = max_k_u32 as usize;
    let mut k = 0usize;
    while k < max_k {
        let active = valid && k < k_dim;
        // 1. Overflow-safe Householder reflector on A[k..m, k].
        let mut lmax = F::new(0.0);
        if active {
            let mut r = k + 1 + tid;
            while r < m {
                let av = F::abs(a[ao + r + k * lda]);
                if av > lmax {
                    lmax = av;
                }
                r += block_size;
            }
        }
        let tail_max = vbatch_reduce_max::<F>(lmax, block_size);
        if active && tid == 0 {
            let head = a[ao + k + k * lda];
            let ah = F::abs(head);
            s_sc[0] = if ah > tail_max { ah } else { tail_max };
            s_sc[1] = head;
            s_sc[2] = tail_max;
        }
        sync_cube();

        let scale = s_sc[0];
        let inv_scale = if scale > F::new(0.0) {
            F::new(1.0) / scale
        } else {
            F::new(0.0)
        };
        let mut lsq = F::new(0.0);
        if active {
            let mut r = k + 1 + tid;
            while r < m {
                let x = a[ao + r + k * lda] * inv_scale;
                lsq += x * x;
                r += block_size;
            }
        }
        let tail_sq = vbatch_reduce_sum::<F>(lsq, block_size);
        if active && tid == 0 {
            let head = s_sc[1];
            if s_sc[2] == F::new(0.0) {
                s_sc[3] = F::new(0.0); // tau
                s_sc[4] = F::new(0.0); // inv_alpha
                tau_out[to + k] = F::new(0.0);
            } else {
                let hs = head * inv_scale;
                let norm = F::sqrt(hs * hs + tail_sq) * scale;
                let beta = if head >= F::new(0.0) { -norm } else { norm };
                let alpha = head - beta;
                let tau = (beta - head) / beta;
                a[ao + k + k * lda] = beta;
                tau_out[to + k] = tau;
                s_sc[3] = tau;
                s_sc[4] = F::new(1.0) / alpha;
            }
        }
        sync_cube();

        let tau = s_sc[3];
        let inv_alpha = s_sc[4];
        if active && tau != F::new(0.0) {
            let mut r = k + 1 + tid;
            while r < m {
                a[ao + r + k * lda] = a[ao + r + k * lda] * inv_alpha;
                r += block_size;
            }
        }
        sync_cube();

        // 2. Apply reflector (I - tau * v * v^T) to trailing columns k+1..n in parallel across columns!
        if active && tau != F::new(0.0) {
            let mut c = k + 1 + tid;
            while c < n {
                let mut dot = a[ao + k + c * lda];
                let mut r = k + 1;
                while r < m {
                    dot += a[ao + r + k * lda] * a[ao + r + c * lda];
                    r += 1;
                }
                let sc = tau * dot;
                a[ao + k + c * lda] -= sc;
                let mut r2 = k + 1;
                while r2 < m {
                    let ark = a[ao + r2 + k * lda]; a[ao + r2 + c * lda] -= sc * ark;
                    r2 += 1;
                }
                c += block_size;
            }
        }
        sync_cube();
        k += 1;
    }
}

/// Apply compact Householder reflectors from [`geqrf_vbatched`] (`Q` or `Q^T`) from the left
/// to a variable-size batch `c`, one thread per `(batch, rhs_col)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ormqr_vbatched_kernel<F: Float>(
    qr: &Array<F>,
    qr_off: &Array<u32>,
    qr_ld: &Array<u32>,
    m_arr: &Array<u32>,
    tau: &Array<F>,
    tau_off: &Array<u32>,
    k_arr: &Array<u32>,
    c_mat: &mut Array<F>,
    c_off: &Array<u32>,
    c_ld: &Array<u32>,
    tile_batch: &Array<u32>,
    tile_col: &Array<u32>,
    num_cols_u32: u32,
    grid_x_u32: u32,
    #[comptime] is_trans: bool,
) {
    let tid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize * (CUBE_DIM_X as usize)
        + (UNIT_POS_X as usize);
    if tid >= num_cols_u32 as usize {
        terminate!();
    }
    let batch = tile_batch[tid] as usize;
    let col = tile_col[tid] as usize;
    let m = m_arr[batch] as usize;
    let k_dim = k_arr[batch] as usize;
    let qo = qr_off[batch] as usize;
    let ldq = qr_ld[batch] as usize;
    let to = tau_off[batch] as usize;
    let co = c_off[batch] as usize;
    let ldc = c_ld[batch] as usize;

    let mut step = 0usize;
    while step < k_dim {
        let k = if comptime!(is_trans) {
            step
        } else {
            k_dim - 1 - step
        };
        let t = tau[to + k];
        if t != F::new(0.0) {
            let mut dot = c_mat[co + k + col * ldc];
            let mut r = k + 1;
            while r < m {
                dot += qr[qo + r + k * ldq] * c_mat[co + r + col * ldc];
                r += 1;
            }
            let sc = t * dot;
            c_mat[co + k + col * ldc] -= sc;
            let mut r2 = k + 1;
            while r2 < m {
                c_mat[co + r2 + col * ldc] -= sc * qr[qo + r2 + k * ldq];
                r2 += 1;
            }
        }
        step += 1;
    }
}

/// Variable-dimension batched Householder QR factorization (`geqrf_vbatched`).
pub fn geqrf_vbatched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut VariableBatchedMatrix<R, F>,
) -> Result<VariableBatchedTau<R, F>> {
    let nb = a.batch_count();
    let mut offsets = Vec::with_capacity(nb);
    let mut off_u32 = Vec::with_capacity(nb);
    let mut min_dims = Vec::with_capacity(nb);
    let mut md_u32 = Vec::with_capacity(nb);
    let mut total_tau = 0usize;
    for idx in 0..nb {
        let k = a.nrows(idx).min(a.ncols(idx));
        offsets.push(total_tau);
        off_u32.push(total_tau as u32);
        min_dims.push(k);
        md_u32.push(k as u32);
        total_tau += k;
    }
    let tau_dev = DeviceVec::<R, F>::zeros(client, total_tau.max(1));
    let offsets_dev = DeviceVec::from_slice(client, &off_u32);
    let min_dims_dev = DeviceVec::from_slice(client, &md_u32);

    if nb > 0 {
        let buckets = partition_size_buckets(nb, |idx| min_dims[idx]);
        for (max_k, batch_ids) in buckets {
            let count = batch_ids.len();
            let bids_dev = DeviceVec::from_slice(client, &batch_ids);
            let (cc, gx) = grid_2d(count);
            let bs = if max_k <= 16 {
                64usize
            } else if max_k <= 32 {
                128usize
            } else {
                256usize
            };
            unsafe {
                geqrf_vbatched_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    CubeDim::new_1d(bs as u32),
                    a.as_array_arg(),
                    a.layout.offsets_dev.as_array_arg(),
                    a.layout.lds_dev.as_array_arg(),
                    a.layout.nrows_dev.as_array_arg(),
                    a.layout.ncols_dev.as_array_arg(),
                    tau_dev.as_array_arg(),
                    offsets_dev.as_array_arg(),
                    bids_dev.as_array_arg(),
                    count as u32,
                    gx,
                    max_k as u32,
                    bs,
                );
            }
        }
    }

    Ok(VariableBatchedTau {
        tau_dev,
        offsets,
        offsets_dev,
        min_dims,
        min_dims_dev,
    })
}

/// Apply orthogonal Householder factors $Q_b$ (`Transpose::NoTrans`) or $Q_b^T$ (`Transpose::Trans`)
/// from [`geqrf_vbatched`] to `c` in-place (`C_b <- op(Q_b) * C_b`).
pub fn ormqr_vbatched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    qr: &VariableBatchedMatrix<R, F>,
    tau: &VariableBatchedTau<R, F>,
    c: &mut VariableBatchedMatrix<R, F>,
) -> Result<()> {
    let nb = c.batch_count();
    if qr.batch_count() != nb || tau.batch_count() != nb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr_vbatched (batch_count)",
            expected: nb,
            actual: qr.batch_count(),
        });
    }
    if nb == 0 {
        return Ok(());
    }
    let mut t_batch = Vec::new();
    let mut t_col = Vec::new();
    for idx in 0..nb {
        if c.nrows(idx) != qr.nrows(idx) {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "ormqr_vbatched mismatch at batch {idx}: qr.nrows={}, c.nrows={}",
                qr.nrows(idx),
                c.nrows(idx)
            )));
        }
        for col in 0..c.ncols(idx) {
            t_batch.push(idx as u32);
            t_col.push(col as u32);
        }
    }
    if t_batch.is_empty() {
        return Ok(());
    }
    let num_cols = t_batch.len();
    let tb_dev = DeviceVec::from_slice(client, &t_batch);
    let tc_dev = DeviceVec::from_slice(client, &t_col);
    let (cc, gx) = grid_2d(num_cols.div_ceil(128));
    unsafe {
        ormqr_vbatched_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            CubeDim::new_1d(128),
            qr.as_array_arg(),
            qr.layout.offsets_dev.as_array_arg(),
            qr.layout.lds_dev.as_array_arg(),
            qr.layout.nrows_dev.as_array_arg(),
            tau.tau_dev.as_array_arg(),
            tau.offsets_dev.as_array_arg(),
            tau.min_dims_dev.as_array_arg(),
            c.as_array_arg(),
            c.layout.offsets_dev.as_array_arg(),
            c.layout.lds_dev.as_array_arg(),
            tb_dev.as_array_arg(),
            tc_dev.as_array_arg(),
            num_cols as u32,
            gx,
            trans == Transpose::Trans,
        );
    }
    Ok(())
}

/// Extract top `n_b x nrhs_b` blocks from `src` (`m_b x nrhs_b`) into `dst` (`n_b x nrhs_b`)
/// and top `n_b x n_b` upper-triangular `R_b` blocks from `qr` (`m_b x n_b`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn extract_top_blocks_vbatched_kernel<F: Float>(
    src: &Array<F>,
    src_off: &Array<u32>,
    src_ld: &Array<u32>,
    dst: &mut Array<F>,
    dst_off: &Array<u32>,
    dst_ld: &Array<u32>,
    rows_arr: &Array<u32>,
    cols_arr: &Array<u32>,
    batch_count_u32: u32,
) {
    let batch_count = batch_count_u32 as usize;
    let mut b = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while b < batch_count {
        let rows = rows_arr[b] as usize;
        let cols = cols_arr[b] as usize;
        let so = src_off[b] as usize;
        let sld = src_ld[b] as usize;
        let doff = dst_off[b] as usize;
        let dld = dst_ld[b] as usize;
        let mut c = 0usize;
        while c < cols {
            let mut r = 0usize;
            while r < rows {
                dst[doff + r + c * dld] = src[so + r + c * sld];
                r += 1;
            }
            c += 1;
        }
        b += stride;
    }
}

/// Variable-dimension batched linear least-squares solve (`qr_solve_vbatched`), solving
/// $\min_{X_b} \|A_b X_b - B_b\|_F$ for heterogeneous `m_b >= n_b` blocks.
pub fn qr_solve_vbatched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &VariableBatchedMatrix<R, F>,
    b: &VariableBatchedMatrix<R, F>,
) -> Result<VariableBatchedMatrix<R, F>> {
    let nb = a.batch_count();
    if b.batch_count() != nb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_solve_vbatched (batch_count)",
            expected: nb,
            actual: b.batch_count(),
        });
    }
    if nb == 0 {
        return Ok(VariableBatchedMatrix::zeros(client, &[]));
    }
    let mut r_dims = Vec::with_capacity(nb);
    let mut x_dims = Vec::with_capacity(nb);
    for idx in 0..nb {
        let (m, n) = (a.nrows(idx), a.ncols(idx));
        if m < n || b.nrows(idx) != m {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "qr_solve_vbatched requires m >= n and b.nrows == m; batch {idx} has A={m}x{n}, B={}x{}",
                b.nrows(idx),
                b.ncols(idx)
            )));
        }
        r_dims.push((n, n));
        x_dims.push((n, b.ncols(idx)));
    }

    let mut qr = a.clone_device(client);
    let tau = geqrf_vbatched(client, &mut qr)?;
    let mut qt_b = b.clone_device(client);
    ormqr_vbatched(client, Transpose::Trans, &qr, &tau, &mut qt_b)?;

    let r_top = VariableBatchedMatrix::<R, F>::uninit(client, &r_dims);
    let mut x_out = VariableBatchedMatrix::<R, F>::uninit(client, &x_dims);
    let (cc, cd) = launch_config_1d(nb);
    unsafe {
        extract_top_blocks_vbatched_kernel::launch_unchecked::<F, R>(
            client,
            cc.clone(),
            cd,
            qr.as_array_arg(),
            qr.layout.offsets_dev.as_array_arg(),
            qr.layout.lds_dev.as_array_arg(),
            r_top.as_array_arg(),
            r_top.layout.offsets_dev.as_array_arg(),
            r_top.layout.lds_dev.as_array_arg(),
            r_top.layout.nrows_dev.as_array_arg(),
            r_top.layout.ncols_dev.as_array_arg(),
            nb as u32,
        );
        extract_top_blocks_vbatched_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            qt_b.as_array_arg(),
            qt_b.layout.offsets_dev.as_array_arg(),
            qt_b.layout.lds_dev.as_array_arg(),
            x_out.as_array_arg(),
            x_out.layout.offsets_dev.as_array_arg(),
            x_out.layout.lds_dev.as_array_arg(),
            x_out.layout.nrows_dev.as_array_arg(),
            x_out.layout.ncols_dev.as_array_arg(),
            nb as u32,
        );
    }

    trsm_vbatched(
        client,
        Side::Left,
        Uplo::Upper,
        Transpose::NoTrans,
        Diag::NonUnit,
        F::new(1.0),
        &r_top,
        &mut x_out,
    )?;
    Ok(x_out)
}

// ============================================================================
// 6. Strided-Batched Small Symmetric Eigensolver (`syevd_strided_batched`)
// ============================================================================

/// Output of [`syevd_strided_batched`].
pub struct BatchedEigenResult<R: Runtime, F: Float> {
    /// Ascending eigenvalues per batch matrix, stored as `(batch_count, n, 1)`.
    pub eigenvalues: BatchedDenseMatrix<R, F>,
    /// Optional orthonormal eigenvectors `(batch_count, n, n)` such that
    /// $A_b = Q_b \operatorname{diag}(\lambda_b) Q_b^T$.
    pub eigenvectors: Option<BatchedDenseMatrix<R, F>>,
}

/// Exact symmetric $2{\times}2$ Jacobi angle `(c, s)` zeroing `a_pq` in
/// `[[a_pp, a_pq], [a_pq, a_qq]]`.
#[cube]
fn sym_jacobi_cs<F: Float>(a_pp: F, a_qq: F, a_pq: F, eps: F) -> (F, F) {
    let abs_pq = F::abs(a_pq);
    let scale = F::sqrt(F::abs(a_pp * a_qq));
    if abs_pq <= eps * scale || abs_pq == F::new(0.0) {
        (F::new(1.0), F::new(0.0))
    } else {
        let tau = (a_qq - a_pp) / (F::new(2.0) * a_pq);
        let t = if tau >= F::new(0.0) {
            F::new(1.0) / (tau + F::sqrt(F::new(1.0) + tau * tau))
        } else {
            -F::new(1.0) / (-tau + F::sqrt(F::new(1.0) + tau * tau))
        };
        let c = F::new(1.0) / F::sqrt(F::new(1.0) + t * t);
        let s = t * c;
        (c, s)
    }
}

/// Ultra-fast 1-thread-per-matrix Jacobi symmetric eigensolver for tiny matrices (`n <= 4`,
/// e.g. `3x3` stress/inertia tensors and `4x4` transforms). 32 independent matrices per CTA,
/// zero barriers, `<= 8 KB` SMEM even in `f64`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn syevd_batched_tiny_kernel<F: Float + CubeElement>(
    a_in: &Array<F>,
    w_out: &mut Array<F>,
    v_out: &mut Array<F>,
    batch_count_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    stride_w_u32: u32,
    ldv_u32: u32,
    stride_v_u32: u32,
    grid_x_u32: u32,
    eps: F,
    #[comptime] is_lower: bool,
    #[comptime] want_v: bool,
    #[comptime] sweeps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let b = bid * 32 + tid;
    if b >= batch_count_u32 as usize {
        terminate!();
    }

    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let a_base = b * (stride_a_u32 as usize);
    let w_base = b * (stride_w_u32 as usize);
    let ldv = ldv_u32 as usize;
    let v_base = b * (stride_v_u32 as usize);

    // 32 matrices * 16 entries each = 512 floats (2 KB f32, 4 KB f64).
    let mut s_a = SharedMemory::<F>::new(512usize);
    let mut s_v = SharedMemory::<F>::new(512usize);
    let off = tid * 16;

    // Load symmetric A into s_a[off .. off + n*n] and initialize V = I.
    let mut c = 0usize;
    while c < n {
        let mut r = 0usize;
        while r < n {
            let val = if comptime!(is_lower) {
                if r >= c {
                    a_in[a_base + r + c * lda]
                } else {
                    a_in[a_base + c + r * lda]
                }
            } else if r <= c {
                a_in[a_base + r + c * lda]
            } else {
                a_in[a_base + c + r * lda]
            };
            s_a[off + r + c * n] = val;
            if comptime!(want_v) {
                s_v[off + r + c * n] = if r == c { F::new(1.0) } else { F::new(0.0) };
            }
            r += 1;
        }
        c += 1;
    }

    // Cyclic two-sided Jacobi sweeps.
    let mut sw = 0usize;
    while sw < comptime!(sweeps) {
        let mut p = 0usize;
        while p < n {
            let mut q = p + 1;
            while q < n {
                let app = s_a[off + p + p * n];
                let aqq = s_a[off + q + q * n];
                let apq = s_a[off + p + q * n];
                let (cs, sn) = sym_jacobi_cs::<F>(app, aqq, apq, eps);
                if sn != F::new(0.0) {
                    // Rotate rows/cols p and q of symmetric A.
                    let mut i = 0usize;
                    while i < n {
                        if i != p && i != q {
                            let aip = s_a[off + i + p * n];
                            let aiq = s_a[off + i + q * n];
                            let np_v = cs * aip - sn * aiq;
                            let nq_v = sn * aip + cs * aiq;
                            s_a[off + i + p * n] = np_v;
                            s_a[off + p + i * n] = np_v;
                            s_a[off + i + q * n] = nq_v;
                            s_a[off + q + i * n] = nq_v;
                        }
                        i += 1;
                    }
                    let c2 = cs * cs;
                    let s2 = sn * sn;
                    let two_cs = F::new(2.0) * cs * sn * apq;
                    s_a[off + p + p * n] = c2 * app - two_cs + s2 * aqq;
                    s_a[off + q + q * n] = s2 * app + two_cs + c2 * aqq;
                    s_a[off + p + q * n] = F::new(0.0);
                    s_a[off + q + p * n] = F::new(0.0);

                    if comptime!(want_v) {
                        let mut r = 0usize;
                        while r < n {
                            let vp = s_v[off + r + p * n];
                            let vq = s_v[off + r + q * n];
                            s_v[off + r + p * n] = cs * vp - sn * vq;
                            s_v[off + r + q * n] = sn * vp + cs * vq;
                            r += 1;
                        }
                    }
                }
                q += 1;
            }
            p += 1;
        }
        sw += 1;
    }

    // Sort eigenvalues ascending + permute columns of V (selection sort on n <= 4).
    let mut i = 0usize;
    while i < n {
        let mut min_j = i;
        let mut min_val = s_a[off + i + i * n];
        let mut j = i + 1;
        while j < n {
            let v = s_a[off + j + j * n];
            if v < min_val {
                min_val = v;
                min_j = j;
            }
            j += 1;
        }
        if min_j != i {
            let tmp = s_a[off + i + i * n];
            s_a[off + i + i * n] = min_val;
            s_a[off + min_j + min_j * n] = tmp;
            if comptime!(want_v) {
                let mut r = 0usize;
                while r < n {
                    let tv = s_v[off + r + i * n];
                    s_v[off + r + i * n] = s_v[off + r + min_j * n];
                    s_v[off + r + min_j * n] = tv;
                    r += 1;
                }
            }
        }
        w_out[w_base + i] = s_a[off + i + i * n];
        if comptime!(want_v) {
            let mut r = 0usize;
            while r < n {
                v_out[v_base + r + i * ldv] = s_v[off + r + i * n];
                r += 1;
            }
        }
        i += 1;
    }
}

/// Parallel 2D-CTA Brent–Luk round-robin SMEM Jacobi symmetric eigensolver for `5 <= n <= 32`:
/// 1 CTA of `(kt_dim, num_pairs)` threads per matrix (`32` for `n<=8`, `128` for `n<=16`,
/// `256` for `n<=32`), bank-conflict-free `max_n + 1` SMEM stride, and WGSL-uniform early skip.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn syevd_batched_smem_kernel<F: Float + CubeElement>(
    a_in: &Array<F>,
    w_out: &mut Array<F>,
    v_out: &mut Array<F>,
    batch_count_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    stride_w_u32: u32,
    ldv_u32: u32,
    stride_v_u32: u32,
    grid_x_u32: u32,
    eps: F,
    #[comptime] max_n: usize,
    #[comptime] kt_dim: usize,
    #[comptime] num_pairs: usize,
    #[comptime] is_lower: bool,
    #[comptime] want_v: bool,
    #[comptime] sweeps: usize,
) {
    let kt = UNIT_POS_X as usize;
    let pair = UNIT_POS_Y as usize;
    let tid = pair * comptime!(kt_dim) + kt;
    let total_threads = comptime!(kt_dim * num_pairs);
    let ld_s = comptime!(max_n + 1);

    let b = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = b < batch_count_u32 as usize;

    let n = n_u32 as usize;
    let half = (n + 1) / 2;
    let np = half * 2; // uniform even padded order
    let lda = lda_u32 as usize;
    let a_base = b * (stride_a_u32 as usize);
    let w_base = b * (stride_w_u32 as usize);
    let ldv = ldv_u32 as usize;
    let v_base = b * (stride_v_u32 as usize);

    let s_a_len = comptime!(ld_s * max_n);
    let s_v_len = comptime!(if want_v { ld_s * max_n } else { 1usize });
    let mut s_a = SharedMemory::<F>::new(s_a_len);
    let mut s_v = SharedMemory::<F>::new(s_v_len);
    let mut s_p = SharedMemory::<u32>::new(num_pairs);
    let mut s_q = SharedMemory::<u32>::new(num_pairs);
    let mut s_c = SharedMemory::<F>::new(num_pairs);
    let mut s_s = SharedMemory::<F>::new(num_pairs);
    let mut s_perm = SharedMemory::<u32>::new(max_n);
    let mut s_rot_any = SharedMemory::<u32>::new(num_pairs);
    let mut s_done = SharedMemory::<u32>::new(2usize);

    if tid == 0 {
        s_done[0] = 0u32;
    }
    if valid {
        let total = n * n;
        let mut idx = tid;
        while idx < total {
            let r = idx % n;
            let c = idx / n;
            let val = if comptime!(is_lower) {
                if r >= c {
                    a_in[a_base + r + c * lda]
                } else {
                    a_in[a_base + c + r * lda]
                }
            } else if r <= c {
                a_in[a_base + r + c * lda]
            } else {
                a_in[a_base + c + r * lda]
            };
            s_a[r + c * ld_s] = val;
            if comptime!(want_v) {
                s_v[r + c * ld_s] = if r == c { F::new(1.0) } else { F::new(0.0) };
            }
            idx += total_threads;
        }
    }
    sync_cube();

    let rounds = np - 1;
    let mut sw = 0usize;
    while sw < comptime!(sweeps) {
        if tid < comptime!(num_pairs) {
            s_rot_any[tid] = 0u32;
        }
        sync_cube();

        let mut r_idx = 0usize;
        while r_idx < rounds {
            // 1. Compute all `half` disjoint rotation angles `(p, q, c, s)` in parallel (`kt == 0`).
            if valid && s_done[0] == 0u32 && kt == 0 && pair < half {
                let mut ia = 0usize;
                if pair != 0 {
                    ia = 1 + ((pair + r_idx - 1) % rounds);
                }
                let ib = 1 + ((np - 2 - pair + r_idx) % rounds);
                let p = if ia < ib { ia } else { ib };
                let q = if ia < ib { ib } else { ia };
                s_p[pair] = p as u32;
                s_q[pair] = q as u32;
                if q < n {
                    let (cs, sn) = sym_jacobi_cs::<F>(
                        s_a[p + p * ld_s],
                        s_a[q + q * ld_s],
                        s_a[p + q * ld_s],
                        eps,
                    );
                    s_c[pair] = cs;
                    s_s[pair] = sn;
                    if sn != F::new(0.0) {
                        s_rot_any[pair] = 1u32;
                    }
                } else {
                    s_c[pair] = F::new(1.0);
                    s_s[pair] = F::new(0.0);
                }
            }
            sync_cube();

            // 2. Apply left row rotations in parallel across `(pair, kt)`.
            if valid && s_done[0] == 0u32 && pair < half {
                let p = s_p[pair] as usize;
                let q = s_q[pair] as usize;
                let cs = s_c[pair];
                let sn = s_s[pair];
                if q < n && sn != F::new(0.0) {
                    let mut col = kt;
                    while col < n {
                        let ap = s_a[p + col * ld_s];
                        let aq = s_a[q + col * ld_s];
                        s_a[p + col * ld_s] = cs * ap - sn * aq;
                        s_a[q + col * ld_s] = sn * ap + cs * aq;
                        col += comptime!(kt_dim);
                    }
                }
            }
            sync_cube();

            // 3. Apply right column rotations on A (and V) in parallel across `(pair, kt)`.
            if valid && s_done[0] == 0u32 && pair < half {
                let p = s_p[pair] as usize;
                let q = s_q[pair] as usize;
                let cs = s_c[pair];
                let sn = s_s[pair];
                if q < n && sn != F::new(0.0) {
                    let mut row = kt;
                    while row < n {
                        let ap = s_a[row + p * ld_s];
                        let aq = s_a[row + q * ld_s];
                        let np_val = if row == q {
                            F::new(0.0)
                        } else {
                            cs * ap - sn * aq
                        };
                        let nq_val = if row == p {
                            F::new(0.0)
                        } else {
                            sn * ap + cs * aq
                        };
                        s_a[row + p * ld_s] = np_val;
                        s_a[row + q * ld_s] = nq_val;
                        row += comptime!(kt_dim);
                    }
                    if comptime!(want_v) {
                        let mut row = kt;
                        while row < n {
                            let vp = s_v[row + p * ld_s];
                            let vq = s_v[row + q * ld_s];
                            s_v[row + p * ld_s] = cs * vp - sn * vq;
                            s_v[row + q * ld_s] = sn * vp + cs * vq;
                            row += comptime!(kt_dim);
                        }
                    }
                }
            }
            sync_cube();

            r_idx += 1;
        }

        if valid && s_done[0] == 0u32 && tid == 0 {
            let mut any: u32 = 0u32;
            let mut i = 0usize;
            while i < half {
                any |= s_rot_any[i];
                i += 1;
            }
            if any == 0u32 {
                s_done[0] = 1u32;
            }
        }
        sync_cube();

        sw += 1;
    }

    // Compute ascending sort permutation on thread 0 (`n <= 32`).
    if valid && tid == 0 {
        let mut i = 0usize;
        while i < n {
            s_perm[i] = i as u32;
            i += 1;
        }
        let mut i2 = 0usize;
        while i2 < n {
            let mut min_j = i2;
            let p_i2 = s_perm[i2] as usize;
            let mut min_v = s_a[p_i2 + p_i2 * ld_s];
            let mut j = i2 + 1;
            while j < n {
                let p_j = s_perm[j] as usize;
                let vv = s_a[p_j + p_j * ld_s];
                if vv < min_v {
                    min_v = vv;
                    min_j = j;
                }
                j += 1;
            }
            if min_j != i2 {
                let tmp = s_perm[i2];
                s_perm[i2] = s_perm[min_j];
                s_perm[min_j] = tmp;
            }
            i2 += 1;
        }
    }
    sync_cube();

    if valid {
        if tid < n {
            let src_idx = s_perm[tid] as usize;
            w_out[w_base + tid] = s_a[src_idx + src_idx * ld_s];
        }
        if comptime!(want_v) {
            let total = n * n;
            let mut idx = tid;
            while idx < total {
                let r = idx % n;
                let c = idx / n;
                let src_c = s_perm[c] as usize;
                v_out[v_base + r + c * ldv] = s_v[r + src_c * ld_s];
                idx += total_threads;
            }
        }
    }
}

/// Strided-batched symmetric eigensolver (`syevd_strided_batched`), computing ascending
/// eigenvalues and optional orthonormal eigenvectors for every matrix in `a`.
///
/// - `n <= 4`: 1-thread-per-matrix warp-packed Jacobi (`32` matrices/CTA, zero barriers).
/// - `5 <= n <= 32`: 2D-CTA parallel Brent–Luk round-robin SMEM Jacobi (`1` CTA/matrix).
/// - `n > 32`: falls back to per-matrix [`syevd`] so arbitrary dimensions work seamlessly.
pub fn syevd_strided_batched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    job: EigJob,
    a: &BatchedDenseMatrix<R, F>,
) -> Result<BatchedEigenResult<R, F>> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "syevd_strided_batched requires square matrices, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    let nb = a.batch_count();
    let want_v = job == EigJob::ValuesAndVectors;
    let eigenvalues = BatchedDenseMatrix::<R, F>::uninit(client, nb, n, 1);
    let eigenvectors = if want_v {
        Some(BatchedDenseMatrix::<R, F>::uninit(client, nb, n, n))
    } else {
        None
    };

    if nb == 0 || n == 0 {
        return Ok(BatchedEigenResult {
            eigenvalues,
            eigenvectors,
        });
    }

    let is_f32 = size_of::<F>() == 4;
    let eps = if is_f32 {
        F::new(1.0e-7)
    } else {
        F::new(1.0e-15)
    };
    let is_lower = uplo == Uplo::Lower;
    let dummy_v = if !want_v {
        Some(BatchedDenseMatrix::<R, F>::uninit(client, 1, 1, 1))
    } else {
        None
    };
    let v_ref = eigenvectors
        .as_ref()
        .unwrap_or_else(|| dummy_v.as_ref().unwrap());

    if n <= 4 {
        let num_blocks = nb.div_ceil(32);
        let (cc, gx) = grid_2d(num_blocks);
        let sweeps = if is_f32 { 7usize } else { 10usize };
        unsafe {
            syevd_batched_tiny_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                CubeDim::new_1d(32),
                a.as_array_arg(),
                eigenvalues.as_array_arg(),
                v_ref.as_array_arg(),
                nb as u32,
                n as u32,
                a.ld() as u32,
                a.stride() as u32,
                eigenvalues.stride() as u32,
                v_ref.ld() as u32,
                v_ref.stride() as u32,
                gx,
                eps,
                is_lower,
                want_v,
                sweeps,
            );
        }
        return Ok(BatchedEigenResult {
            eigenvalues,
            eigenvectors,
        });
    }

    if n <= 32 {
        let (cc, gx) = grid_2d(nb);
        let (max_n, kt_dim, num_pairs) = if n <= 8 {
            (8usize, 8usize, 4usize)
        } else if n <= 16 {
            (16usize, 16usize, 8usize)
        } else {
            (32usize, 16usize, 16usize)
        };
        let sweeps = if is_f32 { 8usize } else { 11usize };
        unsafe {
            syevd_batched_smem_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                CubeDim::new_2d(kt_dim as u32, num_pairs as u32),
                a.as_array_arg(),
                eigenvalues.as_array_arg(),
                v_ref.as_array_arg(),
                nb as u32,
                n as u32,
                a.ld() as u32,
                a.stride() as u32,
                eigenvalues.stride() as u32,
                v_ref.ld() as u32,
                v_ref.stride() as u32,
                gx,
                eps,
                max_n,
                kt_dim,
                num_pairs,
                is_lower,
                want_v,
                sweeps,
            );
        }
        return Ok(BatchedEigenResult {
            eigenvalues,
            eigenvectors,
        });
    }

    // General fallback for `n > 32`: run `syevd` per matrix.
    let all_a = a.to_col_major_vec(client)?;
    let mut all_w = Vec::with_capacity(nb * n);
    let mut all_v = if want_v {
        Vec::with_capacity(nb * n * n)
    } else {
        Vec::new()
    };
    for b in 0..nb {
        let a_mat = DenseMatrix::from_col_major(client, n, n, &all_a[b * n * n..(b + 1) * n * n])?;
        let res = syevd(client, job, uplo, &a_mat)?;
        all_w.extend_from_slice(&res.eigenvalues.to_vec(client)?);
        if let Some(ev) = res.eigenvectors {
            all_v.extend_from_slice(&ev.to_col_major_vec(client)?);
        }
    }
    let eigenvalues = BatchedDenseMatrix::from_col_major(client, nb, n, 1, &all_w)?;
    let eigenvectors = if want_v {
        Some(BatchedDenseMatrix::from_col_major(client, nb, n, n, &all_v)?)
    } else {
        None
    };
    Ok(BatchedEigenResult {
        eigenvalues,
        eigenvectors,
    })
}

// ============================================================================
// 7. Strided-Batched Small SVD (`gesvd_strided_batched`)
// ============================================================================

/// Output of [`gesvd_strided_batched`].
pub struct BatchedSvdResult<R: Runtime, F: Float> {
    /// Optional left singular vectors `U` (`batch_count`, `m x k` for `Thin` or `m x m` for `All`).
    pub u: Option<BatchedDenseMatrix<R, F>>,
    /// Descending singular values per batch matrix (`batch_count`, `k x 1`, `k = min(m, n)`).
    pub s: BatchedDenseMatrix<R, F>,
    /// Optional transposed right singular vectors `V^T` (`batch_count`, `k x n` for `Thin` or
    /// `n x n` for `All`).
    pub vt: Option<BatchedDenseMatrix<R, F>>,
}

/// 1-thread-per-matrix one-sided Hestenes Jacobi SVD for tiny matrices (`m >= n`, `m <= 4`,
/// e.g. `3x3` FEM deformation gradients / polar decomposition and `4x4` transforms).
/// 32 independent matrices per CTA, zero barriers, `<= 8 KB` SMEM even in `f64`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gesvd_batched_tiny_kernel<F: Float + CubeElement>(
    a_in: &Array<F>,
    u_out: &mut Array<F>,
    s_out: &mut Array<F>,
    vt_out: &mut Array<F>,
    batch_count_u32: u32,
    m_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    ldu_u32: u32,
    stride_u_u32: u32,
    stride_s_u32: u32,
    ldvt_u32: u32,
    stride_vt_u32: u32,
    grid_x_u32: u32,
    eps: F,
    #[comptime] want_u: bool,
    #[comptime] u_all: bool,
    #[comptime] want_vt: bool,
    #[comptime] transposed_input: bool,
    #[comptime] sweeps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let b = bid * 32 + tid;
    if b >= batch_count_u32 as usize {
        terminate!();
    }

    // Internal dimensions always satisfy `m >= n` (if `transposed_input`, we read `A^T`).
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let a_base = b * (stride_a_u32 as usize);
    let ldu = ldu_u32 as usize;
    let u_base = b * (stride_u_u32 as usize);
    let s_base = b * (stride_s_u32 as usize);
    let ldvt = ldvt_u32 as usize;
    let vt_base = b * (stride_vt_u32 as usize);

    // 32 matrices * 16 floats each = 512 floats (2 KB f32, 4 KB f64).
    let mut s_u = SharedMemory::<F>::new(512usize);
    let mut s_v = SharedMemory::<F>::new(512usize);
    let mut s_sig = SharedMemory::<F>::new(128usize); // 32 * 4
    let off = tid * 16;
    let soff = tid * 4;

    // Load A (or A^T) into s_u (`m x n`) and initialize s_v = I_n.
    let mut c = 0usize;
    while c < n {
        let mut r = 0usize;
        while r < m {
            let val = if comptime!(transposed_input) {
                a_in[a_base + c + r * lda]
            } else {
                a_in[a_base + r + c * lda]
            };
            s_u[off + r + c * m] = val;
            r += 1;
        }
        let mut rv = 0usize;
        while rv < n {
            s_v[off + rv + c * n] = if rv == c { F::new(1.0) } else { F::new(0.0) };
            rv += 1;
        }
        c += 1;
    }

    // One-sided Jacobi sweeps orthogonalizing columns of U.
    let mut sw = 0usize;
    while sw < comptime!(sweeps) {
        let mut p = 0usize;
        while p < n {
            let mut q = p + 1;
            while q < n {
                let mut g_pp = F::new(0.0);
                let mut g_qq = F::new(0.0);
                let mut g_pq = F::new(0.0);
                let mut r = 0usize;
                while r < m {
                    let up = s_u[off + r + p * m];
                    let uq = s_u[off + r + q * m];
                    g_pp += up * up;
                    g_qq += uq * uq;
                    g_pq += up * uq;
                    r += 1;
                }
                let (cs, sn) = sym_jacobi_cs::<F>(g_pp, g_qq, g_pq, eps);
                if sn != F::new(0.0) {
                    let mut r2 = 0usize;
                    while r2 < m {
                        let up = s_u[off + r2 + p * m];
                        let uq = s_u[off + r2 + q * m];
                        s_u[off + r2 + p * m] = cs * up - sn * uq;
                        s_u[off + r2 + q * m] = sn * up + cs * uq;
                        r2 += 1;
                    }
                    let mut r3 = 0usize;
                    while r3 < n {
                        let vp = s_v[off + r3 + p * n];
                        let vq = s_v[off + r3 + q * n];
                        s_v[off + r3 + p * n] = cs * vp - sn * vq;
                        s_v[off + r3 + q * n] = sn * vp + cs * vq;
                        r3 += 1;
                    }
                }
                q += 1;
            }
            p += 1;
        }
        sw += 1;
    }

    // Column norms -> singular values.
    let mut j = 0usize;
    while j < n {
        let mut nsq = F::new(0.0);
        let mut r = 0usize;
        while r < m {
            let v = s_u[off + r + j * m];
            nsq += v * v;
            r += 1;
        }
        s_sig[soff + j] = F::sqrt(nsq);
        j += 1;
    }

    // Sort singular values DESCENDING and swap columns of U and V accordingly.
    let mut i = 0usize;
    while i < n {
        let mut max_j = i;
        let mut max_v = s_sig[soff + i];
        let mut j2 = i + 1;
        while j2 < n {
            let vv = s_sig[soff + j2];
            if vv > max_v {
                max_v = vv;
                max_j = j2;
            }
            j2 += 1;
        }
        if max_j != i {
            let ts = s_sig[soff + i];
            s_sig[soff + i] = max_v;
            s_sig[soff + max_j] = ts;
            let mut r = 0usize;
            while r < m {
                let tu = s_u[off + r + i * m];
                s_u[off + r + i * m] = s_u[off + r + max_j * m];
                s_u[off + r + max_j * m] = tu;
                r += 1;
            }
            let mut r2 = 0usize;
            while r2 < n {
                let tv = s_v[off + r2 + i * n];
                s_v[off + r2 + i * n] = s_v[off + r2 + max_j * n];
                s_v[off + r2 + max_j * n] = tv;
                r2 += 1;
            }
        }
        s_out[s_base + i] = s_sig[soff + i];
        i += 1;
    }

    // Normalize U columns (with Gram-Schmidt completion for zero singular values or All mode).
    let u_cols_needed = if comptime!(u_all) { m } else { n };
    if comptime!(want_u) {
        let mut col = 0usize;
        while col < u_cols_needed {
            let mut needs_complete = true;
            if col < n {
                needs_complete = s_sig[soff + col] <= eps * (s_sig[soff] + F::new(1.0e-30));
            }
            if !needs_complete {
                let inv = F::new(1.0) / s_sig[soff + col];
                let mut r = 0usize;
                while r < m {
                    s_u[off + r + col * m] = s_u[off + r + col * m] * inv;
                    r += 1;
                }
            } else {
                // Find canonical basis vector e_e0 with largest orthogonal projection against 0..col.
                let mut best_norm = F::new(-1.0);
                let mut best_e = 0usize;
                let mut e0 = 0usize;
                while e0 < m {
                    let mut proj_sq = F::new(0.0);
                    let mut prev = 0usize;
                    while prev < col {
                        let c_val = s_u[off + e0 + prev * m];
                        proj_sq += c_val * c_val;
                        prev += 1;
                    }
                    let rem = F::new(1.0) - proj_sq;
                    if rem > best_norm {
                        best_norm = rem;
                        best_e = e0;
                    }
                    e0 += 1;
                }
                let mut r = 0usize;
                while r < m {
                    s_u[off + r + col * m] = if r == best_e { F::new(1.0) } else { F::new(0.0) };
                    r += 1;
                }
                // Two CGS2 passes against columns 0..col.
                #[unroll]
                for _pass in 0..2usize {
                    let mut prev = 0usize;
                    while prev < col {
                        let mut dot = F::new(0.0);
                        let mut rr = 0usize;
                        while rr < m {
                            dot += s_u[off + rr + prev * m] * s_u[off + rr + col * m];
                            rr += 1;
                        }
                        let mut rr2 = 0usize;
                        while rr2 < m {
                            let up = s_u[off + rr2 + prev * m]; s_u[off + rr2 + col * m] -= dot * up;
                            rr2 += 1;
                        }
                        prev += 1;
                    }
                }
                let mut nsq = F::new(0.0);
                let mut rr = 0usize;
                while rr < m {
                    let val = s_u[off + rr + col * m];
                    nsq += val * val;
                    rr += 1;
                }
                let inv = if nsq > F::new(0.0) {
                    F::new(1.0) / F::sqrt(nsq)
                } else {
                    F::new(0.0)
                };
                let mut rr2 = 0usize;
                while rr2 < m {
                    s_u[off + rr2 + col * m] = s_u[off + rr2 + col * m] * inv;
                    rr2 += 1;
                }
            }
            col += 1;
        }
    }

    // Write outputs (handling transposed_input: if A was m_orig < n_orig, internal U is V_orig
    // and internal V is U_orig!).
    if comptime!(!transposed_input) {
        if comptime!(want_u) {
            let mut c2 = 0usize;
            while c2 < u_cols_needed {
                let mut r2 = 0usize;
                while r2 < m {
                    u_out[u_base + r2 + c2 * ldu] = s_u[off + r2 + c2 * m];
                    r2 += 1;
                }
                c2 += 1;
            }
        }
        if comptime!(want_vt) {
            // Vt[row, col] = V[col, row]
            let mut r2 = 0usize;
            while r2 < n {
                let mut c2 = 0usize;
                while c2 < n {
                    vt_out[vt_base + r2 + c2 * ldvt] = s_v[off + c2 + r2 * n];
                    c2 += 1;
                }
                r2 += 1;
            }
        }
    } else {
        // Original matrix was A_orig (`n x m`, `n < m`), we factored A_orig^T (`m x n`) = s_u * S * s_v^T.
        // Thus A_orig = s_v * S * s_u^T => U_orig = s_v (`n x n`), Vt_orig = s_u^T (`u_cols_needed x m`).
        if comptime!(want_vt) {
            // Here `want_vt` corresponds to `u_out` (internal s_v -> U_orig) and `want_u` -> Vt_orig!
            // Caller passes `u_out` as U_orig (`n x n`) and `vt_out` as Vt_orig (`u_cols_needed x m`).
            let mut c2 = 0usize;
            while c2 < n {
                let mut r2 = 0usize;
                while r2 < n {
                    u_out[u_base + r2 + c2 * ldu] = s_v[off + r2 + c2 * n];
                    r2 += 1;
                }
                c2 += 1;
            }
        }
        if comptime!(want_u) {
            // Vt_orig[row, col] = s_u[col, row]
            let mut r2 = 0usize;
            while r2 < u_cols_needed {
                let mut c2 = 0usize;
                while c2 < m {
                    vt_out[vt_base + r2 + c2 * ldvt] = s_u[off + c2 + r2 * m];
                    c2 += 1;
                }
                r2 += 1;
            }
        }
    }
}

/// Parallel 2D-CTA Brent–Luk round-robin SMEM one-sided Jacobi SVD for `m >= n`, `m <= 32, n <= 32`:
/// 1 CTA of `(kt_dim, num_pairs)` threads per matrix (`32` for `m<=8`, `128` for `m<=16`,
/// `256` for `m<=32`), parallel Gram reduction, bank-conflict-free `max_dim + 1` SMEM stride,
/// and strictly WGSL-uniform barriers.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn gesvd_batched_smem_kernel<F: Float + CubeElement>(
    a_in: &Array<F>,
    u_out: &mut Array<F>,
    s_out: &mut Array<F>,
    vt_out: &mut Array<F>,
    batch_count_u32: u32,
    m_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    ldu_u32: u32,
    stride_u_u32: u32,
    stride_s_u32: u32,
    ldvt_u32: u32,
    stride_vt_u32: u32,
    grid_x_u32: u32,
    eps: F,
    #[comptime] max_dim: usize,
    #[comptime] kt_dim: usize,
    #[comptime] num_pairs: usize,
    #[comptime] want_u: bool,
    #[comptime] u_all: bool,
    #[comptime] want_vt: bool,
    #[comptime] transposed_input: bool,
    #[comptime] sweeps: usize,
) {
    let kt = UNIT_POS_X as usize;
    let pair = UNIT_POS_Y as usize;
    let tid = pair * comptime!(kt_dim) + kt;
    let total_threads = comptime!(kt_dim * num_pairs);
    let ld_s = comptime!(max_dim + 1);

    let b = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = b < batch_count_u32 as usize;

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let half = (n + 1) / 2;
    let np = half * 2;
    let lda = lda_u32 as usize;
    let a_base = b * (stride_a_u32 as usize);
    let ldu = ldu_u32 as usize;
    let u_base = b * (stride_u_u32 as usize);
    let s_base = b * (stride_s_u32 as usize);
    let ldvt = ldvt_u32 as usize;
    let vt_base = b * (stride_vt_u32 as usize);

    let s_u_len = comptime!(ld_s * max_dim);
    let s_v_len = comptime!(if want_vt { ld_s * max_dim } else { 1usize });
    let mut s_u = SharedMemory::<F>::new(s_u_len);
    let mut s_v = SharedMemory::<F>::new(s_v_len);
    let mut s_gpp = SharedMemory::<F>::new(total_threads);
    let mut s_gqq = SharedMemory::<F>::new(total_threads);
    let mut s_gpq = SharedMemory::<F>::new(total_threads);
    let mut s_c = SharedMemory::<F>::new(num_pairs);
    let mut s_s = SharedMemory::<F>::new(num_pairs);
    let mut s_sig = SharedMemory::<F>::new(max_dim);
    let mut s_perm = SharedMemory::<u32>::new(max_dim);
    let mut s_rot_any = SharedMemory::<u32>::new(num_pairs);
    let mut s_done = SharedMemory::<u32>::new(2usize);

    if tid == 0 {
        s_done[0] = 0u32;
    }
    if valid {
        let mn = m * n;
        let mut idx = tid;
        while idx < mn {
            let r = idx % m;
            let c = idx / m;
            let val = if comptime!(transposed_input) {
                a_in[a_base + c + r * lda]
            } else {
                a_in[a_base + r + c * lda]
            };
            s_u[r + c * ld_s] = val;
            idx += total_threads;
        }
        if comptime!(want_vt) {
            let nn = n * n;
            let mut idx2 = tid;
            while idx2 < nn {
                let r = idx2 % n;
                let c = idx2 / n;
                s_v[r + c * ld_s] = if r == c { F::new(1.0) } else { F::new(0.0) };
                idx2 += total_threads;
            }
        }
    }
    sync_cube();

    // Parallel Brent-Luk round-robin one-sided Jacobi sweeps across `(pair, kt)`.
    let mut rounds = 1usize;
    if np > 1 {
        rounds = np - 1;
    }
    let mut sw = 0usize;
    while sw < comptime!(sweeps) {
        if tid < comptime!(num_pairs) {
            s_rot_any[tid] = 0u32;
        }
        sync_cube();

        let mut r_idx = 0usize;
        while r_idx < rounds {
            // Compute disjoint pair `(p, q)` directly from `(pair, r_idx)`.
            let mut p = 0usize;
            let mut q = n;
            if valid && s_done[0] == 0u32 && n > 1 && pair < half {
                let mut ia = 0usize;
                if pair != 0 {
                    ia = 1 + ((pair + r_idx - 1) % rounds);
                }
                let ib = 1 + ((np - 2 - pair + r_idx) % rounds);
                p = if ia < ib { ia } else { ib };
                q = if ia < ib { ib } else { ia };
            }

            // 1. Parallel partial Gram inner products across `kt`.
            let mut g_pp = F::new(0.0);
            let mut g_qq = F::new(0.0);
            let mut g_pq = F::new(0.0);
            if valid && s_done[0] == 0u32 && n > 1 && pair < half && q < n {
                let mut r = kt;
                while r < m {
                    let up = s_u[r + p * ld_s];
                    let uq = s_u[r + q * ld_s];
                    g_pp += up * up;
                    g_qq += uq * uq;
                    g_pq += up * uq;
                    r += comptime!(kt_dim);
                }
            }
            s_gpp[tid] = g_pp;
            s_gqq[tid] = g_qq;
            s_gpq[tid] = g_pq;
            sync_cube();

            // 2. Reduce `kt_dim` partial sums on `kt == 0` per pair and compute Jacobi angle.
            if valid && s_done[0] == 0u32 && n > 1 && pair < half && kt == 0 {
                if q < n {
                    let base = pair * comptime!(kt_dim);
                    let mut sum_pp = F::new(0.0);
                    let mut sum_qq = F::new(0.0);
                    let mut sum_pq = F::new(0.0);
                    let mut i = 0usize;
                    while i < comptime!(kt_dim) {
                        sum_pp += s_gpp[base + i];
                        sum_qq += s_gqq[base + i];
                        sum_pq += s_gpq[base + i];
                        i += 1;
                    }
                    let (cs, sn) = sym_jacobi_cs::<F>(sum_pp, sum_qq, sum_pq, eps);
                    s_c[pair] = cs;
                    s_s[pair] = sn;
                    if sn != F::new(0.0) {
                        s_rot_any[pair] = 1u32;
                    }
                } else {
                    s_c[pair] = F::new(1.0);
                    s_s[pair] = F::new(0.0);
                }
            }
            sync_cube();

            // 3. Apply right rotations to columns `(p, q)` of `s_u` and `s_v` in parallel across `(pair, kt)`.
            if valid && s_done[0] == 0u32 && n > 1 && pair < half && q < n {
                let cs = s_c[pair];
                let sn = s_s[pair];
                if sn != F::new(0.0) {
                    let mut r2 = kt;
                    while r2 < m {
                        let up = s_u[r2 + p * ld_s];
                        let uq = s_u[r2 + q * ld_s];
                        s_u[r2 + p * ld_s] = cs * up - sn * uq;
                        s_u[r2 + q * ld_s] = sn * up + cs * uq;
                        r2 += comptime!(kt_dim);
                    }
                    if comptime!(want_vt) {
                        let mut r3 = kt;
                        while r3 < n {
                            let vp = s_v[r3 + p * ld_s];
                            let vq = s_v[r3 + q * ld_s];
                            s_v[r3 + p * ld_s] = cs * vp - sn * vq;
                            s_v[r3 + q * ld_s] = sn * vp + cs * vq;
                            r3 += comptime!(kt_dim);
                        }
                    }
                }
            }
            sync_cube();
            r_idx += 1;
        }

        if valid && s_done[0] == 0u32 && tid == 0 {
            let mut any: u32 = 0u32;
            let mut i = 0usize;
            while i < half {
                any |= s_rot_any[i];
                i += 1;
            }
            if any == 0u32 {
                s_done[0] = 1u32;
            }
        }
        sync_cube();

        sw += 1;
    }

    // Compute singular values in parallel across columns 0..n.
    if valid && tid < n {
        let mut nsq = F::new(0.0);
        let mut r = 0usize;
        while r < m {
            let v = s_u[r + tid * ld_s];
            nsq += v * v;
            r += 1;
        }
        s_sig[tid] = F::sqrt(nsq);
        s_perm[tid] = tid as u32;
    }
    sync_cube();

    // Sort descending permutation on thread 0.
    if valid && tid == 0 {
        let mut i = 0usize;
        while i < n {
            let mut max_j = i;
            let mut max_v = s_sig[s_perm[i] as usize];
            let mut j = i + 1;
            while j < n {
                let vv = s_sig[s_perm[j] as usize];
                if vv > max_v {
                    max_v = vv;
                    max_j = j;
                }
                j += 1;
            }
            if max_j != i {
                let tmp = s_perm[i];
                s_perm[i] = s_perm[max_j];
                s_perm[max_j] = tmp;
            }
            i += 1;
        }
    }
    sync_cube();

    if valid && tid < n {
        let src_j = s_perm[tid] as usize;
        s_out[s_base + tid] = s_sig[src_j];
    }

    // Normalize non-zero columns of s_u in place.
    let s_max = if valid {
        s_sig[s_perm[0] as usize]
    } else {
        F::new(0.0)
    };
    let tol = eps * (s_max + F::new(1.0e-30));

    if valid && comptime!(want_u) && tid < n {
        let sg = s_sig[tid];
        if sg > tol {
            let inv = F::new(1.0) / sg;
            let mut r = 0usize;
            while r < m {
                s_u[r + tid * ld_s] = s_u[r + tid * ld_s] * inv;
                r += 1;
            }
        }
    }
    sync_cube();

    // Write sorted U (completing any zero singular values or All columns via CGS2 on thread 0).
    let u_cols_needed = if comptime!(u_all) { m } else { n };
    if valid && comptime!(want_u) {
        let mut idx = tid;
        let mn = m * n;
        while idx < mn {
            let r = idx % m;
            let c = idx / m;
            let src_c = s_perm[c] as usize;
            let val = s_u[r + src_c * ld_s];
            if comptime!(!transposed_input) {
                u_out[u_base + r + c * ldu] = val;
            } else {
                vt_out[vt_base + c + r * ldvt] = val;
            }
            idx += total_threads;
        }
    }
    sync_cube();

    // Complete any zero singular columns or extra `n..m` columns in `All` mode on thread 0.
    if valid && comptime!(want_u) && tid == 0 {
        let mut col = 0usize;
        while col < u_cols_needed {
            let mut needs_comp = true;
            if col < n {
                needs_comp = s_sig[s_perm[col] as usize] <= tol;
            }
            if needs_comp {
                let mut best_rem = F::new(-1.0);
                let mut best_e = 0usize;
                let mut e0 = 0usize;
                while e0 < m {
                    let mut psq = F::new(0.0);
                    let mut prev = 0usize;
                    while prev < col {
                        let cv = if comptime!(!transposed_input) {
                            u_out[u_base + e0 + prev * ldu]
                        } else {
                            vt_out[vt_base + prev + e0 * ldvt]
                        };
                        psq += cv * cv;
                        prev += 1;
                    }
                    let rem = F::new(1.0) - psq;
                    if rem > best_rem {
                        best_rem = rem;
                        best_e = e0;
                    }
                    e0 += 1;
                }
                let mut r = 0usize;
                while r < m {
                    let v0 = if r == best_e { F::new(1.0) } else { F::new(0.0) };
                    if comptime!(!transposed_input) {
                        u_out[u_base + r + col * ldu] = v0;
                    } else {
                        vt_out[vt_base + col + r * ldvt] = v0;
                    }
                    r += 1;
                }
                #[unroll]
                for _pass in 0..2usize {
                    let mut prev = 0usize;
                    while prev < col {
                        let mut dot = F::new(0.0);
                        let mut rr = 0usize;
                        while rr < m {
                            let vp = if comptime!(!transposed_input) {
                                u_out[u_base + rr + prev * ldu]
                            } else {
                                vt_out[vt_base + prev + rr * ldvt]
                            };
                            let vc = if comptime!(!transposed_input) {
                                u_out[u_base + rr + col * ldu]
                            } else {
                                vt_out[vt_base + col + rr * ldvt]
                            };
                            dot += vp * vc;
                            rr += 1;
                        }
                        let mut rr2 = 0usize;
                        while rr2 < m {
                            let vp = if comptime!(!transposed_input) {
                                u_out[u_base + rr2 + prev * ldu]
                            } else {
                                vt_out[vt_base + prev + rr2 * ldvt]
                            };
                            if comptime!(!transposed_input) {
                                u_out[u_base + rr2 + col * ldu] -= dot * vp;
                            } else {
                                vt_out[vt_base + col + rr2 * ldvt] -= dot * vp;
                            }
                            rr2 += 1;
                        }
                        prev += 1;
                    }
                }
                let mut nsq = F::new(0.0);
                let mut rr = 0usize;
                while rr < m {
                    let vc = if comptime!(!transposed_input) {
                        u_out[u_base + rr + col * ldu]
                    } else {
                        vt_out[vt_base + col + rr * ldvt]
                    };
                    nsq += vc * vc;
                    rr += 1;
                }
                let inv = if nsq > F::new(0.0) {
                    F::new(1.0) / F::sqrt(nsq)
                } else {
                    F::new(0.0)
                };
                let mut rr2 = 0usize;
                while rr2 < m {
                    if comptime!(!transposed_input) {
                        u_out[u_base + rr2 + col * ldu] = u_out[u_base + rr2 + col * ldu] * inv;
                    } else {
                        vt_out[vt_base + col + rr2 * ldvt] =
                            vt_out[vt_base + col + rr2 * ldvt] * inv;
                    }
                    rr2 += 1;
                }
            }
            col += 1;
        }
    }

    // Write sorted V^T (or U_orig when transposed_input).
    if valid && comptime!(want_vt) {
        let nn = n * n;
        let mut idx = tid;
        while idx < nn {
            let r = idx % n;
            let c = idx / n;
            if comptime!(!transposed_input) {
                let src_col = s_perm[r] as usize;
                vt_out[vt_base + r + c * ldvt] = s_v[c + src_col * ld_s];
            } else {
                let src_col = s_perm[c] as usize;
                u_out[u_base + r + c * ldu] = s_v[r + src_col * ld_s];
            }
            idx += total_threads;
        }
    }
}

/// Strided-batched singular value decomposition (`gesvd_strided_batched`), computing descending
/// singular values and optional left (`U`) / right (`V^T`) singular vectors for every `m x n`
/// matrix in `a`.
///
/// - `m <= 4 && n <= 4` (`3x3`, `4x4` polar decomposition / robotics / vision): 1-thread-per-matrix
///   one-sided Hestenes Jacobi (`32` matrices/CTA, zero barriers).
/// - `m <= 32 && n <= 32`: 2D-CTA parallel Brent–Luk round-robin SMEM one-sided Jacobi (`1` CTA/matrix).
/// - Larger matrices: falls back to per-matrix [`gesvd`].
pub fn gesvd_strided_batched<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    job: SvdJob,
    a: &BatchedDenseMatrix<R, F>,
) -> Result<BatchedSvdResult<R, F>> {
    let nb = a.batch_count();
    let m_orig = a.nrows();
    let n_orig = a.ncols();
    let k = m_orig.min(n_orig);

    let want_vecs = job == SvdJob::Thin;
    let u_cols = if want_vecs { k } else { 0 };
    let vt_rows = if want_vecs { k } else { 0 };

    let s = BatchedDenseMatrix::<R, F>::uninit(client, nb, k, 1);
    let u = if want_vecs {
        Some(BatchedDenseMatrix::<R, F>::uninit(client, nb, m_orig, u_cols))
    } else {
        None
    };
    let vt = if want_vecs {
        Some(BatchedDenseMatrix::<R, F>::uninit(client, nb, vt_rows, n_orig))
    } else {
        None
    };

    if nb == 0 || k == 0 {
        return Ok(BatchedSvdResult { u, s, vt });
    }

    let transposed = m_orig < n_orig;
    let (m, n) = if transposed {
        (n_orig, m_orig)
    } else {
        (m_orig, n_orig)
    };
    let (want_int_u, int_u_all, want_int_vt) = (want_vecs, false, want_vecs);

    let is_f32 = size_of::<F>() == 4;
    let eps = if is_f32 {
        F::new(1.0e-7)
    } else {
        F::new(1.0e-15)
    };

    let dummy_u = if u.is_none() {
        Some(BatchedDenseMatrix::<R, F>::uninit(client, 1, 1, 1))
    } else {
        None
    };
    let dummy_vt = if vt.is_none() {
        Some(BatchedDenseMatrix::<R, F>::uninit(client, 1, 1, 1))
    } else {
        None
    };
    let u_ref = u.as_ref().unwrap_or_else(|| dummy_u.as_ref().unwrap());
    let vt_ref = vt.as_ref().unwrap_or_else(|| dummy_vt.as_ref().unwrap());

    if m <= 4 && n <= 4 {
        let num_blocks = nb.div_ceil(32);
        let (cc, gx) = grid_2d(num_blocks);
        let sweeps = if is_f32 { 8usize } else { 12usize };
        unsafe {
            gesvd_batched_tiny_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                CubeDim::new_1d(32),
                a.as_array_arg(),
                u_ref.as_array_arg(),
                s.as_array_arg(),
                vt_ref.as_array_arg(),
                nb as u32,
                m as u32,
                n as u32,
                a.ld() as u32,
                a.stride() as u32,
                u_ref.ld() as u32,
                u_ref.stride() as u32,
                s.stride() as u32,
                vt_ref.ld() as u32,
                vt_ref.stride() as u32,
                gx,
                eps,
                want_int_u,
                int_u_all,
                want_int_vt,
                transposed,
                sweeps,
            );
        }
        return Ok(BatchedSvdResult { u, s, vt });
    }

    if m <= 32 && n <= 32 {
        let (cc, gx) = grid_2d(nb);
        let (max_dim, kt_dim, num_pairs) = if m <= 8 {
            (8usize, 8usize, 4usize)
        } else if m <= 16 {
            (16usize, 16usize, 8usize)
        } else {
            (32usize, 16usize, 16usize)
        };
        let sweeps = if is_f32 { 10usize } else { 14usize };
        unsafe {
            gesvd_batched_smem_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                CubeDim::new_2d(kt_dim as u32, num_pairs as u32),
                a.as_array_arg(),
                u_ref.as_array_arg(),
                s.as_array_arg(),
                vt_ref.as_array_arg(),
                nb as u32,
                m as u32,
                n as u32,
                a.ld() as u32,
                a.stride() as u32,
                u_ref.ld() as u32,
                u_ref.stride() as u32,
                s.stride() as u32,
                vt_ref.ld() as u32,
                vt_ref.stride() as u32,
                gx,
                eps,
                max_dim,
                kt_dim,
                num_pairs,
                want_int_u,
                int_u_all,
                want_int_vt,
                transposed,
                sweeps,
            );
        }
        return Ok(BatchedSvdResult { u, s, vt });
    }

    // General fallback for `max(m, n) > 32`: run `gesvd` per matrix.
    let all_a = a.to_col_major_vec(client)?;
    let mut all_s = Vec::with_capacity(nb * k);
    let mut all_u = if want_vecs {
        Vec::with_capacity(nb * m_orig * u_cols)
    } else {
        Vec::new()
    };
    let mut all_vt = if want_vecs {
        Vec::with_capacity(nb * vt_rows * n_orig)
    } else {
        Vec::new()
    };
    let block_len = m_orig * n_orig;
    for b in 0..nb {
        let a_mat = DenseMatrix::from_col_major(
            client,
            m_orig,
            n_orig,
            &all_a[b * block_len..(b + 1) * block_len],
        )?;
        let res = gesvd(client, job, &a_mat)?;
        all_s.extend_from_slice(&res.singular_values.to_vec(client)?);
        if let Some(um) = res.u {
            all_u.extend_from_slice(&um.to_col_major_vec(client)?);
        }
        if let Some(vtm) = res.vt {
            all_vt.extend_from_slice(&vtm.to_col_major_vec(client)?);
        }
    }
    let s = BatchedDenseMatrix::from_col_major(client, nb, k, 1, &all_s)?;
    let u = if want_vecs {
        Some(BatchedDenseMatrix::from_col_major(
            client, nb, m_orig, u_cols, &all_u,
        )?)
    } else {
        None
    };
    let vt = if want_vecs {
        Some(BatchedDenseMatrix::from_col_major(
            client, nb, vt_rows, n_orig, &all_vt,
        )?)
    } else {
        None
    };
    Ok(BatchedSvdResult { u, s, vt })
}
