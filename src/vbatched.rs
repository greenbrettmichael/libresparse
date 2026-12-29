//! Variable-size batched dense BLAS/LAPACK (`*_vbatched`) and strided-batched small
//! spectral solvers (`syevd_strided_batched`, `gesvd_strided_batched`) on GPU.
//!
//! Designed for heterogeneous-dimension batches—such as variable-sized multifrontal supernode
//! frontal matrices, irregular Finite Element Method (FEM) element groups, and Variable Block
//! Sparse Row (VBSR) / multi-block graph diagonal preconditioners—as well as high-throughput
//! strided-batched small symmetric eigensolvers and SVDs (FEM hyperelasticity / polar
//! decomposition, robotics kinematics, computer vision, and batched PCA).
//!
//! # Containers & Metadata
//! - [`VariableBatchedMatrix`]: packed contiguous device container for heterogeneous matrix
//!   dimensions `(m_b, n_b)` with shared layout metadata and lazily cached execution schedules.
//! - [`VariableBatchedPivots`], [`VariableBatchedTau`], [`VariableBatchedStatus`]: device-resident
//!   packed LU pivots, Householder reflector scalars `τ`, and zero-sync per-matrix status codes.
//! - [`BatchedEigenResult`], [`BatchedSvdResult`]: device-resident outputs for batched spectral
//!   factorizations.
//!
//! # Operations
//! - Variable-dimension batched BLAS & LAPACK:
//!   - [`gemm_vbatched`]: flat tile-mapped 2D tiled GEMM with zero idle CTAs across mixed sizes,
//!   - [`trsm_vbatched`]: all 16 `Side × Uplo × Transpose × Diag` modes,
//!   - [`potrf_vbatched`], [`potrf_vbatched_device_status`], [`potrs_vbatched`],
//!   - [`getrf_vbatched`], [`getrf_vbatched_device_status`], [`getrs_vbatched`],
//!   - [`geqrf_vbatched`], [`ormqr_vbatched`], [`qr_solve_vbatched`].
//! - Strided-batched small spectral solvers:
//!   - [`syevd_strided_batched`]: 1-thread-per-matrix fast path for `n <= 4`, parallel
//!     Brent–Luk round-robin SMEM Jacobi for `5 <= n <= 32`, [`syevd`] fallback for `n > 32`,
//!   - [`gesvd_strided_batched`]: 1-thread-per-matrix Hestenes Jacobi fast path for `m, n <= 4`,
//!     parallel Brent–Luk round-robin one-sided SMEM Jacobi for `<= 32`, [`gesvd`] fallback for
//!     `> 32`.
//!
//! Every kernel uses size-bucketed uniform loop bounds so all `sync_cube()` barriers are
//! 100% WGSL-uniform across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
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
//! - Brent, R. P., & Luk, F. T. (1985). *The Solution of Singular-Value and Symmetric Eigenvalue
//!   Problems on Multiprocessor Arrays*. SIAM J. Sci. Stat. Comput., 6(1), 69–84.
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
//!   University Press.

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

struct VbatGemmPlan {
    a_layout_id: u64,
    b_layout_id: u64,
    trans_a: bool,
    trans_b: bool,
    small16_bids_dev: Option<DeviceVec<u32>>,
    small16_count: usize,
    tile_meta_dev: Option<DeviceVec<u32>>,
    buckets: Vec<VbatGemmBucket>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VbatLuTier {
    Smem16,
    Smem32,
    Smem48,
    Smem64,
    L2Panel64,
    L2Panel96,
    L2Panel128,
    General,
}

struct VbatLuBucket {
    tier: VbatLuTier,
    max_k: usize,
    count: usize,
    bids_dev: DeviceVec<u32>,
}

struct VbatLuSchedule {
    piv_offsets: Vec<usize>,
    min_dims: Vec<usize>,
    total_piv: usize,
    has_empty: bool,
    piv_offsets_dev: DeviceVec<u32>,
    min_dims_dev: DeviceVec<u32>,
    allow_tile48: bool,
    allow_tile64: bool,
    elem_bytes: usize,
    buckets: Vec<VbatLuBucket>,
}

struct VbatTrsmGenBucket {
    max_dim: usize,
    num_tiles: usize,
    tb_dev: DeviceVec<u32>,
    tc_dev: DeviceVec<u32>,
}

struct VbatTrsmPanelBucket {
    tile: usize,
    col_tile: usize,
    num_panels: usize,
    num_tiles: usize,
    tiles_dev: DeviceVec<u32>,
}

struct VbatTrsmPlan {
    a_layout_id: u64,
    is_right: bool,
    elem_bytes: usize,
    smem_slots: usize,
    smem_tile_dim: usize,
    smem_num_tiles: usize,
    smem_tiles_dev: Option<DeviceVec<u32>>,
    panel_buckets: Vec<VbatTrsmPanelBucket>,
    gen_buckets: Vec<VbatTrsmGenBucket>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VbatPotrfTier {
    Smem16,
    Smem32,
    Smem48,
    Smem64,
    L2Panel64,
    L2Panel96,
    L2Panel128,
    General,
}

struct VbatPotrfBucket {
    tier: VbatPotrfTier,
    max_n: usize,
    count: usize,
    bids_dev: DeviceVec<u32>,
}

struct VbatPotrfSchedule {
    has_empty: bool,
    allow_tile48: bool,
    allow_tile64: bool,
    elem_bytes: usize,
    buckets: Vec<VbatPotrfBucket>,
}

struct VariableBatchedLayout {
    id: u64,
    dims: Vec<(usize, usize)>,
    lds: Vec<usize>,
    offsets: Vec<usize>,
    max_nrows: usize,
    max_ncols: usize,
    total_elements: usize,
    nrows_dev: DeviceVec<u32>,
    ncols_dev: DeviceVec<u32>,
    lds_dev: DeviceVec<u32>,
    offsets_dev: DeviceVec<u32>,
    gemm_plan: Mutex<Option<Arc<VbatGemmPlan>>>,
    trsm_plan: Mutex<Option<Arc<VbatTrsmPlan>>>,
    potrf_schedule: Mutex<Option<Arc<VbatPotrfSchedule>>>,
    lu_schedule: Mutex<Option<Arc<VbatLuSchedule>>>,
}

impl VariableBatchedLayout {
    fn new(client: &Client, dims: &[(usize, usize)]) -> Arc<Self> {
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
            trsm_plan: Mutex::new(None),
            potrf_schedule: Mutex::new(None),
            lu_schedule: Mutex::new(None),
        })
    }
}

/// Packed contiguous device container holding `batch_count` column-major dense matrices with
/// heterogeneous dimensions `(nrows_b, ncols_b)`.
///
/// All matrices are concatenated back-to-back in a single GPU buffer (`offset_b = sum_{j < b} m_j n_j`,
/// `ld_b = m_b`), accompanied by an immutable shared layout holding device-resident dimension/offset
/// arrays and lazily cached execution schedules (`GEMM`, `TRSM`, `POTRF`, `LU`).
///
/// # Common Uses
/// This opinionated heterogeneous-dimension batched container eliminates both per-matrix GPU
/// allocations and wasteful zero-padding to `max_b m_b × max_b n_b`, making it ideal for:
/// - Variable-sized multifrontal sparse Cholesky / LU supernode frontal matrices,
/// - Irregular Finite Element Method (FEM) element groups mixing element orders or physics types,
/// - Multi-block graph Laplacian and Variable Block Sparse Row (VBSR) diagonal preconditioner blocks,
/// - Variable-horizon or multi-agent batched optimization subproblems.
///
/// For batches whose matrices all share the same `(m, n)` shape, prefer
/// [`BatchedDenseMatrix`] for even tighter strided indexing.
pub struct VariableBatchedMatrix<F: Float> {
    handle: Handle,
    layout: Arc<VariableBatchedLayout>,
    _marker: PhantomData<F>,
}

/// Device-resident packed partial-pivoting LU permutation indices returned by [`getrf_vbatched`]
/// and [`getrf_vbatched_device_status`], consumed by [`getrs_vbatched`].
///
/// Stores `min(m_b, n_b)` 1-based LAPACK-style pivot row indices for each batch matrix `b` packed
/// contiguously on device along with the cached LU schedule's per-block offset metadata.
///
/// # Common Uses
/// Stays entirely on GPU between heterogeneous-dimension LU factorizations and subsequent
/// triangular solves (e.g., multifrontal supernode solves, VBSR non-symmetric block-Jacobi
/// preconditioners, or irregular FEM local solves).
pub struct VariableBatchedPivots {
    pivots_dev: DeviceVec<i32>,
    schedule: Arc<VbatLuSchedule>,
}

impl VariableBatchedPivots {
    /// Return the number of matrices (`batch_count`) represented in this pivot buffer.
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.schedule.piv_offsets.len()
    }

    /// Download all packed 1-based pivot arrays from device to host, returning one `Vec<i32>` of
    /// length `min(m_b, n_b)` per batch matrix.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for the device-to-host readback.
    ///
    /// # Returns
    /// A `Vec<Vec<i32>>` of length `self.batch_count()` containing each matrix's 1-based pivot
    /// indices.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if reading the device pivot buffer fails.
    pub fn to_host_vecs(&self, client: &Client) -> Result<Vec<Vec<i32>>> {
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

/// Device-resident packed Householder reflector scalar factors `τ` returned by [`geqrf_vbatched`]
/// and consumed by [`ormqr_vbatched`].
///
/// Stores `min(m_b, n_b)` Householder scalars `τ_{b,j}` for each batch matrix `b` in one
/// contiguous GPU buffer alongside device-resident per-matrix offsets and lengths.
///
/// # Common Uses
/// Keeps variable-length Householder reflector metadata on GPU across heterogeneous-dimension QR
/// factorizations and orthogonal applications (`Q_b` or `Q_bᵀ`) in batched least-squares solvers,
/// multifrontal QR fronts, and irregular FEM/graph orthogonalization workloads.
pub struct VariableBatchedTau<F: Float> {
    tau_dev: DeviceVec<F>,
    offsets: Vec<usize>,
    offsets_dev: DeviceVec<u32>,
    min_dims: Vec<usize>,
    min_dims_dev: DeviceVec<u32>,
}

impl<F: Float + CubeElement> VariableBatchedTau<F> {
    /// Return the number of matrices (`batch_count`) represented in this reflector scalar buffer.
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.offsets.len()
    }

    /// Download all packed `τ` scalar vectors from device to host, returning one `Vec<F>` of
    /// length `min(m_b, n_b)` per batch matrix.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for the device-to-host readback.
    ///
    /// # Returns
    /// A `Vec<Vec<F>>` of length `self.batch_count()` containing the Householder scalar factors
    /// `τ` for each matrix.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if reading the device buffer fails.
    pub fn to_host_vecs(&self, client: &Client) -> Result<Vec<Vec<F>>> {
        crate::context::require_float_support::<F>(client, "to_host_vecs")?;
        let raw = self.tau_dev.to_vec(client)?;
        let mut out = Vec::with_capacity(self.offsets.len());
        for (&off, &k) in self.offsets.iter().zip(self.min_dims.iter()) {
            out.push(raw[off..off + k].to_vec());
        }
        Ok(out)
    }
}

/// Device-resident per-matrix LAPACK status codes (`0` = success, `k > 0` = 1-based failing pivot
/// index) returned by [`potrf_vbatched_device_status`] and [`getrf_vbatched_device_status`].
///
/// # Common Uses
/// Allows variable-size batched Cholesky and LU pipelines (such as multifrontal elimination trees
/// or VBSR preconditioner setup) to execute asynchronously on GPU without forcing a host-blocking
/// readback after each factorization stage.
pub struct VariableBatchedStatus {
    info_dev: DeviceVec<i32>,
}

impl VariableBatchedStatus {
    /// Download all per-matrix LAPACK `info` status codes from device to host (`0` = success,
    /// `k > 0` = 1-based failing pivot index).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for the device-to-host readback.
    ///
    /// # Returns
    /// A `Vec<i32>` containing the status code for every matrix in the batch.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if reading the device status buffer fails.
    pub fn read_info(&self, client: &Client) -> Result<Vec<i32>> {
        self.info_dev.to_vec(client)
    }

    /// Download status codes to host and verify that every matrix in the batch succeeded in
    /// Cholesky factorization (symmetric positive definite).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to read the status buffer.
    ///
    /// # Returns
    /// `Ok(())` if every matrix status code is `0`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if reading the device status buffer fails.
    /// - [`LibreSparseError::BatchedNotPositiveDefinite`]: for the first batch index `batch` whose
    ///   status code `pivot != 0` indicates a non-positive-definite leading minor.
    pub fn check_spd(&self, client: &Client) -> Result<()> {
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

    /// Download status codes to host and verify that every matrix in the batch was nonsingular in
    /// LU factorization.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to read the status buffer.
    ///
    /// # Returns
    /// `Ok(())` if every matrix status code is `0`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if reading the device status buffer fails.
    /// - [`LibreSparseError::SingularMatrix`]: for the first matrix whose status code `pivot != 0`
    ///   reports a 1-based zero-pivot column index.
    pub fn check_nonsingular(&self, client: &Client) -> Result<()> {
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
fn vbatch_fill_kernel<F: Float + CubeElement>(out: &mut [F], val: InputScalar, len_u32: u32) {
    let val = val.get::<F>();
    let len = len_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < len {
        out[i] = val;
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn vbatch_copy_kernel<F: Float>(src: &[F], dst: &mut [F], len_u32: u32) {
    let len = len_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < len {
        dst[i] = src[i];
        i += stride;
    }
}

impl<F: Float + CubeElement> VariableBatchedMatrix<F> {
    /// Allocate an uninitialized tightly packed variable-size batch on device with per-matrix
    /// column-major dimensions `dims[b] = (m_b, n_b)` (`ld_b = m_b`).
    ///
    /// Uploads compact device-side metadata arrays (`nrows`, `ncols`, `lds`, `offsets`) once in an
    /// immutable shared layout that is automatically reused by [`Self::clone_device`] and cached
    /// execution schedules.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to allocate the device buffer and upload
    ///   per-block dimension/offset metadata.
    /// - `dims`: Slice of `(nrows, ncols)` pairs, one per matrix in the batch.
    ///
    /// # Returns
    /// A newly allocated `VariableBatchedMatrix<R, F>` with uninitialized matrix entries.
    pub fn uninit(client: &Client, dims: &[(usize, usize)]) -> Self {
        let layout = VariableBatchedLayout::new(client, dims);
        let bytes = layout.total_elements.max(1) * size_of::<F>();
        Self {
            handle: client.empty(bytes),
            layout,
            _marker: PhantomData,
        }
    }

    /// Allocate a zero-initialized tightly packed variable-size batch on device with per-matrix
    /// dimensions `dims[b] = (m_b, n_b)`.
    ///
    /// Zeroes the contiguous device payload using a 1D GPU fill kernel with zero host transfers
    /// for the matrix values.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to allocate and zero-fill device storage.
    /// - `dims`: Slice of `(nrows, ncols)` pairs, one per matrix in the batch.
    ///
    /// # Returns
    /// A newly allocated `VariableBatchedMatrix<R, F>` whose entries are all `0.0`.
    pub fn zeros(client: &Client, dims: &[(usize, usize)]) -> Self {
        let mat = Self::uninit(client, dims);
        if mat.layout.total_elements > 0 {
            if !crate::context::client_supports_float::<F>(client) {
                crate::types::fill_zeros_raw(
                    client,
                    &mat.handle,
                    mat.layout.total_elements * size_of::<F>(),
                );
                return mat;
            }
            let (cc, cd) = launch_config_1d(mat.layout.total_elements);
            unsafe {
                vbatch_fill_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    mat.as_array_arg(),
                    InputScalar::new(F::new(0.0), F::elem_type_native()),
                    mat.layout.total_elements as u32,
                );
            }
        }
        mat
    }

    /// Upload heterogeneous column-major host blocks `(nrows, ncols, col_major_slice)` into one
    /// packed contiguous device buffer.
    ///
    /// Packs all slices sequentially on host into a single contiguous upload so the GPU receives
    /// all matrices in one H2D transfer instead of one transfer per block.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client performing the host-to-device upload.
    /// - `blocks`: Slice of `(nrows, ncols, data)` tuples where `data` is a column-major slice of
    ///   length `nrows * ncols` for each batch block.
    ///
    /// # Returns
    /// A packed device-resident `VariableBatchedMatrix<R, F>`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`]: if any block `b` has `slice.len() != nrows * ncols`.
    pub fn from_host_blocks(client: &Client, blocks: &[(usize, usize, &[F])]) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host_blocks")?;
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

    /// Allocate a deep device-resident copy of this variable-size batch while sharing its
    /// immutable layout metadata and cached execution schedules (`GEMM`, `TRSM`, `POTRF`, `LU`)
    /// with zero host-to-device uploads.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client executing the device-to-device copy kernel.
    ///
    /// # Returns
    /// A new `VariableBatchedMatrix<R, F>` with independent device storage and identical entries.
    pub fn clone_device(&self, client: &Client) -> Self {
        let bytes = self.layout.total_elements.max(1) * size_of::<F>();
        let dst = Self {
            handle: client.empty(bytes),
            layout: Arc::clone(&self.layout),
            _marker: PhantomData,
        };
        if self.layout.total_elements > 0 {
            if !crate::context::client_supports_float::<F>(client) {
                crate::types::copy_bytes_raw(
                    client,
                    &self.handle,
                    &dst.handle,
                    self.layout.total_elements * size_of::<F>(),
                );
                return dst;
            }
            let (cc, cd) = launch_config_1d(self.layout.total_elements);
            unsafe {
                vbatch_copy_kernel::launch_unchecked::<F>(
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

    /// Download all heterogeneous matrices back to host memory as a `Vec` of
    /// `(nrows, ncols, col_major_vec)` tuples in batch order.
    ///
    /// Performs a single contiguous device-to-host readback and splits the buffer according to each
    /// matrix's stored offset and dimensions.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for the device-to-host readback.
    ///
    /// # Returns
    /// A `Vec<(usize, usize, Vec<F>)>` of length `self.batch_count()` containing the dimensions
    /// and column-major element values of every matrix.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`]: if the device readback fails or returns fewer elements
    ///   than `self.total_elements()`.
    pub fn to_host_blocks(&self, client: &Client) -> Result<Vec<(usize, usize, Vec<F>)>> {
        crate::context::require_float_support::<F>(client, "to_host_blocks")?;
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

    /// Return the number of matrices (`batch_count`) stored in this variable-size batch.
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.layout.dims.len()
    }

    /// Return the slice of `(nrows, ncols)` dimensions for all matrices in batch order.
    #[inline]
    pub fn dims(&self) -> &[(usize, usize)] {
        &self.layout.dims
    }

    /// Return the number of rows `m_b` of matrix `batch`.
    ///
    /// # Parameters
    /// - `batch`: Zero-based batch index (`0 <= batch < self.batch_count()`).
    #[inline]
    pub fn nrows(&self, batch: usize) -> usize {
        self.layout.dims[batch].0
    }

    /// Return the number of columns `n_b` of matrix `batch`.
    ///
    /// # Parameters
    /// - `batch`: Zero-based batch index (`0 <= batch < self.batch_count()`).
    #[inline]
    pub fn ncols(&self, batch: usize) -> usize {
        self.layout.dims[batch].1
    }

    /// Return the column leading dimension `ld_b` of matrix `batch`.
    ///
    /// # Parameters
    /// - `batch`: Zero-based batch index (`0 <= batch < self.batch_count()`).
    #[inline]
    pub fn ld(&self, batch: usize) -> usize {
        self.layout.lds[batch]
    }

    /// Return the starting linear element offset of matrix `batch` within the packed device buffer.
    ///
    /// # Parameters
    /// - `batch`: Zero-based batch index (`0 <= batch < self.batch_count()`).
    #[inline]
    pub fn offset(&self, batch: usize) -> usize {
        self.layout.offsets[batch]
    }

    /// Return the maximum row count `max_b m_b` across all matrices in the batch (`0` if empty).
    #[inline]
    pub fn max_nrows(&self) -> usize {
        self.layout.max_nrows
    }

    /// Return the maximum column count `max_b n_b` across all matrices in the batch (`0` if empty).
    #[inline]
    pub fn max_ncols(&self) -> usize {
        self.layout.max_ncols
    }

    /// Return the total packed element count `sum_b (m_b * n_b)` across all matrices in the batch.
    #[inline]
    pub fn total_elements(&self) -> usize {
        self.layout.total_elements
    }

    #[inline]
    pub(crate) fn as_array_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.layout.total_elements.max(1)) }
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
    a: &[F],
    b: &[F],
    c: &mut [F],
    a_off: &[u32],
    a_ld: &[u32],
    b_off: &[u32],
    b_ld: &[u32],
    c_off: &[u32],
    c_ld: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    k_arr: &[u32],
    batch_ids: &[u32],
    num_batches_u32: u32,
    grid_x_u32: u32,
    alpha: InputScalar,
    beta: InputScalar,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 8 + tx;

    let mut sa = Shared::<[F]>::new_slice(VGEMM_SMALL_TILE * VGEMM_SMALL_STRIDE);
    let mut sb = Shared::<[F]>::new_slice(VGEMM_SMALL_TILE * VGEMM_SMALL_STRIDE);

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
                sa[p * VGEMM_SMALL_STRIDE + ar] = F::new(0.0_f32);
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
                sa[ak * VGEMM_SMALL_STRIDE + ar] = F::new(0.0_f32);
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
                sb[bk * VGEMM_SMALL_STRIDE + bc] = F::new(0.0_f32);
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
                sb[p * VGEMM_SMALL_STRIDE + bc] = F::new(0.0_f32);
            }
        }
    }

    sync_cube();

    let mut c00 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);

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
    a: &[F],
    b: &[F],
    c: &mut [F],
    a_off: &[u32],
    a_ld: &[u32],
    b_off: &[u32],
    b_ld: &[u32],
    c_off: &[u32],
    c_ld: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    k_arr: &[u32],
    tile_meta: &[u32],
    tile_start_u32: u32,
    num_tiles_u32: u32,
    grid_x_u32: u32,
    max_k_tiles_u32: u32,
    alpha: InputScalar,
    beta: InputScalar,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid_tile = bid < num_tiles_u32 as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 8 + tx;

    let mut sa = Shared::<[F]>::new_slice(VGEMM_BK * VGEMM_SMEM_STRIDE);
    let mut sb = Shared::<[F]>::new_slice(VGEMM_BK * VGEMM_SMEM_STRIDE);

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

    let mut c00 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c20 = F::new(0.0_f32);
    let mut c30 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);
    let mut c21 = F::new(0.0_f32);
    let mut c31 = F::new(0.0_f32);
    let mut c02 = F::new(0.0_f32);
    let mut c12 = F::new(0.0_f32);
    let mut c22 = F::new(0.0_f32);
    let mut c32 = F::new(0.0_f32);
    let mut c03 = F::new(0.0_f32);
    let mut c13 = F::new(0.0_f32);
    let mut c23 = F::new(0.0_f32);
    let mut c33 = F::new(0.0_f32);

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
                    sa[p * VGEMM_SMEM_STRIDE + ar] = F::new(0.0_f32);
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
                    sa[ak_l * VGEMM_SMEM_STRIDE + ar] = F::new(0.0_f32);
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
                    sb[bk_l * VGEMM_SMEM_STRIDE + bc] = F::new(0.0_f32);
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
                    sb[p * VGEMM_SMEM_STRIDE + bc] = F::new(0.0_f32);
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

fn get_or_build_gemm_plan<F: Float + CubeElement>(
    client: &Client,
    a: &VariableBatchedMatrix<F>,
    b: &VariableBatchedMatrix<F>,
    c: &VariableBatchedMatrix<F>,
    ta: bool,
    tb: bool,
) -> Result<Arc<VbatGemmPlan>> {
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

/// Variable-dimension batched general matrix-matrix multiplication (`GEMM`): computes
/// `C_b ← α op(A_b) op(B_b) + β C_b` for every matrix `b` in `0..batch_count` with heterogeneous
/// dimensions `(m_b, n_b, k_b)`.
///
/// Here `op(X) = X` for [`Transpose::NoTrans`] and `op(X) = Xᵀ` for [`Transpose::Trans`], with
/// `op(A_b)` of shape `m_b × k_b`, `op(B_b)` of shape `k_b × n_b`, and `C_b` of shape `m_b × n_b`.
///
/// # Algorithm & Cached Tile-Mapped GPU Scheduling
/// Avoids idle CTAs caused by naive max-dimension padding across mixed block sizes by lazily
/// building and caching a flat tile-mapped execution plan on `c`'s layout (reused with zero
/// H2D uploads on subsequent calls sharing the same layouts and transpose modes):
/// - **Small blocks (`m_b, n_b, k_b <= 16`)**: single-barrier `8×8` CTA kernel (`2×2` register
///   blocking per thread, bank-conflict-free `16×17` SMEM tiles, zero `k`-loop).
/// - **General blocks**: partitions matrices into `k`-dimension buckets (`<= 64`, `<= 256`, `> 256`)
///   and expands every output block into a flat table of `32×32` output tiles `[batch, tm, tn]`,
///   dispatched to a register-blocked `32×32×16` kernel (`8×8` threads computing `4×4` outputs per
///   thread, bank-conflict-free `16×33` SMEM tiles, uniform `max_k_tiles` loop bound for strict
///   WGSL barrier uniformity).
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
/// - `client`: Active CubeCL compute client executing the variable-batched GEMM kernels.
/// - `trans_a`: [`Transpose::NoTrans`] to use `A_b`, or [`Transpose::Trans`] to use `A_bᵀ`.
/// - `trans_b`: [`Transpose::NoTrans`] to use `B_b`, or [`Transpose::Trans`] to use `B_bᵀ`.
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: Left variable-size operand batch with `op(A_b)` of shape `(m_b, k_b)`.
/// - `b`: Right variable-size operand batch with `op(B_b)` of shape `(k_b, n_b)`.
/// - `beta`: Scalar multiplier `β` applied to `C_b`.
/// - `c`: Mutable variable-size output batch of shape `(m_b, n_b)`. **Updated in-place** with
///   `α op(A_b) op(B_b) + β C_b`.
///
/// # Returns
/// `Ok(())` once all tile buckets have been queued (no-op when `batch_count == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `batch_count` differs across `a`, `b`, and `c`.
/// - [`LibreSparseError::InvalidMatrix`]: if any batch `b` has incompatible `op(A_b)`, `op(B_b)`,
///   and `C_b` dimensions (`am != cm`, `bn != cn`, or `ak != bk`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_vbatched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: F,
    a: &VariableBatchedMatrix<F>,
    b: &VariableBatchedMatrix<F>,
    beta: F,
    c: &mut VariableBatchedMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "gemm_vbatched")?;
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
            gemm_vbatched_small16_kernel::launch_unchecked::<F>(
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
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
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
                gemm_vbatched_tile32_kernel::launch_unchecked::<F>(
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
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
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
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_vbatched_left_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &mut [F],
    a_off: &[u32],
    a_ld: &[u32],
    b_off: &[u32],
    b_ld: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    tile_batch: &[u32],
    tile_c0: &[u32],
    num_tiles_u32: u32,
    grid_x_u32: u32,
    max_m_u32: u32,
    alpha: InputScalar,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let alpha = alpha.get::<F>();
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let num_tiles = num_tiles_u32 as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;

    let mut s_bk = Shared::<[F]>::new_slice(16usize);
    let mut s_red = Shared::<[F]>::new_slice(256usize);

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
    if col_ok && alpha != F::new(1.0_f32) {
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
            let mut partial = F::new(0.0_f32);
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
                let mut dot = F::new(0.0_f32);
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
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_vbatched_right_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &mut [F],
    a_off: &[u32],
    a_ld: &[u32],
    b_off: &[u32],
    b_ld: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    tile_batch: &[u32],
    tile_r0: &[u32],
    num_tiles_u32: u32,
    grid_x_u32: u32,
    max_n_u32: u32,
    alpha: InputScalar,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let alpha = alpha.get::<F>();
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let num_tiles = num_tiles_u32 as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;

    let mut s_bk = Shared::<[F]>::new_slice(16usize);
    let mut s_red = Shared::<[F]>::new_slice(256usize);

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

    if row_ok && alpha != F::new(1.0_f32) {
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
            let mut partial = F::new(0.0_f32);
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
                let mut dot = F::new(0.0_f32);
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

/// High-throughput A+B-in-SMEM variable-size batched `Side::Left` TRSM kernel for `m <= 16`.
///
/// Packs `slots` 16-column tiles per CTA (`CubeDim::new_2d(16, slots)` = 1 warp when `slots == 2`),
/// loads **both** `A` (pre-transposed into `op(A)` with reciprocal diagonal) and `B` 100%-coalesced
/// into bank-conflict-free SMEM (`stride 17`, `4.35 KB f32` / `8.70 KB f64` total for `slots = 2`),
/// and executes the entire solve with **zero global memory loads** and only 2 top-level `sync_cube()`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_vbatched_left_smem16_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &mut [F],
    a_off: &[u32],
    a_ld: &[u32],
    b_off: &[u32],
    b_ld: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    tile_meta: &[u32],
    num_tiles_u32: u32,
    grid_x_u32: u32,
    alpha: InputScalar,
    #[comptime] slots: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
    #[comptime] alpha_mode: u32,
) {
    let alpha = alpha.get::<F>();
    let cta_id = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tile_idx = cta_id * slots + ty;
    let valid = tile_idx < num_tiles_u32 as usize;

    let mut c0 = 0usize;
    let mut m = 0usize;
    let mut n = 0usize;
    let mut ao = 0usize;
    let mut lda = 1usize;
    let mut bo = 0usize;
    let mut ldb = 1usize;
    if valid {
        let batch = tile_meta[tile_idx * 2] as usize;
        c0 = tile_meta[tile_idx * 2 + 1] as usize;
        m = m_arr[batch] as usize;
        n = n_arr[batch] as usize;
        ao = a_off[batch] as usize;
        lda = a_ld[batch] as usize;
        bo = b_off[batch] as usize;
        ldb = b_ld[batch] as usize;
    }
    let mut nc = 0usize;
    if valid && c0 < n {
        let rem_c = n - c0;
        if rem_c < 16usize {
            nc = rem_c;
        } else {
            nc = 16usize;
        }
    }

    if comptime!(alpha_mode == 0u32) {
        if valid && tx < m {
            let mut c = 0usize;
            while c < nc {
                b[bo + (c0 + c) * ldb + tx] = F::new(0.0_f32);
                c += 1;
            }
        }
    } else {
        let mut s_b = Shared::<[F]>::new_slice(slots * 16usize * 17usize);
        let mut s_a = Shared::<[F]>::new_slice(slots * 16usize * 17usize);
        let base = ty * 16usize * 17usize;

        // 1. Coalesced load of B and active triangle of op(A) (with 1/diag) into SMEM.
        if valid && tx < m {
            let mut c = 0usize;
            while c < nc {
                let mut v = b[bo + (c0 + c) * ldb + tx];
                if comptime!(alpha_mode == 2u32) {
                    v = v * alpha;
                }
                s_b[base + tx * 17usize + c] = v;
                c += 1;
            }

            let mut c_a = 0usize;
            while c_a < m {
                let in_tri = if comptime!(is_lower) {
                    tx >= c_a
                } else {
                    tx <= c_a
                };
                if in_tri {
                    let mut av = a[ao + tx + c_a * lda];
                    if comptime!(!is_unit) {
                        if tx == c_a {
                            av = F::new(1.0_f32) / av;
                        }
                    }
                    if comptime!(!is_trans) {
                        s_a[base + c_a * 17usize + tx] = av;
                    } else {
                        s_a[base + tx * 17usize + c_a] = av;
                    }
                }
                c_a += 1;
            }
        }
        sync_cube();

        // 2. Barrier-free, zero-LDG SMEM solve: thread `tx` owns column `tx` of `s_b`.
        if valid && tx < nc {
            if comptime!(is_lower != is_trans) {
                // Forward substitution (`Lower NoTrans` or `Upper Trans`).
                let mut k = 0usize;
                while k + 4 <= m {
                    let a0 = base + k * 17usize;
                    let a1 = base + (k + 1) * 17usize;
                    let a2 = base + (k + 2) * 17usize;
                    let a3 = base + (k + 3) * 17usize;

                    let mut b0 = s_b[base + k * 17usize + tx];
                    if comptime!(!is_unit) {
                        b0 = b0 * s_a[a0 + k];
                    }
                    s_b[base + k * 17usize + tx] = b0;

                    let mut b1 = s_b[base + (k + 1) * 17usize + tx] - s_a[a0 + k + 1] * b0;
                    if comptime!(!is_unit) {
                        b1 = b1 * s_a[a1 + k + 1];
                    }
                    s_b[base + (k + 1) * 17usize + tx] = b1;

                    let mut b2 = s_b[base + (k + 2) * 17usize + tx]
                        - s_a[a0 + k + 2] * b0
                        - s_a[a1 + k + 2] * b1;
                    if comptime!(!is_unit) {
                        b2 = b2 * s_a[a2 + k + 2];
                    }
                    s_b[base + (k + 2) * 17usize + tx] = b2;

                    let mut b3 = s_b[base + (k + 3) * 17usize + tx]
                        - s_a[a0 + k + 3] * b0
                        - s_a[a1 + k + 3] * b1
                        - s_a[a2 + k + 3] * b2;
                    if comptime!(!is_unit) {
                        b3 = b3 * s_a[a3 + k + 3];
                    }
                    s_b[base + (k + 3) * 17usize + tx] = b3;

                    let mut r = k + 4;
                    while r < m {
                        let idx = base + r * 17usize + tx;
                        let v = s_b[idx]
                            - s_a[a0 + r] * b0
                            - s_a[a1 + r] * b1
                            - s_a[a2 + r] * b2
                            - s_a[a3 + r] * b3;
                        s_b[idx] = v;
                        r += 1;
                    }
                    k += 4;
                }
                while k < m {
                    let ak = base + k * 17usize;
                    let mut bk = s_b[base + k * 17usize + tx];
                    if comptime!(!is_unit) {
                        bk = bk * s_a[ak + k];
                    }
                    s_b[base + k * 17usize + tx] = bk;
                    let mut r = k + 1;
                    while r < m {
                        let idx = base + r * 17usize + tx;
                        let v = s_b[idx] - s_a[ak + r] * bk;
                        s_b[idx] = v;
                        r += 1;
                    }
                    k += 1;
                }
            } else {
                // Backward substitution (`Upper NoTrans` or `Lower Trans`).
                let mut rem = m;
                while rem >= 4 {
                    let k3 = rem - 1;
                    let k2 = rem - 2;
                    let k1 = rem - 3;
                    let k0 = rem - 4;
                    let a3 = base + k3 * 17usize;
                    let a2 = base + k2 * 17usize;
                    let a1 = base + k1 * 17usize;
                    let a0 = base + k0 * 17usize;

                    let mut b3 = s_b[base + k3 * 17usize + tx];
                    if comptime!(!is_unit) {
                        b3 = b3 * s_a[a3 + k3];
                    }
                    s_b[base + k3 * 17usize + tx] = b3;

                    let mut b2 = s_b[base + k2 * 17usize + tx] - s_a[a3 + k2] * b3;
                    if comptime!(!is_unit) {
                        b2 = b2 * s_a[a2 + k2];
                    }
                    s_b[base + k2 * 17usize + tx] = b2;

                    let mut b1 =
                        s_b[base + k1 * 17usize + tx] - s_a[a3 + k1] * b3 - s_a[a2 + k1] * b2;
                    if comptime!(!is_unit) {
                        b1 = b1 * s_a[a1 + k1];
                    }
                    s_b[base + k1 * 17usize + tx] = b1;

                    let mut b0 = s_b[base + k0 * 17usize + tx]
                        - s_a[a3 + k0] * b3
                        - s_a[a2 + k0] * b2
                        - s_a[a1 + k0] * b1;
                    if comptime!(!is_unit) {
                        b0 = b0 * s_a[a0 + k0];
                    }
                    s_b[base + k0 * 17usize + tx] = b0;

                    let mut r = 0usize;
                    while r < k0 {
                        let idx = base + r * 17usize + tx;
                        let v = s_b[idx]
                            - s_a[a3 + r] * b3
                            - s_a[a2 + r] * b2
                            - s_a[a1 + r] * b1
                            - s_a[a0 + r] * b0;
                        s_b[idx] = v;
                        r += 1;
                    }
                    rem -= 4;
                }
                while rem > 0 {
                    let k = rem - 1;
                    let ak = base + k * 17usize;
                    let mut bk = s_b[base + k * 17usize + tx];
                    if comptime!(!is_unit) {
                        bk = bk * s_a[ak + k];
                    }
                    s_b[base + k * 17usize + tx] = bk;
                    let mut r = 0usize;
                    while r < k {
                        let idx = base + r * 17usize + tx;
                        let v = s_b[idx] - s_a[ak + r] * bk;
                        s_b[idx] = v;
                        r += 1;
                    }
                    rem -= 1;
                }
            }
        }
        sync_cube();

        // 3. Coalesced store of solved B tile.
        if valid && tx < m {
            let mut c = 0usize;
            while c < nc {
                b[bo + (c0 + c) * ldb + tx] = s_b[base + tx * 17usize + c];
                c += 1;
            }
        }
    }
}

/// High-throughput `NB = 8` coalesced panel-blocked 2D `Side::Left` TRSM kernel for `m <= tile`
/// (`tile` in `{32, 64}`, `col_tile` in `{16, 32}`, `CubeDim::new_2d(col_tile, 4)`).
///
/// With `col_tile = 32` (`128` threads = 4 full warps, 1 `m x 32` tile per CTA), each matrix loads
/// `A` half as many times (1x for `n <= 32`, 2x for `33..64`), runs the `8 x 8` diagonal block
/// solve at 100% full-warp efficiency (`ty == 0`), stages `tile x 8` panels of `op(A)` coalesced
/// into bank-conflict-free SMEM, and executes a 4-way row-parallel rank-8 trailing GEMM update.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_vbatched_left_panel8_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &mut [F],
    a_off: &[u32],
    a_ld: &[u32],
    b_off: &[u32],
    b_ld: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    tile_meta: &[u32],
    num_tiles_u32: u32,
    grid_x_u32: u32,
    num_panels_u32: u32,
    alpha: InputScalar,
    #[comptime] tile: usize,
    #[comptime] col_tile: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
    #[comptime] alpha_mode: u32,
) {
    let alpha = alpha.get::<F>();
    let tile_idx = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * col_tile + tx;
    let valid = tile_idx < num_tiles_u32 as usize;

    let mut c0 = 0usize;
    let mut m = 0usize;
    let mut n = 0usize;
    let mut ao = 0usize;
    let mut lda = 1usize;
    let mut bo = 0usize;
    let mut ldb = 1usize;
    if valid {
        let batch = tile_meta[tile_idx * 2] as usize;
        c0 = tile_meta[tile_idx * 2 + 1] as usize;
        m = m_arr[batch] as usize;
        n = n_arr[batch] as usize;
        ao = a_off[batch] as usize;
        lda = a_ld[batch] as usize;
        bo = b_off[batch] as usize;
        ldb = b_ld[batch] as usize;
    }
    let mut nc = 0usize;
    if valid && c0 < n {
        let rem_c = n - c0;
        if rem_c < col_tile {
            nc = rem_c;
        } else {
            nc = col_tile;
        }
    }

    let r_b = tid & 63usize;
    let c_half = tid >> 6usize;
    let c_step = comptime!(if col_tile == 32usize { 2usize } else { 1usize });

    if comptime!(alpha_mode == 0u32) {
        if valid {
            let mut r = r_b;
            while r < m {
                let mut c = c_half;
                while c < nc {
                    b[bo + (c0 + c) * ldb + r] = F::new(0.0_f32);
                    c += c_step;
                }
                r += 64usize;
            }
        }
    } else {
        let b_stride = comptime!(col_tile + 1usize);
        let a_stride = comptime!(tile + 1usize);
        let mut s_b = Shared::<[F]>::new_slice(tile * b_stride);
        let mut s_a = Shared::<[F]>::new_slice(8usize * a_stride);

        // 1. Full-warp coalesced load of B tile into padded SMEM.
        if valid {
            let mut r = r_b;
            while r < m {
                let mut c = c_half;
                while c < nc {
                    let mut v = b[bo + (c0 + c) * ldb + r];
                    if comptime!(alpha_mode == 2u32) {
                        v = v * alpha;
                    }
                    s_b[r * b_stride + c] = v;
                    c += c_step;
                }
                r += 64usize;
            }
        }

        let num_panels = num_panels_u32 as usize;
        let mut p = 0usize;
        while p < num_panels {
            // Compute panel range [kb, k_end) of length plen <= 8.
            let mut active = false;
            let mut kb = 0usize;
            let mut k_end = 0usize;
            let mut plen = 0usize;
            if valid {
                let p_off = p * 8usize;
                if p_off < m {
                    active = true;
                    if comptime!(is_lower != is_trans) {
                        kb = p_off;
                        if kb + 8usize < m {
                            k_end = kb + 8usize;
                        } else {
                            k_end = m;
                        }
                    } else {
                        k_end = m - p_off;
                        if k_end > 8usize {
                            kb = k_end - 8usize;
                        } else {
                            kb = 0usize;
                        }
                    }
                    plen = k_end - kb;
                }
            }

            // 2. Coalesced panel load of op(A)[:, kb..k_end] into s_a[j * a_stride + r].
            if active {
                if comptime!(!is_trans) {
                    if comptime!(is_lower) {
                        let mut r = r_b;
                        while r < m {
                            if r >= kb {
                                let mut j = c_half;
                                while j < plen {
                                    let col_a = kb + j;
                                    if r >= col_a {
                                        let mut av = a[ao + r + col_a * lda];
                                        if comptime!(!is_unit) {
                                            if r == col_a {
                                                av = F::new(1.0_f32) / av;
                                            }
                                        }
                                        s_a[j * a_stride + r] = av;
                                    }
                                    j += c_step;
                                }
                            }
                            r += 64usize;
                        }
                    } else {
                        let mut r = r_b;
                        while r < k_end {
                            let mut j = c_half;
                            while j < plen {
                                let col_a = kb + j;
                                if r <= col_a {
                                    let mut av = a[ao + r + col_a * lda];
                                    if comptime!(!is_unit) {
                                        if r == col_a {
                                            av = F::new(1.0_f32) / av;
                                        }
                                    }
                                    s_a[j * a_stride + r] = av;
                                }
                                j += c_step;
                            }
                            r += 64usize;
                        }
                    }
                } else {
                    // Transpose panel load: 8 consecutive threads read 8 contiguous rows `kb..k_end`
                    // of `col_tile / 2` columns in parallel, storing transposed into `s_a`.
                    let j = tid & 7usize;
                    let c_lane = tid >> 3usize;
                    let c_step_t = comptime!(col_tile / 2usize);
                    if j < plen {
                        let row_a = kb + j;
                        if comptime!(is_lower) {
                            let mut c = c_lane;
                            while c < k_end {
                                if row_a >= c {
                                    let mut av = a[ao + row_a + c * lda];
                                    if comptime!(!is_unit) {
                                        if row_a == c {
                                            av = F::new(1.0_f32) / av;
                                        }
                                    }
                                    s_a[j * a_stride + c] = av;
                                }
                                c += c_step_t;
                            }
                        } else {
                            let mut c = kb + c_lane;
                            while c < m {
                                if row_a <= c {
                                    let mut av = a[ao + row_a + c * lda];
                                    if comptime!(!is_unit) {
                                        if row_a == c {
                                            av = F::new(1.0_f32) / av;
                                        }
                                    }
                                    s_a[j * a_stride + c] = av;
                                }
                                c += c_step_t;
                            }
                        }
                    }
                }
            }
            sync_cube();

            // 3. Diagonal block solve (`ty == 0`, `col_tile` columns in parallel).
            if active && ty == 0 && tx < nc {
                if comptime!(is_lower != is_trans) {
                    if plen == 8usize {
                        let mut x0 = s_b[kb * b_stride + tx];
                        if comptime!(!is_unit) {
                            x0 = x0 * s_a[kb];
                        }
                        s_b[kb * b_stride + tx] = x0;

                        let r1 = kb + 1;
                        let mut x1 = s_b[r1 * b_stride + tx] - s_a[r1] * x0;
                        if comptime!(!is_unit) {
                            x1 = x1 * s_a[a_stride + r1];
                        }
                        s_b[r1 * b_stride + tx] = x1;

                        let r2 = kb + 2;
                        let mut x2 =
                            s_b[r2 * b_stride + tx] - s_a[r2] * x0 - s_a[a_stride + r2] * x1;
                        if comptime!(!is_unit) {
                            x2 = x2 * s_a[2usize * a_stride + r2];
                        }
                        s_b[r2 * b_stride + tx] = x2;

                        let r3 = kb + 3;
                        let mut x3 = s_b[r3 * b_stride + tx]
                            - s_a[r3] * x0
                            - s_a[a_stride + r3] * x1
                            - s_a[2usize * a_stride + r3] * x2;
                        if comptime!(!is_unit) {
                            x3 = x3 * s_a[3usize * a_stride + r3];
                        }
                        s_b[r3 * b_stride + tx] = x3;

                        let r4 = kb + 4;
                        let mut x4 = s_b[r4 * b_stride + tx]
                            - s_a[r4] * x0
                            - s_a[a_stride + r4] * x1
                            - s_a[2usize * a_stride + r4] * x2
                            - s_a[3usize * a_stride + r4] * x3;
                        if comptime!(!is_unit) {
                            x4 = x4 * s_a[4usize * a_stride + r4];
                        }
                        s_b[r4 * b_stride + tx] = x4;

                        let r5 = kb + 5;
                        let mut x5 = s_b[r5 * b_stride + tx]
                            - s_a[r5] * x0
                            - s_a[a_stride + r5] * x1
                            - s_a[2usize * a_stride + r5] * x2
                            - s_a[3usize * a_stride + r5] * x3
                            - s_a[4usize * a_stride + r5] * x4;
                        if comptime!(!is_unit) {
                            x5 = x5 * s_a[5usize * a_stride + r5];
                        }
                        s_b[r5 * b_stride + tx] = x5;

                        let r6 = kb + 6;
                        let mut x6 = s_b[r6 * b_stride + tx]
                            - s_a[r6] * x0
                            - s_a[a_stride + r6] * x1
                            - s_a[2usize * a_stride + r6] * x2
                            - s_a[3usize * a_stride + r6] * x3
                            - s_a[4usize * a_stride + r6] * x4
                            - s_a[5usize * a_stride + r6] * x5;
                        if comptime!(!is_unit) {
                            x6 = x6 * s_a[6usize * a_stride + r6];
                        }
                        s_b[r6 * b_stride + tx] = x6;

                        let r7 = kb + 7;
                        let mut x7 = s_b[r7 * b_stride + tx]
                            - s_a[r7] * x0
                            - s_a[a_stride + r7] * x1
                            - s_a[2usize * a_stride + r7] * x2
                            - s_a[3usize * a_stride + r7] * x3
                            - s_a[4usize * a_stride + r7] * x4
                            - s_a[5usize * a_stride + r7] * x5
                            - s_a[6usize * a_stride + r7] * x6;
                        if comptime!(!is_unit) {
                            x7 = x7 * s_a[7usize * a_stride + r7];
                        }
                        s_b[r7 * b_stride + tx] = x7;
                    } else {
                        let mut i = 0usize;
                        while i < plen {
                            let ri = kb + i;
                            let mut acc = s_b[ri * b_stride + tx];
                            let mut j = 0usize;
                            while j < i {
                                acc = acc - s_a[j * a_stride + ri] * s_b[(kb + j) * b_stride + tx];
                                j += 1;
                            }
                            if comptime!(!is_unit) {
                                acc = acc * s_a[i * a_stride + ri];
                            }
                            s_b[ri * b_stride + tx] = acc;
                            i += 1;
                        }
                    }
                } else if plen == 8usize {
                    let r7 = kb + 7;
                    let mut x7 = s_b[r7 * b_stride + tx];
                    if comptime!(!is_unit) {
                        x7 = x7 * s_a[7usize * a_stride + r7];
                    }
                    s_b[r7 * b_stride + tx] = x7;

                    let r6 = kb + 6;
                    let mut x6 = s_b[r6 * b_stride + tx] - s_a[7usize * a_stride + r6] * x7;
                    if comptime!(!is_unit) {
                        x6 = x6 * s_a[6usize * a_stride + r6];
                    }
                    s_b[r6 * b_stride + tx] = x6;

                    let r5 = kb + 5;
                    let mut x5 = s_b[r5 * b_stride + tx]
                        - s_a[7usize * a_stride + r5] * x7
                        - s_a[6usize * a_stride + r5] * x6;
                    if comptime!(!is_unit) {
                        x5 = x5 * s_a[5usize * a_stride + r5];
                    }
                    s_b[r5 * b_stride + tx] = x5;

                    let r4 = kb + 4;
                    let mut x4 = s_b[r4 * b_stride + tx]
                        - s_a[7usize * a_stride + r4] * x7
                        - s_a[6usize * a_stride + r4] * x6
                        - s_a[5usize * a_stride + r4] * x5;
                    if comptime!(!is_unit) {
                        x4 = x4 * s_a[4usize * a_stride + r4];
                    }
                    s_b[r4 * b_stride + tx] = x4;

                    let r3 = kb + 3;
                    let mut x3 = s_b[r3 * b_stride + tx]
                        - s_a[7usize * a_stride + r3] * x7
                        - s_a[6usize * a_stride + r3] * x6
                        - s_a[5usize * a_stride + r3] * x5
                        - s_a[4usize * a_stride + r3] * x4;
                    if comptime!(!is_unit) {
                        x3 = x3 * s_a[3usize * a_stride + r3];
                    }
                    s_b[r3 * b_stride + tx] = x3;

                    let r2 = kb + 2;
                    let mut x2 = s_b[r2 * b_stride + tx]
                        - s_a[7usize * a_stride + r2] * x7
                        - s_a[6usize * a_stride + r2] * x6
                        - s_a[5usize * a_stride + r2] * x5
                        - s_a[4usize * a_stride + r2] * x4
                        - s_a[3usize * a_stride + r2] * x3;
                    if comptime!(!is_unit) {
                        x2 = x2 * s_a[2usize * a_stride + r2];
                    }
                    s_b[r2 * b_stride + tx] = x2;

                    let r1 = kb + 1;
                    let mut x1 = s_b[r1 * b_stride + tx]
                        - s_a[7usize * a_stride + r1] * x7
                        - s_a[6usize * a_stride + r1] * x6
                        - s_a[5usize * a_stride + r1] * x5
                        - s_a[4usize * a_stride + r1] * x4
                        - s_a[3usize * a_stride + r1] * x3
                        - s_a[2usize * a_stride + r1] * x2;
                    if comptime!(!is_unit) {
                        x1 = x1 * s_a[a_stride + r1];
                    }
                    s_b[r1 * b_stride + tx] = x1;

                    let mut x0 = s_b[kb * b_stride + tx]
                        - s_a[7usize * a_stride + kb] * x7
                        - s_a[6usize * a_stride + kb] * x6
                        - s_a[5usize * a_stride + kb] * x5
                        - s_a[4usize * a_stride + kb] * x4
                        - s_a[3usize * a_stride + kb] * x3
                        - s_a[2usize * a_stride + kb] * x2
                        - s_a[a_stride + kb] * x1;
                    if comptime!(!is_unit) {
                        x0 = x0 * s_a[kb];
                    }
                    s_b[kb * b_stride + tx] = x0;
                } else {
                    let mut rem_i = plen;
                    while rem_i > 0 {
                        let i = rem_i - 1;
                        let ri = kb + i;
                        let mut acc = s_b[ri * b_stride + tx];
                        let mut j = i + 1;
                        while j < plen {
                            acc = acc - s_a[j * a_stride + ri] * s_b[(kb + j) * b_stride + tx];
                            j += 1;
                        }
                        if comptime!(!is_unit) {
                            acc = acc * s_a[i * a_stride + ri];
                        }
                        s_b[ri * b_stride + tx] = acc;
                        rem_i -= 1;
                    }
                }
            }
            sync_cube();

            // 4. 4-way row-parallel rank-8 trailing GEMM update (`all (tx, ty)`).
            if active && tx < nc {
                let has_tail = if comptime!(is_lower != is_trans) {
                    k_end < m
                } else {
                    kb > 0
                };
                if has_tail {
                    let x0 = s_b[kb * b_stride + tx];
                    let x1 = s_b[(kb + 1) * b_stride + tx];
                    let x2 = s_b[(kb + 2) * b_stride + tx];
                    let x3 = s_b[(kb + 3) * b_stride + tx];
                    let x4 = s_b[(kb + 4) * b_stride + tx];
                    let x5 = s_b[(kb + 5) * b_stride + tx];
                    let x6 = s_b[(kb + 6) * b_stride + tx];
                    let x7 = s_b[(kb + 7) * b_stride + tx];

                    let mut r = ty;
                    let mut r_end = kb;
                    if comptime!(is_lower != is_trans) {
                        r = k_end + ty;
                        r_end = m;
                    }
                    while r < r_end {
                        let idx = r * b_stride + tx;
                        let v = s_b[idx]
                            - s_a[r] * x0
                            - s_a[a_stride + r] * x1
                            - s_a[2usize * a_stride + r] * x2
                            - s_a[3usize * a_stride + r] * x3
                            - s_a[4usize * a_stride + r] * x4
                            - s_a[5usize * a_stride + r] * x5
                            - s_a[6usize * a_stride + r] * x6
                            - s_a[7usize * a_stride + r] * x7;
                        s_b[idx] = v;
                        r += 4usize;
                    }
                }
            }
            if p + 1 < num_panels {
                sync_cube();
            }
            p += 1;
        }

        // 5. Full-warp coalesced store of solved B tile.
        if valid {
            let mut r = r_b;
            while r < m {
                let mut c = c_half;
                while c < nc {
                    b[bo + (c0 + c) * ldb + r] = s_b[r * b_stride + c];
                    c += c_step;
                }
                r += 64usize;
            }
        }
    }
}

/// High-throughput SMEM variable-size batched `Side::Right` TRSM kernel for `n <= tile`
/// (`tile` in `{32, 64}`).
///
/// Thread `tx` directly owns row `r0 + tx` of `B` across all `n` columns, giving 100%-coalesced
/// global loads and stores with only **1 single top-level `sync_cube()`** (to make `s_inv` visible).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_vbatched_right_smem_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &mut [F],
    a_off: &[u32],
    a_ld: &[u32],
    b_off: &[u32],
    b_ld: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    tile_meta: &[u32],
    num_tiles_u32: u32,
    grid_x_u32: u32,
    alpha: InputScalar,
    #[comptime] tile: usize,
    #[comptime] slots: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
    #[comptime] alpha_mode: u32,
) {
    let alpha = alpha.get::<F>();
    let cta_id = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tile_idx = cta_id * slots + ty;
    let valid = tile_idx < num_tiles_u32 as usize;

    let mut r0 = 0usize;
    let mut m = 0usize;
    let mut n = 0usize;
    let mut ao = 0usize;
    let mut lda = 1usize;
    let mut bo = 0usize;
    let mut ldb = 1usize;
    if valid {
        let batch = tile_meta[tile_idx * 2] as usize;
        r0 = tile_meta[tile_idx * 2 + 1] as usize;
        m = m_arr[batch] as usize;
        n = n_arr[batch] as usize;
        ao = a_off[batch] as usize;
        lda = a_ld[batch] as usize;
        bo = b_off[batch] as usize;
        ldb = b_ld[batch] as usize;
    }
    let row = r0 + tx;
    let row_ok = valid && row < m;

    if comptime!(alpha_mode == 0u32) {
        if row_ok {
            let mut c = 0usize;
            while c < n {
                b[bo + row + c * ldb] = F::new(0.0_f32);
                c += 1;
            }
        }
    } else {
        let mut s_b = Shared::<[F]>::new_slice(slots * tile * 17usize);
        let mut s_inv = Shared::<[F]>::new_slice(slots * tile);
        let base_b = ty * tile * 17usize;
        let base_inv = ty * tile;
        let row_base = base_b + tx;

        if valid && comptime!(!is_unit) {
            let mut c = tx;
            while c < n {
                s_inv[base_inv + c] = F::new(1.0_f32) / a[ao + c + c * lda];
                c += 16;
            }
        }
        if row_ok {
            let mut c = 0usize;
            while c < n {
                let mut v = b[bo + row + c * ldb];
                if comptime!(alpha_mode == 2u32) {
                    v = v * alpha;
                }
                s_b[row_base + c * 17usize] = v;
                c += 1;
            }
        }
        sync_cube();

        if row_ok {
            if comptime!(!is_trans) {
                if comptime!(!is_lower) {
                    // Right Upper NoTrans: X * U = B -> forward left-looking along col k of A.
                    let mut k = 0usize;
                    while k < n {
                        let a_k = ao + k * lda;
                        let mut acc = s_b[row_base + k * 17usize];
                        let mut j = 0usize;
                        while j + 3 < k {
                            acc = acc - s_b[row_base + j * 17usize] * a[a_k + j];
                            acc = acc - s_b[row_base + (j + 1) * 17usize] * a[a_k + j + 1];
                            acc = acc - s_b[row_base + (j + 2) * 17usize] * a[a_k + j + 2];
                            acc = acc - s_b[row_base + (j + 3) * 17usize] * a[a_k + j + 3];
                            j += 4;
                        }
                        while j < k {
                            acc = acc - s_b[row_base + j * 17usize] * a[a_k + j];
                            j += 1;
                        }
                        if comptime!(!is_unit) {
                            acc = acc * s_inv[base_inv + k];
                        }
                        s_b[row_base + k * 17usize] = acc;
                        k += 1;
                    }
                } else {
                    // Right Lower NoTrans: X * L = B -> backward left-looking along col k of A.
                    let mut rem = n;
                    while rem > 0 {
                        let k = rem - 1;
                        let a_k = ao + k * lda;
                        let mut acc = s_b[row_base + k * 17usize];
                        let mut j = k + 1;
                        while j + 3 < n {
                            acc = acc - s_b[row_base + j * 17usize] * a[a_k + j];
                            acc = acc - s_b[row_base + (j + 1) * 17usize] * a[a_k + j + 1];
                            acc = acc - s_b[row_base + (j + 2) * 17usize] * a[a_k + j + 2];
                            acc = acc - s_b[row_base + (j + 3) * 17usize] * a[a_k + j + 3];
                            j += 4;
                        }
                        while j < n {
                            acc = acc - s_b[row_base + j * 17usize] * a[a_k + j];
                            j += 1;
                        }
                        if comptime!(!is_unit) {
                            acc = acc * s_inv[base_inv + k];
                        }
                        s_b[row_base + k * 17usize] = acc;
                        rem -= 1;
                    }
                }
            } else if comptime!(is_lower) {
                // Right Lower Trans: X * L^T = B -> forward 4-way blocked right-looking solve.
                let mut k = 0usize;
                while k + 3 < n {
                    let a_k0 = ao + k * lda;
                    let a_k1 = a_k0 + lda;
                    let a_k2 = a_k1 + lda;
                    let a_k3 = a_k2 + lda;
                    let mut b0 = s_b[row_base + k * 17usize];
                    let mut b1 = s_b[row_base + (k + 1) * 17usize];
                    let mut b2 = s_b[row_base + (k + 2) * 17usize];
                    let mut b3 = s_b[row_base + (k + 3) * 17usize];

                    if comptime!(!is_unit) {
                        b0 = b0 * s_inv[base_inv + k];
                    }
                    s_b[row_base + k * 17usize] = b0;
                    b1 = b1 - b0 * a[a_k0 + k + 1];
                    b2 = b2 - b0 * a[a_k0 + k + 2];
                    b3 = b3 - b0 * a[a_k0 + k + 3];

                    if comptime!(!is_unit) {
                        b1 = b1 * s_inv[base_inv + k + 1];
                    }
                    s_b[row_base + (k + 1) * 17usize] = b1;
                    b2 = b2 - b1 * a[a_k1 + k + 2];
                    b3 = b3 - b1 * a[a_k1 + k + 3];

                    if comptime!(!is_unit) {
                        b2 = b2 * s_inv[base_inv + k + 2];
                    }
                    s_b[row_base + (k + 2) * 17usize] = b2;
                    b3 = b3 - b2 * a[a_k2 + k + 3];

                    if comptime!(!is_unit) {
                        b3 = b3 * s_inv[base_inv + k + 3];
                    }
                    s_b[row_base + (k + 3) * 17usize] = b3;

                    let mut c = k + 4;
                    while c < n {
                        let idx = row_base + c * 17usize;
                        let mut v = s_b[idx];
                        v = v - b0 * a[a_k0 + c];
                        v = v - b1 * a[a_k1 + c];
                        v = v - b2 * a[a_k2 + c];
                        v = v - b3 * a[a_k3 + c];
                        s_b[idx] = v;
                        c += 1;
                    }
                    k += 4;
                }
                while k < n {
                    let a_k = ao + k * lda;
                    let mut bk = s_b[row_base + k * 17usize];
                    if comptime!(!is_unit) {
                        bk = bk * s_inv[base_inv + k];
                    }
                    s_b[row_base + k * 17usize] = bk;
                    let mut c = k + 1;
                    while c < n {
                        let idx = row_base + c * 17usize;
                        let v = s_b[idx] - bk * a[a_k + c];
                        s_b[idx] = v;
                        c += 1;
                    }
                    k += 1;
                }
            } else {
                // Right Upper Trans: X * U^T = B -> backward 4-way blocked right-looking solve.
                let mut rem = n;
                while rem >= 4 {
                    let k3 = rem - 1;
                    let k2 = rem - 2;
                    let k1 = rem - 3;
                    let k0 = rem - 4;
                    let a_k3 = ao + k3 * lda;
                    let a_k2 = ao + k2 * lda;
                    let a_k1 = ao + k1 * lda;
                    let a_k0 = ao + k0 * lda;
                    let mut b3 = s_b[row_base + k3 * 17usize];
                    let mut b2 = s_b[row_base + k2 * 17usize];
                    let mut b1 = s_b[row_base + k1 * 17usize];
                    let mut b0 = s_b[row_base + k0 * 17usize];

                    if comptime!(!is_unit) {
                        b3 = b3 * s_inv[base_inv + k3];
                    }
                    s_b[row_base + k3 * 17usize] = b3;
                    b2 = b2 - b3 * a[a_k3 + k2];
                    b1 = b1 - b3 * a[a_k3 + k1];
                    b0 = b0 - b3 * a[a_k3 + k0];

                    if comptime!(!is_unit) {
                        b2 = b2 * s_inv[base_inv + k2];
                    }
                    s_b[row_base + k2 * 17usize] = b2;
                    b1 = b1 - b2 * a[a_k2 + k1];
                    b0 = b0 - b2 * a[a_k2 + k0];

                    if comptime!(!is_unit) {
                        b1 = b1 * s_inv[base_inv + k1];
                    }
                    s_b[row_base + k1 * 17usize] = b1;
                    b0 = b0 - b1 * a[a_k1 + k0];

                    if comptime!(!is_unit) {
                        b0 = b0 * s_inv[base_inv + k0];
                    }
                    s_b[row_base + k0 * 17usize] = b0;

                    let mut c = 0usize;
                    while c < k0 {
                        let idx = row_base + c * 17usize;
                        let mut v = s_b[idx];
                        v = v - b3 * a[a_k3 + c];
                        v = v - b2 * a[a_k2 + c];
                        v = v - b1 * a[a_k1 + c];
                        v = v - b0 * a[a_k0 + c];
                        s_b[idx] = v;
                        c += 1;
                    }
                    rem -= 4;
                }
                while rem > 0 {
                    let k = rem - 1;
                    let a_k = ao + k * lda;
                    let mut bk = s_b[row_base + k * 17usize];
                    if comptime!(!is_unit) {
                        bk = bk * s_inv[base_inv + k];
                    }
                    s_b[row_base + k * 17usize] = bk;
                    let mut c = 0usize;
                    while c < k {
                        let idx = row_base + c * 17usize;
                        let v = s_b[idx] - bk * a[a_k + c];
                        s_b[idx] = v;
                        c += 1;
                    }
                    rem -= 1;
                }
            }

            // Coalesced store directly from thread's own row in SMEM (no second barrier needed).
            let mut c = 0usize;
            while c < n {
                b[bo + row + c * ldb] = s_b[row_base + c * 17usize];
                c += 1;
            }
        }
    }
}

fn get_or_build_trsm_plan<F: Float + CubeElement>(
    client: &Client,
    side: Side,
    a: &VariableBatchedMatrix<F>,
    b: &VariableBatchedMatrix<F>,
) -> Arc<VbatTrsmPlan> {
    let is_right = side == Side::Right;
    let elem_bytes = core::mem::size_of::<F>();
    let hw = &client.properties().hardware;
    let max_smem = hw.max_shared_memory_size;

    let nb = b.batch_count();
    let max_small_dim = (0..nb)
        .map(|idx| if is_right { b.ncols(idx) } else { b.nrows(idx) })
        .filter(|&d| d > 0 && d <= 64)
        .max()
        .unwrap_or(0);

    let (smem_tile_dim, smem_slots) = if is_right {
        let tile = if max_small_dim <= 32 { 32 } else { 64 };
        let two_slot_bytes = 2 * tile * 18 * elem_bytes;
        let one_slot_bytes = tile * 18 * elem_bytes;
        let slots = if max_smem >= two_slot_bytes
            && hw.max_units_per_cube >= 32
            && hw.max_cube_dim.1 >= 2
        {
            2
        } else if max_smem >= one_slot_bytes && hw.max_units_per_cube >= 16 {
            1
        } else {
            0
        };
        (tile, slots)
    } else {
        // Side::Left smem16 holds both s_b and s_a (2 * 16 * 17 elements per slot).
        let two_slot_bytes = 2 * 2 * 16 * 17 * elem_bytes;
        let one_slot_bytes = 2 * 16 * 17 * elem_bytes;
        let slots = if max_smem >= two_slot_bytes
            && hw.max_units_per_cube >= 32
            && hw.max_cube_dim.1 >= 2
        {
            2
        } else if max_smem >= one_slot_bytes && hw.max_units_per_cube >= 16 {
            1
        } else {
            0
        };
        (16, slots)
    };

    let choose_panel_col_tile = |tile: usize| -> usize {
        if !is_right
            && max_smem >= (tile * 33 + 8 * (tile + 1)) * elem_bytes
            && hw.max_units_per_cube >= 128
            && hw.max_cube_dim.0 >= 32
            && hw.max_cube_dim.1 >= 4
        {
            32usize
        } else if !is_right
            && max_smem >= (tile * 17 + 8 * (tile + 1)) * elem_bytes
            && hw.max_units_per_cube >= 64
            && hw.max_cube_dim.0 >= 16
            && hw.max_cube_dim.1 >= 4
        {
            16usize
        } else {
            0usize
        }
    };
    let col_tile32 = choose_panel_col_tile(32);
    let col_tile64 = choose_panel_col_tile(64);
    let col_tile96 = choose_panel_col_tile(96);
    let col_tile128 = choose_panel_col_tile(128);

    if let Ok(guard) = b.layout.trsm_plan.lock()
        && let Some(plan) = guard.as_ref()
        && plan.a_layout_id == a.layout.id
        && plan.is_right == is_right
        && plan.elem_bytes == elem_bytes
        && plan.smem_slots == smem_slots
    {
        return Arc::clone(plan);
    }

    let mut smem_entries: Vec<(usize, u32, u32)> = Vec::new();
    let mut panel32_entries: Vec<(usize, u32, u32)> = Vec::new();
    let mut panel48_entries: Vec<(usize, u32, u32)> = Vec::new();
    let mut panel64_entries: Vec<(usize, u32, u32)> = Vec::new();
    let mut panel96_entries: Vec<(usize, u32, u32)> = Vec::new();
    let mut panel128_entries: Vec<(usize, u32, u32)> = Vec::new();
    let mut gen_ids: Vec<u32> = Vec::new();

    for idx in 0..nb {
        let m = b.nrows(idx);
        let n = b.ncols(idx);
        if m == 0 || n == 0 {
            continue;
        }
        let tri_dim = if is_right { n } else { m };
        let other_dim = if is_right { m } else { n };
        if is_right {
            if smem_slots > 0 && tri_dim <= 64 {
                let mut off = 0usize;
                while off < other_dim {
                    smem_entries.push((tri_dim, idx as u32, off as u32));
                    off += 16;
                }
            } else {
                gen_ids.push(idx as u32);
            }
        } else if smem_slots > 0 && tri_dim <= 16 {
            let mut off = 0usize;
            while off < other_dim {
                smem_entries.push((tri_dim, idx as u32, off as u32));
                off += 16;
            }
        } else if col_tile32 > 0 && tri_dim <= 32 {
            let mut off = 0usize;
            while off < other_dim {
                panel32_entries.push((tri_dim, idx as u32, off as u32));
                off += col_tile32;
            }
        } else if col_tile64 > 0 && tri_dim <= 48 {
            let mut off = 0usize;
            while off < other_dim {
                panel48_entries.push((tri_dim, idx as u32, off as u32));
                off += col_tile64;
            }
        } else if col_tile64 > 0 && tri_dim <= 64 {
            let mut off = 0usize;
            while off < other_dim {
                panel64_entries.push((tri_dim, idx as u32, off as u32));
                off += col_tile64;
            }
        } else if col_tile96 > 0 && tri_dim <= 96 {
            let mut off = 0usize;
            while off < other_dim {
                panel96_entries.push((tri_dim, idx as u32, off as u32));
                off += col_tile96;
            }
        } else if col_tile128 > 0 && tri_dim <= 128 {
            let mut off = 0usize;
            while off < other_dim {
                panel128_entries.push((tri_dim, idx as u32, off as u32));
                off += col_tile128;
            }
        } else {
            gen_ids.push(idx as u32);
        }
    }

    // Merge tiny 33..48 bucket into 49..64 to avoid extra launch overhead on small batches.
    if panel48_entries.len() < 128 && !panel64_entries.is_empty() {
        panel64_entries.extend_from_slice(&panel48_entries);
        panel48_entries.clear();
    }

    // Sort descending by triangular dimension so adjacent slots packed into the same warp have
    // identical/similar work and the longest blocks schedule first (eliminating tail effect).
    smem_entries.sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));

    let smem_num_tiles = smem_entries.len();
    let smem_tiles_dev = if smem_num_tiles > 0 {
        let mut meta = Vec::with_capacity(smem_num_tiles * 2);
        for &(_, bid, off) in &smem_entries {
            meta.push(bid);
            meta.push(off);
        }
        Some(DeviceVec::from_slice(client, &meta))
    } else {
        None
    };

    let mut panel_buckets = Vec::new();
    let mut push_panel_bucket =
        |tile: usize, col_tile: usize, mut entries: Vec<(usize, u32, u32)>| {
            if entries.is_empty() {
                return;
            }
            entries.sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
            let max_m = entries[0].0;
            let num_panels = max_m.div_ceil(8);
            let num_tiles = entries.len();
            let mut meta = Vec::with_capacity(num_tiles * 2);
            for &(_, bid, off) in &entries {
                meta.push(bid);
                meta.push(off);
            }
            panel_buckets.push(VbatTrsmPanelBucket {
                tile,
                col_tile,
                num_panels,
                num_tiles,
                tiles_dev: DeviceVec::from_slice(client, &meta),
            });
        };
    push_panel_bucket(128, col_tile128, panel128_entries);
    push_panel_bucket(96, col_tile96, panel96_entries);
    push_panel_bucket(64, col_tile64, panel64_entries);
    push_panel_bucket(64, col_tile64, panel48_entries);
    push_panel_bucket(32, col_tile32, panel32_entries);

    let mut gen_buckets = Vec::new();
    if !gen_ids.is_empty() {
        // Bucket remaining `tri_dim > 64` matrices by size.
        let mut max_dim_all = 0usize;
        for &bid_u32 in &gen_ids {
            let idx = bid_u32 as usize;
            let d = if is_right { b.ncols(idx) } else { b.nrows(idx) };
            max_dim_all = max_dim_all.max(d);
        }
        let mut t_batch = Vec::new();
        let mut t_off = Vec::new();
        for &bid_u32 in &gen_ids {
            let idx = bid_u32 as usize;
            let other_dim = if is_right { b.nrows(idx) } else { b.ncols(idx) };
            let mut off = 0usize;
            while off < other_dim {
                t_batch.push(bid_u32);
                t_off.push(off as u32);
                off += 16;
            }
        }
        if !t_batch.is_empty() {
            gen_buckets.push(VbatTrsmGenBucket {
                max_dim: max_dim_all,
                num_tiles: t_batch.len(),
                tb_dev: DeviceVec::from_slice(client, &t_batch),
                tc_dev: DeviceVec::from_slice(client, &t_off),
            });
        }
    }

    let plan = Arc::new(VbatTrsmPlan {
        a_layout_id: a.layout.id,
        is_right,
        elem_bytes,
        smem_slots,
        smem_tile_dim,
        smem_num_tiles,
        smem_tiles_dev,
        panel_buckets,
        gen_buckets,
    });
    if let Ok(mut guard) = b.layout.trsm_plan.lock() {
        *guard = Some(Arc::clone(&plan));
    }
    plan
}

/// Variable-dimension batched triangular matrix equation solver (`TRSM`) supporting all 16
/// `Side × Uplo × Transpose × Diag` combinations for heterogeneous matrix dimensions
/// `(m_b, n_b)`, overwriting `b` in-place with `X`:
/// - [`Side::Left`]: solves `op(A_b) X_b = α B_b` where `A_b` is `m_b × m_b` and `B_b` is
///   `m_b × n_b`.
/// - [`Side::Right`]: solves `X_b op(A_b) = α B_b` where `A_b` is `n_b × n_b` and `B_b` is
///   `m_b × n_b`.
///
/// # Algorithm & Cached GPU Scheduling
/// Builds and caches a layout-keyed TRSM plan on `b` (zero H2D plan uploads on subsequent solves
/// with the same batch shapes) partitioning tiles across three WGSL-uniform execution tiers:
/// - **Panel-blocked Left TRSM (`panel_buckets`)**: multi-panel SMEM triangular solves with
///   register-blocked trailing updates for medium-to-large Left systems.
/// - **Multi-slot SMEM TRSM (`smem_tiles_dev`)**: packs multiple small triangular tiles per CTA
///   in bank-conflict-free shared memory for both Left (`16×slots`) and Right modes.
/// - **General 2D-CTA TRSM (`gen_buckets`)**: `16×16` cooperative CTA fallback bucketed by
///   `max_dim` so all `sync_cube()` barriers remain strictly WGSL-uniform across CUDA, Vulkan
///   SPIR-V, and WebGPU.
///
/// Compile-time specialization handles `alpha == 0`, `alpha == 1`, and general `alpha`, as well
/// as all `(uplo, trans, diag)` combinations.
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
/// - `client`: Active CubeCL compute client executing the variable-batched TRSM kernels.
/// - `side`: [`Side::Left`] for `op(A_b) X_b = α B_b`, or [`Side::Right`] for `X_b op(A_b) = α B_b`.
/// - `uplo`: [`Uplo::Lower`] if `A_b` is lower triangular, or [`Uplo::Upper`] if upper triangular.
/// - `trans`: [`Transpose::NoTrans`] to use `A_b`, or [`Transpose::Trans`] to use `A_bᵀ`.
/// - `diag`: [`Diag::Unit`] to assume unit diagonal (`1.0`, diagonal entries not read), or
///   [`Diag::NonUnit`] to divide by stored diagonal entries `A_b[i, i]`.
/// - `alpha`: Scalar multiplier `α` applied to `B_b`.
/// - `a`: Variable-size batch of square triangular matrices (`m_b × m_b` for Left, `n_b × n_b` for
///   Right).
/// - `b`: Mutable variable-size right-hand-side batch of shape `(m_b, n_b)`. **Overwritten
///   in-place** with the solution batch `X`.
///
/// # Returns
/// `Ok(())` once all TRSM bucket kernels have been queued (no-op when `batch_count == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `a.batch_count() != b.batch_count()`.
/// - [`LibreSparseError::InvalidMatrix`]: if any matrix `A_b` is not square or its order does not
///   match `b.nrows(b)` ([`Side::Left`]) or `b.ncols(b)` ([`Side::Right`]).
#[allow(clippy::too_many_arguments)]
pub fn trsm_vbatched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    alpha: F,
    a: &VariableBatchedMatrix<F>,
    b: &mut VariableBatchedMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "trsm_vbatched")?;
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
    let alpha_mode: u32 = if alpha == <F as num_traits::Zero>::zero() {
        0
    } else if alpha == <F as num_traits::One>::one() {
        1
    } else {
        2
    };

    let plan = get_or_build_trsm_plan(client, side, a, b);

    for bucket in &plan.panel_buckets {
        let (cc, gx) = grid_2d(bucket.num_tiles);
        unsafe {
            trsm_vbatched_left_panel8_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(bucket.col_tile as u32, 4),
                a.as_array_arg(),
                b.as_array_arg(),
                a.layout.offsets_dev.as_array_arg(),
                a.layout.lds_dev.as_array_arg(),
                b.layout.offsets_dev.as_array_arg(),
                b.layout.lds_dev.as_array_arg(),
                b.layout.nrows_dev.as_array_arg(),
                b.layout.ncols_dev.as_array_arg(),
                bucket.tiles_dev.as_array_arg(),
                bucket.num_tiles as u32,
                gx,
                bucket.num_panels as u32,
                InputScalar::new(alpha, F::elem_type_native()),
                bucket.tile,
                bucket.col_tile,
                is_lower,
                is_trans,
                is_unit,
                alpha_mode,
            );
        }
    }

    if let Some(ref tiles_dev) = plan.smem_tiles_dev {
        let slots = plan.smem_slots;
        let tile = plan.smem_tile_dim;
        let num_ctas = plan.smem_num_tiles.div_ceil(slots);
        let (cc, gx) = grid_2d(num_ctas);
        match side {
            Side::Left => unsafe {
                trsm_vbatched_left_smem16_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    CubeDim::new_2d(16, slots as u32),
                    a.as_array_arg(),
                    b.as_array_arg(),
                    a.layout.offsets_dev.as_array_arg(),
                    a.layout.lds_dev.as_array_arg(),
                    b.layout.offsets_dev.as_array_arg(),
                    b.layout.lds_dev.as_array_arg(),
                    b.layout.nrows_dev.as_array_arg(),
                    b.layout.ncols_dev.as_array_arg(),
                    tiles_dev.as_array_arg(),
                    plan.smem_num_tiles as u32,
                    gx,
                    InputScalar::new(alpha, F::elem_type_native()),
                    slots,
                    is_lower,
                    is_trans,
                    is_unit,
                    alpha_mode,
                );
            },
            Side::Right => unsafe {
                trsm_vbatched_right_smem_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    CubeDim::new_2d(16, slots as u32),
                    a.as_array_arg(),
                    b.as_array_arg(),
                    a.layout.offsets_dev.as_array_arg(),
                    a.layout.lds_dev.as_array_arg(),
                    b.layout.offsets_dev.as_array_arg(),
                    b.layout.lds_dev.as_array_arg(),
                    b.layout.nrows_dev.as_array_arg(),
                    b.layout.ncols_dev.as_array_arg(),
                    tiles_dev.as_array_arg(),
                    plan.smem_num_tiles as u32,
                    gx,
                    InputScalar::new(alpha, F::elem_type_native()),
                    tile,
                    slots,
                    is_lower,
                    is_trans,
                    is_unit,
                    alpha_mode,
                );
            },
        }
    }

    for bucket in &plan.gen_buckets {
        let (cc, gx) = grid_2d(bucket.num_tiles);
        match side {
            Side::Left => unsafe {
                trsm_vbatched_left_kernel::launch_unchecked::<F>(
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
                    bucket.tb_dev.as_array_arg(),
                    bucket.tc_dev.as_array_arg(),
                    bucket.num_tiles as u32,
                    gx,
                    bucket.max_dim as u32,
                    InputScalar::new(alpha, F::elem_type_native()),
                    is_lower,
                    is_trans,
                    is_unit,
                );
            },
            Side::Right => unsafe {
                trsm_vbatched_right_kernel::launch_unchecked::<F>(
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
                    bucket.tb_dev.as_array_arg(),
                    bucket.tc_dev.as_array_arg(),
                    bucket.num_tiles as u32,
                    gx,
                    bucket.max_dim as u32,
                    InputScalar::new(alpha, F::elem_type_native()),
                    is_lower,
                    is_trans,
                    is_unit,
                );
            },
        }
    }

    Ok(())
}

// ============================================================================
// 3. Variable-Size Batched Cholesky (`potrf_vbatched` / `potrs_vbatched`)
// ============================================================================

/// Rectangular Full Packed (RFP) shared-memory index for a symmetric triangle of even order
/// `tile` (`half = tile / 2`, `stride = tile + 1`), mapping every `(row, col)` with
/// `0 <= col <= row < tile` bijectively onto `half * (tile + 1)` elements (exact 2x SMEM
/// reduction, contiguous in `row` -> zero shared-memory bank conflicts).
#[cube]
fn rfp_idx(
    row: usize,
    col: usize,
    #[comptime] tile: usize,
    #[comptime] half: usize,
    #[comptime] stride: usize,
) -> usize {
    if col < half {
        (row + 1usize) + col * stride
    } else {
        (tile - 1usize - row) + (tile - 1usize - col) * stride
    }
}

/// Fast full-precision reciprocal square root (`1 / sqrt(d)`) using hardware `inverse_sqrt` plus
/// one Newton-Raphson refinement step (`<= 0.5 ULP` for `f32` and `f64` on CUDA/Vulkan).
#[cube]
fn chol_rsqrt<F: Float>(d: F) -> F {
    let y0 = F::inverse_sqrt(d);
    y0 * (F::new(1.5_f32) - F::new(0.5_f32) * d * y0 * y0)
}

/// Multi-matrix-per-CTA `NB = 4` blocked SMEM Cholesky kernel for `n <= 16`
/// (`CubeDim::new_2d(16, 2)` = 1 warp/CTA, 2 independent matrices per CTA, bank-conflict-free
/// stride `17`, only `2 * ceil(n / 4) <= 8` barriers total, 4 FMAs per SMEM RMW).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::neg_cmp_op_on_partial_ord
)]
fn potrf_vbatched_smem_multi_kernel<F: Float>(
    a: &mut [F],
    offsets: &[u32],
    lds: &[u32],
    n_arr: &[u32],
    batch_ids: &[u32],
    info_out: &mut [i32],
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_n_u32: u32,
    #[comptime] is_lower: bool,
) {
    let cta_id = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let slot_idx = cta_id * 2usize + ty;
    let valid = slot_idx < num_batches_u32 as usize;

    let mut s_a = Shared::<[F]>::new_slice(2usize * 16usize * 17usize);
    let mut s_diag = Shared::<[F]>::new_slice(20usize);
    let mut s_fail = Shared::<[i32]>::new_slice(2usize);
    if tx == 0 {
        s_fail[ty] = 0i32;
    }

    let mut batch = 0usize;
    let mut n = 0usize;
    let mut ao = 0usize;
    let mut lda = 1usize;
    if valid {
        batch = batch_ids[slot_idx] as usize;
        n = n_arr[batch] as usize;
        ao = offsets[batch] as usize;
        lda = lds[batch] as usize;
    }

    let base = ty * 16usize * 17usize;
    let dbase = ty * 10usize;
    if valid && tx < n {
        let mut c = 0usize;
        while c < n {
            if comptime!(is_lower) {
                if tx >= c {
                    s_a[base + tx + c * 17usize] = a[ao + tx + c * lda];
                }
            } else if tx <= c {
                s_a[base + tx + c * 17usize] = a[ao + tx + c * lda];
            }
            c += 1;
        }
    }
    sync_cube();

    let max_n = max_n_u32 as usize;
    let mut kb = 0usize;
    while kb < max_n {
        if valid && kb < n && s_fail[ty] == 0i32 {
            let k0 = kb;
            let k1 = kb + 1;
            let k2 = kb + 2;
            let k3 = kb + 3;
            if kb + 4 <= n {
                let a00 = s_a[base + k0 + k0 * 17usize];
                let a11 = s_a[base + k1 + k1 * 17usize];
                let a22 = s_a[base + k2 + k2 * 17usize];
                let a33 = s_a[base + k3 + k3 * 17usize];
                let a10 = if comptime!(is_lower) {
                    s_a[base + k1 + k0 * 17usize]
                } else {
                    s_a[base + k0 + k1 * 17usize]
                };
                let a20 = if comptime!(is_lower) {
                    s_a[base + k2 + k0 * 17usize]
                } else {
                    s_a[base + k0 + k2 * 17usize]
                };
                let a21 = if comptime!(is_lower) {
                    s_a[base + k2 + k1 * 17usize]
                } else {
                    s_a[base + k1 + k2 * 17usize]
                };
                let a30 = if comptime!(is_lower) {
                    s_a[base + k3 + k0 * 17usize]
                } else {
                    s_a[base + k0 + k3 * 17usize]
                };
                let a31 = if comptime!(is_lower) {
                    s_a[base + k3 + k1 * 17usize]
                } else {
                    s_a[base + k1 + k3 * 17usize]
                };
                let a32 = if comptime!(is_lower) {
                    s_a[base + k3 + k2 * 17usize]
                } else {
                    s_a[base + k2 + k3 * 17usize]
                };

                let mut fail = 0i32;
                let mut l00 = F::new(0.0_f32);
                let mut inv0 = F::new(0.0_f32);
                let mut l10 = F::new(0.0_f32);
                let mut l20 = F::new(0.0_f32);
                let mut l30 = F::new(0.0_f32);
                let mut l11 = F::new(0.0_f32);
                let mut inv1 = F::new(0.0_f32);
                let mut l21 = F::new(0.0_f32);
                let mut l31 = F::new(0.0_f32);
                let mut l22 = F::new(0.0_f32);
                let mut inv2 = F::new(0.0_f32);
                let mut l32 = F::new(0.0_f32);
                let mut l33 = F::new(0.0_f32);
                let mut inv3 = F::new(0.0_f32);

                if !(a00 > F::new(0.0_f32)) {
                    fail = (k0 + 1) as i32;
                } else {
                    inv0 = chol_rsqrt::<F>(a00);
                    l00 = a00 * inv0;
                    l10 = a10 * inv0;
                    l20 = a20 * inv0;
                    l30 = a30 * inv0;
                    let d1 = a11 - l10 * l10;
                    if !(d1 > F::new(0.0_f32)) {
                        fail = (k1 + 1) as i32;
                    } else {
                        inv1 = chol_rsqrt::<F>(d1);
                        l11 = d1 * inv1;
                        l21 = (a21 - l20 * l10) * inv1;
                        l31 = (a31 - l30 * l10) * inv1;
                        let d2 = a22 - l20 * l20 - l21 * l21;
                        if !(d2 > F::new(0.0_f32)) {
                            fail = (k2 + 1) as i32;
                        } else {
                            inv2 = chol_rsqrt::<F>(d2);
                            l22 = d2 * inv2;
                            l32 = (a32 - l30 * l20 - l31 * l21) * inv2;
                            let d3 = a33 - l30 * l30 - l31 * l31 - l32 * l32;
                            if !(d3 > F::new(0.0_f32)) {
                                fail = (k3 + 1) as i32;
                            } else {
                                inv3 = chol_rsqrt::<F>(d3);
                                l33 = d3 * inv3;
                            }
                        }
                    }
                }

                if fail != 0i32 {
                    if tx == 0 {
                        s_fail[ty] = fail;
                    }
                } else if tx == 0 {
                    s_diag[dbase] = l00;
                    s_diag[dbase + 1] = l10;
                    s_diag[dbase + 2] = l20;
                    s_diag[dbase + 3] = l30;
                    s_diag[dbase + 4] = l11;
                    s_diag[dbase + 5] = l21;
                    s_diag[dbase + 6] = l31;
                    s_diag[dbase + 7] = l22;
                    s_diag[dbase + 8] = l32;
                    s_diag[dbase + 9] = l33;
                } else if tx >= kb + 4 && tx < n {
                    if comptime!(is_lower) {
                        let p0 = s_a[base + tx + k0 * 17usize] * inv0;
                        let p1 = (s_a[base + tx + k1 * 17usize] - p0 * l10) * inv1;
                        let p2 = (s_a[base + tx + k2 * 17usize] - p0 * l20 - p1 * l21) * inv2;
                        let p3 =
                            (s_a[base + tx + k3 * 17usize] - p0 * l30 - p1 * l31 - p2 * l32) * inv3;
                        s_a[base + tx + k0 * 17usize] = p0;
                        s_a[base + tx + k1 * 17usize] = p1;
                        s_a[base + tx + k2 * 17usize] = p2;
                        s_a[base + tx + k3 * 17usize] = p3;
                    } else {
                        let p0 = s_a[base + k0 + tx * 17usize] * inv0;
                        let p1 = (s_a[base + k1 + tx * 17usize] - p0 * l10) * inv1;
                        let p2 = (s_a[base + k2 + tx * 17usize] - p0 * l20 - p1 * l21) * inv2;
                        let p3 =
                            (s_a[base + k3 + tx * 17usize] - p0 * l30 - p1 * l31 - p2 * l32) * inv3;
                        s_a[base + k0 + tx * 17usize] = p0;
                        s_a[base + k1 + tx * 17usize] = p1;
                        s_a[base + k2 + tx * 17usize] = p2;
                        s_a[base + k3 + tx * 17usize] = p3;
                    }
                }
            } else if tx == 0 {
                // Tail corner (`rem = n - kb` in `{1, 2, 3}`): factor in place.
                let rem = n - kb;
                let a00 = s_a[base + k0 + k0 * 17usize];
                if !(a00 > F::new(0.0_f32)) {
                    s_fail[ty] = (k0 + 1) as i32;
                } else {
                    let inv0 = chol_rsqrt::<F>(a00);
                    let l00 = a00 * inv0;
                    s_a[base + k0 + k0 * 17usize] = l00;
                    if rem >= 2 {
                        let l10 = if comptime!(is_lower) {
                            s_a[base + k1 + k0 * 17usize] * inv0
                        } else {
                            s_a[base + k0 + k1 * 17usize] * inv0
                        };
                        if comptime!(is_lower) {
                            s_a[base + k1 + k0 * 17usize] = l10;
                        } else {
                            s_a[base + k0 + k1 * 17usize] = l10;
                        }
                        let d1 = s_a[base + k1 + k1 * 17usize] - l10 * l10;
                        if !(d1 > F::new(0.0_f32)) {
                            s_fail[ty] = (k1 + 1) as i32;
                        } else {
                            let inv1 = chol_rsqrt::<F>(d1);
                            let l11 = d1 * inv1;
                            s_a[base + k1 + k1 * 17usize] = l11;
                            if rem >= 3 {
                                let l20 = if comptime!(is_lower) {
                                    s_a[base + k2 + k0 * 17usize] * inv0
                                } else {
                                    s_a[base + k0 + k2 * 17usize] * inv0
                                };
                                let l21 = if comptime!(is_lower) {
                                    (s_a[base + k2 + k1 * 17usize] - l20 * l10) * inv1
                                } else {
                                    (s_a[base + k1 + k2 * 17usize] - l20 * l10) * inv1
                                };
                                if comptime!(is_lower) {
                                    s_a[base + k2 + k0 * 17usize] = l20;
                                    s_a[base + k2 + k1 * 17usize] = l21;
                                } else {
                                    s_a[base + k0 + k2 * 17usize] = l20;
                                    s_a[base + k1 + k2 * 17usize] = l21;
                                }
                                let d2 = s_a[base + k2 + k2 * 17usize] - l20 * l20 - l21 * l21;
                                if !(d2 > F::new(0.0_f32)) {
                                    s_fail[ty] = (k2 + 1) as i32;
                                } else {
                                    s_a[base + k2 + k2 * 17usize] = d2 * chol_rsqrt::<F>(d2);
                                }
                            }
                        }
                    }
                }
            }
        }
        sync_cube();

        if valid && kb + 4 <= n && s_fail[ty] == 0i32 {
            let k0 = kb;
            let k1 = kb + 1;
            let k2 = kb + 2;
            let k3 = kb + 3;
            if tx == 0 {
                s_a[base + k0 + k0 * 17usize] = s_diag[dbase];
                s_a[base + k1 + k1 * 17usize] = s_diag[dbase + 4];
                s_a[base + k2 + k2 * 17usize] = s_diag[dbase + 7];
                s_a[base + k3 + k3 * 17usize] = s_diag[dbase + 9];
                if comptime!(is_lower) {
                    s_a[base + k1 + k0 * 17usize] = s_diag[dbase + 1];
                    s_a[base + k2 + k0 * 17usize] = s_diag[dbase + 2];
                    s_a[base + k3 + k0 * 17usize] = s_diag[dbase + 3];
                    s_a[base + k2 + k1 * 17usize] = s_diag[dbase + 5];
                    s_a[base + k3 + k1 * 17usize] = s_diag[dbase + 6];
                    s_a[base + k3 + k2 * 17usize] = s_diag[dbase + 8];
                } else {
                    s_a[base + k0 + k1 * 17usize] = s_diag[dbase + 1];
                    s_a[base + k0 + k2 * 17usize] = s_diag[dbase + 2];
                    s_a[base + k0 + k3 * 17usize] = s_diag[dbase + 3];
                    s_a[base + k1 + k2 * 17usize] = s_diag[dbase + 5];
                    s_a[base + k1 + k3 * 17usize] = s_diag[dbase + 6];
                    s_a[base + k2 + k3 * 17usize] = s_diag[dbase + 8];
                }
            }
            if tx >= kb + 4 && tx < n {
                if comptime!(is_lower) {
                    let p0 = s_a[base + tx + k0 * 17usize];
                    let p1 = s_a[base + tx + k1 * 17usize];
                    let p2 = s_a[base + tx + k2 * 17usize];
                    let p3 = s_a[base + tx + k3 * 17usize];
                    let mut c = kb + 4;
                    while c <= tx {
                        let idx = base + tx + c * 17usize;
                        let v = s_a[idx]
                            - p0 * s_a[base + c + k0 * 17usize]
                            - p1 * s_a[base + c + k1 * 17usize]
                            - p2 * s_a[base + c + k2 * 17usize]
                            - p3 * s_a[base + c + k3 * 17usize];
                        s_a[idx] = v;
                        c += 1;
                    }
                } else {
                    let p0 = s_a[base + k0 + tx * 17usize];
                    let p1 = s_a[base + k1 + tx * 17usize];
                    let p2 = s_a[base + k2 + tx * 17usize];
                    let p3 = s_a[base + k3 + tx * 17usize];
                    let mut r = kb + 4;
                    while r <= tx {
                        let idx = base + r + tx * 17usize;
                        let v = s_a[idx]
                            - s_a[base + k0 + r * 17usize] * p0
                            - s_a[base + k1 + r * 17usize] * p1
                            - s_a[base + k2 + r * 17usize] * p2
                            - s_a[base + k3 + r * 17usize] * p3;
                        s_a[idx] = v;
                        r += 1;
                    }
                }
            }
        }
        sync_cube();
        kb += 4usize;
    }

    if valid && tx < n {
        let mut c = 0usize;
        while c < n {
            if comptime!(is_lower) {
                if tx >= c {
                    a[ao + tx + c * lda] = s_a[base + tx + c * 17usize];
                }
            } else if tx <= c {
                a[ao + tx + c * lda] = s_a[base + tx + c * 17usize];
            }
            c += 1;
        }
        if tx == 0 {
            info_out[batch] = s_fail[ty];
        }
    }
}

/// 2D-CTA `NB = 4` blocked right-looking RFP-SMEM Cholesky kernel for `n <= tile`
/// (`tile` in `{32, 48, 64}`, `CubeDim::new_2d(tile, col_workers)` with `col_workers = 4`).
///
/// Uses Rectangular Full Packed (RFP) shared memory (`(tile / 2) * (tile + 1)` elements — exact
/// 2x SMEM reduction vs full `tile x (tile + 1)` so `64 x 64 f64` fits in `16.7 KB` and
/// `64 x 64 f32` fits in `8.4 KB` even on 16 KB WebGPU!), unified Lower/Upper inner loop with
/// coalesced global load/store in both modes, Newton-refined `chol_rsqrt`, and an optional
/// `single_thread_diag` mode (`f64` with `tile > 32`) that runs the `4 x 4` diagonal factor on
/// only 1 warp instead of 2 warps.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::neg_cmp_op_on_partial_ord
)]
fn potrf_vbatched_smem_2d_kernel<F: Float>(
    a: &mut [F],
    offsets: &[u32],
    lds: &[u32],
    n_arr: &[u32],
    batch_ids: &[u32],
    info_out: &mut [i32],
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_n_u32: u32,
    #[comptime] tile: usize,
    #[comptime] col_workers: usize,
    #[comptime] is_lower: bool,
    #[comptime] single_thread_diag: bool,
) {
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let valid = bid < num_batches_u32 as usize;

    let half = comptime!(tile / 2usize);
    let stride = comptime!(tile + 1usize);
    let mut s_a = Shared::<[F]>::new_slice(half * stride);
    let mut s_diag = Shared::<[F]>::new_slice(10usize);
    let mut s_fail = Shared::<[i32]>::new_slice(2usize);
    if tx == 0 && ty == 0 {
        s_fail[0] = 0i32;
    }

    let mut batch = 0usize;
    let mut n = 0usize;
    let mut ao = 0usize;
    let mut lda = 1usize;
    if valid {
        batch = batch_ids[bid] as usize;
        n = n_arr[batch] as usize;
        ao = offsets[batch] as usize;
        lda = lds[batch] as usize;
    }

    // Coalesced global load into RFP SMEM (for Upper, transpose `(tx, c) -> rfp_idx(c, tx)` so
    // the entire inner factorization loop is 100% identical to Lower with zero `is_lower` checks).
    if valid && tx < n {
        let mut c = ty;
        while c < n {
            if comptime!(is_lower) {
                if tx >= c {
                    s_a[rfp_idx(tx, c, tile, half, stride)] = a[ao + tx + c * lda];
                }
            } else if tx <= c {
                s_a[rfp_idx(c, tx, tile, half, stride)] = a[ao + tx + c * lda];
            }
            c += col_workers;
        }
    }
    sync_cube();

    let max_n = max_n_u32 as usize;
    let mut kb = 0usize;
    while kb < max_n {
        let k0 = kb;
        let k1 = kb + 1;
        let k2 = kb + 2;
        let k3 = kb + 3;

        if comptime!(single_thread_diag) {
            // Phase 1a (single thread / single warp): factor the 4x4 diagonal block and broadcast
            // `[l10, l20, l30, l21, l31, l32, inv0, inv1, inv2, inv3]` via `s_diag`.
            if valid && kb < n && tx == 0 && ty == 0 && s_fail[0] == 0i32 {
                if kb + 4 <= n {
                    let a00 = s_a[rfp_idx(k0, k0, tile, half, stride)];
                    let a11 = s_a[rfp_idx(k1, k1, tile, half, stride)];
                    let a22 = s_a[rfp_idx(k2, k2, tile, half, stride)];
                    let a33 = s_a[rfp_idx(k3, k3, tile, half, stride)];
                    let a10 = s_a[rfp_idx(k1, k0, tile, half, stride)];
                    let a20 = s_a[rfp_idx(k2, k0, tile, half, stride)];
                    let a21 = s_a[rfp_idx(k2, k1, tile, half, stride)];
                    let a30 = s_a[rfp_idx(k3, k0, tile, half, stride)];
                    let a31 = s_a[rfp_idx(k3, k1, tile, half, stride)];
                    let a32 = s_a[rfp_idx(k3, k2, tile, half, stride)];

                    if !(a00 > F::new(0.0_f32)) {
                        s_fail[0] = (k0 + 1) as i32;
                    } else {
                        let inv0 = chol_rsqrt::<F>(a00);
                        let l00 = a00 * inv0;
                        let l10 = a10 * inv0;
                        let l20 = a20 * inv0;
                        let l30 = a30 * inv0;
                        let d1 = a11 - l10 * l10;
                        if !(d1 > F::new(0.0_f32)) {
                            s_fail[0] = (k1 + 1) as i32;
                        } else {
                            let inv1 = chol_rsqrt::<F>(d1);
                            let l11 = d1 * inv1;
                            let l21 = (a21 - l20 * l10) * inv1;
                            let l31 = (a31 - l30 * l10) * inv1;
                            let d2 = a22 - l20 * l20 - l21 * l21;
                            if !(d2 > F::new(0.0_f32)) {
                                s_fail[0] = (k2 + 1) as i32;
                            } else {
                                let inv2 = chol_rsqrt::<F>(d2);
                                let l22 = d2 * inv2;
                                let l32 = (a32 - l30 * l20 - l31 * l21) * inv2;
                                let d3 = a33 - l30 * l30 - l31 * l31 - l32 * l32;
                                if !(d3 > F::new(0.0_f32)) {
                                    s_fail[0] = (k3 + 1) as i32;
                                } else {
                                    let inv3 = chol_rsqrt::<F>(d3);
                                    let l33 = d3 * inv3;
                                    s_a[rfp_idx(k0, k0, tile, half, stride)] = l00;
                                    s_a[rfp_idx(k1, k0, tile, half, stride)] = l10;
                                    s_a[rfp_idx(k2, k0, tile, half, stride)] = l20;
                                    s_a[rfp_idx(k3, k0, tile, half, stride)] = l30;
                                    s_a[rfp_idx(k1, k1, tile, half, stride)] = l11;
                                    s_a[rfp_idx(k2, k1, tile, half, stride)] = l21;
                                    s_a[rfp_idx(k3, k1, tile, half, stride)] = l31;
                                    s_a[rfp_idx(k2, k2, tile, half, stride)] = l22;
                                    s_a[rfp_idx(k3, k2, tile, half, stride)] = l32;
                                    s_a[rfp_idx(k3, k3, tile, half, stride)] = l33;
                                    s_diag[0] = l10;
                                    s_diag[1] = l20;
                                    s_diag[2] = l30;
                                    s_diag[3] = l21;
                                    s_diag[4] = l31;
                                    s_diag[5] = l32;
                                    s_diag[6] = inv0;
                                    s_diag[7] = inv1;
                                    s_diag[8] = inv2;
                                    s_diag[9] = inv3;
                                }
                            }
                        }
                    }
                } else {
                    let rem = n - kb;
                    let a00 = s_a[rfp_idx(k0, k0, tile, half, stride)];
                    if !(a00 > F::new(0.0_f32)) {
                        s_fail[0] = (k0 + 1) as i32;
                    } else {
                        let inv0 = chol_rsqrt::<F>(a00);
                        s_a[rfp_idx(k0, k0, tile, half, stride)] = a00 * inv0;
                        if rem >= 2 {
                            let l10 = s_a[rfp_idx(k1, k0, tile, half, stride)] * inv0;
                            s_a[rfp_idx(k1, k0, tile, half, stride)] = l10;
                            let d1 = s_a[rfp_idx(k1, k1, tile, half, stride)] - l10 * l10;
                            if !(d1 > F::new(0.0_f32)) {
                                s_fail[0] = (k1 + 1) as i32;
                            } else {
                                let inv1 = chol_rsqrt::<F>(d1);
                                s_a[rfp_idx(k1, k1, tile, half, stride)] = d1 * inv1;
                                if rem >= 3 {
                                    let l20 = s_a[rfp_idx(k2, k0, tile, half, stride)] * inv0;
                                    let l21 = (s_a[rfp_idx(k2, k1, tile, half, stride)]
                                        - l20 * l10)
                                        * inv1;
                                    s_a[rfp_idx(k2, k0, tile, half, stride)] = l20;
                                    s_a[rfp_idx(k2, k1, tile, half, stride)] = l21;
                                    let d2 = s_a[rfp_idx(k2, k2, tile, half, stride)]
                                        - l20 * l20
                                        - l21 * l21;
                                    if !(d2 > F::new(0.0_f32)) {
                                        s_fail[0] = (k2 + 1) as i32;
                                    } else {
                                        s_a[rfp_idx(k2, k2, tile, half, stride)] =
                                            d2 * chol_rsqrt::<F>(d2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            sync_cube();

            // Phase 1b: parallel 4-column panel TRSM using broadcast `s_diag`.
            if valid && kb + 4 <= n && ty == 0 && tx >= kb + 4 && tx < n && s_fail[0] == 0i32 {
                let l10 = s_diag[0];
                let l20 = s_diag[1];
                let l30 = s_diag[2];
                let l21 = s_diag[3];
                let l31 = s_diag[4];
                let l32 = s_diag[5];
                let inv0 = s_diag[6];
                let inv1 = s_diag[7];
                let inv2 = s_diag[8];
                let inv3 = s_diag[9];
                let i0 = rfp_idx(tx, k0, tile, half, stride);
                let i1 = rfp_idx(tx, k1, tile, half, stride);
                let i2 = rfp_idx(tx, k2, tile, half, stride);
                let i3 = rfp_idx(tx, k3, tile, half, stride);
                let p0 = s_a[i0] * inv0;
                let p1 = (s_a[i1] - p0 * l10) * inv1;
                let p2 = (s_a[i2] - p0 * l20 - p1 * l21) * inv2;
                let p3 = (s_a[i3] - p0 * l30 - p1 * l31 - p2 * l32) * inv3;
                s_a[i0] = p0;
                s_a[i1] = p1;
                s_a[i2] = p2;
                s_a[i3] = p3;
            }
        } else if valid && kb < n && ty == 0 && s_fail[0] == 0i32 {
            // Fused Phase 1 (`f32` / 1-warp X): avoids an extra barrier per 4 columns.
            if kb + 4 <= n {
                let a00 = s_a[rfp_idx(k0, k0, tile, half, stride)];
                let a11 = s_a[rfp_idx(k1, k1, tile, half, stride)];
                let a22 = s_a[rfp_idx(k2, k2, tile, half, stride)];
                let a33 = s_a[rfp_idx(k3, k3, tile, half, stride)];
                let a10 = s_a[rfp_idx(k1, k0, tile, half, stride)];
                let a20 = s_a[rfp_idx(k2, k0, tile, half, stride)];
                let a21 = s_a[rfp_idx(k2, k1, tile, half, stride)];
                let a30 = s_a[rfp_idx(k3, k0, tile, half, stride)];
                let a31 = s_a[rfp_idx(k3, k1, tile, half, stride)];
                let a32 = s_a[rfp_idx(k3, k2, tile, half, stride)];

                let mut fail = 0i32;
                let mut l00 = F::new(0.0_f32);
                let mut inv0 = F::new(0.0_f32);
                let mut l10 = F::new(0.0_f32);
                let mut l20 = F::new(0.0_f32);
                let mut l30 = F::new(0.0_f32);
                let mut l11 = F::new(0.0_f32);
                let mut inv1 = F::new(0.0_f32);
                let mut l21 = F::new(0.0_f32);
                let mut l31 = F::new(0.0_f32);
                let mut l22 = F::new(0.0_f32);
                let mut inv2 = F::new(0.0_f32);
                let mut l32 = F::new(0.0_f32);
                let mut l33 = F::new(0.0_f32);
                let mut inv3 = F::new(0.0_f32);

                if !(a00 > F::new(0.0_f32)) {
                    fail = (k0 + 1) as i32;
                } else {
                    inv0 = chol_rsqrt::<F>(a00);
                    l00 = a00 * inv0;
                    l10 = a10 * inv0;
                    l20 = a20 * inv0;
                    l30 = a30 * inv0;
                    let d1 = a11 - l10 * l10;
                    if !(d1 > F::new(0.0_f32)) {
                        fail = (k1 + 1) as i32;
                    } else {
                        inv1 = chol_rsqrt::<F>(d1);
                        l11 = d1 * inv1;
                        l21 = (a21 - l20 * l10) * inv1;
                        l31 = (a31 - l30 * l10) * inv1;
                        let d2 = a22 - l20 * l20 - l21 * l21;
                        if !(d2 > F::new(0.0_f32)) {
                            fail = (k2 + 1) as i32;
                        } else {
                            inv2 = chol_rsqrt::<F>(d2);
                            l22 = d2 * inv2;
                            l32 = (a32 - l30 * l20 - l31 * l21) * inv2;
                            let d3 = a33 - l30 * l30 - l31 * l31 - l32 * l32;
                            if !(d3 > F::new(0.0_f32)) {
                                fail = (k3 + 1) as i32;
                            } else {
                                inv3 = chol_rsqrt::<F>(d3);
                                l33 = d3 * inv3;
                            }
                        }
                    }
                }

                if fail != 0i32 {
                    if tx == 0 {
                        s_fail[0] = fail;
                    }
                } else if tx == 0 {
                    s_diag[0] = l00;
                    s_diag[1] = l10;
                    s_diag[2] = l20;
                    s_diag[3] = l30;
                    s_diag[4] = l11;
                    s_diag[5] = l21;
                    s_diag[6] = l31;
                    s_diag[7] = l22;
                    s_diag[8] = l32;
                    s_diag[9] = l33;
                } else if tx >= kb + 4 && tx < n {
                    let i0 = rfp_idx(tx, k0, tile, half, stride);
                    let i1 = rfp_idx(tx, k1, tile, half, stride);
                    let i2 = rfp_idx(tx, k2, tile, half, stride);
                    let i3 = rfp_idx(tx, k3, tile, half, stride);
                    let p0 = s_a[i0] * inv0;
                    let p1 = (s_a[i1] - p0 * l10) * inv1;
                    let p2 = (s_a[i2] - p0 * l20 - p1 * l21) * inv2;
                    let p3 = (s_a[i3] - p0 * l30 - p1 * l31 - p2 * l32) * inv3;
                    s_a[i0] = p0;
                    s_a[i1] = p1;
                    s_a[i2] = p2;
                    s_a[i3] = p3;
                }
            } else if tx == 0 {
                let rem = n - kb;
                let a00 = s_a[rfp_idx(k0, k0, tile, half, stride)];
                if !(a00 > F::new(0.0_f32)) {
                    s_fail[0] = (k0 + 1) as i32;
                } else {
                    let inv0 = chol_rsqrt::<F>(a00);
                    s_a[rfp_idx(k0, k0, tile, half, stride)] = a00 * inv0;
                    if rem >= 2 {
                        let l10 = s_a[rfp_idx(k1, k0, tile, half, stride)] * inv0;
                        s_a[rfp_idx(k1, k0, tile, half, stride)] = l10;
                        let d1 = s_a[rfp_idx(k1, k1, tile, half, stride)] - l10 * l10;
                        if !(d1 > F::new(0.0_f32)) {
                            s_fail[0] = (k1 + 1) as i32;
                        } else {
                            let inv1 = chol_rsqrt::<F>(d1);
                            s_a[rfp_idx(k1, k1, tile, half, stride)] = d1 * inv1;
                            if rem >= 3 {
                                let l20 = s_a[rfp_idx(k2, k0, tile, half, stride)] * inv0;
                                let l21 =
                                    (s_a[rfp_idx(k2, k1, tile, half, stride)] - l20 * l10) * inv1;
                                s_a[rfp_idx(k2, k0, tile, half, stride)] = l20;
                                s_a[rfp_idx(k2, k1, tile, half, stride)] = l21;
                                let d2 = s_a[rfp_idx(k2, k2, tile, half, stride)]
                                    - l20 * l20
                                    - l21 * l21;
                                if !(d2 > F::new(0.0_f32)) {
                                    s_fail[0] = (k2 + 1) as i32;
                                } else {
                                    s_a[rfp_idx(k2, k2, tile, half, stride)] =
                                        d2 * chol_rsqrt::<F>(d2);
                                }
                            }
                        }
                    }
                }
            }
        }
        sync_cube();

        if valid && kb + 4 <= n && s_fail[0] == 0i32 {
            if comptime!(!single_thread_diag) {
                if tx == 0 && ty == 0 {
                    s_a[rfp_idx(k0, k0, tile, half, stride)] = s_diag[0];
                    s_a[rfp_idx(k1, k0, tile, half, stride)] = s_diag[1];
                    s_a[rfp_idx(k2, k0, tile, half, stride)] = s_diag[2];
                    s_a[rfp_idx(k3, k0, tile, half, stride)] = s_diag[3];
                    s_a[rfp_idx(k1, k1, tile, half, stride)] = s_diag[4];
                    s_a[rfp_idx(k2, k1, tile, half, stride)] = s_diag[5];
                    s_a[rfp_idx(k3, k1, tile, half, stride)] = s_diag[6];
                    s_a[rfp_idx(k2, k2, tile, half, stride)] = s_diag[7];
                    s_a[rfp_idx(k3, k2, tile, half, stride)] = s_diag[8];
                    s_a[rfp_idx(k3, k3, tile, half, stride)] = s_diag[9];
                }
            }
            if tx >= kb + 4 && tx < n {
                // `kb` and `half` are both multiples of 4, so `k0..k3` lie on the same RFP side.
                if kb < half {
                    let tx_base = (tx + 1usize) + k0 * stride;
                    let p0 = s_a[tx_base];
                    let p1 = s_a[tx_base + stride];
                    let p2 = s_a[tx_base + 2usize * stride];
                    let p3 = s_a[tx_base + 3usize * stride];
                    let mut c = kb + 4 + ty;
                    while c <= tx {
                        let c_base = (c + 1usize) + k0 * stride;
                        let idx = rfp_idx(tx, c, tile, half, stride);
                        let v = s_a[idx]
                            - p0 * s_a[c_base]
                            - p1 * s_a[c_base + stride]
                            - p2 * s_a[c_base + 2usize * stride]
                            - p3 * s_a[c_base + 3usize * stride];
                        s_a[idx] = v;
                        c += col_workers;
                    }
                } else {
                    let tx_base = (tile - 1usize - tx) + (tile - 1usize - k0) * stride;
                    let p0 = s_a[tx_base];
                    let p1 = s_a[tx_base - stride];
                    let p2 = s_a[tx_base - 2usize * stride];
                    let p3 = s_a[tx_base - 3usize * stride];
                    let mut c = kb + 4 + ty;
                    while c <= tx {
                        let c_base = (tile - 1usize - c) + (tile - 1usize - k0) * stride;
                        let idx = (tile - 1usize - tx) + (tile - 1usize - c) * stride;
                        let v = s_a[idx]
                            - p0 * s_a[c_base]
                            - p1 * s_a[c_base - stride]
                            - p2 * s_a[c_base - 2usize * stride]
                            - p3 * s_a[c_base - 3usize * stride];
                        s_a[idx] = v;
                        c += col_workers;
                    }
                }
            }
        }
        sync_cube();
        kb += 4usize;
    }

    if valid && tx < n {
        let mut c = ty;
        while c < n {
            if comptime!(is_lower) {
                if tx >= c {
                    a[ao + tx + c * lda] = s_a[rfp_idx(tx, c, tile, half, stride)];
                }
            } else if tx <= c {
                a[ao + tx + c * lda] = s_a[rfp_idx(c, tx, tile, half, stride)];
            }
            c += col_workers;
        }
        if tx == 0 && ty == 0 {
            info_out[batch] = s_fail[0];
        }
    }
}

/// High-occupancy `NB = 4` blocked L2-panel 2D Cholesky kernel for `n <= max_tile`
/// (`max_tile` in `{64, 96, 128}`, `CubeDim::new_2d(64, col_workers)` with `col_workers = 4` or `8`):
/// stages the active `max_tile x 4` factorized panel in bank-conflict-free SMEM
/// (`<= 4.2 KB f64` even at `max_tile = 128`, 100% WebGPU-safe) and executes coalesced rank-4
/// SYRK updates directly in L2 with only `2 * ceil(n / 4)` barriers (4x fewer barriers and
/// 4x less L2 traffic than unblocked Cholesky).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::neg_cmp_op_on_partial_ord
)]
fn potrf_vbatched_l2_2d_kernel<F: Float>(
    a: &mut [F],
    offsets: &[u32],
    lds: &[u32],
    n_arr: &[u32],
    batch_ids: &[u32],
    info_out: &mut [i32],
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_n_u32: u32,
    #[comptime] max_tile: usize,
    #[comptime] col_workers: usize,
    #[comptime] is_lower: bool,
    #[comptime] single_thread_diag: bool,
) {
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let valid = bid < num_batches_u32 as usize;

    let panel_stride = comptime!(max_tile + 1usize);
    let mut s_panel = Shared::<[F]>::new_slice(comptime!(4usize * panel_stride));
    let mut s_diag = Shared::<[F]>::new_slice(10usize);
    let mut s_fail = Shared::<[i32]>::new_slice(2usize);
    if tx == 0 && ty == 0 {
        s_fail[0] = 0i32;
    }
    sync_cube();

    let mut batch = 0usize;
    let mut n = 0usize;
    let mut ao = 0usize;
    let mut lda = 1usize;
    if valid {
        batch = batch_ids[bid] as usize;
        n = n_arr[batch] as usize;
        ao = offsets[batch] as usize;
        lda = lds[batch] as usize;
    }

    let max_n = max_n_u32 as usize;
    let mut kb = 0usize;
    while kb < max_n {
        if comptime!(single_thread_diag) {
            if valid && kb < n && tx == 0 && ty == 0 && s_fail[0] == 0i32 {
                let k0 = kb;
                let k1 = kb + 1;
                let k2 = kb + 2;
                let k3 = kb + 3;
                if kb + 4 <= n {
                    let a00 = a[ao + k0 + k0 * lda];
                    let a11 = a[ao + k1 + k1 * lda];
                    let a22 = a[ao + k2 + k2 * lda];
                    let a33 = a[ao + k3 + k3 * lda];
                    let a10 = if comptime!(is_lower) {
                        a[ao + k1 + k0 * lda]
                    } else {
                        a[ao + k0 + k1 * lda]
                    };
                    let a20 = if comptime!(is_lower) {
                        a[ao + k2 + k0 * lda]
                    } else {
                        a[ao + k0 + k2 * lda]
                    };
                    let a21 = if comptime!(is_lower) {
                        a[ao + k2 + k1 * lda]
                    } else {
                        a[ao + k1 + k2 * lda]
                    };
                    let a30 = if comptime!(is_lower) {
                        a[ao + k3 + k0 * lda]
                    } else {
                        a[ao + k0 + k3 * lda]
                    };
                    let a31 = if comptime!(is_lower) {
                        a[ao + k3 + k1 * lda]
                    } else {
                        a[ao + k1 + k3 * lda]
                    };
                    let a32 = if comptime!(is_lower) {
                        a[ao + k3 + k2 * lda]
                    } else {
                        a[ao + k2 + k3 * lda]
                    };

                    if !(a00 > F::new(0.0_f32)) {
                        s_fail[0] = (k0 + 1) as i32;
                    } else {
                        let inv0 = chol_rsqrt::<F>(a00);
                        let l00 = a00 * inv0;
                        let l10 = a10 * inv0;
                        let l20 = a20 * inv0;
                        let l30 = a30 * inv0;
                        let d1 = a11 - l10 * l10;
                        if !(d1 > F::new(0.0_f32)) {
                            s_fail[0] = (k1 + 1) as i32;
                        } else {
                            let inv1 = chol_rsqrt::<F>(d1);
                            let l11 = d1 * inv1;
                            let l21 = (a21 - l20 * l10) * inv1;
                            let l31 = (a31 - l30 * l10) * inv1;
                            let d2 = a22 - l20 * l20 - l21 * l21;
                            if !(d2 > F::new(0.0_f32)) {
                                s_fail[0] = (k2 + 1) as i32;
                            } else {
                                let inv2 = chol_rsqrt::<F>(d2);
                                let l22 = d2 * inv2;
                                let l32 = (a32 - l30 * l20 - l31 * l21) * inv2;
                                let d3 = a33 - l30 * l30 - l31 * l31 - l32 * l32;
                                if !(d3 > F::new(0.0_f32)) {
                                    s_fail[0] = (k3 + 1) as i32;
                                } else {
                                    let inv3 = chol_rsqrt::<F>(d3);
                                    let l33 = d3 * inv3;
                                    a[ao + k0 + k0 * lda] = l00;
                                    a[ao + k1 + k1 * lda] = l11;
                                    a[ao + k2 + k2 * lda] = l22;
                                    a[ao + k3 + k3 * lda] = l33;
                                    if comptime!(is_lower) {
                                        a[ao + k1 + k0 * lda] = l10;
                                        a[ao + k2 + k0 * lda] = l20;
                                        a[ao + k3 + k0 * lda] = l30;
                                        a[ao + k2 + k1 * lda] = l21;
                                        a[ao + k3 + k1 * lda] = l31;
                                        a[ao + k3 + k2 * lda] = l32;
                                    } else {
                                        a[ao + k0 + k1 * lda] = l10;
                                        a[ao + k0 + k2 * lda] = l20;
                                        a[ao + k0 + k3 * lda] = l30;
                                        a[ao + k1 + k2 * lda] = l21;
                                        a[ao + k1 + k3 * lda] = l31;
                                        a[ao + k2 + k3 * lda] = l32;
                                    }
                                    s_diag[0] = l10;
                                    s_diag[1] = l20;
                                    s_diag[2] = l30;
                                    s_diag[3] = l21;
                                    s_diag[4] = l31;
                                    s_diag[5] = l32;
                                    s_diag[6] = inv0;
                                    s_diag[7] = inv1;
                                    s_diag[8] = inv2;
                                    s_diag[9] = inv3;
                                }
                            }
                        }
                    }
                } else {
                    let rem = n - kb;
                    let a00 = a[ao + k0 + k0 * lda];
                    if !(a00 > F::new(0.0_f32)) {
                        s_fail[0] = (k0 + 1) as i32;
                    } else {
                        let inv0 = chol_rsqrt::<F>(a00);
                        a[ao + k0 + k0 * lda] = a00 * inv0;
                        if rem >= 2 {
                            let l10 = if comptime!(is_lower) {
                                a[ao + k1 + k0 * lda] * inv0
                            } else {
                                a[ao + k0 + k1 * lda] * inv0
                            };
                            if comptime!(is_lower) {
                                a[ao + k1 + k0 * lda] = l10;
                            } else {
                                a[ao + k0 + k1 * lda] = l10;
                            }
                            let d1 = a[ao + k1 + k1 * lda] - l10 * l10;
                            if !(d1 > F::new(0.0_f32)) {
                                s_fail[0] = (k1 + 1) as i32;
                            } else {
                                let inv1 = chol_rsqrt::<F>(d1);
                                a[ao + k1 + k1 * lda] = d1 * inv1;
                                if rem >= 3 {
                                    let l20 = if comptime!(is_lower) {
                                        a[ao + k2 + k0 * lda] * inv0
                                    } else {
                                        a[ao + k0 + k2 * lda] * inv0
                                    };
                                    let l21 = if comptime!(is_lower) {
                                        (a[ao + k2 + k1 * lda] - l20 * l10) * inv1
                                    } else {
                                        (a[ao + k1 + k2 * lda] - l20 * l10) * inv1
                                    };
                                    if comptime!(is_lower) {
                                        a[ao + k2 + k0 * lda] = l20;
                                        a[ao + k2 + k1 * lda] = l21;
                                    } else {
                                        a[ao + k0 + k2 * lda] = l20;
                                        a[ao + k1 + k2 * lda] = l21;
                                    }
                                    let d2 = a[ao + k2 + k2 * lda] - l20 * l20 - l21 * l21;
                                    if !(d2 > F::new(0.0_f32)) {
                                        s_fail[0] = (k2 + 1) as i32;
                                    } else {
                                        a[ao + k2 + k2 * lda] = d2 * chol_rsqrt::<F>(d2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            sync_cube();

            if valid && kb + 4 <= n && ty == 0 && s_fail[0] == 0i32 {
                let k0 = kb;
                let k1 = kb + 1;
                let k2 = kb + 2;
                let k3 = kb + 3;
                let l10 = s_diag[0];
                let l20 = s_diag[1];
                let l30 = s_diag[2];
                let l21 = s_diag[3];
                let l31 = s_diag[4];
                let l32 = s_diag[5];
                let inv0 = s_diag[6];
                let inv1 = s_diag[7];
                let inv2 = s_diag[8];
                let inv3 = s_diag[9];
                let mut r = tx;
                while r < n {
                    if r >= kb + 4 {
                        if comptime!(is_lower) {
                            let p0 = a[ao + r + k0 * lda] * inv0;
                            let p1 = (a[ao + r + k1 * lda] - p0 * l10) * inv1;
                            let p2 = (a[ao + r + k2 * lda] - p0 * l20 - p1 * l21) * inv2;
                            let p3 = (a[ao + r + k3 * lda] - p0 * l30 - p1 * l31 - p2 * l32) * inv3;
                            a[ao + r + k0 * lda] = p0;
                            a[ao + r + k1 * lda] = p1;
                            a[ao + r + k2 * lda] = p2;
                            a[ao + r + k3 * lda] = p3;
                            s_panel[r] = p0;
                            s_panel[panel_stride + r] = p1;
                            s_panel[2usize * panel_stride + r] = p2;
                            s_panel[3usize * panel_stride + r] = p3;
                        } else {
                            let p0 = a[ao + k0 + r * lda] * inv0;
                            let p1 = (a[ao + k1 + r * lda] - p0 * l10) * inv1;
                            let p2 = (a[ao + k2 + r * lda] - p0 * l20 - p1 * l21) * inv2;
                            let p3 = (a[ao + k3 + r * lda] - p0 * l30 - p1 * l31 - p2 * l32) * inv3;
                            a[ao + k0 + r * lda] = p0;
                            a[ao + k1 + r * lda] = p1;
                            a[ao + k2 + r * lda] = p2;
                            a[ao + k3 + r * lda] = p3;
                            s_panel[r] = p0;
                            s_panel[panel_stride + r] = p1;
                            s_panel[2usize * panel_stride + r] = p2;
                            s_panel[3usize * panel_stride + r] = p3;
                        }
                    }
                    r += 64usize;
                }
            }
        } else if valid && kb < n && ty == 0 && s_fail[0] == 0i32 {
            let k0 = kb;
            let k1 = kb + 1;
            let k2 = kb + 2;
            let k3 = kb + 3;
            if kb + 4 <= n {
                let a00 = a[ao + k0 + k0 * lda];
                let a11 = a[ao + k1 + k1 * lda];
                let a22 = a[ao + k2 + k2 * lda];
                let a33 = a[ao + k3 + k3 * lda];
                let a10 = if comptime!(is_lower) {
                    a[ao + k1 + k0 * lda]
                } else {
                    a[ao + k0 + k1 * lda]
                };
                let a20 = if comptime!(is_lower) {
                    a[ao + k2 + k0 * lda]
                } else {
                    a[ao + k0 + k2 * lda]
                };
                let a21 = if comptime!(is_lower) {
                    a[ao + k2 + k1 * lda]
                } else {
                    a[ao + k1 + k2 * lda]
                };
                let a30 = if comptime!(is_lower) {
                    a[ao + k3 + k0 * lda]
                } else {
                    a[ao + k0 + k3 * lda]
                };
                let a31 = if comptime!(is_lower) {
                    a[ao + k3 + k1 * lda]
                } else {
                    a[ao + k1 + k3 * lda]
                };
                let a32 = if comptime!(is_lower) {
                    a[ao + k3 + k2 * lda]
                } else {
                    a[ao + k2 + k3 * lda]
                };

                let mut fail = 0i32;
                let mut l00 = F::new(0.0_f32);
                let mut inv0 = F::new(0.0_f32);
                let mut l10 = F::new(0.0_f32);
                let mut l20 = F::new(0.0_f32);
                let mut l30 = F::new(0.0_f32);
                let mut l11 = F::new(0.0_f32);
                let mut inv1 = F::new(0.0_f32);
                let mut l21 = F::new(0.0_f32);
                let mut l31 = F::new(0.0_f32);
                let mut l22 = F::new(0.0_f32);
                let mut inv2 = F::new(0.0_f32);
                let mut l32 = F::new(0.0_f32);
                let mut l33 = F::new(0.0_f32);
                let mut inv3 = F::new(0.0_f32);

                if !(a00 > F::new(0.0_f32)) {
                    fail = (k0 + 1) as i32;
                } else {
                    inv0 = chol_rsqrt::<F>(a00);
                    l00 = a00 * inv0;
                    l10 = a10 * inv0;
                    l20 = a20 * inv0;
                    l30 = a30 * inv0;
                    let d1 = a11 - l10 * l10;
                    if !(d1 > F::new(0.0_f32)) {
                        fail = (k1 + 1) as i32;
                    } else {
                        inv1 = chol_rsqrt::<F>(d1);
                        l11 = d1 * inv1;
                        l21 = (a21 - l20 * l10) * inv1;
                        l31 = (a31 - l30 * l10) * inv1;
                        let d2 = a22 - l20 * l20 - l21 * l21;
                        if !(d2 > F::new(0.0_f32)) {
                            fail = (k2 + 1) as i32;
                        } else {
                            inv2 = chol_rsqrt::<F>(d2);
                            l22 = d2 * inv2;
                            l32 = (a32 - l30 * l20 - l31 * l21) * inv2;
                            let d3 = a33 - l30 * l30 - l31 * l31 - l32 * l32;
                            if !(d3 > F::new(0.0_f32)) {
                                fail = (k3 + 1) as i32;
                            } else {
                                inv3 = chol_rsqrt::<F>(d3);
                                l33 = d3 * inv3;
                            }
                        }
                    }
                }

                if fail != 0i32 {
                    if tx == 0 {
                        s_fail[0] = fail;
                    }
                } else {
                    if tx == 0 {
                        s_diag[0] = l00;
                        s_diag[1] = l10;
                        s_diag[2] = l20;
                        s_diag[3] = l30;
                        s_diag[4] = l11;
                        s_diag[5] = l21;
                        s_diag[6] = l31;
                        s_diag[7] = l22;
                        s_diag[8] = l32;
                        s_diag[9] = l33;
                    }
                    let mut r = tx;
                    while r < n {
                        if r >= kb + 4 {
                            if comptime!(is_lower) {
                                let p0 = a[ao + r + k0 * lda] * inv0;
                                let p1 = (a[ao + r + k1 * lda] - p0 * l10) * inv1;
                                let p2 = (a[ao + r + k2 * lda] - p0 * l20 - p1 * l21) * inv2;
                                let p3 =
                                    (a[ao + r + k3 * lda] - p0 * l30 - p1 * l31 - p2 * l32) * inv3;
                                a[ao + r + k0 * lda] = p0;
                                a[ao + r + k1 * lda] = p1;
                                a[ao + r + k2 * lda] = p2;
                                a[ao + r + k3 * lda] = p3;
                                s_panel[r] = p0;
                                s_panel[panel_stride + r] = p1;
                                s_panel[2usize * panel_stride + r] = p2;
                                s_panel[3usize * panel_stride + r] = p3;
                            } else {
                                let p0 = a[ao + k0 + r * lda] * inv0;
                                let p1 = (a[ao + k1 + r * lda] - p0 * l10) * inv1;
                                let p2 = (a[ao + k2 + r * lda] - p0 * l20 - p1 * l21) * inv2;
                                let p3 =
                                    (a[ao + k3 + r * lda] - p0 * l30 - p1 * l31 - p2 * l32) * inv3;
                                a[ao + k0 + r * lda] = p0;
                                a[ao + k1 + r * lda] = p1;
                                a[ao + k2 + r * lda] = p2;
                                a[ao + k3 + r * lda] = p3;
                                s_panel[r] = p0;
                                s_panel[panel_stride + r] = p1;
                                s_panel[2usize * panel_stride + r] = p2;
                                s_panel[3usize * panel_stride + r] = p3;
                            }
                        }
                        r += 64usize;
                    }
                }
            } else if tx == 0 {
                // Tail corner (`rem = n - kb` in `{1, 2, 3}`): factor in place.
                let rem = n - kb;
                let a00 = a[ao + k0 + k0 * lda];
                if !(a00 > F::new(0.0_f32)) {
                    s_fail[0] = (k0 + 1) as i32;
                } else {
                    let inv0 = chol_rsqrt::<F>(a00);
                    let l00 = a00 * inv0;
                    a[ao + k0 + k0 * lda] = l00;
                    if rem >= 2 {
                        let l10 = if comptime!(is_lower) {
                            a[ao + k1 + k0 * lda] * inv0
                        } else {
                            a[ao + k0 + k1 * lda] * inv0
                        };
                        if comptime!(is_lower) {
                            a[ao + k1 + k0 * lda] = l10;
                        } else {
                            a[ao + k0 + k1 * lda] = l10;
                        }
                        let d1 = a[ao + k1 + k1 * lda] - l10 * l10;
                        if !(d1 > F::new(0.0_f32)) {
                            s_fail[0] = (k1 + 1) as i32;
                        } else {
                            let inv1 = chol_rsqrt::<F>(d1);
                            let l11 = d1 * inv1;
                            a[ao + k1 + k1 * lda] = l11;
                            if rem >= 3 {
                                let l20 = if comptime!(is_lower) {
                                    a[ao + k2 + k0 * lda] * inv0
                                } else {
                                    a[ao + k0 + k2 * lda] * inv0
                                };
                                let l21 = if comptime!(is_lower) {
                                    (a[ao + k2 + k1 * lda] - l20 * l10) * inv1
                                } else {
                                    (a[ao + k1 + k2 * lda] - l20 * l10) * inv1
                                };
                                if comptime!(is_lower) {
                                    a[ao + k2 + k0 * lda] = l20;
                                    a[ao + k2 + k1 * lda] = l21;
                                } else {
                                    a[ao + k0 + k2 * lda] = l20;
                                    a[ao + k1 + k2 * lda] = l21;
                                }
                                let d2 = a[ao + k2 + k2 * lda] - l20 * l20 - l21 * l21;
                                if !(d2 > F::new(0.0_f32)) {
                                    s_fail[0] = (k2 + 1) as i32;
                                } else {
                                    a[ao + k2 + k2 * lda] = d2 * chol_rsqrt::<F>(d2);
                                }
                            }
                        }
                    }
                }
            }
        }
        sync_cube();

        if valid && kb + 4 <= n && s_fail[0] == 0i32 {
            let k0 = kb;
            let k1 = kb + 1;
            let k2 = kb + 2;
            let k3 = kb + 3;
            if comptime!(!single_thread_diag) {
                if tx == 0 && ty == 0 {
                    a[ao + k0 + k0 * lda] = s_diag[0];
                    a[ao + k1 + k1 * lda] = s_diag[4];
                    a[ao + k2 + k2 * lda] = s_diag[7];
                    a[ao + k3 + k3 * lda] = s_diag[9];
                    if comptime!(is_lower) {
                        a[ao + k1 + k0 * lda] = s_diag[1];
                        a[ao + k2 + k0 * lda] = s_diag[2];
                        a[ao + k3 + k0 * lda] = s_diag[3];
                        a[ao + k2 + k1 * lda] = s_diag[5];
                        a[ao + k3 + k1 * lda] = s_diag[6];
                        a[ao + k3 + k2 * lda] = s_diag[8];
                    } else {
                        a[ao + k0 + k1 * lda] = s_diag[1];
                        a[ao + k0 + k2 * lda] = s_diag[2];
                        a[ao + k0 + k3 * lda] = s_diag[3];
                        a[ao + k1 + k2 * lda] = s_diag[5];
                        a[ao + k1 + k3 * lda] = s_diag[6];
                        a[ao + k2 + k3 * lda] = s_diag[8];
                    }
                }
            }
            let mut r = tx;
            while r < n {
                if r >= kb + 4 {
                    let p0 = s_panel[r];
                    let p1 = s_panel[panel_stride + r];
                    let p2 = s_panel[2usize * panel_stride + r];
                    let p3 = s_panel[3usize * panel_stride + r];
                    if comptime!(is_lower) {
                        let mut c = kb + 4 + ty;
                        while c <= r {
                            let idx = ao + r + c * lda;
                            let v = a[idx]
                                - p0 * s_panel[c]
                                - p1 * s_panel[panel_stride + c]
                                - p2 * s_panel[2usize * panel_stride + c]
                                - p3 * s_panel[3usize * panel_stride + c];
                            a[idx] = v;
                            c += col_workers;
                        }
                    } else {
                        let mut c_base = kb + 4;
                        if r >= 64usize && kb + 4 < 64usize {
                            c_base = 64usize;
                        }
                        let mut c = c_base + ty;
                        while c < n {
                            if r <= c {
                                let idx = ao + r + c * lda;
                                let v = a[idx]
                                    - p0 * s_panel[c]
                                    - p1 * s_panel[panel_stride + c]
                                    - p2 * s_panel[2usize * panel_stride + c]
                                    - p3 * s_panel[3usize * panel_stride + c];
                                a[idx] = v;
                            }
                            c += col_workers;
                        }
                    }
                }
                r += 64usize;
            }
        }
        sync_cube();
        kb += 4usize;
    }

    if valid && tx == 0 && ty == 0 {
        info_out[batch] = s_fail[0];
    }
}

/// Division-free 2D coalesced variable-size batched Cholesky fallback kernel for `n > 64`
/// (`CubeDim::new_2d(32, 8)`, 2 barriers/step, strictly WGSL-uniform via uniform `max_n_u32`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::neg_cmp_op_on_partial_ord
)]
fn potrf_vbatched_general_kernel<F: Float>(
    a: &mut [F],
    offsets: &[u32],
    lds: &[u32],
    n_arr: &[u32],
    batch_ids: &[u32],
    info_out: &mut [i32],
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_n_u32: u32,
    #[comptime] is_lower: bool,
) {
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let valid = bid < num_batches_u32 as usize;

    let mut s_fail = Shared::<[i32]>::new_slice(2usize);
    if tid == 0 {
        s_fail[0] = 0i32;
    }
    sync_cube();

    let mut batch = 0usize;
    let mut n = 0usize;
    let mut ao = 0usize;
    let mut lda = 1usize;
    if valid {
        batch = batch_ids[bid] as usize;
        n = n_arr[batch] as usize;
        ao = offsets[batch] as usize;
        lda = lds[batch] as usize;
    }

    let max_n = max_n_u32 as usize;
    let mut k = 0usize;
    while k < max_n {
        if valid && k < n && s_fail[0] == 0i32 {
            let d = a[ao + k + k * lda];
            if !(d > F::new(0.0_f32)) {
                if tid == 0 {
                    s_fail[0] = (k + 1) as i32;
                }
            } else {
                let r = F::sqrt(d);
                let inv_r = F::new(1.0_f32) / r;
                if tid == 0 {
                    a[ao + k + k * lda] = r;
                }
                let mut idx = k + 1 + tid;
                while idx < n {
                    if comptime!(is_lower) {
                        let p = ao + idx + k * lda;
                        a[p] = a[p] * inv_r;
                    } else {
                        let p = ao + k + idx * lda;
                        a[p] = a[p] * inv_r;
                    }
                    idx += 256usize;
                }
            }
        }
        sync_cube();

        if valid && k < n && s_fail[0] == 0i32 {
            if comptime!(is_lower) {
                let mut r = k + 1 + tx;
                while r < n {
                    let l_rk = a[ao + r + k * lda];
                    let mut c = k + 1 + ty;
                    while c <= r {
                        let l_ck = a[ao + c + k * lda];
                        let p = ao + r + c * lda;
                        let v = a[p] - l_rk * l_ck;
                        a[p] = v;
                        c += 8usize;
                    }
                    r += 32usize;
                }
            } else {
                let mut c = k + 1 + tx;
                while c < n {
                    let u_kc = a[ao + k + c * lda];
                    let mut r = k + 1 + ty;
                    while r <= c {
                        let u_kr = a[ao + k + r * lda];
                        let p = ao + r + c * lda;
                        let v = a[p] - u_kr * u_kc;
                        a[p] = v;
                        r += 8usize;
                    }
                    c += 32usize;
                }
            }
        }
        sync_cube();
        k += 1;
    }

    if valid && tid == 0 {
        info_out[batch] = s_fail[0];
    }
}

fn get_or_build_potrf_schedule<F: Float + CubeElement>(
    client: &Client,
    a: &VariableBatchedMatrix<F>,
) -> Arc<VbatPotrfSchedule> {
    let elem_bytes = core::mem::size_of::<F>();
    let hw = &client.properties().hardware;
    let max_smem = hw.max_shared_memory_size;
    let allow_tile48 = max_smem >= (24 * 49 * elem_bytes + 256)
        && hw.max_units_per_cube >= 192
        && hw.max_cube_dim.0 >= 48
        && hw.max_cube_dim.1 >= 4;
    let allow_tile64 = max_smem >= (32 * 65 * elem_bytes + 256)
        && hw.max_units_per_cube >= 256
        && hw.max_cube_dim.0 >= 64
        && hw.max_cube_dim.1 >= 4;

    if let Ok(guard) = a.layout.potrf_schedule.lock()
        && let Some(sched) = guard.as_ref()
        && sched.elem_bytes == elem_bytes
        && sched.allow_tile48 == allow_tile48
        && sched.allow_tile64 == allow_tile64
    {
        return Arc::clone(sched);
    }

    let nb = a.batch_count();
    let mut has_empty = false;
    let mut b16: Vec<(usize, u32)> = Vec::new();
    let mut b32: Vec<(usize, u32)> = Vec::new();
    let mut b48: Vec<(usize, u32)> = Vec::new();
    let mut b64: Vec<(usize, u32)> = Vec::new();
    let mut b_l2_64: Vec<(usize, u32)> = Vec::new();
    let mut b_l2_96: Vec<(usize, u32)> = Vec::new();
    let mut b_l2_128: Vec<(usize, u32)> = Vec::new();
    let mut b_gen: Vec<(usize, u32)> = Vec::new();

    for idx in 0..nb {
        let n = a.nrows(idx);
        if n == 0 {
            has_empty = true;
            continue;
        }
        if n <= 16 {
            b16.push((n, idx as u32));
        } else if n <= 32 {
            b32.push((n, idx as u32));
        } else if n <= 48 && allow_tile48 {
            b48.push((n, idx as u32));
        } else if n <= 64 && allow_tile64 {
            b64.push((n, idx as u32));
        } else if n <= 64 {
            b_l2_64.push((n, idx as u32));
        } else if n <= 96 {
            b_l2_96.push((n, idx as u32));
        } else if n <= 128 {
            b_l2_128.push((n, idx as u32));
        } else {
            b_gen.push((n, idx as u32));
        }
    }

    // With RFP shared memory (`8.3 KB f32`, `16.6 KB f64` for `64 x 64`), merging 33..48 into
    // `Smem64` eliminates a kernel launch + wave drain and keeps X=64 warp-aligned (`32`-multiple),
    // while descending sort puts `64 x 64` blocks in the leading waves and `48 x 48` behind them.
    if allow_tile64 && !b48.is_empty() && !b64.is_empty() {
        b64.extend_from_slice(&b48);
        b48.clear();
    }

    let mut buckets = Vec::new();
    let mut push_bucket = |tier: VbatPotrfTier, mut entries: Vec<(usize, u32)>| {
        if !entries.is_empty() {
            // Sort descending by matrix dimension so largest blocks launch first and 2-slot
            // Smem16 CTAs pair equal-sized matrices inside the same warp.
            entries.sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
            let max_n = entries[0].0;
            let count = entries.len();
            let bids: Vec<u32> = entries.into_iter().map(|(_, bid)| bid).collect();
            let bids_dev = DeviceVec::from_slice(client, &bids);
            buckets.push(VbatPotrfBucket {
                tier,
                max_n,
                count,
                bids_dev,
            });
        }
    };
    push_bucket(VbatPotrfTier::General, b_gen);
    push_bucket(VbatPotrfTier::L2Panel128, b_l2_128);
    push_bucket(VbatPotrfTier::L2Panel96, b_l2_96);
    push_bucket(VbatPotrfTier::Smem64, b64);
    push_bucket(VbatPotrfTier::L2Panel64, b_l2_64);
    push_bucket(VbatPotrfTier::Smem48, b48);
    push_bucket(VbatPotrfTier::Smem32, b32);
    push_bucket(VbatPotrfTier::Smem16, b16);

    let sched = Arc::new(VbatPotrfSchedule {
        has_empty,
        allow_tile48,
        allow_tile64,
        elem_bytes,
        buckets,
    });
    if let Ok(mut guard) = a.layout.potrf_schedule.lock() {
        *guard = Some(Arc::clone(&sched));
    }
    sched
}

/// Variable-dimension batched Cholesky factorization (`A_b = L_b L_bᵀ` for [`Uplo::Lower`] or
/// `A_b = U_bᵀ U_b` for [`Uplo::Upper`]) returning device-resident per-matrix status codes without
/// blocking the host.
///
/// # Algorithm & Multi-Tier GPU Scheduling
/// Lazily constructs and caches an immutable execution schedule on `a`'s shared layout so repeated
/// factorizations of identically shaped batches (e.g., multifrontal supernode frontal matrices or
/// VBSR/Block-Jacobi preconditioner updates) incur zero host-to-device metadata uploads. Blocks
/// are grouped into hardware-aware tiers with WGSL-uniform barriers:
/// - **Tiny blocks (`Smem16`, `n_b <= 16`)**: multi-matrix-per-CTA (`16×2` threads, 2 matrices per
///   warp) `NB = 4` blocked SMEM Cholesky with bank-conflict-free stride `17` and at most 8
///   barriers total.
/// - **Small blocks (`Smem32`, `Smem48`, `Smem64`)**: 2D cooperative SMEM Cholesky using
///   Rectangular Full Packed (RFP) symmetric triangle indexing (halving SMEM footprint with zero
///   bank conflicts) and Newton–Raphson-refined reciprocal square roots.
/// - **Medium blocks (`L2Panel64`, `L2Panel96`, `L2Panel128`)**: L2-cache-resident blocked panel
///   Cholesky kernels caching active panels in SMEM while applying trailing updates through L2.
/// - **Large blocks (`General`)**: cooperative 2D CTA (`32×8`) global-memory Cholesky for
///   arbitrarily large heterogeneous SPD blocks.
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
/// - `uplo`: [`Uplo::Lower`] to factor `A_b = L_b L_bᵀ` in the lower triangle, or [`Uplo::Upper`]
///   to factor `A_b = U_bᵀ U_b` in the upper triangle. The opposite triangle is left untouched.
/// - `a`: Mutable variable-size batch of square `n_b × n_b` SPD matrices. **Overwritten in-place**
///   on the selected triangle with the Cholesky factor.
///
/// # Returns
/// A [`VariableBatchedStatus`] containing one LAPACK-style `i32` status code per matrix (`0` =
/// SPD success, `k > 0` = 1-based non-positive-definite pivot index) with zero host readback. Call
/// [`VariableBatchedStatus::check_spd`] or [`VariableBatchedStatus::read_info`] to inspect on host.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`]: if any matrix in `a` is not square
///   (`a.nrows(b) != a.ncols(b)`).
pub fn potrf_vbatched_device_status<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &mut VariableBatchedMatrix<F>,
) -> Result<VariableBatchedStatus> {
    crate::context::require_float_support::<F>(client, "potrf_vbatched_device_status")?;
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
    if nb == 0 {
        let info_dev = DeviceVec::<i32>::zeros(client, 1);
        return Ok(VariableBatchedStatus { info_dev });
    }

    let sched = get_or_build_potrf_schedule(client, a);
    let info_dev = if sched.has_empty {
        DeviceVec::<i32>::zeros(client, nb)
    } else {
        DeviceVec::<i32>::uninit(client, nb)
    };
    let is_lower = uplo == Uplo::Lower;
    let is_f64 = core::mem::size_of::<F>() > 4;
    let hw = &client.properties().hardware;
    let l2_big_cw = if !is_f64 && hw.max_units_per_cube >= 512 && hw.max_cube_dim.1 >= 8 {
        8usize
    } else {
        4usize
    };

    for bucket in &sched.buckets {
        match bucket.tier {
            VbatPotrfTier::Smem16 => {
                let num_ctas = bucket.count.div_ceil(2);
                let (cc, gx) = grid_2d(num_ctas);
                unsafe {
                    potrf_vbatched_smem_multi_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(16, 2),
                        a.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        a.layout.nrows_dev.as_array_arg(),
                        bucket.bids_dev.as_array_arg(),
                        info_dev.as_array_arg(),
                        bucket.count as u32,
                        gx,
                        bucket.max_n as u32,
                        is_lower,
                    );
                }
            }
            VbatPotrfTier::Smem32 | VbatPotrfTier::Smem48 | VbatPotrfTier::Smem64 => {
                let tile = match bucket.tier {
                    VbatPotrfTier::Smem32 => 32usize,
                    VbatPotrfTier::Smem48 => 48usize,
                    _ => 64usize,
                };
                let cw = 4usize;
                let single_thread_diag = is_f64 && tile > 32;
                let (cc, gx) = grid_2d(bucket.count);
                unsafe {
                    potrf_vbatched_smem_2d_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(tile as u32, cw as u32),
                        a.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        a.layout.nrows_dev.as_array_arg(),
                        bucket.bids_dev.as_array_arg(),
                        info_dev.as_array_arg(),
                        bucket.count as u32,
                        gx,
                        bucket.max_n as u32,
                        tile,
                        cw,
                        is_lower,
                        single_thread_diag,
                    );
                }
            }
            VbatPotrfTier::L2Panel64 | VbatPotrfTier::L2Panel96 | VbatPotrfTier::L2Panel128 => {
                let (max_tile, cw) = match bucket.tier {
                    VbatPotrfTier::L2Panel64 => (64usize, 4usize),
                    VbatPotrfTier::L2Panel96 => (96usize, l2_big_cw),
                    _ => (128usize, l2_big_cw),
                };
                let (cc, gx) = grid_2d(bucket.count);
                unsafe {
                    potrf_vbatched_l2_2d_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(64, cw as u32),
                        a.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        a.layout.nrows_dev.as_array_arg(),
                        bucket.bids_dev.as_array_arg(),
                        info_dev.as_array_arg(),
                        bucket.count as u32,
                        gx,
                        bucket.max_n as u32,
                        max_tile,
                        cw,
                        is_lower,
                        is_f64,
                    );
                }
            }
            VbatPotrfTier::General => {
                let (cc, gx) = grid_2d(bucket.count);
                unsafe {
                    potrf_vbatched_general_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(32, 8),
                        a.as_array_arg(),
                        a.layout.offsets_dev.as_array_arg(),
                        a.layout.lds_dev.as_array_arg(),
                        a.layout.nrows_dev.as_array_arg(),
                        bucket.bids_dev.as_array_arg(),
                        info_dev.as_array_arg(),
                        bucket.count as u32,
                        gx,
                        bucket.max_n as u32,
                        is_lower,
                    );
                }
            }
        }
    }
    Ok(VariableBatchedStatus { info_dev })
}

/// Variable-dimension batched Cholesky factorization (`A_b = L_b L_bᵀ` for [`Uplo::Lower`] or
/// `A_b = U_bᵀ U_b` for [`Uplo::Upper`]) with host-side positive-definiteness verification.
///
/// Convenience wrapper around [`potrf_vbatched_device_status`] that runs the multi-tier
/// variable-batched Cholesky factorization on GPU and immediately calls
/// [`VariableBatchedStatus::check_spd`] to check all batch blocks on host. Use
/// [`potrf_vbatched_device_status`] directly when you want zero host synchronization.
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
/// - `uplo`: [`Uplo::Lower`] to factor into lower-triangular `L_b` (`A_b = L_b L_bᵀ`), or
///   [`Uplo::Upper`] to factor into upper-triangular `U_b` (`A_b = U_bᵀ U_b`). Only the selected
///   triangle is read and overwritten; the opposite triangle is untouched.
/// - `a`: Mutable variable-size batch of square `n_b × n_b` SPD matrices. **Overwritten in-place**
///   on the triangle indicated by `uplo`.
///
/// # Returns
/// `Ok(())` if every matrix in the batch is symmetric positive definite and has been factored.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`]: if any batch matrix `a` is not square.
/// - [`LibreSparseError::DeviceError`]: if reading the device status buffer fails.
/// - [`LibreSparseError::BatchedNotPositiveDefinite`]: if any batch matrix encounters a
///   non-positive pivot (reports the first failing `batch` index and 1-based `pivot` index).
pub fn potrf_vbatched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &mut VariableBatchedMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrf_vbatched")?;
    let status = potrf_vbatched_device_status(client, uplo, a)?;
    status.check_spd(client)
}

/// Variable-dimension batched Cholesky triangular solve (`A_b X_b = B_b`), overwriting `b`
/// in-place using factors produced by [`potrf_vbatched`] or [`potrf_vbatched_device_status`].
///
/// Executes two consecutive [`trsm_vbatched`] triangular solves on GPU:
/// - [`Uplo::Lower`] (`A_b = L_b L_bᵀ`): solves `L_b Y_b = B_b` followed by `L_bᵀ X_b = Y_b`.
/// - [`Uplo::Upper`] (`A_b = U_bᵀ U_b`): solves `U_bᵀ Y_b = B_b` followed by `U_b X_b = Y_b`.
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
/// - `client`: Active CubeCL compute client executing the triangular solve kernels.
/// - `uplo`: [`Uplo::Lower`] if `factor` stores lower-triangular `L_b`, or [`Uplo::Upper`] if
///   `factor` stores upper-triangular `U_b` (must match the `uplo` passed to [`potrf_vbatched`]).
/// - `factor`: Variable-size batch of square `n_b × n_b` Cholesky factors produced by
///   [`potrf_vbatched`] or [`potrf_vbatched_device_status`].
/// - `b`: Mutable variable-size right-hand-side batch with per-matrix dimensions `(n_b, nrhs_b)`.
///   **Overwritten in-place** with the solution batch `X`.
///
/// # Returns
/// `Ok(())` once both triangular solve passes have been queued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `factor.batch_count() != b.batch_count()`.
/// - [`LibreSparseError::InvalidMatrix`]: if any batch `b` has a non-square factor or
///   `b.nrows(b) != factor.nrows(b)`.
pub fn potrs_vbatched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    factor: &VariableBatchedMatrix<F>,
    b: &mut VariableBatchedMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrs_vbatched")?;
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
    let mut sv = Shared::<[F]>::new_slice(block_size);
    let mut si = Shared::<[u32]>::new_slice(block_size);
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
    a: &mut [F],
    offsets: &[u32],
    lds: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    piv_out: &mut [i32],
    piv_off: &[u32],
    batch_ids: &[u32],
    info_out: &mut [i32],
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
    let mut s_a = Shared::<[F]>::new_slice(comptime!(m_per_cta * tile * (tile + 1)));
    let mut s_piv_inv = Shared::<[F]>::new_slice(m_per_cta);
    let mut s_meta = Shared::<[u32]>::new_slice(comptime!(m_per_cta * 2));

    let a_base = sub * mat_stride;
    if tx == 0 {
        s_meta[sub * 2] = 0u32;
        s_meta[sub * 2 + 1] = 0u32;
        s_piv_inv[sub] = F::new(0.0_f32);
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
            let mut pmax = F::new(-1.0_f32);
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
            if pmax == F::new(0.0_f32) {
                if s_meta[sub * 2 + 1] == 0u32 {
                    s_meta[sub * 2 + 1] = (k + 1) as u32;
                }
                s_piv_inv[sub] = F::new(0.0_f32);
            } else {
                s_piv_inv[sub] = F::new(1.0_f32) / s_a[col_off + (prow as usize)];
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
        if active && inv_p != F::new(0.0_f32) && tx > k && tx < m {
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
    a: &mut [F],
    offsets: &[u32],
    lds: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    piv_out: &mut [i32],
    piv_off: &[u32],
    batch_ids: &[u32],
    info_out: &mut [i32],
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
    let mut s_a = Shared::<[F]>::new_slice(comptime!(tile * (tile + 1)));
    let mut s_piv_inv = Shared::<[F]>::new_slice(2usize);
    let mut s_meta = Shared::<[u32]>::new_slice(4usize); // [0]=piv_row, [1]=first_zero_1based

    if tx == 0 && ty == 0 {
        s_meta[0] = 0u32;
        s_meta[1] = 0u32;
        s_piv_inv[0] = F::new(0.0_f32);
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
        let mut pmax = F::new(-1.0_f32);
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
        if pmax == F::new(0.0_f32) {
            s_meta[1] = 1u32;
            s_piv_inv[0] = F::new(0.0_f32);
        } else {
            s_piv_inv[0] = F::new(1.0_f32) / s_a[prow as usize];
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
        if active && inv_p != F::new(0.0_f32) && tx > k && tx < m {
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
        if active && inv_p != F::new(0.0_f32) && ty == 0 && tx > k && tx < m {
            s_a[k * ld_s + tx] = s_a[k * ld_s + tx] * inv_p;
        }
        let k_next = k + 1;
        if valid && k_next < k_dim && ty == 1 && tx == 0 {
            let col_off = k_next * ld_s;
            let mut pmax = F::new(-1.0_f32);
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
            if pmax == F::new(0.0_f32) {
                if s_meta[1] == 0u32 {
                    s_meta[1] = (k_next + 1) as u32;
                }
                s_piv_inv[0] = F::new(0.0_f32);
            } else {
                s_piv_inv[0] = F::new(1.0_f32) / s_a[col_off + (prow as usize)];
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
    a: &mut [F],
    offsets: &[u32],
    lds: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    piv_out: &mut [i32],
    piv_off: &[u32],
    batch_ids: &[u32],
    info_out: &mut [i32],
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_k_u32: u32,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;

    let mut s_col = Shared::<[F]>::new_slice(64usize);
    let mut s_l = Shared::<[F]>::new_slice(64usize);
    let mut s_row = Shared::<[F]>::new_slice(64usize);
    let mut s_piv_inv = Shared::<[F]>::new_slice(2usize);
    let mut s_meta = Shared::<[u32]>::new_slice(4usize); // [0]=piv_row, [1]=first_zero_1based

    if tx == 0 && ty == 0 {
        s_meta[0] = 0u32;
        s_meta[1] = 0u32;
        s_piv_inv[0] = F::new(0.0_f32);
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
            let mut pmax = F::new(-1.0_f32);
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
            if pmax == F::new(0.0_f32) {
                if s_meta[1] == 0u32 {
                    s_meta[1] = (k + 1) as u32;
                }
                s_piv_inv[0] = F::new(0.0_f32);
            } else {
                s_piv_inv[0] = F::new(1.0_f32) / s_col[prow as usize];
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
            if inv_p != F::new(0.0_f32) {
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
        if active && inv_p != F::new(0.0_f32) && tx > k && tx < m {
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

/// High-occupancy `NB = 4` blocked L2-panel 2D partial-pivoting LU kernel for
/// `max(m, n) <= max_tile` (`max_tile` in `{64, 96, 128}`, `CubeDim::new_2d(64, col_workers)`
/// with `col_workers = 8` on CUDA/Vulkan and `4` on WebGPU).
///
/// Stages the active `max_tile x 4` panel `L` and `4 x max_tile` upper panel `U` in
/// bank-conflict-free SMEM (`<= 4.2 KB f32` / `<= 8.4 KB f64` at `max_tile = 128`, 100%
/// WebGPU-safe), factors each 4-column panel in SMEM, applies row swaps + 4x4 unit-lower TRSM
/// + panel store in a single overlapped pass, and executes coalesced rank-4 trailing GEMM updates
/// in L2 (4x fewer trailing global RMWs than unblocked LU).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn getrf_vbatched_l2_panel4_kernel<F: Float>(
    a: &mut [F],
    offsets: &[u32],
    lds: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    piv_out: &mut [i32],
    piv_off: &[u32],
    batch_ids: &[u32],
    info_out: &mut [i32],
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_k_u32: u32,
    #[comptime] max_tile: usize,
    #[comptime] col_workers: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;

    let panel_stride = comptime!(max_tile + 1usize);
    let mut s_l = Shared::<[F]>::new_slice(comptime!(4usize * panel_stride));
    let mut s_u = Shared::<[F]>::new_slice(comptime!(4usize * panel_stride));
    let mut s_v = Shared::<[F]>::new_slice(16usize);
    let mut s_i = Shared::<[u32]>::new_slice(16usize);
    let mut s_inv = Shared::<[F]>::new_slice(4usize);
    let mut s_piv = Shared::<[u32]>::new_slice(4usize);
    let mut s_meta = Shared::<[u32]>::new_slice(2usize); // [0] = first_zero_1based

    if tx == 0 && ty == 0 {
        s_meta[0] = 0u32;
    }
    sync_cube();

    let mut batch = 0usize;
    let mut m = 0usize;
    let mut n = 0usize;
    let mut ao = 0usize;
    let mut lda = 1usize;
    let mut po = 0usize;
    if valid {
        batch = batch_ids[bid] as usize;
        m = m_arr[batch] as usize;
        n = n_arr[batch] as usize;
        ao = offsets[batch] as usize;
        lda = lds[batch] as usize;
        po = piv_off[batch] as usize;
    }
    let k_dim = if m < n { m } else { n };

    let max_k = max_k_u32 as usize;
    let mut kb = 0usize;
    while kb < max_k {
        let active = valid && kb < k_dim;
        let mut plen = 0usize;
        if kb + 4usize <= k_dim {
            plen = 4usize;
        } else if kb < k_dim {
            plen = k_dim - kb;
        }

        // Phase 1: Coalesced load of active panel A[kb..m, kb..kb+plen] into SMEM `s_l`.
        if active && ty < plen {
            let col_off = ao + (kb + ty) * lda;
            let s_col_off = ty * panel_stride;
            let mut r = tx;
            while r < m {
                if r >= kb {
                    s_l[s_col_off + r] = a[col_off + r];
                }
                r += 64usize;
            }
        }
        sync_cube();

        // Phase 2: In-SMEM 4-column partial-pivoting LU panel factorization.
        #[unroll]
        for j in 0..4usize {
            let j_base = comptime!(j * panel_stride);
            if active && j < plen && ty == 0 && tx < 16usize {
                let k_row = kb + j;
                let mut lmax = F::new(-1.0_f32);
                let mut lidx = k_row as u32;
                let mut r = k_row + tx;
                while r < m {
                    let av = F::abs(s_l[j_base + r]);
                    if av > lmax {
                        lmax = av;
                        lidx = r as u32;
                    }
                    r += 16usize;
                }
                s_v[tx] = lmax;
                s_i[tx] = lidx;
            }
            sync_cube();

            if active && j < plen && ty == 0 && tx == 0 {
                let k_row = kb + j;
                let mut pmax = F::new(-1.0_f32);
                let mut prow = k_row as u32;
                let mut t = 0usize;
                while t < 16usize {
                    let av = s_v[t];
                    let ri = s_i[t];
                    if av > pmax || (av == pmax && ri < prow) {
                        pmax = av;
                        prow = ri;
                    }
                    t += 1;
                }
                piv_out[po + k_row] = (prow + 1u32) as i32;
                s_piv[j] = prow;
                let prow_u = prow as usize;
                if prow_u != k_row {
                    #[unroll]
                    for c in 0..4usize {
                        if c < plen {
                            let c_base = comptime!(c * panel_stride);
                            let tmp = s_l[c_base + k_row];
                            s_l[c_base + k_row] = s_l[c_base + prow_u];
                            s_l[c_base + prow_u] = tmp;
                        }
                    }
                }
                if pmax == F::new(0.0_f32) {
                    if s_meta[0] == 0u32 {
                        s_meta[0] = (k_row + 1) as u32;
                    }
                    s_inv[j] = F::new(0.0_f32);
                } else {
                    s_inv[j] = F::new(1.0_f32) / s_l[j_base + k_row];
                }
            }
            sync_cube();

            if active && j < plen && ty == 0 {
                let inv_j = s_inv[j];
                if inv_j != F::new(0.0_f32) {
                    let k_row = kb + j;
                    let mut r = tx;
                    while r < m {
                        if r > k_row {
                            let l_rj = s_l[j_base + r] * inv_j;
                            s_l[j_base + r] = l_rj;
                            #[unroll]
                            for c in 1..4usize {
                                if comptime!(c > j) {
                                    if c < plen {
                                        let c_base = comptime!(c * panel_stride);
                                        let u_jc = s_l[c_base + k_row];
                                        s_l[c_base + r] = s_l[c_base + r] - l_rj * u_jc;
                                    }
                                }
                            }
                        }
                        r += 64usize;
                    }
                }
            }
            sync_cube();
        }

        // Phase 3 (overlapped, race-free):
        // - `ty < 2`: apply `plen` row swaps to `c < kb` and `c >= kb + plen`; for `c >= kb + plen`
        //   also solve the `plen x plen` unit-lower TRSM into `A` and stage `U` in `s_u`.
        // - `ty >= 2`: coalesced store of factorized panel `s_l[kb..m, 0..plen]` back to `A`.
        if active {
            let k_end = kb + plen;
            if ty < 2usize {
                let c = ty * 64usize + tx;
                if c < kb {
                    let col_off = ao + c * lda;
                    let mut j = 0usize;
                    while j < plen {
                        let rj = kb + j;
                        let p = s_piv[j] as usize;
                        if p != rj {
                            let tmp = a[col_off + rj];
                            a[col_off + rj] = a[col_off + p];
                            a[col_off + p] = tmp;
                        }
                        j += 1;
                    }
                } else if c >= k_end && c < n {
                    let col_off = ao + c * lda;
                    let mut j = 0usize;
                    while j < plen {
                        let rj = kb + j;
                        let p = s_piv[j] as usize;
                        if p != rj {
                            let tmp = a[col_off + rj];
                            a[col_off + rj] = a[col_off + p];
                            a[col_off + p] = tmp;
                        }
                        j += 1;
                    }
                    let u0 = a[col_off + kb];
                    if plen == 4usize {
                        let l10 = s_l[kb + 1usize];
                        let l20 = s_l[kb + 2usize];
                        let l30 = s_l[kb + 3usize];
                        let l21 = s_l[panel_stride + kb + 2usize];
                        let l31 = s_l[panel_stride + kb + 3usize];
                        let l32 = s_l[2usize * panel_stride + kb + 3usize];
                        let u1 = a[col_off + kb + 1usize] - l10 * u0;
                        let u2 = a[col_off + kb + 2usize] - l20 * u0 - l21 * u1;
                        let u3 = a[col_off + kb + 3usize] - l30 * u0 - l31 * u1 - l32 * u2;
                        a[col_off + kb + 1usize] = u1;
                        a[col_off + kb + 2usize] = u2;
                        a[col_off + kb + 3usize] = u3;
                        s_u[c] = u0;
                        s_u[panel_stride + c] = u1;
                        s_u[2usize * panel_stride + c] = u2;
                        s_u[3usize * panel_stride + c] = u3;
                    } else if plen >= 2usize {
                        let l10 = s_l[kb + 1usize];
                        let u1 = a[col_off + kb + 1usize] - l10 * u0;
                        a[col_off + kb + 1usize] = u1;
                        if plen >= 3usize {
                            let l20 = s_l[kb + 2usize];
                            let l21 = s_l[panel_stride + kb + 2usize];
                            let u2 = a[col_off + kb + 2usize] - l20 * u0 - l21 * u1;
                            a[col_off + kb + 2usize] = u2;
                        }
                    }
                }
            } else {
                let mut j = ty - 2usize;
                while j < plen {
                    let col_off = ao + (kb + j) * lda;
                    let s_col_off = j * panel_stride;
                    let mut r = tx;
                    while r < m {
                        if r >= kb {
                            a[col_off + r] = s_l[s_col_off + r];
                        }
                        r += 64usize;
                    }
                    j += comptime!(col_workers - 2usize);
                }
            }
        }
        sync_cube();

        // Phase 4: Coalesced 2D rank-4 trailing GEMM update in L2.
        if active && kb + 4usize < m && kb + 4usize < n {
            let k_end = kb + 4usize;
            let mut r = tx;
            while r < m {
                if r >= k_end {
                    let l0 = s_l[r];
                    let l1 = s_l[panel_stride + r];
                    let l2 = s_l[2usize * panel_stride + r];
                    let l3 = s_l[3usize * panel_stride + r];
                    let mut c = k_end + ty;
                    while c < n {
                        let idx = ao + r + c * lda;
                        let v = a[idx]
                            - l0 * s_u[c]
                            - l1 * s_u[panel_stride + c]
                            - l2 * s_u[2usize * panel_stride + c]
                            - l3 * s_u[3usize * panel_stride + c];
                        a[idx] = v;
                        c += col_workers;
                    }
                }
                r += 64usize;
            }
        }
        sync_cube();
        kb += 4usize;
    }

    if valid && tx == 0 && ty == 0 {
        info_out[batch] = s_meta[0] as i32;
    }
}

/// 2D division-free general fallback variable-size batched partial-pivoting LU kernel
/// (`CubeDim::new_2d(32, 8)` = 256 threads) for blocks with `max(m, n) > 128`.
/// Strictly WGSL-uniform via `max_k_u32`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn getrf_vbatched_general_kernel<F: Float>(
    a: &mut [F],
    offsets: &[u32],
    lds: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    piv_out: &mut [i32],
    piv_off: &[u32],
    batch_ids: &[u32],
    info_out: &mut [i32],
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_k_u32: u32,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32 + tx;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;

    let mut s_piv_inv = Shared::<[F]>::new_slice(2usize);
    let mut s_meta = Shared::<[u32]>::new_slice(4usize);
    if tid == 0 {
        s_meta[0] = 0u32;
        s_meta[1] = 0u32;
        s_piv_inv[0] = F::new(0.0_f32);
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
        let mut lmax = F::new(-1.0_f32);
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
            if pmax == F::new(0.0_f32) {
                if s_meta[1] == 0u32 {
                    s_meta[1] = (k + 1) as u32;
                }
                s_piv_inv[0] = F::new(0.0_f32);
            } else {
                s_piv_inv[0] = F::new(1.0_f32) / a[ao + (prow as usize) + k * lda];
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
        if active && inv_p != F::new(0.0_f32) {
            let mut r = k + 1 + tid;
            while r < m {
                a[ao + r + k * lda] = a[ao + r + k * lda] * inv_p;
                r += 256;
            }
        }
        sync_cube();

        // Coalesced 2D trailing rank-1 update with register-cached `ark` and zero integer div/mod.
        if active && inv_p != F::new(0.0_f32) {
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
    b: &mut [F],
    b_off: &[u32],
    b_ld: &[u32],
    n_arr: &[u32],
    piv: &[i32],
    piv_off: &[u32],
    k_arr: &[u32],
    tile_batch: &[u32],
    tile_col: &[u32],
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

fn get_or_build_lu_schedule<F: Float + CubeElement>(
    client: &Client,
    a: &VariableBatchedMatrix<F>,
) -> Arc<VbatLuSchedule> {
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

    let mut b16: Vec<(usize, usize, u32)> = Vec::new();
    let mut b32: Vec<(usize, usize, u32)> = Vec::new();
    let mut b48: Vec<(usize, usize, u32)> = Vec::new();
    let mut b64: Vec<(usize, usize, u32)> = Vec::new();
    let mut b_l2_64: Vec<(usize, usize, u32)> = Vec::new();
    let mut b_l2_96: Vec<(usize, usize, u32)> = Vec::new();
    let mut b_l2_128: Vec<(usize, usize, u32)> = Vec::new();
    let mut b_gen_k64: Vec<(usize, usize, u32)> = Vec::new();
    let mut b_gen_big: Vec<(usize, usize, u32)> = Vec::new();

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
        let entry = (k, mx, idx as u32);
        if mx <= 16 {
            b16.push(entry);
        } else if mx <= 32 {
            b32.push(entry);
        } else if mx <= 48 && allow_tile48 {
            b48.push(entry);
        } else if mx <= 64 && allow_tile64 {
            b64.push(entry);
        } else if mx <= 64 {
            b_l2_64.push(entry);
        } else if mx <= 96 {
            b_l2_96.push(entry);
        } else if mx <= 128 {
            b_l2_128.push(entry);
        } else if k <= 64 {
            b_gen_k64.push(entry);
        } else {
            b_gen_big.push(entry);
        }
    }

    // For f32 on CUDA/Vulkan, merge 33..48 into Smem64 to halve launch overhead and improve
    // SM wave balance.
    if allow_tile64 && !b48.is_empty() && !b64.is_empty() {
        b64.extend_from_slice(&b48);
        b48.clear();
    }

    let mut buckets = Vec::new();
    let mut push_bucket = |tier: VbatLuTier, mut entries: Vec<(usize, usize, u32)>| {
        if !entries.is_empty() {
            // Sort descending by `(k, mx)` so heaviest matrices launch in the leading waves
            // (eliminating tail-wave imbalance) and 2-slot Smem16 CTAs pair equal-sized blocks.
            entries.sort_unstable_by(|x, y| {
                y.0.cmp(&x.0)
                    .then_with(|| y.1.cmp(&x.1))
                    .then_with(|| x.2.cmp(&y.2))
            });
            let max_k = entries[0].0;
            let count = entries.len();
            let bids: Vec<u32> = entries.into_iter().map(|(_, _, bid)| bid).collect();
            let bids_dev = DeviceVec::from_slice(client, &bids);
            buckets.push(VbatLuBucket {
                tier,
                max_k,
                count,
                bids_dev,
            });
        }
    };
    push_bucket(VbatLuTier::General, b_gen_big);
    push_bucket(VbatLuTier::General, b_gen_k64);
    push_bucket(VbatLuTier::L2Panel128, b_l2_128);
    push_bucket(VbatLuTier::L2Panel96, b_l2_96);
    push_bucket(VbatLuTier::Smem64, b64);
    push_bucket(VbatLuTier::L2Panel64, b_l2_64);
    push_bucket(VbatLuTier::Smem48, b48);
    push_bucket(VbatLuTier::Smem32, b32);
    push_bucket(VbatLuTier::Smem16, b16);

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

/// Variable-dimension batched partial-pivoting LU factorization (`P_b A_b = L_b U_b`) returning
/// device-resident pivots and per-matrix singularity status codes without blocking the host.
///
/// # Algorithm & Multi-Tier GPU Scheduling
/// Lazily constructs and caches an immutable execution schedule on `a`'s shared layout (reused
/// across repeated factorizations of identically shaped batches—such as iterative nonlinear or
/// multifrontal solves—with zero host-to-device metadata transfers). Blocks are partitioned by
/// dimension into hardware-aware tiers with WGSL-uniform barrier counts:
/// - **Tiny/small blocks (`Smem16`, `Smem32`, `Smem48`, `Smem64`)**: bank-conflict-free
///   shared-memory kernels (`16×2` multi-matrix-per-CTA for `<= 16`, and 2D cooperative SMEM
///   kernels up to `64×64` subject to shared-memory limits).
/// - **Medium blocks (`L2Panel64`, `L2Panel96`, `L2Panel128`)**: L2-cache-resident 2D and
///   4-column panel-blocked kernels keeping active panels in SMEM while streaming trailing updates
///   through L2.
/// - **Large blocks (`General`)**: cooperative 2D CTA (`32×8`) global-memory right-looking LU
///   supporting arbitrary heterogeneous dimensions.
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
/// - `client`: Active CubeCL compute client executing the LU factorization kernels.
/// - `a`: Mutable variable-size matrix batch with heterogeneous dimensions `(m_b, n_b)`.
///   **Overwritten in-place** with unit lower-triangular `L_b` (below diagonal) and
///   upper-triangular `U_b` (on and above diagonal).
///
/// # Returns
/// A tuple `(VariableBatchedPivots<R>, VariableBatchedStatus<R>)` containing:
/// - `VariableBatchedPivots<R>`: packed device-resident 1-based pivot indices (length
///   `sum_b min(m_b, n_b)`) for use with [`getrs_vbatched`].
/// - `VariableBatchedStatus<R>`: per-matrix LAPACK `info` codes (`0` = nonsingular, `k > 0` =
///   1-based column of the first zero pivot).
///
/// # Errors
/// Currently infallible for all valid [`VariableBatchedMatrix`] inputs (singularity is recorded
/// per-matrix inside the returned [`VariableBatchedStatus`]; call
/// [`VariableBatchedStatus::check_nonsingular`] to surface errors on host).
pub fn getrf_vbatched_device_status<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut VariableBatchedMatrix<F>,
) -> Result<(VariableBatchedPivots, VariableBatchedStatus)> {
    crate::context::require_float_support::<F>(client, "getrf_vbatched_device_status")?;
    let nb = a.batch_count();
    let schedule = get_or_build_lu_schedule(client, a);

    let pivots_dev = DeviceVec::<i32>::uninit(client, schedule.total_piv.max(1));
    let info_dev = if nb == 0 || schedule.has_empty {
        DeviceVec::<i32>::zeros(client, nb.max(1))
    } else {
        DeviceVec::<i32>::uninit(client, nb)
    };

    let hw = &client.properties().hardware;
    let choose_col_workers = |tile: u32| -> usize {
        if size_of::<F>() <= 4 && hw.max_units_per_cube >= tile * 8 && hw.max_cube_dim.1 >= 8 {
            8usize
        } else {
            4usize
        }
    };
    let l2_big_cw = if size_of::<F>() <= 4 && hw.max_units_per_cube >= 512 && hw.max_cube_dim.1 >= 8
    {
        8usize
    } else {
        4usize
    };

    for bucket in &schedule.buckets {
        match bucket.tier {
            VbatLuTier::Smem16 => {
                let m_per_cta = 2usize;
                let num_ctas = bucket.count.div_ceil(m_per_cta);
                let (cc, gx) = grid_2d(num_ctas);
                unsafe {
                    getrf_vbatched_smem_multi_kernel::launch_unchecked::<F>(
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
                    getrf_vbatched_smem_2d_kernel::launch_unchecked::<F>(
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
                    getrf_vbatched_smem_2d_kernel::launch_unchecked::<F>(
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
                    getrf_vbatched_smem_2d_kernel::launch_unchecked::<F>(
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
                    getrf_vbatched_l2_2d_kernel::launch_unchecked::<F>(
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
            VbatLuTier::L2Panel96 | VbatLuTier::L2Panel128 => {
                let max_tile = match bucket.tier {
                    VbatLuTier::L2Panel96 => 96usize,
                    _ => 128usize,
                };
                let (cc, gx) = grid_2d(bucket.count);
                unsafe {
                    getrf_vbatched_l2_panel4_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(64, l2_big_cw as u32),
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
                        max_tile,
                        l2_big_cw,
                    );
                }
            }
            VbatLuTier::General => {
                let (cc, gx) = grid_2d(bucket.count);
                unsafe {
                    getrf_vbatched_general_kernel::launch_unchecked::<F>(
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

/// Variable-dimension batched partial-pivoting LU factorization (`P_b A_b = L_b U_b`) with
/// host-side nonsingularity verification.
///
/// Convenience wrapper around [`getrf_vbatched_device_status`] that runs the multi-tier
/// variable-batched LU factorization on GPU and immediately calls
/// [`VariableBatchedStatus::check_nonsingular`] to verify every block on host. Use
/// [`getrf_vbatched_device_status`] directly for zero-synchronization pipelines.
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
/// - `a`: Mutable variable-size matrix batch with heterogeneous dimensions `(m_b, n_b)`.
///   **Overwritten in-place** with unit lower-triangular `L_b` below the diagonal and
///   upper-triangular `U_b` on and above the diagonal.
///
/// # Returns
/// [`VariableBatchedPivots`] storing the packed 1-based partial-pivoting row swaps for every
/// matrix in the batch.
///
/// # Errors
/// - [`LibreSparseError::DeviceError`]: if reading the device status buffer fails.
/// - [`LibreSparseError::SingularMatrix`]: if any matrix in the batch encounters an exact zero
///   pivot (`pivot` gives the 1-based column index of the first singular pivot).
pub fn getrf_vbatched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut VariableBatchedMatrix<F>,
) -> Result<VariableBatchedPivots> {
    crate::context::require_float_support::<F>(client, "getrf_vbatched")?;
    let (piv, status) = getrf_vbatched_device_status(client, a)?;
    status.check_nonsingular(client)?;
    Ok(piv)
}

/// Variable-dimension batched LU triangular solve (`op(A_b) X_b = B_b`), overwriting `b` in-place
/// using factors and pivots produced by [`getrf_vbatched`] or [`getrf_vbatched_device_status`].
///
/// # Algorithm & GPU Pipeline
/// Flattens every `(batch_b, rhs_col)` across all heterogeneous right-hand-side blocks into a
/// parallel `laswp` permutation pass combined with two [`trsm_vbatched`] solves:
/// - [`Transpose::NoTrans`]: applies forward row swaps `P_b B_b`, solves unit lower
///   `L_b Y_b = P_b B_b`, and solves non-unit upper `U_b X_b = Y_b`.
/// - [`Transpose::Trans`]: solves non-unit transposed upper `U_bᵀ Y_b = B_b`, solves unit
///   transposed lower `L_bᵀ Z_b = Y_b`, and applies reverse row swaps `X_b = P_bᵀ Z_b`.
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
/// - `client`: Active CubeCL compute client executing the row-swap and triangular solve kernels.
/// - `trans`: [`Transpose::NoTrans`] to solve `A_b X_b = B_b`, or [`Transpose::Trans`] to solve
///   `A_bᵀ X_b = B_b`.
/// - `factor`: Variable-size batch of square `n_b × n_b` LU factors produced by [`getrf_vbatched`]
///   or [`getrf_vbatched_device_status`].
/// - `pivots`: Matching [`VariableBatchedPivots`] returned by the LU factorization.
/// - `b`: Mutable variable-size right-hand-side batch with per-matrix shape `(n_b, nrhs_b)`.
///   **Overwritten in-place** with the solution batch `X`.
///
/// # Returns
/// `Ok(())` once all kernels have been queued (no-op when `batch_count == 0` or total RHS columns
/// is `0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `factor.batch_count()` or `pivots.batch_count()`
///   does not equal `b.batch_count()`.
/// - [`LibreSparseError::InvalidMatrix`]: if any batch `b` has a non-square factor or
///   `b.nrows(b) != factor.nrows(b)`.
pub fn getrs_vbatched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    factor: &VariableBatchedMatrix<F>,
    pivots: &VariableBatchedPivots,
    b: &mut VariableBatchedMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "getrs_vbatched")?;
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
                laswp_vbatched_kernel::launch_unchecked::<F>(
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
                laswp_vbatched_kernel::launch_unchecked::<F>(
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
    let mut s = Shared::<[F]>::new_slice(block_size);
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
    let mut s = Shared::<[F]>::new_slice(block_size);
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
    a: &mut [F],
    offsets: &[u32],
    lds: &[u32],
    m_arr: &[u32],
    n_arr: &[u32],
    tau_out: &mut [F],
    tau_off: &[u32],
    batch_ids: &[u32],
    num_batches_u32: u32,
    grid_x_u32: u32,
    max_k_u32: u32,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X as usize;
    let bid = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let valid = bid < num_batches_u32 as usize;

    let mut s_sc = Shared::<[F]>::new_slice(8usize);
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
        let mut lmax = F::new(0.0_f32);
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
        let inv_scale = if scale > F::new(0.0_f32) {
            F::new(1.0_f32) / scale
        } else {
            F::new(0.0_f32)
        };
        let mut lsq = F::new(0.0_f32);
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
            if s_sc[2] == F::new(0.0_f32) {
                s_sc[3] = F::new(0.0_f32); // tau
                s_sc[4] = F::new(0.0_f32); // inv_alpha
                tau_out[to + k] = F::new(0.0_f32);
            } else {
                let hs = head * inv_scale;
                let norm = F::sqrt(hs * hs + tail_sq) * scale;
                let beta = if head >= F::new(0.0_f32) { -norm } else { norm };
                let alpha = head - beta;
                let tau = (beta - head) / beta;
                a[ao + k + k * lda] = beta;
                tau_out[to + k] = tau;
                s_sc[3] = tau;
                s_sc[4] = F::new(1.0_f32) / alpha;
            }
        }
        sync_cube();

        let tau = s_sc[3];
        let inv_alpha = s_sc[4];
        if active && tau != F::new(0.0_f32) {
            let mut r = k + 1 + tid;
            while r < m {
                a[ao + r + k * lda] = a[ao + r + k * lda] * inv_alpha;
                r += block_size;
            }
        }
        sync_cube();

        // 2. Apply reflector (I - tau * v * v^T) to trailing columns k+1..n in parallel across columns!
        if active && tau != F::new(0.0_f32) {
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
                    let ark = a[ao + r2 + k * lda];
                    a[ao + r2 + c * lda] -= sc * ark;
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
    qr: &[F],
    qr_off: &[u32],
    qr_ld: &[u32],
    m_arr: &[u32],
    tau: &[F],
    tau_off: &[u32],
    k_arr: &[u32],
    c_mat: &mut [F],
    c_off: &[u32],
    c_ld: &[u32],
    tile_batch: &[u32],
    tile_col: &[u32],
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
        if t != F::new(0.0_f32) {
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

/// Variable-dimension batched Householder QR factorization (`A_b = Q_b R_b`) for heterogeneous
/// rectangular matrices `A_b` of dimensions `(m_b, n_b)`.
///
/// # Algorithm & GPU Scheduling
/// Partitions batch indices into power-of-two size buckets (`k_b = min(m_b, n_b)` in `<= 8`,
/// `<= 16`, `<= 32`, `<= 64`, and `> 64`) so each bucket launches with a tight, WGSL-uniform
/// reflector loop bound `max_k` and an appropriately sized CTA (`64`, `128`, or `256` threads per
/// matrix). Within each CTA, threads collaboratively perform parallel sum-of-squares norm
/// reductions, scale the reflector tail `v_{b,j}[j+1..m_b]`, and update trailing columns
/// `j + 1 .. n_b` in parallel.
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
/// - `client`: Active CubeCL compute client executing the batched QR kernels.
/// - `a`: Mutable variable-size matrix batch with per-matrix dimensions `(m_b, n_b)`.
///   **Overwritten in-place**: on return, the upper-trapezoidal part (`row <= col`) stores `R_b`
///   and the strictly lower part (`row > col`) stores the scaled Householder reflector tails
///   `v_{b,j}[j+1..m_b]`.
///
/// # Returns
/// A device-resident [`VariableBatchedTau`] storing the packed Householder scalar factors `τ`
/// (with `min(m_b, n_b)` entries for batch `b`) for use with [`ormqr_vbatched`].
///
/// # Errors
/// Currently infallible for all valid [`VariableBatchedMatrix`] inputs (returns `Ok` with an empty
/// [`VariableBatchedTau`] when `batch_count == 0`).
pub fn geqrf_vbatched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut VariableBatchedMatrix<F>,
) -> Result<VariableBatchedTau<F>> {
    crate::context::require_float_support::<F>(client, "geqrf_vbatched")?;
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
    let tau_dev = DeviceVec::<F>::zeros(client, total_tau.max(1));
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
                geqrf_vbatched_kernel::launch_unchecked::<F>(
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

/// Variable-dimension batched orthogonal Householder reflector application: overwrites `c`
/// in-place with `C_b ← op(Q_b) C_b` for every matrix `b` in `0..batch_count`, where
/// `op(Q_b) = Q_b` ([`Transpose::NoTrans`]) or `Q_bᵀ` ([`Transpose::Trans`]).
///
/// # Algorithm & GPU Scheduling
/// Flattens every `(batch_b, col)` pair across all matrices in `c` into a 1D work list so every
/// GPU thread independently applies the `k_b = min(m_b, n_b)` elementary Householder reflectors
/// `H_{b,j} = I - τ_{b,j} v_{b,j} v_{b,j}ᵀ` stored in `(qr, tau)` to one column of `C_b`—in
/// forward order (`j = 0..k_b`) for `Q_bᵀ C_b` and reverse order (`j = k_b - 1..=0`) for
/// `Q_b C_b`—achieving full load balance across heterogeneous column counts.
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
/// - `trans`: [`Transpose::NoTrans`] to apply `Q_b` from the left, or [`Transpose::Trans`] to
///   apply `Q_bᵀ` from the left.
/// - `qr`: Variable-size factored batch produced in-place by [`geqrf_vbatched`], storing the
///   sub-diagonal Householder vectors `v_{b,j}`.
/// - `tau`: Matching [`VariableBatchedTau`] returned by [`geqrf_vbatched`].
/// - `c`: Mutable variable-size target batch with `c.nrows(b) == qr.nrows(b)` for every `b`.
///   **Overwritten in-place** with `op(Q_b) C_b`.
///
/// # Returns
/// `Ok(())` once the kernel has been queued (no-op when `batch_count == 0` or total columns is
/// `0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `qr.batch_count()` or `tau.batch_count()` does
///   not match `c.batch_count()`.
/// - [`LibreSparseError::InvalidMatrix`]: if any batch `b` has `c.nrows(b) != qr.nrows(b)`.
pub fn ormqr_vbatched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    qr: &VariableBatchedMatrix<F>,
    tau: &VariableBatchedTau<F>,
    c: &mut VariableBatchedMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "ormqr_vbatched")?;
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
        ormqr_vbatched_kernel::launch_unchecked::<F>(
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
    src: &[F],
    src_off: &[u32],
    src_ld: &[u32],
    dst: &mut [F],
    dst_off: &[u32],
    dst_ld: &[u32],
    rows_arr: &[u32],
    cols_arr: &[u32],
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

/// Variable-dimension batched linear least-squares and square QR solver: computes
/// `X_b = argmin_X ‖A_b X - B_b‖_F` for every block `b` in `0..batch_count` with heterogeneous
/// dimensions `(m_b, n_b)` satisfying `m_b >= n_b`.
///
/// # Algorithm & GPU Pipeline
/// Executes a four-stage out-of-place GPU pipeline leaving both `a` and `b` unmodified:
/// 1. Clones `a` on device and factors `A_b = Q_b R_b` via [`geqrf_vbatched`].
/// 2. Clones `b` on device and applies `Q_bᵀ` from the left via [`ormqr_vbatched`].
/// 3. Extracts each top `n_b × n_b` upper-triangular block `R_b` and top `n_b × nrhs_b` slice of
///    `Q_bᵀ B_b` into packed [`VariableBatchedMatrix`] buffers on device.
/// 4. Solves `R_b X_b = (Q_bᵀ B_b)[0..n_b, :]` via [`trsm_vbatched`] (`Side::Left`,
///    `Uplo::Upper`, `Transpose::NoTrans`, `Diag::NonUnit`).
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
/// - `client`: Active CubeCL compute client executing the variable-batched QR solve pipeline.
/// - `a`: Variable-size coefficient batch with per-matrix dimensions `(m_b, n_b)` (`m_b >= n_b`),
///   left unmodified.
/// - `b`: Variable-size right-hand-side batch with per-matrix dimensions `(m_b, nrhs_b)`, left
///   unmodified.
///
/// # Returns
/// A freshly allocated [`VariableBatchedMatrix`] with per-matrix dimensions `(n_b, nrhs_b)`
/// containing the least-squares (or exact square) solution `X_b` for every batch `b`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `b.batch_count() != a.batch_count()`.
/// - [`LibreSparseError::InvalidMatrix`]: if any batch `b` has `m_b < n_b` or
///   `b.nrows(b) != a.nrows(b)`.
pub fn qr_solve_vbatched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &VariableBatchedMatrix<F>,
    b: &VariableBatchedMatrix<F>,
) -> Result<VariableBatchedMatrix<F>> {
    crate::context::require_float_support::<F>(client, "qr_solve_vbatched")?;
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

    let r_top = VariableBatchedMatrix::<F>::uninit(client, &r_dims);
    let mut x_out = VariableBatchedMatrix::<F>::uninit(client, &x_dims);
    let (cc, cd) = launch_config_1d(nb);
    unsafe {
        extract_top_blocks_vbatched_kernel::launch_unchecked::<F>(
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
        extract_top_blocks_vbatched_kernel::launch_unchecked::<F>(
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

/// Device-resident output of [`syevd_strided_batched`] representing the batched symmetric
/// eigendecomposition `A_b = Q_b diag(λ_b) Q_bᵀ` for `b` in `0..batch_count`.
///
/// # Common Uses
/// Keeps per-matrix eigenvalues and orthonormal eigenvectors packed as [`BatchedDenseMatrix`]
/// allocations on GPU for downstream batched spectral workflows such as principal stress/strain
/// analysis in continuum mechanics and FEM elasticity, batched covariance PCA / point-cloud normal
/// estimation, diffusion tensor imaging (DTI), and spectral projection onto the SPD cone.
pub struct BatchedEigenResult<F: Float> {
    /// Ascending eigenvalues (`λ_0 <= λ_1 <= ... <= λ_{n-1}`) per batch matrix, stored as a
    /// `(batch_count, n, 1)` [`BatchedDenseMatrix`].
    pub eigenvalues: BatchedDenseMatrix<F>,
    /// Optional orthonormal eigenvectors `Q_b` stored as a `(batch_count, n, n)`
    /// [`BatchedDenseMatrix`] satisfying `A_b = Q_b diag(λ_b) Q_bᵀ` (column `j` corresponds to
    /// eigenvalue `j`) when [`EigJob::ValuesAndVectors`] is requested, or `None` for
    /// [`EigJob::ValuesOnly`].
    pub eigenvectors: Option<BatchedDenseMatrix<F>>,
}

/// Exact symmetric `2×2` Jacobi angle `(c, s)` zeroing `a_pq` in
/// `[[a_pp, a_pq], [a_pq, a_qq]]`.
#[cube]
fn sym_jacobi_cs<F: Float>(a_pp: F, a_qq: F, a_pq: F, eps: F) -> (F, F) {
    let abs_pq = F::abs(a_pq);
    let scale = F::sqrt(F::abs(a_pp * a_qq));
    if abs_pq <= eps * scale || abs_pq == F::new(0.0_f32) {
        (F::new(1.0_f32), F::new(0.0_f32))
    } else {
        let tau = (a_qq - a_pp) / (F::new(2.0_f32) * a_pq);
        let t = if tau >= F::new(0.0_f32) {
            F::new(1.0_f32) / (tau + F::sqrt(F::new(1.0_f32) + tau * tau))
        } else {
            -F::new(1.0_f32) / (-tau + F::sqrt(F::new(1.0_f32) + tau * tau))
        };
        let c = F::new(1.0_f32) / F::sqrt(F::new(1.0_f32) + t * t);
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
    a_in: &[F],
    w_out: &mut [F],
    v_out: &mut [F],
    batch_count_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    stride_w_u32: u32,
    ldv_u32: u32,
    stride_v_u32: u32,
    grid_x_u32: u32,
    eps: InputScalar,
    #[comptime] is_lower: bool,
    #[comptime] want_v: bool,
    #[comptime] sweeps: usize,
) {
    let eps = eps.get::<F>();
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
    let mut s_a = Shared::<[F]>::new_slice(512usize);
    let mut s_v = Shared::<[F]>::new_slice(512usize);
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
                s_v[off + r + c * n] = if r == c {
                    F::new(1.0_f32)
                } else {
                    F::new(0.0_f32)
                };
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
                if sn != F::new(0.0_f32) {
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
                    let two_cs = F::new(2.0_f32) * cs * sn * apq;
                    s_a[off + p + p * n] = c2 * app - two_cs + s2 * aqq;
                    s_a[off + q + q * n] = s2 * app + two_cs + c2 * aqq;
                    s_a[off + p + q * n] = F::new(0.0_f32);
                    s_a[off + q + p * n] = F::new(0.0_f32);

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

/// Overflow/underflow-safe Euclidean hypotenuse `sqrt(a^2 + b^2)` for GPU spectral kernels.
#[cube]
fn safe_hypot<F: Float>(a: F, b: F) -> F {
    let aa = F::abs(a);
    let bb = F::abs(b);
    let hi = F::max(aa, bb);
    let lo = F::min(aa, bb);
    if hi == F::new(0.0_f32) {
        F::new(0.0_f32)
    } else {
        let ratio = lo / hi;
        hi * F::sqrt(F::new(1.0_f32) + ratio * ratio)
    }
}

/// Barrier-free sub-warp butterfly sum across `width` contiguous lanes (`width` in `{8, 16, 32}`).
#[cube]
fn subwarp_sum<F: Float>(mut val: F, #[comptime] width: usize) -> F {
    if comptime!(width >= 32) {
        val += plane_shuffle_xor(val, 16u32);
    }
    if comptime!(width >= 16) {
        val += plane_shuffle_xor(val, 8u32);
    }
    if comptime!(width >= 8) {
        val += plane_shuffle_xor(val, 4u32);
    }
    val += plane_shuffle_xor(val, 2u32);
    val += plane_shuffle_xor(val, 1u32);
    val
}

/// Barrier-free sub-warp butterfly max across `width` contiguous lanes (`width` in `{8, 16, 32}`).
#[cube]
fn subwarp_max<F: Float>(mut val: F, #[comptime] width: usize) -> F {
    if comptime!(width >= 32) {
        val = F::max(val, plane_shuffle_xor(val, 16u32));
    }
    if comptime!(width >= 16) {
        val = F::max(val, plane_shuffle_xor(val, 8u32));
    }
    if comptime!(width >= 8) {
        val = F::max(val, plane_shuffle_xor(val, 4u32));
    }
    val = F::max(val, plane_shuffle_xor(val, 2u32));
    val = F::max(val, plane_shuffle_xor(val, 1u32));
    val
}

/// 1-warp-per-CTA in-place Householder tridiagonalization (`sytrd`) + in-place orthogonal
/// accumulation (`orgtr`) + row-parallel implicit QL (`tql2`) symmetric eigensolver for
/// `5 <= n <= 32`.
///
/// Packs `mats_per_cta` matrices per 32-thread warp (`4` for `n<=8`, `2` for `n<=16`, `1` for
/// `n<=32`), keeping all storage strictly inside `<= 10.4 KB` SMEM (`<= 16 KB` WebGPU limit) with
/// bank-conflict-free `max_n + 1` stride, barrier-free `plane_shuffle_xor` sub-warp reductions in
/// `sytrd` (on 32-lane plane backends), register-carried Givens sweeps, and WGSL-uniform
/// `sync_cube()` barriers (early break enabled on CUDA/HIP when all CTA slots finish).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn syevd_batched_smem_kernel<F: Float + CubeElement>(
    a_in: &[F],
    w_out: &mut [F],
    v_out: &mut [F],
    batch_count_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    stride_a_u32: u32,
    stride_w_u32: u32,
    ldv_u32: u32,
    stride_v_u32: u32,
    grid_x_u32: u32,
    eps: InputScalar,
    #[comptime] max_n: usize,
    #[comptime] mats_per_cta: usize,
    #[comptime] is_lower: bool,
    #[comptime] want_v: bool,
    #[comptime] allow_early_break: bool,
    #[comptime] use_plane: bool,
) {
    let eps = eps.get::<F>();
    let tx = UNIT_POS_X as usize;
    let slot = UNIT_POS_Y as usize;
    let ld_s = comptime!(max_n + 1);
    let mat_stride = comptime!(ld_s * max_n);

    let cta_idx = (CUBE_POS_Y * grid_x_u32 + CUBE_POS_X) as usize;
    let b = cta_idx * comptime!(mats_per_cta) + slot;
    let valid = b < batch_count_u32 as usize;

    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let a_base = b * (stride_a_u32 as usize);
    let w_base = b * (stride_w_u32 as usize);
    let ldv = ldv_u32 as usize;
    let v_base = b * (stride_v_u32 as usize);

    let a_off = slot * mat_stride;
    let v_off = slot * comptime!(max_n);
    let meta_off = slot * 4usize;

    let mut s_a = Shared::<[F]>::new_slice(comptime!(mats_per_cta * (max_n + 1) * max_n));
    let mut s_d = Shared::<[F]>::new_slice(comptime!(mats_per_cta * max_n));
    let mut s_e = Shared::<[F]>::new_slice(comptime!(mats_per_cta * max_n));
    let mut s_tau = Shared::<[F]>::new_slice(comptime!(mats_per_cta * max_n));
    let mut s_v = Shared::<[F]>::new_slice(comptime!(mats_per_cta * max_n));
    let mut s_w = Shared::<[F]>::new_slice(comptime!(mats_per_cta * max_n));
    let mut s_c = Shared::<[F]>::new_slice(comptime!(mats_per_cta * max_n));
    let mut s_s = Shared::<[F]>::new_slice(comptime!(mats_per_cta * max_n));
    let mut s_perm = Shared::<[u32]>::new_slice(comptime!(mats_per_cta * max_n));
    let mut s_meta = Shared::<[u32]>::new_slice(comptime!(mats_per_cta * 4));
    let mut s_done = Shared::<[u32]>::new_slice(mats_per_cta);

    // -------------------------------------------------------------------------
    // Phase 0: Load symmetric A into s_a (mirroring triangle `uplo`).
    // -------------------------------------------------------------------------
    if tx == 0 {
        s_meta[meta_off] = 0u32; // l
        s_meta[meta_off + 1] = 0u32; // l_start
        s_meta[meta_off + 2] = 0u32; // m_end
        s_meta[meta_off + 3] = 0u32; // l_iters
        s_done[slot] = if valid { 0u32 } else { 1u32 };
    }
    if valid && tx < n {
        let mut c = 0usize;
        while c < n {
            let val = if comptime!(is_lower) {
                if tx >= c {
                    a_in[a_base + tx + c * lda]
                } else {
                    a_in[a_base + c + tx * lda]
                }
            } else if tx <= c {
                a_in[a_base + tx + c * lda]
            } else {
                a_in[a_base + c + tx * lda]
            };
            s_a[a_off + tx + c * ld_s] = val;
            c += 1;
        }
    }
    sync_cube();

    // -------------------------------------------------------------------------
    // Phase 1: In-place Householder tridiagonalization (`sytrd`) for k = 0..n-2.
    // -------------------------------------------------------------------------
    let mut k = 0usize;
    while k + 2 < n {
        if comptime!(use_plane) {
            // Fast 32-lane plane path: barrier-free sub-warp reductions cut barriers from 6 to 3/step
            // and eliminate all serial tx == 0 loops.
            let ak = if valid && tx > k && tx < n {
                s_a[a_off + tx + k * ld_s]
            } else {
                F::new(0.0_f32)
            };
            let max_abs = subwarp_max::<F>(F::abs(ak), max_n);
            let inv_max = if max_abs > F::new(0.0_f32) {
                F::new(1.0_f32) / max_abs
            } else {
                F::new(0.0_f32)
            };
            let tail_sc = if valid && tx > k + 1 && tx < n {
                ak * inv_max
            } else {
                F::new(0.0_f32)
            };
            let tail_sq = subwarp_sum::<F>(tail_sc * tail_sc, max_n);

            let mut tau = F::new(0.0_f32);
            let mut v_tx = F::new(0.0_f32);
            if valid {
                let alpha = s_a[a_off + (k + 1) + k * ld_s];
                let mut e_k = alpha;
                let mut inv_denom = F::new(0.0_f32);
                if max_abs == F::new(0.0_f32) {
                    e_k = F::new(0.0_f32);
                } else if tail_sq > F::new(0.0_f32) {
                    let alpha_s = alpha * inv_max;
                    let norm = max_abs * F::sqrt(fma(alpha_s, alpha_s, tail_sq));
                    let beta = if alpha >= F::new(0.0_f32) {
                        F::new(0.0_f32) - norm
                    } else {
                        norm
                    };
                    tau = (beta - alpha) / beta;
                    inv_denom = F::new(1.0_f32) / (alpha - beta);
                    e_k = beta;
                }
                if tx == 0 {
                    s_d[v_off + k] = s_a[a_off + k + k * ld_s];
                    s_e[v_off + k] = e_k;
                    s_tau[v_off + k] = tau;
                }
                if tx > k && tx < n {
                    v_tx = if tx == k + 1 {
                        F::new(1.0_f32)
                    } else if inv_denom != F::new(0.0_f32) {
                        let vi = ak * inv_denom;
                        s_a[a_off + tx + k * ld_s] = vi;
                        vi
                    } else {
                        F::new(0.0_f32)
                    };
                    s_v[v_off + tx] = v_tx;
                }
            }
            sync_cube();

            // Fused 1c + 1d + 1e: p = tau * A * v, pv = p^T v via subwarp_sum, w = p - 0.5*tau*pv*v.
            let mut p_tx = F::new(0.0_f32);
            if valid && tx > k && tx < n && tau != F::new(0.0_f32) {
                let mut acc = F::new(0.0_f32);
                let mut c = k + 1;
                while c < n {
                    acc = fma(s_a[a_off + tx + c * ld_s], s_v[v_off + c], acc);
                    c += 1;
                }
                p_tx = tau * acc;
            }
            let pv_term = if valid && tx > k && tx < n {
                p_tx * v_tx
            } else {
                F::new(0.0_f32)
            };
            let pv = subwarp_sum::<F>(pv_term, max_n);
            let w_tx = fma(F::new(-0.5_f32) * tau * pv, v_tx, p_tx);
            if valid && tx > k && tx < n {
                s_w[v_off + tx] = w_tx;
            }
            sync_cube();

            // 1f. Symmetric rank-2 update A[k+1..n, k+1..n] -= v w^T + w v^T.
            if valid && tx > k && tx < n && tau != F::new(0.0_f32) {
                let mut c = k + 1;
                while c < n {
                    let cur = s_a[a_off + tx + c * ld_s];
                    s_a[a_off + tx + c * ld_s] =
                        cur - v_tx * s_w[v_off + c] - w_tx * s_v[v_off + c];
                    c += 1;
                }
            }
            sync_cube();
        } else {
            // Portable WGSL fallback (strictly uniform barriers, zero plane ops).
            if valid && tx == 0 {
                s_d[v_off + k] = s_a[a_off + k + k * ld_s];
                let mut max_abs = F::new(0.0_f32);
                let mut r = k + 1;
                while r < n {
                    let av = F::abs(s_a[a_off + r + k * ld_s]);
                    if av > max_abs {
                        max_abs = av;
                    }
                    r += 1;
                }
                let alpha = s_a[a_off + (k + 1) + k * ld_s];
                if max_abs == F::new(0.0_f32) {
                    s_e[v_off + k] = F::new(0.0_f32);
                    s_tau[v_off + k] = F::new(0.0_f32);
                    s_s[v_off] = F::new(0.0_f32);
                } else {
                    let inv_max = F::new(1.0_f32) / max_abs;
                    let mut tail_sq = F::new(0.0_f32);
                    let mut r2 = k + 2;
                    while r2 < n {
                        let sc = s_a[a_off + r2 + k * ld_s] * inv_max;
                        tail_sq += sc * sc;
                        r2 += 1;
                    }
                    if tail_sq == F::new(0.0_f32) {
                        s_e[v_off + k] = alpha;
                        s_tau[v_off + k] = F::new(0.0_f32);
                        s_s[v_off] = F::new(0.0_f32);
                    } else {
                        let alpha_s = alpha * inv_max;
                        let norm = max_abs * F::sqrt(alpha_s * alpha_s + tail_sq);
                        let beta = if alpha >= F::new(0.0_f32) {
                            F::new(0.0_f32) - norm
                        } else {
                            norm
                        };
                        let tau = (beta - alpha) / beta;
                        let inv_denom = F::new(1.0_f32) / (alpha - beta);
                        s_e[v_off + k] = beta;
                        s_tau[v_off + k] = tau;
                        s_s[v_off] = inv_denom;
                    }
                }
            }
            sync_cube();

            if valid && tx > k && tx < n {
                let inv_denom = s_s[v_off];
                let v_val = if tx == k + 1 {
                    F::new(1.0_f32)
                } else if inv_denom != F::new(0.0_f32) {
                    let vi = s_a[a_off + tx + k * ld_s] * inv_denom;
                    s_a[a_off + tx + k * ld_s] = vi;
                    vi
                } else {
                    F::new(0.0_f32)
                };
                s_v[v_off + tx] = v_val;
            }
            sync_cube();

            if valid && tx > k && tx < n {
                let tau = s_tau[v_off + k];
                let mut acc = F::new(0.0_f32);
                if tau != F::new(0.0_f32) {
                    let mut c = k + 1;
                    while c < n {
                        acc = fma(s_a[a_off + tx + c * ld_s], s_v[v_off + c], acc);
                        c += 1;
                    }
                }
                s_w[v_off + tx] = tau * acc;
            }
            sync_cube();

            if valid && tx == 0 {
                let tau = s_tau[v_off + k];
                let mut pv = F::new(0.0_f32);
                if tau != F::new(0.0_f32) {
                    let mut r = k + 1;
                    while r < n {
                        pv = fma(s_w[v_off + r], s_v[v_off + r], pv);
                        r += 1;
                    }
                }
                s_s[v_off + 1] = F::new(-0.5_f32) * tau * pv;
            }
            sync_cube();

            if valid && tx > k && tx < n {
                s_w[v_off + tx] = fma(s_s[v_off + 1], s_v[v_off + tx], s_w[v_off + tx]);
            }
            sync_cube();

            if valid && tx > k && tx < n {
                let tau = s_tau[v_off + k];
                if tau != F::new(0.0_f32) {
                    let vr = s_v[v_off + tx];
                    let wr = s_w[v_off + tx];
                    let mut c = k + 1;
                    while c < n {
                        let cur = s_a[a_off + tx + c * ld_s];
                        s_a[a_off + tx + c * ld_s] =
                            cur - vr * s_w[v_off + c] - wr * s_v[v_off + c];
                        c += 1;
                    }
                }
            }
            sync_cube();
        }

        k += 1;
    }

    // Extract trailing 2x2 tridiagonal entries into (s_d, s_e).
    if valid && tx == 0 {
        s_d[v_off + n - 2] = s_a[a_off + (n - 2) + (n - 2) * ld_s];
        s_e[v_off + n - 2] = s_a[a_off + (n - 1) + (n - 2) * ld_s];
        s_d[v_off + n - 1] = s_a[a_off + (n - 1) + (n - 1) * ld_s];
        s_e[v_off + n - 1] = F::new(0.0_f32);
    }
    sync_cube();

    // -------------------------------------------------------------------------
    // Phase 2: In-place `orgtr` (accumulate Q = H_0 H_1 ... H_{n-3} inside s_a).
    // -------------------------------------------------------------------------
    if comptime!(want_v) {
        if valid && tx == 0 {
            s_a[a_off + (n - 2) + (n - 2) * ld_s] = F::new(1.0_f32);
            s_a[a_off + (n - 1) + (n - 2) * ld_s] = F::new(0.0_f32);
            s_a[a_off + (n - 2) + (n - 1) * ld_s] = F::new(0.0_f32);
            s_a[a_off + (n - 1) + (n - 1) * ld_s] = F::new(1.0_f32);
        }
        sync_cube();

        let n_ref = n - 2;
        let mut step = 0usize;
        while step < n_ref {
            let kb = (n_ref - 1) - step; // n-3 down to 0
            if valid && tx > kb && tx < n {
                s_v[v_off + tx] = if tx == kb + 1 {
                    F::new(1.0_f32)
                } else {
                    s_a[a_off + tx + kb * ld_s]
                };
            }
            sync_cube();

            // w[c] = tau_kb * sum_{r=kb+1..n} v[r] * Q[r, c] for each column c = tx in kb+1..n.
            if valid && tx > kb && tx < n {
                let tau = s_tau[v_off + kb];
                let mut acc = F::new(0.0_f32);
                if tau != F::new(0.0_f32) {
                    let mut r = kb + 1;
                    while r < n {
                        acc = fma(s_v[v_off + r], s_a[a_off + r + tx * ld_s], acc);
                        r += 1;
                    }
                }
                s_w[v_off + tx] = tau * acc;
            }
            sync_cube();

            // Q[r, c] -= v[r] * w[c] for r = tx in kb+1..n, and set row/col kb to e_kb.
            if valid && tx < n {
                if tx > kb {
                    let tau = s_tau[v_off + kb];
                    if tau != F::new(0.0_f32) {
                        let vr = s_v[v_off + tx];
                        let mut c = kb + 1;
                        while c < n {
                            s_a[a_off + tx + c * ld_s] -= vr * s_w[v_off + c];
                            c += 1;
                        }
                    }
                    s_a[a_off + tx + kb * ld_s] = F::new(0.0_f32);
                    s_a[a_off + kb + tx * ld_s] = F::new(0.0_f32);
                } else if tx == kb {
                    s_a[a_off + kb + kb * ld_s] = F::new(1.0_f32);
                }
            }
            sync_cube();

            step += 1;
        }
    }

    // -------------------------------------------------------------------------
    // Phase 3: Row-parallel implicit QL with Wilkinson shifts (`tql2`).
    // -------------------------------------------------------------------------
    let max_iters = comptime!(5 * max_n);
    let mut iter = 0usize;
    while iter < max_iters {
        // 3a. Thread tx == 0 performs one scalar Wilkinson-shifted QL chase on (s_d, s_e),
        // recording the Givens chain (s_c[i], s_s[i]) for i in l_start..m_end.
        if valid && tx == 0 && s_done[slot] == 0u32 {
            let mut l = s_meta[meta_off] as usize;
            let mut l_iters = s_meta[meta_off + 3];
            let mut m = l;
            let mut found = false;

            while l < n {
                m = l;
                while m + 1 < n {
                    let dd = F::abs(s_d[v_off + m]) + F::abs(s_d[v_off + m + 1]);
                    if F::abs(s_e[v_off + m]) <= eps * dd {
                        break;
                    }
                    m += 1;
                }
                if m == l {
                    l += 1;
                    l_iters = 0u32;
                } else if l_iters >= 40u32 {
                    // Stagnation fallback: force split and advance.
                    s_e[v_off + l] = F::new(0.0_f32);
                    l += 1;
                    l_iters = 0u32;
                } else {
                    found = true;
                    break;
                }
            }

            if !found {
                s_done[slot] = 1u32;
                s_meta[meta_off] = n as u32;
                s_meta[meta_off + 1] = 0u32;
                s_meta[meta_off + 2] = 0u32;
                s_meta[meta_off + 3] = 0u32;
            } else {
                l_iters += 1u32;
                let dl = s_d[v_off + l];
                let el = s_e[v_off + l];
                let dl1 = s_d[v_off + l + 1];
                let mut g = (dl1 - dl) / (F::new(2.0_f32) * el);
                let ag = F::abs(g);
                let r_shift = if ag < F::new(1.0e15_f32) {
                    F::sqrt(fma(g, g, F::new(1.0_f32)))
                } else {
                    ag
                };
                let r_signed = if g >= F::new(0.0_f32) {
                    r_shift
                } else {
                    F::new(0.0_f32) - r_shift
                };
                g = s_d[v_off + m] - dl + el / (g + r_signed);

                let mut s = F::new(1.0_f32);
                let mut c = F::new(1.0_f32);
                let mut p = F::new(0.0_f32);
                let mut l_start = l;
                let mut underflow_break = false;

                let mut rev = 0usize;
                let span = m - l;
                while rev < span {
                    let i = (m - 1) - rev;
                    let ei = s_e[v_off + i];
                    let f = s * ei;
                    let b_val = c * ei;
                    let fg2 = fma(f, f, g * g);
                    let r = if fg2 > F::new(1.0e-20_f32) && fg2 < F::new(1.0e20_f32) {
                        F::sqrt(fg2)
                    } else {
                        safe_hypot::<F>(f, g)
                    };
                    let inv_r = if r != F::new(0.0_f32) {
                        F::new(1.0_f32) / r
                    } else {
                        F::new(0.0_f32)
                    };
                    s_e[v_off + i + 1] = r;
                    if r == F::new(0.0_f32) {
                        s_d[v_off + i + 1] -= p;
                        s_e[v_off + m] = F::new(0.0_f32);
                        l_start = i + 1;
                        underflow_break = true;
                        break;
                    }
                    s = f * inv_r;
                    c = g * inv_r;
                    g = s_d[v_off + i + 1] - p;
                    let t = fma(s_d[v_off + i] - g, s, F::new(2.0_f32) * c * b_val);
                    p = s * t;
                    s_d[v_off + i + 1] = g + p;
                    g = fma(c, t, F::new(0.0_f32) - b_val);
                    s_c[v_off + i] = c;
                    s_s[v_off + i] = s;
                    rev += 1;
                }

                if !underflow_break {
                    s_d[v_off + l] -= p;
                    s_e[v_off + l] = g;
                    s_e[v_off + m] = F::new(0.0_f32);
                }

                s_meta[meta_off] = l as u32;
                s_meta[meta_off + 1] = l_start as u32;
                s_meta[meta_off + 2] = m as u32;
                s_meta[meta_off + 3] = l_iters;
            }
        }
        sync_cube();

        // 3b. Early exit when all CTA slots are converged (uniform across CTA on CUDA/HIP).
        if comptime!(allow_early_break) {
            let mut all_done = 1u32;
            #[unroll]
            for sl in 0..mats_per_cta {
                all_done &= s_done[sl];
            }
            if all_done != 0u32 {
                break;
            }
        }

        // 3c. Row-parallel Givens update: each lane tx < n updates row tx of s_a, keeping q_{i+1}
        // in a register across the entire sweep (zero bank conflicts, 2x less SMEM traffic).
        if comptime!(want_v) {
            if valid && tx < n && s_done[slot] == 0u32 {
                let l_start = s_meta[meta_off + 1] as usize;
                let m_end = s_meta[meta_off + 2] as usize;
                if l_start < m_end {
                    let mut q_ip1 = s_a[a_off + tx + m_end * ld_s];
                    let span = m_end - l_start;
                    let mut rev = 0usize;
                    while rev < span {
                        let i = (m_end - 1) - rev;
                        let ci = s_c[v_off + i];
                        let si = s_s[v_off + i];
                        let q_i = s_a[a_off + tx + i * ld_s];
                        s_a[a_off + tx + (i + 1) * ld_s] = si * q_i + ci * q_ip1;
                        q_ip1 = ci * q_i - si * q_ip1;
                        rev += 1;
                    }
                    s_a[a_off + tx + l_start * ld_s] = q_ip1;
                }
            }
            sync_cube();
        }

        iter += 1;
    }

    // -------------------------------------------------------------------------
    // Phase 4: Sort eigenvalues ascending and store coalesced outputs.
    // -------------------------------------------------------------------------
    if valid && tx == 0 {
        let mut i = 0usize;
        while i < n {
            s_perm[v_off + i] = i as u32;
            i += 1;
        }
        let mut i2 = 0usize;
        while i2 < n {
            let mut min_j = i2;
            let p_i2 = s_perm[v_off + i2] as usize;
            let mut min_v = s_d[v_off + p_i2];
            let mut j = i2 + 1;
            while j < n {
                let p_j = s_perm[v_off + j] as usize;
                let vv = s_d[v_off + p_j];
                if vv < min_v {
                    min_v = vv;
                    min_j = j;
                }
                j += 1;
            }
            if min_j != i2 {
                let tmp = s_perm[v_off + i2];
                s_perm[v_off + i2] = s_perm[v_off + min_j];
                s_perm[v_off + min_j] = tmp;
            }
            i2 += 1;
        }
    }
    sync_cube();

    if valid && tx < n {
        let src_idx = s_perm[v_off + tx] as usize;
        w_out[w_base + tx] = s_d[v_off + src_idx];
        if comptime!(want_v) {
            let mut c = 0usize;
            while c < n {
                let src_c = s_perm[v_off + c] as usize;
                v_out[v_base + tx + c * ldv] = s_a[a_off + tx + src_c * ld_s];
                c += 1;
            }
        }
    }
}

/// Strided-batched symmetric eigensolver (`A_b = Q_b diag(λ_b) Q_bᵀ`), computing ascending
/// eigenvalues and optional orthonormal eigenvectors for every symmetric `n × n` matrix in `a`.
///
/// # Algorithm & GPU Dispatch
/// Reads only the triangle specified by `uplo` (mirroring it internally into symmetric storage)
/// and dispatches across three size-tuned execution tiers:
/// - **Tiny matrices (`n <= 4`)**: 1-thread-per-matrix warp-packed cyclic Jacobi eigensolver
///   (`32` independent matrices per CTA, zero barriers, `7` sweeps in `f32`, `10` in `f64`)—ideal
///   for `3×3` stress/strain tensors, covariance ellipsoids, and inertia matrices.
/// - **Small matrices (`5 <= n <= 32`)**: 1-warp-per-CTA in-place Householder tridiagonalization
///   (`sytrd`) + in-place orthogonal accumulation (`orgtr`) + row-parallel implicit QL (`tql2`)
///   completely in shared memory (`4` matrices/warp for `n<=8`, `2` for `n<=16`, `1` for `n<=32`)
///   with WGSL-uniform barriers and in-CTA ascending eigenvalue sorting.
/// - **Larger matrices (`n > 32`)**: falls back to per-matrix [`syevd`] (Householder
///   tridiagonalization + divide-and-conquer / QR) so arbitrary matrix dimensions work seamlessly.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §8.3–§8.5. Johns
///   Hopkins University Press.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the batched eigensolver.
/// - `uplo`: [`Uplo::Lower`] if the symmetric matrices are stored in the lower triangle, or
///   [`Uplo::Upper`] if stored in the upper triangle. The opposite triangle is ignored.
/// - `job`: [`EigJob::ValuesOnly`] to compute only eigenvalues, or [`EigJob::ValuesAndVectors`] to
///   also compute orthonormal eigenvectors `Q_b`.
/// - `a`: Input square symmetric batch of shape `batch_count × n × n` (unmodified).
///
/// # Returns
/// A [`BatchedEigenResult`] containing:
/// - `eigenvalues`: ascending eigenvalues (`λ_0 <= λ_1 <= ... <= λ_{n-1}`) of shape
///   `(batch_count, n, 1)`.
/// - `eigenvectors`: `Some` `(batch_count, n, n)` orthonormal eigenvector batch when
///   `job == EigJob::ValuesAndVectors`, or `None`.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`]: if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::DeviceError`] / [`LibreSparseError::NonConvergence`]: propagated from
///   host readback or per-matrix [`syevd`] in the `n > 32` fallback path.
pub fn syevd_strided_batched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    job: EigJob,
    a: &BatchedDenseMatrix<F>,
) -> Result<BatchedEigenResult<F>> {
    crate::context::require_float_support::<F>(client, "syevd_strided_batched")?;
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
    let eigenvalues = BatchedDenseMatrix::<F>::uninit(client, nb, n, 1);
    let eigenvectors = if want_v {
        Some(BatchedDenseMatrix::<F>::uninit(client, nb, n, n))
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
        Some(BatchedDenseMatrix::<F>::uninit(client, 1, 1, 1))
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
            syevd_batched_tiny_kernel::launch_unchecked::<F>(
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
                InputScalar::new(eps, F::elem_type_native()),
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
        let (max_n, mats_per_cta) = if n <= 8 {
            (8usize, 4usize)
        } else if n <= 16 {
            (16usize, 2usize)
        } else {
            (32usize, 1usize)
        };
        let num_ctas = nb.div_ceil(mats_per_cta);
        let (cc, gx) = grid_2d(num_ctas);
        let allow_early_break = crate::context::is_cuda_or_hip(client);
        let (p_ok, p_warps) = crate::blas1::plane_reduce_params(client);
        let use_plane = p_ok && p_warps == 8;
        let ql_eps = if is_f32 {
            F::new(f32::EPSILON)
        } else {
            F::new(f64::EPSILON as f32)
        };
        unsafe {
            syevd_batched_smem_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_2d(max_n as u32, mats_per_cta as u32),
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
                InputScalar::new(ql_eps, F::elem_type_native()),
                max_n,
                mats_per_cta,
                is_lower,
                want_v,
                allow_early_break,
                use_plane,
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
        Some(BatchedDenseMatrix::from_col_major(
            client, nb, n, n, &all_v,
        )?)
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

/// Device-resident output of [`gesvd_strided_batched`] representing the batched singular value
/// decomposition `A_b = U_b diag(σ_b) V_bᵀ` for `b` in `0..batch_count`.
///
/// # Common Uses
/// Keeps all singular values and economy singular vector matrices packed as
/// [`BatchedDenseMatrix`] buffers on the GPU so downstream batched operations—such as `3×3` FEM
/// hyperelasticity / polar decomposition (`R = U Vᵀ`), batched Procrustes / ICP point-cloud
/// alignment, robotics kinematics, computer-vision essential/homography matrix decomposition, and
/// batched PCA—can consume `u`, `s`, and `vt` directly without host round-trips.
pub struct BatchedSvdResult<F: Float> {
    /// Optional left singular vectors `U_b` with orthonormal columns, stored as a
    /// `(batch_count, m, k)` [`BatchedDenseMatrix`] (`k = min(m, n)`) when [`SvdJob::Thin`] is
    /// requested, or `None` for [`SvdJob::ValuesOnly`].
    pub u: Option<BatchedDenseMatrix<F>>,
    /// Descending non-negative singular values (`σ_0 >= σ_1 >= ... >= σ_{k-1} >= 0`) for each
    /// batch matrix, stored as a `(batch_count, k, 1)` [`BatchedDenseMatrix`] (`k = min(m, n)`).
    pub s: BatchedDenseMatrix<F>,
    /// Optional transposed right singular vectors `V_bᵀ` with orthonormal rows, stored as a
    /// `(batch_count, k, n)` [`BatchedDenseMatrix`] (`k = min(m, n)`) when [`SvdJob::Thin`] is
    /// requested, or `None` for [`SvdJob::ValuesOnly`].
    pub vt: Option<BatchedDenseMatrix<F>>,
}

/// 1-thread-per-matrix one-sided Hestenes Jacobi SVD for tiny matrices (`m >= n`, `m <= 4`,
/// e.g. `3x3` FEM deformation gradients / polar decomposition and `4x4` transforms).
/// 32 independent matrices per CTA, zero barriers, `<= 8 KB` SMEM even in `f64`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gesvd_batched_tiny_kernel<F: Float + CubeElement>(
    a_in: &[F],
    u_out: &mut [F],
    s_out: &mut [F],
    vt_out: &mut [F],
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
    eps: InputScalar,
    #[comptime] want_u: bool,
    #[comptime] u_all: bool,
    #[comptime] want_vt: bool,
    #[comptime] transposed_input: bool,
    #[comptime] sweeps: usize,
) {
    let eps = eps.get::<F>();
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
    let mut s_u = Shared::<[F]>::new_slice(512usize);
    let mut s_v = Shared::<[F]>::new_slice(512usize);
    let mut s_sig = Shared::<[F]>::new_slice(128usize); // 32 * 4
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
            s_v[off + rv + c * n] = if rv == c {
                F::new(1.0_f32)
            } else {
                F::new(0.0_f32)
            };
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
                let mut g_pp = F::new(0.0_f32);
                let mut g_qq = F::new(0.0_f32);
                let mut g_pq = F::new(0.0_f32);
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
                if sn != F::new(0.0_f32) {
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
        let mut nsq = F::new(0.0_f32);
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
                needs_complete = s_sig[soff + col] <= eps * (s_sig[soff] + F::new(1.0e-30_f32));
            }
            if !needs_complete {
                let inv = F::new(1.0_f32) / s_sig[soff + col];
                let mut r = 0usize;
                while r < m {
                    s_u[off + r + col * m] = s_u[off + r + col * m] * inv;
                    r += 1;
                }
            } else {
                // Find canonical basis vector e_e0 with largest orthogonal projection against 0..col.
                let mut best_norm = F::new(-1.0_f32);
                let mut best_e = 0usize;
                let mut e0 = 0usize;
                while e0 < m {
                    let mut proj_sq = F::new(0.0_f32);
                    let mut prev = 0usize;
                    while prev < col {
                        let c_val = s_u[off + e0 + prev * m];
                        proj_sq += c_val * c_val;
                        prev += 1;
                    }
                    let rem = F::new(1.0_f32) - proj_sq;
                    if rem > best_norm {
                        best_norm = rem;
                        best_e = e0;
                    }
                    e0 += 1;
                }
                let mut r = 0usize;
                while r < m {
                    s_u[off + r + col * m] = if r == best_e {
                        F::new(1.0_f32)
                    } else {
                        F::new(0.0_f32)
                    };
                    r += 1;
                }
                // Two CGS2 passes against columns 0..col.
                #[unroll]
                for _pass in 0..2usize {
                    let mut prev = 0usize;
                    while prev < col {
                        let mut dot = F::new(0.0_f32);
                        let mut rr = 0usize;
                        while rr < m {
                            dot += s_u[off + rr + prev * m] * s_u[off + rr + col * m];
                            rr += 1;
                        }
                        let mut rr2 = 0usize;
                        while rr2 < m {
                            let up = s_u[off + rr2 + prev * m];
                            s_u[off + rr2 + col * m] -= dot * up;
                            rr2 += 1;
                        }
                        prev += 1;
                    }
                }
                let mut nsq = F::new(0.0_f32);
                let mut rr = 0usize;
                while rr < m {
                    let val = s_u[off + rr + col * m];
                    nsq += val * val;
                    rr += 1;
                }
                let inv = if nsq > F::new(0.0_f32) {
                    F::new(1.0_f32) / F::sqrt(nsq)
                } else {
                    F::new(0.0_f32)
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
    a_in: &[F],
    u_out: &mut [F],
    s_out: &mut [F],
    vt_out: &mut [F],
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
    eps: InputScalar,
    #[comptime] max_dim: usize,
    #[comptime] kt_dim: usize,
    #[comptime] num_pairs: usize,
    #[comptime] want_u: bool,
    #[comptime] u_all: bool,
    #[comptime] want_vt: bool,
    #[comptime] transposed_input: bool,
    #[comptime] sweeps: usize,
) {
    let eps = eps.get::<F>();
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
    let mut s_u = Shared::<[F]>::new_slice(s_u_len);
    let mut s_v = Shared::<[F]>::new_slice(s_v_len);
    let mut s_gpp = Shared::<[F]>::new_slice(total_threads);
    let mut s_gqq = Shared::<[F]>::new_slice(total_threads);
    let mut s_gpq = Shared::<[F]>::new_slice(total_threads);
    let mut s_c = Shared::<[F]>::new_slice(num_pairs);
    let mut s_s = Shared::<[F]>::new_slice(num_pairs);
    let mut s_sig = Shared::<[F]>::new_slice(max_dim);
    let mut s_perm = Shared::<[u32]>::new_slice(max_dim);
    let mut s_rot_any = Shared::<[u32]>::new_slice(num_pairs);
    let mut s_done = Shared::<[u32]>::new_slice(2usize);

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
                s_v[r + c * ld_s] = if r == c {
                    F::new(1.0_f32)
                } else {
                    F::new(0.0_f32)
                };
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
            let mut g_pp = F::new(0.0_f32);
            let mut g_qq = F::new(0.0_f32);
            let mut g_pq = F::new(0.0_f32);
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
                    let mut sum_pp = F::new(0.0_f32);
                    let mut sum_qq = F::new(0.0_f32);
                    let mut sum_pq = F::new(0.0_f32);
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
                    if sn != F::new(0.0_f32) {
                        s_rot_any[pair] = 1u32;
                    }
                } else {
                    s_c[pair] = F::new(1.0_f32);
                    s_s[pair] = F::new(0.0_f32);
                }
            }
            sync_cube();

            // 3. Apply right rotations to columns `(p, q)` of `s_u` and `s_v` in parallel across `(pair, kt)`.
            if valid && s_done[0] == 0u32 && n > 1 && pair < half && q < n {
                let cs = s_c[pair];
                let sn = s_s[pair];
                if sn != F::new(0.0_f32) {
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
            let mut any = 0u32;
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
        let mut nsq = F::new(0.0_f32);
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
        F::new(0.0_f32)
    };
    let tol = eps * (s_max + F::new(1.0e-30_f32));

    if valid && comptime!(want_u) && tid < n {
        let sg = s_sig[tid];
        if sg > tol {
            let inv = F::new(1.0_f32) / sg;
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
                let mut best_rem = F::new(-1.0_f32);
                let mut best_e = 0usize;
                let mut e0 = 0usize;
                while e0 < m {
                    let mut psq = F::new(0.0_f32);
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
                    let rem = F::new(1.0_f32) - psq;
                    if rem > best_rem {
                        best_rem = rem;
                        best_e = e0;
                    }
                    e0 += 1;
                }
                let mut r = 0usize;
                while r < m {
                    let v0 = if r == best_e {
                        F::new(1.0_f32)
                    } else {
                        F::new(0.0_f32)
                    };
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
                        let mut dot = F::new(0.0_f32);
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
                let mut nsq = F::new(0.0_f32);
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
                let inv = if nsq > F::new(0.0_f32) {
                    F::new(1.0_f32) / F::sqrt(nsq)
                } else {
                    F::new(0.0_f32)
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

/// Strided-batched singular value decomposition (`A_b = U_b diag(σ_b) V_bᵀ`), computing
/// descending non-negative singular values and optional economy (thin) left (`U_b`) and
/// transposed right (`V_bᵀ`) singular vectors for every `m × n` matrix in `a`.
///
/// # Algorithm & GPU Dispatch
/// When `m < n`, internally transposes the computation onto `A_bᵀ` and swaps the resulting
/// singular vector factors so both tall (`m >= n`) and wide (`m < n`) batches are supported
/// uniformly. Three size-tuned execution tiers are dispatched automatically:
/// - **Tiny matrices (`m <= 4 && n <= 4`)**: 1-thread-per-matrix one-sided Hestenes Jacobi SVD
///   packing 32 independent matrices per CTA with zero barriers (`8` sweeps in `f32`, `12` in
///   `f64`)—ideal for `3×3` FEM deformation gradients / polar decomposition, `3×3` essential/
///   homography estimation, and `4×4` rigid transforms.
/// - **Small matrices (`m <= 32 && n <= 32`)**: 1-CTA-per-matrix 2D parallel Brent–Luk
///   round-robin one-sided Jacobi SVD entirely in shared memory (`10` sweeps in `f32`, `14` in
///   `f64`) with WGSL-uniform barriers.
/// - **Larger matrices (`max(m, n) > 32`)**: falls back to per-matrix [`gesvd`] so arbitrary
///   matrix dimensions are supported seamlessly.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §8.6. Johns Hopkins
///   University Press.
/// - Brent, R. P., & Luk, F. T. (1985). *The Solution of Singular-Value and Symmetric Eigenvalue
///   Problems on Multiprocessor Arrays*. SIAM J. Sci. Stat. Comput., 6(1), 69–84.
/// - Dongarra, J., et al. (2017). *The Design and Performance of Batched BLAS on Modern
///   High-Performance Computing Systems*. Procedia Computer Science, 108, 495–504.
/// - Haidar, A., Dong, T., Luszczek, P., Tomov, S., & Dongarra, J. (2015). *Batched Matrix
///   Computations on Hardware Accelerators Based on GPUs*. Int. J. High Perform. Comput. Appl.,
///   29(2), 193–208.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing the batched SVD kernels.
/// - `job`: [`SvdJob::ValuesOnly`] to compute only singular values `s`, or [`SvdJob::Thin`] to
///   also compute economy left (`m × k`) and transposed right (`k × n`) singular vectors, where
///   `k = min(m, n)`.
/// - `a`: Input strided batch of shape `batch_count × m × n` (unmodified).
///
/// # Returns
/// A [`BatchedSvdResult`] containing:
/// - `s`: descending singular values (`σ_0 >= σ_1 >= ... >= σ_{k-1} >= 0`) of shape
///   `(batch_count, k, 1)`.
/// - `u`: `Some` `(batch_count, m, k)` left singular vectors when `job == SvdJob::Thin`, or `None`.
/// - `vt`: `Some` `(batch_count, k, n)` transposed right singular vectors when `job == SvdJob::Thin`,
///   or `None`.
///
/// # Errors
/// - [`LibreSparseError::DeviceError`] / [`LibreSparseError::NonConvergence`]: propagated from
///   host readback or per-matrix [`gesvd`] in the `max(m, n) > 32` fallback path.
pub fn gesvd_strided_batched<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    job: SvdJob,
    a: &BatchedDenseMatrix<F>,
) -> Result<BatchedSvdResult<F>> {
    crate::context::require_float_support::<F>(client, "gesvd_strided_batched")?;
    let nb = a.batch_count();
    let m_orig = a.nrows();
    let n_orig = a.ncols();
    let k = m_orig.min(n_orig);

    let want_vecs = job == SvdJob::Thin;
    let u_cols = if want_vecs { k } else { 0 };
    let vt_rows = if want_vecs { k } else { 0 };

    let s = BatchedDenseMatrix::<F>::uninit(client, nb, k, 1);
    let u = if want_vecs {
        Some(BatchedDenseMatrix::<F>::uninit(client, nb, m_orig, u_cols))
    } else {
        None
    };
    let vt = if want_vecs {
        Some(BatchedDenseMatrix::<F>::uninit(client, nb, vt_rows, n_orig))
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
        Some(BatchedDenseMatrix::<F>::uninit(client, 1, 1, 1))
    } else {
        None
    };
    let dummy_vt = if vt.is_none() {
        Some(BatchedDenseMatrix::<F>::uninit(client, 1, 1, 1))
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
            gesvd_batched_tiny_kernel::launch_unchecked::<F>(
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
                InputScalar::new(eps, F::elem_type_native()),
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
            gesvd_batched_smem_kernel::launch_unchecked::<F>(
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
                InputScalar::new(eps, F::elem_type_native()),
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
