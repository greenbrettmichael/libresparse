//! Distributed Sparse BLAS, Domain-Decomposition Preconditioners, and Krylov Solvers
//! (`cuSPARSE Mg` parity).
//!
//! This module provides 1D contiguous row-partitioned linear algebra across `P` GPUs or MPI ranks
//! using the [`Communicator`] abstraction:
//!
//! - **Partitioning & Distributed Containers**: [`RowPartition`] maps global row/column indices
//!   `0..N` onto ranks `P = {0, …, n_ranks - 1}`. [`DistributedVec`] and
//!   [`DistributedDenseMatrix`] store each rank's contiguous slice on GPU, while
//!   [`DistributedCsrMatrix`] splits each rank's local rows into an on-rank diagonal block
//!   `A_diag` and an off-rank block `A_off` paired with a precomputed [`HaloExchangePlan`].
//! - **Communication-Hiding Halo Exchange**: During [`dist_csr_spmv`], outgoing ghost entries are
//!   gathered on GPU, local `A_diag x_local` executes asynchronously on the GPU while peer ghost
//!   values are exchanged over CUDA NVLink/PCIe P2P (`cuMemcpyPeerAsync`) or host-staged
//!   `Alltoallv`, and `A_off x_halo` is accumulated into `y_local` once remote data arrives.
//! - **Distributed BLAS-1 & SpMM**: [`dist_dot`], [`dist_nrm2`], [`dist_axpy`], [`dist_scal`],
//!   and [`dist_csr_spmm`].
//! - **Distributed Preconditioners**: [`DistIdentityPreconditioner`], [`DistJacobiPreconditioner`],
//!   communication-free [`DistBlockJacobiPreconditioner`] (with local GPU `IC(0)`, `ILU(0)`,
//!   exact Cholesky, or exact LU via [`BlockJacobiLocalSolver`]), and 1-layer overlapping
//!   Restricted Additive Schwarz ([`DistRasPreconditioner`]).
//! - **Distributed Krylov Solvers**: [`dist_pcg_solve`] (SPD systems), [`dist_gmres_solve`]
//!   (restarted right-preconditioned `GMRES(m)` with batched single-collective CGS2
//!   orthogonalization), and [`dist_bicgstab_solve`] (general non-symmetric systems).
//!
//! # References
//!
//! - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 11: Parallel
//!   Implementations).
//! - S. Balay et al., *PETSc/TAO Users Manual*, Argonne National Laboratory, 2024 (parallel
//!   `MPIAIJ` split-diagonal/off-diagonal storage and halo scatter).
//! - M. A. Heroux et al., "An overview of the Trilinos project," *ACM Trans. Math. Softw.*,
//!   31(3):397–423, 2005 (Tpetra `Map` / `Import` halo communication model).
//! - X.-C. Cai and M. Sarkis, "A restricted additive Schwarz preconditioner for general sparse
//!   linear systems," *SIAM J. Sci. Comput.*, 21(2):792–797, 1999.

#[cfg(feature = "cuda")]
use core::any::{Any, TypeId};
use core::mem::size_of;
use std::sync::Mutex;

use cubecl::prelude::*;

use crate::blas1::{axpy, dot, scal};
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::distributed::comm::{Communicator, allreduce_scalar_f64};
use crate::error::{LibreSparseError, Result};
use crate::krylov::GmresConfig;
use crate::ordering::Ordering;
use crate::pcg::{IterativeConfig, JacobiPreconditioner, SolveReport};
use crate::precond::{Ic0Preconditioner, Ilu0Preconditioner};
use crate::sparse_cholesky::SparseCholesky;
use crate::sparse_lu::SparseLu;
use crate::spmm::csr_spmm;
use crate::spmv::csr_spmv;
use crate::traits::Preconditioner;
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

#[inline]
fn f_from_f64<F: num_traits::Float>(v: f64) -> F {
    F::from(v).unwrap_or_else(F::zero)
}

// ============================================================================
// GPU Pack / Unpack Kernels
// ============================================================================

#[cube(launch_unchecked)]
fn gather_pack_vec_kernel<F: Float>(
    x: &Array<F>,
    indices: &Array<u32>,
    out: &mut Array<F>,
    count: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = count as usize;
    while i < limit {
        let idx = indices[i] as usize;
        out[i] = x[idx];
        i += stride;
    }
}

/// Pack selected rows of a column-major `DenseMatrix` (`x_nrows x ncols`) into a row-major
/// contiguous buffer (`count x ncols`) so each destination rank's slice is contiguous in memory.
#[cube(launch_unchecked)]
fn gather_pack_dense_rm_kernel<F: Float>(
    x: &Array<F>,
    indices: &Array<u32>,
    out: &mut Array<F>,
    count: u32,
    x_nrows: u32,
    ncols: u32,
) {
    let mut gid = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = (count as usize) * (ncols as usize);
    let k = ncols as usize;
    let ld = x_nrows as usize;
    while gid < total {
        let row_pos = gid / k;
        let col = gid % k;
        let src_row = indices[row_pos] as usize;
        out[gid] = x[src_row + col * ld];
        gid += stride;
    }
}

/// Unpack a row-major buffer (`nrows x ncols`) into a column-major `DenseMatrix` (`nrows x ncols`).
#[cube(launch_unchecked)]
fn unpack_rm_to_cm_kernel<F: Float>(
    src_rm: &Array<F>,
    dst_cm: &mut Array<F>,
    nrows: u32,
    ncols: u32,
) {
    let mut gid = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = (nrows as usize) * (ncols as usize);
    let m = nrows as usize;
    let k = ncols as usize;
    while gid < total {
        let r = gid / k;
        let c = gid % k;
        dst_cm[r + c * m] = src_rm[gid];
        gid += stride;
    }
}

/// Concatenate `[local (n_local); halo (n_halo)]` into `ext (n_local + n_halo)`.
#[cube(launch_unchecked)]
fn concat_two_vecs_kernel<F: Float>(
    a: &Array<F>,
    b: &Array<F>,
    out: &mut Array<F>,
    n_a: u32,
    n_b: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let na = n_a as usize;
    let total = na + (n_b as usize);
    while i < total {
        if i < na {
            out[i] = a[i];
        } else {
            out[i] = b[i - na];
        }
        i += stride;
    }
}

/// Copy the first `n` elements of `src` into `dst`.
#[cube(launch_unchecked)]
fn copy_prefix_kernel<F: Float>(src: &Array<F>, dst: &mut Array<F>, n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        dst[i] = src[i];
        i += stride;
    }
}

// ============================================================================
// Byte Cast Helpers for Typed Slices (f32 / f64 / usize / i32)
// ============================================================================

#[inline]
fn as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    unsafe {
        core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), core::mem::size_of_val(slice))
    }
}

#[inline]
fn as_bytes_mut<T: Copy>(slice: &mut [T]) -> &mut [u8] {
    unsafe {
        core::slice::from_raw_parts_mut(
            slice.as_mut_ptr().cast::<u8>(),
            core::mem::size_of_val(slice),
        )
    }
}

/// Exchange `send_buf` (`DeviceVec<R, F>`) -> `recv_buf` (`DeviceVec<R, F>`) across `comm`.
///
/// Uses zero-host-copy CUDA NVLink / PCIe P2P (`cuMemcpyPeer`) whenever `R == CudaRuntime` and
/// `comm.cuda_p2p_enabled()`, transparently falling back to host-staged `alltoallv_bytes` otherwise.
#[allow(clippy::too_many_arguments)]
fn device_alltoallv_vec<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    comm: &dyn Communicator,
    send_buf: &DeviceVec<R, F>,
    send_counts: &[usize],
    send_displs: &[usize],
    recv_buf: &mut DeviceVec<R, F>,
    recv_counts: &[usize],
    recv_displs: &[usize],
) -> Result<()> {
    let elem_bytes = size_of::<F>();
    let send_bytes: Vec<usize> = send_counts.iter().map(|&c| c * elem_bytes).collect();
    let send_displs_bytes: Vec<usize> = send_displs.iter().map(|&d| d * elem_bytes).collect();
    let recv_bytes: Vec<usize> = recv_counts.iter().map(|&c| c * elem_bytes).collect();
    let recv_displs_bytes: Vec<usize> = recv_displs.iter().map(|&d| d * elem_bytes).collect();

    #[cfg(feature = "cuda")]
    if TypeId::of::<R>() == TypeId::of::<cubecl::cuda::CudaRuntime>() && comm.cuda_p2p_enabled() {
        let cuda_client = (client as &dyn Any)
            .downcast_ref::<ComputeClient<cubecl::cuda::CudaRuntime>>()
            .unwrap();
        let cuda_send = (send_buf as &dyn Any)
            .downcast_ref::<DeviceVec<cubecl::cuda::CudaRuntime, F>>()
            .unwrap();
        let cuda_recv = (&*recv_buf as &dyn Any)
            .downcast_ref::<DeviceVec<cubecl::cuda::CudaRuntime, F>>()
            .unwrap();
        // Single GPU sync makes packed send_buf visible to peer GPUs before exchanging pointers.
        if !send_buf.is_empty() || !recv_buf.is_empty() {
            crate::sync_device(cuda_client)?;
        }
        let _send_guard = if send_buf.is_empty() {
            None
        } else {
            Some(crate::gpu_interop::vec_as_cuda_view_unsynced(
                cuda_client,
                cuda_send,
            )?)
        };
        let _recv_guard = if recv_buf.is_empty() {
            None
        } else {
            Some(crate::gpu_interop::vec_as_cuda_view_unsynced(
                cuda_client,
                cuda_recv,
            )?)
        };
        let send_ptr = _send_guard.as_ref().map_or(0u64, |v| v.cu_device_ptr());
        let recv_ptr = _recv_guard.as_ref().map_or(0u64, |v| v.cu_device_ptr());
        if comm.try_cuda_p2p_alltoallv(
            send_ptr,
            &send_bytes,
            &send_displs_bytes,
            recv_ptr,
            &recv_bytes,
            &recv_displs_bytes,
        )? {
            return Ok(());
        }
    }

    let host_send = if send_buf.is_empty() {
        Vec::new()
    } else {
        send_buf.to_vec(client)?
    };
    let total_recv: usize = recv_counts.iter().sum();
    let mut host_recv = vec![F::zero(); total_recv];
    comm.alltoallv_bytes(
        as_bytes(&host_send),
        &send_bytes,
        &send_displs_bytes,
        as_bytes_mut(&mut host_recv),
        &recv_bytes,
        &recv_displs_bytes,
    )?;
    if !host_recv.is_empty() {
        *recv_buf = DeviceVec::from_slice(client, &host_recv);
    }
    Ok(())
}

// ============================================================================
// RowPartition (1D Contiguous Row Ownership Map)
// ============================================================================

/// Contiguous 1D row (or column) ownership descriptor partitioning a global index space `0..N`
/// across `P = {0, …, n_ranks - 1}` ranks.
///
/// Commonly used together with [`HaloExchangePlan`] in PETSc- / Tpetra-style distributed PDE
/// and graph iterative solvers to define how rows of [`DistributedCsrMatrix`],
/// [`DistributedVec`], and [`DistributedDenseMatrix`] are distributed across GPUs or MPI ranks.
/// Rank `p` owns the contiguous half-open range `[row_starts[p], row_starts[p + 1])`.
///
/// Two distributed objects are compatible for communication-free local operations (`dist_axpy`,
/// `dist_dot`, `copy_from`) when their [`RowPartition`] descriptors compare equal (`==`).
///
/// # References
///
/// - S. Balay et al., *PETSc/TAO Users Manual*, Argonne National Laboratory, 2024.
/// - M. A. Heroux et al., "An overview of the Trilinos project," *ACM Trans. Math. Softw.*,
///   31(3):397–423, 2005 (Tpetra contiguous `Map`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowPartition {
    row_starts: Vec<usize>,
    rank: usize,
}

impl RowPartition {
    /// Construct a balanced contiguous 1D block partition of `global_nrows` rows across `size`
    /// ranks.
    ///
    /// Ranks `0 .. (global_nrows % size)` receive `⌊global_nrows / size⌋ + 1` rows and the
    /// remaining ranks receive `⌊global_nrows / size⌋` rows, ensuring a load imbalance of at most
    /// one row across all GPUs.
    ///
    /// # Parameters
    ///
    /// - `global_nrows`: Total global dimension `N`.
    /// - `rank`: Calling worker's zero-based rank index in `0..size`.
    /// - `size`: Total number of ranks `P ≥ 1`.
    ///
    /// # Returns
    ///
    /// A [`RowPartition`] describing the balanced 1D ownership map for `rank`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `size == 0` or `rank >= size`.
    pub fn uniform(global_nrows: usize, rank: usize, size: usize) -> Result<Self> {
        if size == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "RowPartition::uniform: size must be >= 1".into(),
            ));
        }
        if rank >= size {
            return Err(LibreSparseError::InvalidConfig(format!(
                "RowPartition::uniform: rank {rank} >= size {size}"
            )));
        }
        let base = global_nrows / size;
        let rem = global_nrows % size;
        let mut row_starts = Vec::with_capacity(size + 1);
        let mut acc = 0usize;
        row_starts.push(0);
        for r in 0..size {
            acc += base + usize::from(r < rem);
            row_starts.push(acc);
        }
        Ok(Self { row_starts, rank })
    }

    /// Construct a contiguous 1D partition from explicit per-rank row counts.
    ///
    /// Commonly used for heterogeneous multi-GPU setups (e.g., discrete + integrated GPU) or
    /// weighted mesh partitions where different ranks own different numbers of rows.
    ///
    /// # Parameters
    ///
    /// - `counts`: Non-empty slice of length `P` where `counts[r]` is the number of rows owned by
    ///   rank `r`.
    /// - `rank`: Calling worker's zero-based rank index in `0..counts.len()`.
    ///
    /// # Returns
    ///
    /// A [`RowPartition`] whose prefix sums match `counts`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `counts` is empty or `rank >= counts.len()`.
    pub fn from_row_counts(counts: &[usize], rank: usize) -> Result<Self> {
        if counts.is_empty() {
            return Err(LibreSparseError::InvalidConfig(
                "RowPartition::from_row_counts: counts must be non-empty".into(),
            ));
        }
        if rank >= counts.len() {
            return Err(LibreSparseError::InvalidConfig(format!(
                "RowPartition::from_row_counts: rank {rank} >= size {}",
                counts.len()
            )));
        }
        let mut row_starts = Vec::with_capacity(counts.len() + 1);
        let mut acc = 0usize;
        row_starts.push(0);
        for &c in counts {
            acc += c;
            row_starts.push(acc);
        }
        Ok(Self { row_starts, rank })
    }

    /// Construct a contiguous 1D partition directly from a monotonic prefix-sum offset array
    /// `row_starts` of length `P + 1`.
    ///
    /// # Parameters
    ///
    /// - `row_starts`: Non-decreasing prefix offsets of length `P + 1` with `row_starts[0] == 0`
    ///   and `row_starts[P] == N`. Rank `r` owns `row_starts[r]..row_starts[r + 1]`.
    /// - `rank`: Calling worker's zero-based rank index in `0..P`.
    ///
    /// # Returns
    ///
    /// A validated [`RowPartition`] for `rank`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `row_starts.len() < 2`, `row_starts[0] != 0`,
    ///   `row_starts` is not non-decreasing, or `rank >= row_starts.len() - 1`.
    pub fn from_row_starts(row_starts: Vec<usize>, rank: usize) -> Result<Self> {
        if row_starts.len() < 2 || row_starts[0] != 0 {
            return Err(LibreSparseError::InvalidConfig(
                "RowPartition::from_row_starts: must start at 0 with len >= 2".into(),
            ));
        }
        for w in row_starts.windows(2) {
            if w[0] > w[1] {
                return Err(LibreSparseError::InvalidConfig(
                    "RowPartition::from_row_starts: must be non-decreasing".into(),
                ));
            }
        }
        let size = row_starts.len() - 1;
        if rank >= size {
            return Err(LibreSparseError::InvalidConfig(format!(
                "RowPartition::from_row_starts: rank {rank} >= size {size}"
            )));
        }
        Ok(Self { row_starts, rank })
    }

    /// Return the zero-based rank index `p ∈ {0, …, P - 1}` associated with this partition view.
    ///
    /// # Returns
    ///
    /// Calling rank index.
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Return the total number of ranks `P ≥ 1` in this partition.
    ///
    /// # Returns
    ///
    /// Partition rank count `P`.
    #[inline]
    pub fn size(&self) -> usize {
        self.row_starts.len() - 1
    }

    /// Return the total global number of rows `N` summed across all ranks.
    ///
    /// # Returns
    ///
    /// Global dimension `N = row_starts[P]`.
    #[inline]
    pub fn global_nrows(&self) -> usize {
        *self.row_starts.last().unwrap_or(&0)
    }

    /// Return the inclusive global start index of the calling rank's owned rows.
    ///
    /// # Returns
    ///
    /// `row_starts[self.rank()]`.
    #[inline]
    pub fn row_start(&self) -> usize {
        self.row_starts[self.rank]
    }

    /// Return the exclusive global end index of the calling rank's owned rows.
    ///
    /// # Returns
    ///
    /// `row_starts[self.rank() + 1]`.
    #[inline]
    pub fn row_end(&self) -> usize {
        self.row_starts[self.rank + 1]
    }

    /// Return the number of rows owned locally by the calling rank (`row_end() - row_start()`).
    ///
    /// # Returns
    ///
    /// Local row count `n_local`.
    #[inline]
    pub fn local_nrows(&self) -> usize {
        self.row_end() - self.row_start()
    }

    /// Return the half-open global row range `row_start()..row_end()` owned by the calling rank.
    ///
    /// # Returns
    ///
    /// `Range<usize>` covering this rank's owned global indices.
    #[inline]
    pub fn row_range(&self) -> core::ops::Range<usize> {
        self.row_start()..self.row_end()
    }

    /// Return the full prefix-sum offset slice of length `P + 1`.
    ///
    /// # Returns
    ///
    /// Slice `&[usize]` where rank `r` owns `row_starts[r]..row_starts[r + 1]`.
    #[inline]
    pub fn row_starts(&self) -> &[usize] {
        &self.row_starts
    }

    /// Return the number of rows owned by rank `r`.
    ///
    /// # Parameters
    ///
    /// - `r`: Target rank index in `0..self.size()`.
    ///
    /// # Returns
    ///
    /// Row count `row_starts[r + 1] - row_starts[r]` for rank `r`.
    #[inline]
    pub fn rank_row_count(&self, r: usize) -> usize {
        self.row_starts[r + 1] - self.row_starts[r]
    }

    /// Locate the owning rank `p` for a global row index `global_row < global_nrows()` in
    /// `O(log P)` time via binary search (`partition_point`).
    ///
    /// # Parameters
    ///
    /// - `global_row`: Zero-based global row or column index in `0..self.global_nrows()`.
    ///
    /// # Returns
    ///
    /// Owning rank index `p ∈ {0, …, P - 1}` such that
    /// `row_starts[p] ≤ global_row < row_starts[p + 1]`.
    #[inline]
    pub fn owner_of(&self, global_row: usize) -> usize {
        let pos = self.row_starts.partition_point(|&s| s <= global_row);
        pos.saturating_sub(1).min(self.size() - 1)
    }
}

// ============================================================================
// DistributedVec<R, F> & DistributedDenseMatrix<R, F>
// ============================================================================

/// 1D contiguous row-partitioned GPU vector distributed across `P` GPUs or MPI ranks.
///
/// Commonly used as the right-hand side `b`, iterate `x`, residual `r`, and Krylov basis vectors
/// in [`dist_pcg_solve`], [`dist_gmres_solve`], [`dist_bicgstab_solve`], and [`dist_csr_spmv`].
/// Each rank stores only its owned subvector `x[row_start..row_end]` in GPU memory as a
/// [`DeviceVec`] paired with its [`RowPartition`] metadata.
pub struct DistributedVec<R: Runtime, F: Float> {
    local: DeviceVec<R, F>,
    partition: RowPartition,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedVec<R, F> {
    /// Extract and upload the calling rank's local slice from a full global host vector.
    ///
    /// Slices `global[partition.row_range()]` and transfers only those `local_nrows` entries to
    /// the calling rank's GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `partition`: [`RowPartition`] defining global dimension and this rank's owned slice.
    /// - `global`: Complete host vector of length `partition.global_nrows()`.
    ///
    /// # Returns
    ///
    /// A [`DistributedVec`] storing this rank's portion of `global` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `global.len() != partition.global_nrows()`.
    pub fn from_global_host(
        client: &ComputeClient<R>,
        partition: RowPartition,
        global: &[F],
    ) -> Result<Self> {
        if global.len() != partition.global_nrows() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedVec::from_global_host",
                expected: partition.global_nrows(),
                actual: global.len(),
            });
        }
        let slice = &global[partition.row_range()];
        let local = if slice.is_empty() {
            DeviceVec::zeros(client, 0)
        } else {
            DeviceVec::from_slice(client, slice)
        };
        Ok(Self { local, partition })
    }

    /// Upload a rank's already-partitioned local host slice to GPU memory.
    ///
    /// Preferred for large-scale multi-node MPI runs where no single rank holds the full global
    /// vector in host RAM.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `partition`: [`RowPartition`] for this rank.
    /// - `local_data`: Host slice of length `partition.local_nrows()` containing this rank's
    ///   owned entries.
    ///
    /// # Returns
    ///
    /// A [`DistributedVec`] holding `local_data` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `local_data.len() != partition.local_nrows()`.
    pub fn from_local_host(
        client: &ComputeClient<R>,
        partition: RowPartition,
        local_data: &[F],
    ) -> Result<Self> {
        if local_data.len() != partition.local_nrows() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedVec::from_local_host",
                expected: partition.local_nrows(),
                actual: local_data.len(),
            });
        }
        let local = if local_data.is_empty() {
            DeviceVec::zeros(client, 0)
        } else {
            DeviceVec::from_slice(client, local_data)
        };
        Ok(Self { local, partition })
    }

    /// Wrap an existing GPU-resident [`DeviceVec`] with its [`RowPartition`] without copying.
    ///
    /// # Parameters
    ///
    /// - `partition`: [`RowPartition`] describing global ownership for this rank.
    /// - `local`: Device vector of length `partition.local_nrows()`.
    ///
    /// # Returns
    ///
    /// A [`DistributedVec`] taking ownership of `local`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `local.len() != partition.local_nrows()`.
    pub fn from_local_device(partition: RowPartition, local: DeviceVec<R, F>) -> Result<Self> {
        if local.len() != partition.local_nrows() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedVec::from_local_device",
                expected: partition.local_nrows(),
                actual: local.len(),
            });
        }
        Ok(Self { local, partition })
    }

    /// Allocate a zero-initialized distributed vector on the calling rank's GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `partition`: [`RowPartition`] determining the local buffer length.
    ///
    /// # Returns
    ///
    /// A zero-filled [`DistributedVec`] with `local_len() == partition.local_nrows()`.
    pub fn zeros(client: &ComputeClient<R>, partition: RowPartition) -> Self {
        let local = DeviceVec::zeros(client, partition.local_nrows());
        Self { local, partition }
    }

    /// Return a reference to this vector's [`RowPartition`].
    ///
    /// # Returns
    ///
    /// Shared reference to the underlying [`RowPartition`].
    #[inline]
    pub fn partition(&self) -> &RowPartition {
        &self.partition
    }

    /// Return the global length `N` of the distributed vector across all ranks.
    ///
    /// # Returns
    ///
    /// Global element count `partition.global_nrows()`.
    #[inline]
    pub fn global_len(&self) -> usize {
        self.partition.global_nrows()
    }

    /// Return the number of elements owned locally on this rank's GPU.
    ///
    /// # Returns
    ///
    /// Local element count `n_local`.
    #[inline]
    pub fn local_len(&self) -> usize {
        self.local.len()
    }

    /// Return a shared reference to the underlying local GPU [`DeviceVec`].
    ///
    /// # Returns
    ///
    /// Reference to this rank's local [`DeviceVec`].
    #[inline]
    pub fn local(&self) -> &DeviceVec<R, F> {
        &self.local
    }

    /// Return a mutable reference to the underlying local GPU [`DeviceVec`].
    ///
    /// # Returns
    ///
    /// Mutable reference to this rank's local [`DeviceVec`].
    #[inline]
    pub fn local_mut(&mut self) -> &mut DeviceVec<R, F> {
        &mut self.local
    }

    /// Copy the contents of `other` into `self` directly on device (zero communication).
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `other`: Source [`DistributedVec`] with an identical [`RowPartition`].
    ///
    /// # Returns
    ///
    /// `Ok(())` once `self`'s local device buffer holds a copy of `other`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `self.partition() != other.partition()`.
    /// - Propagates any device copy error from `DeviceVec::copy_from`.
    pub fn copy_from(&mut self, client: &ComputeClient<R>, other: &Self) -> Result<()> {
        if self.partition != other.partition {
            return Err(LibreSparseError::InvalidConfig(
                "DistributedVec::copy_from: partition mismatch".into(),
            ));
        }
        if !self.local.is_empty() {
            self.local.copy_from(client, &other.local)?;
        }
        Ok(())
    }

    /// Gather the complete global vector of length `global_len()` onto host memory on every rank.
    ///
    /// Downloads each rank's local device slice to host and performs a variable-size
    /// [`Communicator::allgatherv_bytes`] collective across `comm`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `comm`: [`Communicator`] spanning all ranks in `self.partition()`.
    ///
    /// # Returns
    ///
    /// A host `Vec<F>` of length `self.global_len()` containing the assembled global vector.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if the device-to-host download or `allgatherv_bytes`
    ///   collective fails.
    /// - [`LibreSparseError::InvalidConfig`] or [`LibreSparseError::DimensionMismatch`] if
    ///   `comm.size()` does not match `self.partition().size()`.
    pub fn gather_global(
        &self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
    ) -> Result<Vec<F>> {
        let local_host = if self.local.is_empty() {
            Vec::new()
        } else {
            self.local.to_vec(client)?
        };
        let elem_bytes = size_of::<F>();
        let recv_counts: Vec<usize> = (0..self.partition.size())
            .map(|r| self.partition.rank_row_count(r) * elem_bytes)
            .collect();
        let mut global = vec![F::zero(); self.partition.global_nrows()];
        comm.allgatherv_bytes(as_bytes(&local_host), &recv_counts, as_bytes_mut(&mut global))?;
        Ok(global)
    }
}

/// 1D contiguous row-partitioned dense matrix of global shape `global_nrows × ncols`, stored
/// column-major on each rank's GPU.
///
/// Commonly used for multi-RHS sparse matrix-matrix multiplication ([`dist_csr_spmm`]),
/// block-Krylov / eigensolver tall-skinny blocks, and graph neural network (GNN) node-feature
/// propagation across multiple GPUs. Each rank owns `local_nrows × ncols` entries in a local
/// column-major [`DenseMatrix`] governed by its [`RowPartition`].
pub struct DistributedDenseMatrix<R: Runtime, F: Float> {
    local: DenseMatrix<R, F>,
    partition: RowPartition,
    ncols: usize,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedDenseMatrix<R, F> {
    /// Extract and upload the calling rank's row block from a global column-major host matrix of
    /// shape `global_nrows × ncols`.
    ///
    /// Copies rows `partition.row_range()` from each of the `ncols` columns into a contiguous
    /// local column-major buffer and uploads it to the calling rank's GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `partition`: [`RowPartition`] defining global row count and this rank's owned range.
    /// - `ncols`: Number of columns `k` (replicated across all ranks).
    /// - `global_col_major`: Host slice of length `partition.global_nrows() * ncols` in
    ///   column-major layout (`entry(r, c) = global_col_major[r + c * global_nrows]`).
    ///
    /// # Returns
    ///
    /// A [`DistributedDenseMatrix`] holding this rank's `local_nrows × ncols` slice on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if
    ///   `global_col_major.len() != partition.global_nrows() * ncols`.
    /// - Propagates any [`LibreSparseError::InvalidMatrix`] or device upload error from
    ///   `DenseMatrix::from_col_major`.
    pub fn from_global_col_major(
        client: &ComputeClient<R>,
        partition: RowPartition,
        ncols: usize,
        global_col_major: &[F],
    ) -> Result<Self> {
        let gn = partition.global_nrows();
        if global_col_major.len() != gn * ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedDenseMatrix::from_global_col_major",
                expected: gn * ncols,
                actual: global_col_major.len(),
            });
        }
        let lm = partition.local_nrows();
        let r0 = partition.row_start();
        let mut local_cm = vec![F::zero(); lm * ncols];
        for c in 0..ncols {
            let src_off = c * gn + r0;
            let dst_off = c * lm;
            local_cm[dst_off..dst_off + lm]
                .copy_from_slice(&global_col_major[src_off..src_off + lm]);
        }
        let local = if lm == 0 || ncols == 0 {
            DenseMatrix::zeros(client, lm, ncols)
        } else {
            DenseMatrix::from_col_major(client, lm, ncols, &local_cm)?
        };
        Ok(Self {
            local,
            partition,
            ncols,
        })
    }

    /// Allocate a zero-initialized distributed dense matrix on the calling rank's GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `partition`: [`RowPartition`] determining `local_nrows`.
    /// - `ncols`: Number of columns `k`.
    ///
    /// # Returns
    ///
    /// A zero-filled [`DistributedDenseMatrix`] of global shape `global_nrows × ncols`.
    pub fn zeros(client: &ComputeClient<R>, partition: RowPartition, ncols: usize) -> Self {
        let local = DenseMatrix::zeros(client, partition.local_nrows(), ncols);
        Self {
            local,
            partition,
            ncols,
        }
    }

    /// Return a reference to this matrix's [`RowPartition`].
    ///
    /// # Returns
    ///
    /// Shared reference to the underlying [`RowPartition`].
    #[inline]
    pub fn partition(&self) -> &RowPartition {
        &self.partition
    }

    /// Return the global number of rows `M` summed across all ranks.
    ///
    /// # Returns
    ///
    /// Global row count `partition.global_nrows()`.
    #[inline]
    pub fn global_nrows(&self) -> usize {
        self.partition.global_nrows()
    }

    /// Return the number of rows owned locally on this rank's GPU.
    ///
    /// # Returns
    ///
    /// Local row count `partition.local_nrows()`.
    #[inline]
    pub fn local_nrows(&self) -> usize {
        self.partition.local_nrows()
    }

    /// Return the number of columns `k` (identical on every rank).
    ///
    /// # Returns
    ///
    /// Column count `ncols`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Return a shared reference to this rank's local column-major GPU [`DenseMatrix`].
    ///
    /// # Returns
    ///
    /// Reference to the local `local_nrows × ncols` [`DenseMatrix`].
    #[inline]
    pub fn local(&self) -> &DenseMatrix<R, F> {
        &self.local
    }

    /// Return a mutable reference to this rank's local column-major GPU [`DenseMatrix`].
    ///
    /// # Returns
    ///
    /// Mutable reference to the local `local_nrows × ncols` [`DenseMatrix`].
    #[inline]
    pub fn local_mut(&mut self) -> &mut DenseMatrix<R, F> {
        &mut self.local
    }

    /// Gather the complete global column-major dense matrix (`global_nrows × ncols`) onto host
    /// memory on every rank.
    ///
    /// Downloads each rank's local column-major block, exchanges blocks across `comm` via
    /// [`Communicator::allgatherv_bytes`], and unpacks each rank's row stripe into the global
    /// column-major layout.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `comm`: [`Communicator`] spanning all ranks in `self.partition()`.
    ///
    /// # Returns
    ///
    /// A host `Vec<F>` of length `global_nrows() * ncols()` in column-major order.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if the device download or `allgatherv_bytes` fails.
    /// - [`LibreSparseError::InvalidConfig`] or [`LibreSparseError::DimensionMismatch`] if
    ///   `comm.size()` does not match `self.partition().size()`.
    pub fn gather_global_col_major(
        &self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
    ) -> Result<Vec<F>> {
        let lm = self.local_nrows();
        let k = self.ncols;
        let local_cm = if lm == 0 || k == 0 {
            Vec::new()
        } else {
            self.local.to_col_major_vec(client)?
        };
        let elem_bytes = size_of::<F>();
        let recv_counts: Vec<usize> = (0..self.partition.size())
            .map(|r| self.partition.rank_row_count(r) * k * elem_bytes)
            .collect();
        let gn = self.global_nrows();
        let mut packed = vec![F::zero(); gn * k];
        comm.allgatherv_bytes(as_bytes(&local_cm), &recv_counts, as_bytes_mut(&mut packed))?;

        let mut global = vec![F::zero(); gn * k];
        let mut block_off = 0usize;
        for r in 0..self.partition.size() {
            let rm = self.partition.rank_row_count(r);
            let r0 = self.partition.row_starts()[r];
            for c in 0..k {
                let src = block_off + c * rm;
                let dst = c * gn + r0;
                global[dst..dst + rm].copy_from_slice(&packed[src..src + rm]);
            }
            block_off += rm * k;
        }
        Ok(global)
    }
}

// ============================================================================
// HaloExchangePlan & DistributedCsrMatrix<R, F>
// ============================================================================

/// Precomputed sparse ghost-entry (halo) communication schedule across `P` ranks.
///
/// Commonly used together with [`RowPartition`] and [`DistributedCsrMatrix`] to perform repeated
/// ghost-value exchanges in distributed PDE iterative solvers (`dist_csr_spmv`, `dist_csr_spmm`)
/// and Restricted Additive Schwarz preconditioning ([`DistRasPreconditioner`]) without repeating
/// sparsity discovery on every iteration.
///
/// Stores GPU-resident gather indices (`send_local_indices`) so outgoing boundary entries are
/// packed directly on the GPU into a contiguous per-destination buffer and exchanged via
/// zero-host-copy CUDA NVLink/PCIe P2P (`Communicator::try_cuda_p2p_alltoallv`) when peer GPUs
/// are present, or via host-staged [`Communicator::alltoallv_bytes`] otherwise.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 11.5).
/// - S. Balay et al., *PETSc/TAO Users Manual*, Argonne National Laboratory, 2024 (`VecScatter`).
/// - M. A. Heroux et al., "An overview of the Trilinos project," *ACM Trans. Math. Softw.*,
///   31(3):397–423, 2005 (Tpetra `Import`).
pub struct HaloExchangePlan<R: Runtime> {
    send_local_indices: DeviceVec<R, u32>,
    send_counts: Vec<usize>,
    send_displs: Vec<usize>,
    recv_counts: Vec<usize>,
    recv_displs: Vec<usize>,
    total_send: usize,
    total_recv: usize,
    halo_global_cols: Vec<usize>,
}

impl<R: Runtime> HaloExchangePlan<R> {
    /// Return the total number of remote ghost entries received by this rank.
    ///
    /// Equal to the number of unique off-rank column indices referenced in this rank's rows of
    /// the associated [`DistributedCsrMatrix`].
    ///
    /// # Returns
    ///
    /// Ghost vector length `n_halo`.
    #[inline]
    pub fn num_halo(&self) -> usize {
        self.total_recv
    }

    /// Return the total number of local entries sent from this rank to remote ranks.
    ///
    /// # Returns
    ///
    /// Total outgoing element count `Σ_q send_counts[q]`.
    #[inline]
    pub fn num_send(&self) -> usize {
        self.total_send
    }

    /// Return the sorted global column indices of the ghost entries received by this rank.
    ///
    /// Entry `h` in `0..self.num_halo()` corresponds to column `h` of the off-diagonal block
    /// `A_off` and global column `halo_global_cols()[h]`.
    ///
    /// # Returns
    ///
    /// Strictly increasing slice of length `self.num_halo()`.
    #[inline]
    pub fn halo_global_cols(&self) -> &[usize] {
        &self.halo_global_cols
    }

    /// Return the per-source-rank ghost entry counts received by this rank.
    ///
    /// # Returns
    ///
    /// Slice of length `P` where element `q` is the number of ghost entries received from rank
    /// `q`.
    #[inline]
    pub fn recv_counts(&self) -> &[usize] {
        &self.recv_counts
    }

    /// Return the per-destination-rank local entry counts sent by this rank.
    ///
    /// # Returns
    ///
    /// Slice of length `P` where element `q` is the number of owned entries sent to rank `q`.
    #[inline]
    pub fn send_counts(&self) -> &[usize] {
        &self.send_counts
    }

    /// Launch the GPU gather/pack kernel for a vector `x_local` into `send_buf`.
    fn pack_vec<F: Float + CubeElement + num_traits::Float>(
        &self,
        client: &ComputeClient<R>,
        x_local: &DeviceVec<R, F>,
    ) -> DeviceVec<R, F> {
        if self.total_send == 0 {
            return DeviceVec::uninit(client, 0);
        }
        let out = DeviceVec::<R, F>::uninit(client, self.total_send);
        let (cube_count, cube_dim) = launch_config_1d(self.total_send);
        unsafe {
            gather_pack_vec_kernel::launch_unchecked::<F, R>(
                client,
                cube_count,
                cube_dim,
                x_local.as_array_arg(),
                self.send_local_indices.as_array_arg(),
                out.as_array_arg(),
                self.total_send as u32,
            );
        }
        out
    }

    /// Exchange ghost entries of a distributed vector across `comm`, returning a GPU-resident
    /// halo vector of length `self.num_halo()`.
    ///
    /// Gathers this rank's outgoing boundary entries on GPU via a 1D gather kernel and transfers
    /// them across all ranks via direct CUDA P2P (`Communicator::try_cuda_p2p_alltoallv`) when
    /// available, or host-staged [`Communicator::alltoallv_bytes`] otherwise.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `comm`: [`Communicator`] spanning all ranks in the plan.
    /// - `x_local`: Calling rank's local [`DeviceVec`] slice corresponding to its column
    ///   partition.
    ///
    /// # Returns
    ///
    /// A [`DeviceVec`] of length `self.num_halo()` ordered to match [`Self::halo_global_cols`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if CUDA P2P synchronization/copy, device-to-host
    ///   transfer, or `alltoallv_bytes` fails.
    /// - [`LibreSparseError::InvalidConfig`] or [`LibreSparseError::DimensionMismatch`] if `comm`
    ///   size or peer metadata disagrees with the plan.
    pub fn exchange_vec<F: Float + CubeElement + num_traits::Float>(
        &self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        x_local: &DeviceVec<R, F>,
    ) -> Result<DeviceVec<R, F>> {
        let send_buf = self.pack_vec(client, x_local);
        let mut recv_buf = DeviceVec::<R, F>::uninit(client, self.total_recv);
        device_alltoallv_vec(
            client,
            comm,
            &send_buf,
            &self.send_counts,
            &self.send_displs,
            &mut recv_buf,
            &self.recv_counts,
            &self.recv_displs,
        )?;
        Ok(recv_buf)
    }

    /// Exchange ghost rows of a distributed column-major dense matrix across `comm`, returning a
    /// GPU-resident column-major [`DenseMatrix`] of shape `self.num_halo() × x_local.ncols()`.
    ///
    /// Packs outgoing rows from column-major `x_local` into a contiguous row-major send buffer on
    /// GPU (so each destination rank's rows form one contiguous slice), performs the peer
    /// `Alltoallv` exchange (CUDA P2P or host-staged), and unpacks the received row-major halo
    /// buffer back into column-major layout on GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `comm`: [`Communicator`] spanning all ranks in the plan.
    /// - `x_local`: Calling rank's local column-major [`DenseMatrix`] of shape
    ///   `local_ncols × k`.
    ///
    /// # Returns
    ///
    /// A column-major [`DenseMatrix`] of shape `self.num_halo() × x_local.ncols()` containing the
    /// remote rows indexed by [`Self::halo_global_cols`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if CUDA P2P, host-device staging, or `alltoallv_bytes`
    ///   fails.
    /// - [`LibreSparseError::InvalidConfig`] or [`LibreSparseError::DimensionMismatch`] if `comm`
    ///   metadata disagrees with the plan.
    pub fn exchange_dense<F: Float + CubeElement + num_traits::Float>(
        &self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        x_local: &DenseMatrix<R, F>,
    ) -> Result<DenseMatrix<R, F>> {
        let ncols = x_local.ncols();
        let send_rm = if self.total_send == 0 || ncols == 0 {
            DeviceVec::<R, F>::uninit(client, 0)
        } else {
            let out = DeviceVec::<R, F>::uninit(client, self.total_send * ncols);
            let (cube_count, cube_dim) = launch_config_1d(self.total_send * ncols);
            unsafe {
                gather_pack_dense_rm_kernel::launch_unchecked::<F, R>(
                    client,
                    cube_count,
                    cube_dim,
                    x_local.as_array_arg(),
                    self.send_local_indices.as_array_arg(),
                    out.as_array_arg(),
                    self.total_send as u32,
                    x_local.nrows() as u32,
                    ncols as u32,
                );
            }
            out
        };

        let sc: Vec<usize> = self.send_counts.iter().map(|&c| c * ncols).collect();
        let sd: Vec<usize> = self.send_displs.iter().map(|&d| d * ncols).collect();
        let rc: Vec<usize> = self.recv_counts.iter().map(|&c| c * ncols).collect();
        let rd: Vec<usize> = self.recv_displs.iter().map(|&d| d * ncols).collect();
        let mut recv_rm = DeviceVec::<R, F>::uninit(client, self.total_recv * ncols);

        device_alltoallv_vec(client, comm, &send_rm, &sc, &sd, &mut recv_rm, &rc, &rd)?;

        let out_cm = DenseMatrix::<R, F>::zeros(client, self.total_recv, ncols);
        if self.total_recv > 0 && ncols > 0 {
            let (cube_count, cube_dim) = launch_config_1d(self.total_recv * ncols);
            unsafe {
                unpack_rm_to_cm_kernel::launch_unchecked::<F, R>(
                    client,
                    cube_count,
                    cube_dim,
                    recv_rm.as_array_arg(),
                    out_cm.as_array_arg(),
                    self.total_recv as u32,
                    ncols as u32,
                );
            }
        }
        Ok(out_cm)
    }
}

/// 1D contiguous row-partitioned distributed CSR matrix split into local diagonal (`A_diag`) and
/// remote off-diagonal (`A_off`) blocks paired with a precomputed [`HaloExchangePlan`].
///
/// Commonly used to represent large sparse PDE discretizations, finite-element stiffness matrices,
/// and graph Laplacians across multiple GPUs or MPI ranks in iterative Krylov solves
/// ([`dist_pcg_solve`], [`dist_gmres_solve`], [`dist_bicgstab_solve`]) and sparse matrix-matrix
/// products ([`dist_csr_spmm`]).
///
/// Following PETSc's `MPIAIJ` storage model, each rank `p` stores its owned rows as two compact
/// GPU [`CsrMatrix`] blocks:
/// - `A_diag` (`local_nrows × local_ncols`): entries whose global columns fall inside this rank's
///   column range `[c_0, c_1)`, re-indexed to `0..local_ncols`.
/// - `A_off` (`local_nrows × num_halo`): entries referencing remote columns, re-indexed to
///   `0..num_halo` matching [`HaloExchangePlan::halo_global_cols`].
///
/// This split allows [`dist_csr_spmv`] to overlap asynchronous GPU execution of `A_diag x_local`
/// with off-rank halo communication, and lets [`DistJacobiPreconditioner`] and
/// [`DistBlockJacobiPreconditioner`] operate directly on `A_diag` with zero communication.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 11.5).
/// - S. Balay et al., *PETSc/TAO Users Manual*, Argonne National Laboratory, 2024 (`MPIAIJ`).
/// - M. A. Heroux et al., "An overview of the Trilinos project," *ACM Trans. Math. Softw.*,
///   31(3):397–423, 2005 (Tpetra `CrsMatrix`).
pub struct DistributedCsrMatrix<R: Runtime, F: Float> {
    row_partition: RowPartition,
    col_partition: RowPartition,
    a_diag: CsrMatrix<R, F>,
    a_off: CsrMatrix<R, F>,
    halo: HaloExchangePlan<R>,
    /// Retained local host CSR (global column indices) for RAS overlap construction.
    local_row_ptr: Vec<i32>,
    local_col_idx: Vec<i32>,
    local_values: Vec<F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedCsrMatrix<R, F> {
    /// Partition a global host CSR matrix across `comm` using balanced uniform 1D row and column
    /// [`RowPartition`]s.
    ///
    /// Convenience constructor for single-node multi-GPU workloads or moderate-size matrices where
    /// the full CSR structure is already available on host. Delegates to
    /// [`Self::from_global_csr_with_partition`].
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `comm`: [`Communicator`] spanning all `P` ranks.
    /// - `nrows`: Global number of rows `M`.
    /// - `ncols`: Global number of columns `N`.
    /// - `row_ptr`: Global CSR row pointer slice of length `nrows + 1`.
    /// - `col_idx`: Global CSR column index slice of length `nnz` (`0..ncols`).
    /// - `values`: Global CSR nonzero value slice of length `nnz`.
    ///
    /// # Returns
    ///
    /// This rank's [`DistributedCsrMatrix`] with split `A_diag`, `A_off`, and precomputed
    /// [`HaloExchangePlan`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `comm.size() == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `row_ptr.len() != nrows + 1`.
    /// - [`LibreSparseError::InvalidCsr`] if CSR arrays are malformed or contain out-of-range
    ///   column indices.
    /// - [`LibreSparseError::DeviceError`] if collective halo discovery or GPU upload fails.
    pub fn from_global_csr_host(
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        values: &[F],
    ) -> Result<Self> {
        let row_part = RowPartition::uniform(nrows, comm.rank(), comm.size())?;
        let col_part = RowPartition::uniform(ncols, comm.rank(), comm.size())?;
        Self::from_global_csr_with_partition(
            client, comm, row_part, col_part, row_ptr, col_idx, values,
        )
    }

    /// Partition a global host CSR matrix across `comm` using explicit row and column
    /// [`RowPartition`] descriptors.
    ///
    /// Slices out the calling rank's row range `row_partition.row_range()`, rebases its local
    /// `row_ptr` to start at `0`, and delegates to [`Self::from_local_csr_host`].
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `comm`: [`Communicator`] spanning all `P` ranks.
    /// - `row_partition`: 1D partition of global rows `0..M`.
    /// - `col_partition`: 1D partition of global columns `0..N` (determines `A_diag` vs. `A_off`
    ///   ownership and matches the input vector `x` partition in [`dist_csr_spmv`]).
    /// - `row_ptr`: Global CSR row pointers of length `row_partition.global_nrows() + 1`.
    /// - `col_idx`: Global CSR column indices of length `nnz`.
    /// - `values`: Global CSR nonzero values of length `nnz`.
    ///
    /// # Returns
    ///
    /// This rank's [`DistributedCsrMatrix`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if
    ///   `row_ptr.len() != row_partition.global_nrows() + 1`.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::DeviceError`] if CSR validation,
    ///   halo discovery, or GPU upload fails.
    pub fn from_global_csr_with_partition(
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        row_partition: RowPartition,
        col_partition: RowPartition,
        row_ptr: &[i32],
        col_idx: &[i32],
        values: &[F],
    ) -> Result<Self> {
        if row_ptr.len() != row_partition.global_nrows() + 1 {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedCsrMatrix::from_global_csr_with_partition",
                expected: row_partition.global_nrows() + 1,
                actual: row_ptr.len(),
            });
        }
        let r0 = row_partition.row_start();
        let r1 = row_partition.row_end();
        let start_nnz = row_ptr[r0] as usize;
        let end_nnz = row_ptr[r1] as usize;
        let mut local_rp = Vec::with_capacity(r1 - r0 + 1);
        for &p in &row_ptr[r0..=r1] {
            local_rp.push((p as usize - start_nnz) as i32);
        }
        let local_ci = &col_idx[start_nnz..end_nnz];
        let local_vals = &values[start_nnz..end_nnz];
        Self::from_local_csr_host(
            client,
            comm,
            row_partition,
            col_partition,
            &local_rp,
            local_ci,
            local_vals,
        )
    }

    /// Construct a [`DistributedCsrMatrix`] directly from each rank's already-distributed local
    /// CSR rows (with global column indices in `0..col_partition.global_nrows()`).
    ///
    /// Preferred for large-scale multi-node MPI simulations where each rank assembles only its
    /// own finite-element / finite-volume rows. Executes two `Alltoallv` collectives to discover
    /// exact peer ghost requests, builds the GPU-resident [`HaloExchangePlan`], splits the local
    /// rows into `A_diag` and `A_off`, and uploads both CSR blocks to GPU memory.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `comm`: [`Communicator`] spanning all `P` ranks.
    /// - `row_partition`: 1D partition of global rows `0..M`.
    /// - `col_partition`: 1D partition of global columns `0..N`.
    /// - `local_row_ptr`: Local CSR row pointer slice of length `row_partition.local_nrows() + 1`
    ///   starting at `0`.
    /// - `local_col_idx`: Local CSR global column indices of length `nnz_local` in
    ///   `0..col_partition.global_nrows()`.
    /// - `local_values`: Local CSR nonzero values of length `nnz_local`.
    ///
    /// # Returns
    ///
    /// This rank's [`DistributedCsrMatrix`] ready for [`dist_csr_spmv`], [`dist_csr_spmm`], and
    /// distributed preconditioner construction.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if
    ///   `local_row_ptr.len() != row_partition.local_nrows() + 1`.
    /// - [`LibreSparseError::InvalidCsr`] if `local_col_idx.len() != nnz_local`,
    ///   `local_values.len() != nnz_local`, any column index is out of range, or `CsrMatrix`
    ///   validation fails.
    /// - [`LibreSparseError::DeviceError`] if collective halo exchange fails.
    ///
    /// # References
    ///
    /// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 11.5).
    /// - S. Balay et al., *PETSc/TAO Users Manual*, Argonne National Laboratory, 2024.
    pub fn from_local_csr_host(
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        row_partition: RowPartition,
        col_partition: RowPartition,
        local_row_ptr: &[i32],
        local_col_idx: &[i32],
        local_values: &[F],
    ) -> Result<Self> {
        let lm = row_partition.local_nrows();
        let p_size = comm.size();
        if local_row_ptr.len() != lm + 1 {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedCsrMatrix::from_local_csr_host(row_ptr)",
                expected: lm + 1,
                actual: local_row_ptr.len(),
            });
        }
        let nnz_local = *local_row_ptr.last().unwrap_or(&0) as usize;
        if local_col_idx.len() != nnz_local || local_values.len() != nnz_local {
            return Err(LibreSparseError::InvalidCsr(
                "DistributedCsrMatrix::from_local_csr_host: col_idx/values len != nnz".into(),
            ));
        }

        let c0 = col_partition.row_start();
        let c1 = col_partition.row_end();
        let gcols = col_partition.global_nrows();

        // 1. Collect and sort unique off-rank column indices.
        let mut halo_global_cols = Vec::new();
        for &col_i32 in local_col_idx {
            if col_i32 < 0 || (col_i32 as usize) >= gcols {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "DistributedCsrMatrix: column index {col_i32} out of range 0..{gcols}"
                )));
            }
            let col = col_i32 as usize;
            if col < c0 || col >= c1 {
                halo_global_cols.push(col);
            }
        }
        halo_global_cols.sort_unstable();
        halo_global_cols.dedup();

        // 2. Group received ghost columns by owner rank.
        let mut recv_counts = vec![0usize; p_size];
        for &gcol in &halo_global_cols {
            let owner = col_partition.owner_of(gcol);
            recv_counts[owner] += 1;
        }
        let mut recv_displs = vec![0usize; p_size];
        let mut total_recv = 0usize;
        for q in 0..p_size {
            recv_displs[q] = total_recv;
            total_recv += recv_counts[q];
        }

        // 3. Exchange counts so every rank knows how many entries each peer wants from it.
        let mut send_counts = vec![0usize; p_size];
        let u_bytes = size_of::<usize>();
        let cnt_one = vec![u_bytes; p_size];
        let cnt_displ: Vec<usize> = (0..p_size).map(|q| q * u_bytes).collect();
        comm.alltoallv_bytes(
            as_bytes(&recv_counts),
            &cnt_one,
            &cnt_displ,
            as_bytes_mut(&mut send_counts),
            &cnt_one,
            &cnt_displ,
        )?;

        let mut send_displs = vec![0usize; p_size];
        let mut total_send = 0usize;
        for q in 0..p_size {
            send_displs[q] = total_send;
            total_send += send_counts[q];
        }

        // 4. Exchange the actual requested global column indices.
        let req_send_bytes: Vec<usize> = recv_counts.iter().map(|&c| c * u_bytes).collect();
        let req_send_displs: Vec<usize> = recv_displs.iter().map(|&d| d * u_bytes).collect();
        let req_recv_bytes: Vec<usize> = send_counts.iter().map(|&c| c * u_bytes).collect();
        let req_recv_displs: Vec<usize> = send_displs.iter().map(|&d| d * u_bytes).collect();
        let mut requested_from_me = vec![0usize; total_send];
        comm.alltoallv_bytes(
            as_bytes(&halo_global_cols),
            &req_send_bytes,
            &req_send_displs,
            as_bytes_mut(&mut requested_from_me),
            &req_recv_bytes,
            &req_recv_displs,
        )?;

        let send_local_u32: Vec<u32> = requested_from_me
            .iter()
            .map(|&gcol| (gcol - c0) as u32)
            .collect();
        let send_local_indices = if send_local_u32.is_empty() {
            DeviceVec::zeros(client, 0)
        } else {
            DeviceVec::from_slice(client, &send_local_u32)
        };

        // 5. Split local CSR into A_diag (local_nrows x local_ncols) and A_off (local_nrows x num_halo).
        let mut diag_rp = Vec::with_capacity(lm + 1);
        let mut diag_ci = Vec::new();
        let mut diag_vals = Vec::new();
        let mut off_rp = Vec::with_capacity(lm + 1);
        let mut off_ci = Vec::new();
        let mut off_vals = Vec::new();
        diag_rp.push(0i32);
        off_rp.push(0i32);

        for r in 0..lm {
            let s = local_row_ptr[r] as usize;
            let e = local_row_ptr[r + 1] as usize;
            for idx in s..e {
                let gcol = local_col_idx[idx] as usize;
                let val = local_values[idx];
                if gcol >= c0 && gcol < c1 {
                    diag_ci.push((gcol - c0) as i32);
                    diag_vals.push(val);
                } else {
                    let hidx = halo_global_cols
                        .binary_search(&gcol)
                        .expect("halo col must exist");
                    off_ci.push(hidx as i32);
                    off_vals.push(val);
                }
            }
            diag_rp.push(diag_ci.len() as i32);
            off_rp.push(off_ci.len() as i32);
        }

        let local_ncols = col_partition.local_nrows();
        let a_diag =
            CsrMatrix::from_host(client, lm, local_ncols, &diag_rp, &diag_ci, &diag_vals)?;
        let a_off =
            CsrMatrix::from_host(client, lm, total_recv.max(1), &off_rp, &off_ci, &off_vals)?;

        let halo = HaloExchangePlan {
            send_local_indices,
            send_counts,
            send_displs,
            recv_counts,
            recv_displs,
            total_send,
            total_recv,
            halo_global_cols,
        };

        Ok(Self {
            row_partition,
            col_partition,
            a_diag,
            a_off,
            halo,
            local_row_ptr: local_row_ptr.to_vec(),
            local_col_idx: local_col_idx.to_vec(),
            local_values: local_values.to_vec(),
        })
    }

    /// Return the row [`RowPartition`] governing output vectors `y` in `y ← α A x + β y`.
    ///
    /// # Returns
    ///
    /// Shared reference to the row partition.
    #[inline]
    pub fn row_partition(&self) -> &RowPartition {
        &self.row_partition
    }

    /// Return the column [`RowPartition`] governing input vectors `x` in `y ← α A x + β y`.
    ///
    /// # Returns
    ///
    /// Shared reference to the column partition.
    #[inline]
    pub fn col_partition(&self) -> &RowPartition {
        &self.col_partition
    }

    /// Return the global number of rows `M` of the distributed matrix.
    ///
    /// # Returns
    ///
    /// Global row count `row_partition.global_nrows()`.
    #[inline]
    pub fn global_nrows(&self) -> usize {
        self.row_partition.global_nrows()
    }

    /// Return the global number of columns `N` of the distributed matrix.
    ///
    /// # Returns
    ///
    /// Global column count `col_partition.global_nrows()`.
    #[inline]
    pub fn global_ncols(&self) -> usize {
        self.col_partition.global_nrows()
    }

    /// Return the number of rows owned locally by the calling rank.
    ///
    /// # Returns
    ///
    /// Local row count `row_partition.local_nrows()`.
    #[inline]
    pub fn local_nrows(&self) -> usize {
        self.row_partition.local_nrows()
    }

    /// Return the local on-rank diagonal CSR block `A_diag` (`local_nrows × local_ncols`).
    ///
    /// # Returns
    ///
    /// Shared reference to `A_diag` on this rank's GPU.
    #[inline]
    pub fn diag_matrix(&self) -> &CsrMatrix<R, F> {
        &self.a_diag
    }

    /// Return the local off-rank CSR block `A_off` (`local_nrows × max(num_halo, 1)`), whose
    /// columns index directly into the ghost vector produced by [`HaloExchangePlan::exchange_vec`].
    ///
    /// # Returns
    ///
    /// Shared reference to `A_off` on this rank's GPU.
    #[inline]
    pub fn off_matrix(&self) -> &CsrMatrix<R, F> {
        &self.a_off
    }

    /// Return the precomputed [`HaloExchangePlan`] associated with this matrix's off-rank columns.
    ///
    /// # Returns
    ///
    /// Shared reference to the [`HaloExchangePlan`].
    #[inline]
    pub fn halo_plan(&self) -> &HaloExchangePlan<R> {
        &self.halo
    }

    /// Return the total number of nonzeros owned by the calling rank (`nnz(A_diag) + nnz(A_off)`).
    ///
    /// # Returns
    ///
    /// Local nonzero count `nnz_local`.
    #[inline]
    pub fn local_nnz(&self) -> usize {
        self.local_values.len()
    }
}

// ============================================================================
// Distributed BLAS-1, SpMV & SpMM
// ============================================================================

/// Compute the distributed inner product `xᵀ y = Σ_{p=0}^{P-1} x_pᵀ y_p` across all ranks,
/// accumulated in `f64` precision.
///
/// Computes each rank's partial inner product on GPU via [`crate::dot`], downloads the scalar,
/// and performs a single scalar `Allreduce(SUM)` via [`Communicator::allreduce_sum_f64`].
///
/// # Parameters
///
/// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
/// - `comm`: [`Communicator`] spanning all `P` ranks.
/// - `x`: First distributed vector.
/// - `y`: Second distributed vector with the same [`RowPartition`] as `x`.
///
/// # Returns
///
/// Global inner product `xᵀ y` as `f64` (identical on every rank).
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `x.partition() != y.partition()`.
/// - [`LibreSparseError::DeviceError`] if the local GPU reduction or `allreduce_sum_f64` fails.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 11.4).
pub fn dist_dot<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    comm: &dyn Communicator,
    x: &DistributedVec<R, F>,
    y: &DistributedVec<R, F>,
) -> Result<f64> {
    if x.partition() != y.partition() {
        return Err(LibreSparseError::InvalidConfig(
            "dist_dot: partition mismatch".into(),
        ));
    }
    let local_val = if x.local_len() == 0 {
        0.0f64
    } else {
        dot(client, x.local(), y.local())?
            .to_host(client)?
            .to_f64()
            .unwrap_or(0.0)
    };
    allreduce_scalar_f64(comm, local_val)
}

/// Compute the distributed Euclidean 2-norm `‖x‖₂ = √(xᵀ x)` across all ranks.
///
/// Evaluates [`dist_dot`] on `(x, x)` and takes the square root, clamping small negative roundoff
/// to `0.0`.
///
/// # Parameters
///
/// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
/// - `comm`: [`Communicator`] spanning all `P` ranks.
/// - `x`: Distributed vector whose global Euclidean norm is computed.
///
/// # Returns
///
/// Global 2-norm `‖x‖₂` as `f64` (identical on every rank).
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] if the local GPU reduction or `Allreduce` fails.
pub fn dist_nrm2<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    comm: &dyn Communicator,
    x: &DistributedVec<R, F>,
) -> Result<f64> {
    Ok(dist_dot(client, comm, x, x)?.max(0.0).sqrt())
}

/// Compute the distributed AXPY vector update `y ← α x + y` on GPU (zero communication).
///
/// Because `x` and `y` share the same [`RowPartition`], every rank executes [`crate::axpy`]
/// independently on its local GPU slice without any collective synchronization.
///
/// # Parameters
///
/// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
/// - `alpha`: Scalar multiplier `α`.
/// - `x`: Source distributed vector.
/// - `y`: Destination distributed vector updated in place (`y ← α x + y`).
///
/// # Returns
///
/// `Ok(())` after launching the local GPU AXPY kernel.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `x.partition() != y.partition()`.
/// - Propagates any [`LibreSparseError`] from the local [`crate::axpy`] kernel.
pub fn dist_axpy<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: F,
    x: &DistributedVec<R, F>,
    y: &mut DistributedVec<R, F>,
) -> Result<()> {
    if x.partition() != y.partition() {
        return Err(LibreSparseError::InvalidConfig(
            "dist_axpy: partition mismatch".into(),
        ));
    }
    if !x.local().is_empty() {
        axpy(client, alpha, x.local(), y.local_mut())?;
    }
    Ok(())
}

/// Scale a distributed vector in place on GPU: `x ← α x` (zero communication).
///
/// Embarrassingly parallel across all ranks via [`crate::scal`].
///
/// # Parameters
///
/// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
/// - `alpha`: Scalar multiplier `α`.
/// - `x`: Distributed vector scaled in place.
///
/// # Returns
///
/// `Ok(())` after launching the local GPU scaling kernel.
///
/// # Errors
///
/// - Propagates any [`LibreSparseError`] from the local [`crate::scal`] kernel.
pub fn dist_scal<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: F,
    x: &mut DistributedVec<R, F>,
) -> Result<()> {
    if !x.local().is_empty() {
        scal(client, alpha, x.local_mut())?;
    }
    Ok(())
}

/// Compute the distributed Sparse Matrix-Vector product `y ← α A x + β y` with overlapped local
/// compute and halo exchange.
///
/// # Algorithm
///
/// Each rank `p` decomposes its owned rows as `y_p ← α A_diag x_p + β y_p + α A_off x_halo`:
/// 1. **Pack**: Gather outgoing boundary elements of `x_p` on GPU using `a.halo_plan()`.
/// 2. **Overlap compute**: Enqueue `y_p ← α A_diag x_p + β y_p` asynchronously on the GPU.
/// 3. **Halo exchange**: Exchange packed boundary entries across `comm` via zero-host-copy CUDA
///    NVLink/PCIe P2P (`cuMemcpyPeerAsync`) when available, or host-staged `Alltoallv` otherwise,
///    overlapping communication latency with step 2.
/// 4. **Off-diagonal accumulation**: Enqueue `y_p ← α A_off x_halo + y_p` on GPU.
///
/// # Parameters
///
/// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
/// - `comm`: [`Communicator`] spanning all `P` ranks.
/// - `alpha`: Scalar multiplier `α` for `A x`.
/// - `a`: Distributed CSR matrix (`M × N`).
/// - `x`: Input distributed vector whose partition matches `a.col_partition()`.
/// - `beta`: Scalar multiplier `β` for the existing contents of `y`.
/// - `y`: Output distributed vector whose partition matches `a.row_partition()`, updated in place.
///
/// # Returns
///
/// `Ok(())` once both local diagonal and remote off-diagonal contributions have been applied to
/// `y`.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `x.partition() != a.col_partition()` or
///   `y.partition() != a.row_partition()`.
/// - [`LibreSparseError::DeviceError`] if CUDA P2P or host-staged halo transfer fails.
/// - Propagates any [`LibreSparseError`] from the local [`csr_spmv`] kernels.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 11.5).
/// - S. Balay et al., *PETSc/TAO Users Manual*, Argonne National Laboratory, 2024.
pub fn dist_csr_spmv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    comm: &dyn Communicator,
    alpha: F,
    a: &DistributedCsrMatrix<R, F>,
    x: &DistributedVec<R, F>,
    beta: F,
    y: &mut DistributedVec<R, F>,
) -> Result<()> {
    if x.partition() != a.col_partition() || y.partition() != a.row_partition() {
        return Err(LibreSparseError::InvalidConfig(
            "dist_csr_spmv: vector/matrix partition mismatch".into(),
        ));
    }

    // 1. Pack outgoing halo entries on GPU first.
    let send_buf = a.halo.pack_vec(client, x.local());

    // 2. Launch local diagonal SpMV on GPU (asynchronous) so GPU compute overlaps with halo transfer.
    if a.local_nrows() > 0 {
        csr_spmv(client, alpha, &a.a_diag, x.local(), beta, y.local_mut())?;
    }

    // 3. Exchange halo entries across all ranks (CUDA P2P or host-staged alltoallv).
    if comm.size() > 1 {
        let mut recv_buf = DeviceVec::<R, F>::uninit(client, a.halo.total_recv);
        device_alltoallv_vec(
            client,
            comm,
            &send_buf,
            &a.halo.send_counts,
            &a.halo.send_displs,
            &mut recv_buf,
            &a.halo.recv_counts,
            &a.halo.recv_displs,
        )?;
        // 4. Accumulate off-diagonal contribution: y_local += alpha * A_off * x_halo.
        if a.local_nrows() > 0 && a.halo.total_recv > 0 && a.a_off.nnz() > 0 {
            csr_spmv(
                client,
                alpha,
                &a.a_off,
                &recv_buf,
                F::one(),
                y.local_mut(),
            )?;
        }
    }

    Ok(())
}

/// Compute the distributed Sparse Matrix – Dense Matrix product `C ← α A B + β C`.
///
/// Evaluates `C_p ← α A_diag B_p + β C_p` locally on GPU, exchanges ghost rows `B_halo` across
/// `comm` via [`HaloExchangePlan::exchange_dense`] (GPU row-major pack → CUDA P2P or host-staged
/// `Alltoallv` → GPU column-major unpack), and accumulates `C_p ← α A_off B_halo + C_p`.
///
/// # Parameters
///
/// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
/// - `comm`: [`Communicator`] spanning all `P` ranks.
/// - `alpha`: Scalar multiplier `α` for `A B`.
/// - `a`: Distributed CSR matrix (`M × N`).
/// - `b`: Input distributed dense matrix (`N × k`) whose partition matches `a.col_partition()`.
/// - `beta`: Scalar multiplier `β` for the existing contents of `c`.
/// - `c`: Output distributed dense matrix (`M × k`) whose partition matches `a.row_partition()`
///   and `c.ncols() == b.ncols()`, updated in place.
///
/// # Returns
///
/// `Ok(())` once `C` holds `α A B + β C` across all ranks.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `b.partition() != a.col_partition()`,
///   `c.partition() != a.row_partition()`, or `b.ncols() != c.ncols()`.
/// - [`LibreSparseError::DeviceError`] if dense halo exchange fails.
/// - Propagates any [`LibreSparseError`] from the local [`csr_spmm`] kernels.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 11).
/// - M. A. Heroux et al., "An overview of the Trilinos project," *ACM Trans. Math. Softw.*,
///   31(3):397–423, 2005.
pub fn dist_csr_spmm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    comm: &dyn Communicator,
    alpha: F,
    a: &DistributedCsrMatrix<R, F>,
    b: &DistributedDenseMatrix<R, F>,
    beta: F,
    c: &mut DistributedDenseMatrix<R, F>,
) -> Result<()> {
    if b.partition() != a.col_partition()
        || c.partition() != a.row_partition()
        || b.ncols() != c.ncols()
    {
        return Err(LibreSparseError::InvalidConfig(
            "dist_csr_spmm: partition or column count mismatch".into(),
        ));
    }
    let ncols = b.ncols();
    if ncols == 0 {
        return Ok(());
    }

    if a.local_nrows() > 0 {
        csr_spmm(
            client,
            Transpose::NoTrans,
            alpha,
            &a.a_diag,
            b.local(),
            beta,
            c.local_mut(),
        )?;
    }

    if comm.size() > 1 {
        let b_halo = a.halo.exchange_dense(client, comm, b.local())?;
        if a.local_nrows() > 0 && a.halo.total_recv > 0 && a.a_off.nnz() > 0 {
            csr_spmm(
                client,
                Transpose::NoTrans,
                alpha,
                &a.a_off,
                &b_halo,
                F::one(),
                c.local_mut(),
            )?;
        }
    }

    Ok(())
}

// ============================================================================
// Distributed Linear Operator & Preconditioner Traits
// ============================================================================

/// Distributed square linear operator abstraction `y ← A x` over a 1D [`RowPartition`].
///
/// Implemented automatically for [`DistributedCsrMatrix`] via [`dist_csr_spmv`], and can be
/// implemented for matrix-free PDE stencils, block-structured operators, or Schur complements so
/// they work directly with [`dist_pcg_solve`], [`dist_gmres_solve`], and [`dist_bicgstab_solve`].
pub trait DistributedLinearOperator<R: Runtime, F: Float> {
    /// Return the [`RowPartition`] shared by the operator's domain and codomain vectors.
    ///
    /// # Returns
    ///
    /// Shared reference to the square operator's [`RowPartition`].
    fn partition(&self) -> &RowPartition;

    /// Apply the distributed linear operator `y ← A x` across all ranks in `comm`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `comm`: [`Communicator`] spanning all ranks in `self.partition()`.
    /// - `x`: Input distributed vector.
    /// - `y`: Output distributed vector overwritten with `A x`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `y` holds the distributed action `A x`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `x` or `y` has a mismatched [`RowPartition`].
    /// - [`LibreSparseError::DeviceError`] if communication or GPU execution fails.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        x: &DistributedVec<R, F>,
        y: &mut DistributedVec<R, F>,
    ) -> Result<()>;
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedLinearOperator<R, F>
    for DistributedCsrMatrix<R, F>
{
    fn partition(&self) -> &RowPartition {
        self.row_partition()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        x: &DistributedVec<R, F>,
        y: &mut DistributedVec<R, F>,
    ) -> Result<()> {
        dist_csr_spmv(client, comm, F::one(), self, x, F::zero(), y)
    }
}

/// Distributed preconditioner abstraction `z ← M⁻¹ r` for parallel Krylov solvers.
///
/// Implemented by:
/// - [`DistIdentityPreconditioner`]: unpreconditioned solve (`M = I`).
/// - [`DistJacobiPreconditioner`]: diagonal scaling (`M = diag(A)`, zero communication).
/// - [`DistBlockJacobiPreconditioner`]: independent per-rank subdomain solves on `A_diag` (zero
///   communication on `apply`).
/// - [`DistRasPreconditioner`]: 1-layer overlapping Restricted Additive Schwarz (one halo exchange
///   on `apply`, stronger convergence across subdomain interfaces).
pub trait DistributedPreconditioner<R: Runtime, F: Float> {
    /// Apply the preconditioner `z ← M⁻¹ r` across all ranks in `comm`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `comm`: [`Communicator`] spanning all `P` ranks (unused by communication-free
    ///   preconditioners, used for halo exchange in [`DistRasPreconditioner`]).
    /// - `r`: Input distributed residual vector.
    /// - `z`: Output distributed preconditioned vector overwritten with `M⁻¹ r`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `z` holds `M⁻¹ r`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `r` and `z` partitions disagree.
    /// - [`LibreSparseError::DeviceError`] if local GPU solve, mutex lock, or halo transfer fails.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        r: &DistributedVec<R, F>,
        z: &mut DistributedVec<R, F>,
    ) -> Result<()>;

    /// Hint returning `true` when this preconditioner is the exact identity `M = I`.
    ///
    /// # Returns
    ///
    /// `true` for [`DistIdentityPreconditioner`], `false` by default.
    fn is_identity(&self) -> bool {
        false
    }
}

/// Distributed identity preconditioner (`z ← r`, `M = I`).
///
/// Commonly used when running unpreconditioned [`dist_pcg_solve`], [`dist_gmres_solve`], or
/// [`dist_bicgstab_solve`] on already well-conditioned systems or when benchmarking raw Krylov
/// convergence.
#[derive(Debug, Default, Clone, Copy)]
pub struct DistIdentityPreconditioner;

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedPreconditioner<R, F>
    for DistIdentityPreconditioner
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        _comm: &dyn Communicator,
        r: &DistributedVec<R, F>,
        z: &mut DistributedVec<R, F>,
    ) -> Result<()> {
        z.copy_from(client, r)
    }

    fn is_identity(&self) -> bool {
        true
    }
}

/// Distributed diagonal (Jacobi) preconditioner `M = diag(A)` with zero communication on `apply`.
///
/// Commonly used as a lightweight baseline preconditioner for diagonally dominant matrices or
/// GPU-bandwidth-bound PDE problems where even a single triangular solve is too expensive. Each
/// rank extracts the inverse diagonal of its local `A_diag` block independently via
/// [`JacobiPreconditioner`].
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 10.2 & 11).
pub struct DistJacobiPreconditioner<R: Runtime, F: Float> {
    local: Option<JacobiPreconditioner<R, F>>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistJacobiPreconditioner<R, F> {
    /// Build a distributed diagonal preconditioner from each rank's local `A_diag` block.
    ///
    /// Performs zero inter-rank communication because the global diagonal entries of a square
    /// row/column-aligned [`DistributedCsrMatrix`] lie strictly within `A_diag`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `a`: Distributed CSR matrix whose local diagonal block `a.diag_matrix()` is inverted.
    ///
    /// # Returns
    ///
    /// A [`DistJacobiPreconditioner`] ready for [`DistributedPreconditioner::apply`].
    ///
    /// # Errors
    ///
    /// - Propagates any [`LibreSparseError`] returned by [`JacobiPreconditioner::from_csr`]
    ///   (e.g., invalid or non-square diagonal block).
    pub fn from_distributed_csr(
        client: &ComputeClient<R>,
        a: &DistributedCsrMatrix<R, F>,
    ) -> Result<Self> {
        let local = if a.local_nrows() == 0 {
            None
        } else {
            Some(JacobiPreconditioner::from_csr(client, a.diag_matrix())?)
        };
        Ok(Self { local })
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedPreconditioner<R, F>
    for DistJacobiPreconditioner<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        _comm: &dyn Communicator,
        r: &DistributedVec<R, F>,
        z: &mut DistributedVec<R, F>,
    ) -> Result<()> {
        if let Some(p) = &self.local {
            p.apply(client, r.local(), z.local_mut())?;
        }
        Ok(())
    }
}

/// Local per-rank subdomain solver selected inside [`DistBlockJacobiPreconditioner`].
///
/// Controls the accuracy vs. setup/memory trade-off for inverting each rank's diagonal block
/// `A_pp = A_diag`:
/// - Choose [`Self::Ic0`] or [`Self::Cholesky`] for symmetric positive-definite (SPD) systems
///   solved with [`dist_pcg_solve`].
/// - Choose [`Self::Ilu0`] or [`Self::Lu`] for general non-symmetric or indefinite systems solved
///   with [`dist_gmres_solve`] or [`dist_bicgstab_solve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockJacobiLocalSolver {
    /// Zero-fill incomplete Cholesky `IC(0)` factorization of `A_diag` on GPU (for SPD systems;
    /// low memory footprint, fast setup).
    Ic0,
    /// Zero-fill incomplete LU `ILU(0)` factorization of `A_diag` on GPU (for general non-symmetric
    /// systems; low memory footprint, fast setup).
    Ilu0,
    /// Exact local GPU multifrontal [`SparseCholesky`] factorization of `A_diag` with AMD
    /// ordering (for SPD systems; strongest zero-overlap subdomain preconditioner).
    Cholesky,
    /// Exact local GPU multifrontal [`SparseLu`] factorization of `A_diag` with AMD ordering (for
    /// general non-symmetric systems; strongest zero-overlap subdomain preconditioner).
    Lu,
}

#[allow(clippy::large_enum_variant)]
enum LocalSubdomainSolver<R: Runtime, F: Float + CubeElement> {
    Empty,
    Ic0(Ic0Preconditioner<R, F>),
    Ilu0(Ilu0Preconditioner<R, F>),
    Cholesky(Mutex<SparseCholesky<R, F>>),
    Lu(Mutex<SparseLu<R, F>>),
}

/// Communication-free distributed Block-Jacobi preconditioner (`M = block_diag(A_00, …, A_{P-1,P-1})`).
///
/// Commonly used when minimizing inter-GPU / MPI latency is paramount: every rank independently
/// factorizes its own diagonal block `A_diag` using the chosen [`BlockJacobiLocalSolver`] and
/// performs zero communication during both construction and [`DistributedPreconditioner::apply`].
///
/// Compared to [`DistRasPreconditioner`], Block-Jacobi avoids halo communication inside the
/// preconditioner at the expense of slightly more Krylov iterations across subdomain boundaries
/// (non-overlapping additive Schwarz vs. 1-layer overlapping Restricted Additive Schwarz).
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 11.6 & 14).
/// - S. Balay et al., *PETSc/TAO Users Manual*, Argonne National Laboratory, 2024 (`PCBJACOBI`).
pub struct DistBlockJacobiPreconditioner<R: Runtime, F: Float + CubeElement> {
    solver: LocalSubdomainSolver<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistBlockJacobiPreconditioner<R, F> {
    /// Factorize each rank's local diagonal block `a.diag_matrix()` using the requested
    /// [`BlockJacobiLocalSolver`] with zero inter-rank communication.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `a`: Distributed CSR matrix whose local diagonal block `A_diag` is factorized.
    /// - `mode`: Choice of local GPU subdomain factorization (`Ic0`, `Ilu0`, `Cholesky`, or `Lu`).
    ///
    /// # Returns
    ///
    /// A [`DistBlockJacobiPreconditioner`] ready for communication-free `apply` calls.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotPositiveDefinite`] if `mode` is `Ic0` or `Cholesky` and `A_diag`
    ///   is not SPD.
    /// - [`LibreSparseError::SingularMatrix`] or [`LibreSparseError::NumericalBreakdown`] if
    ///   `mode` is `Ilu0` or `Lu` and `A_diag` encounters a zero pivot.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::DeviceError`] if local
    ///   factorization fails.
    pub fn from_distributed_csr(
        client: &ComputeClient<R>,
        a: &DistributedCsrMatrix<R, F>,
        mode: BlockJacobiLocalSolver,
    ) -> Result<Self> {
        if a.local_nrows() == 0 {
            return Ok(Self {
                solver: LocalSubdomainSolver::Empty,
            });
        }
        let d = a.diag_matrix();
        let solver = match mode {
            BlockJacobiLocalSolver::Ic0 => {
                LocalSubdomainSolver::Ic0(Ic0Preconditioner::from_csr(client, d)?)
            }
            BlockJacobiLocalSolver::Ilu0 => {
                LocalSubdomainSolver::Ilu0(Ilu0Preconditioner::from_csr(client, d)?)
            }
            BlockJacobiLocalSolver::Cholesky => {
                let mut chol = SparseCholesky::analyze_csr(client, d, Ordering::Amd)?;
                chol.factorize(client, d)?;
                LocalSubdomainSolver::Cholesky(Mutex::new(chol))
            }
            BlockJacobiLocalSolver::Lu => {
                let mut lu = SparseLu::analyze_csr(client, d, Ordering::Amd)?;
                lu.factorize(client, d)?;
                LocalSubdomainSolver::Lu(Mutex::new(lu))
            }
        };
        Ok(Self { solver })
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedPreconditioner<R, F>
    for DistBlockJacobiPreconditioner<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        _comm: &dyn Communicator,
        r: &DistributedVec<R, F>,
        z: &mut DistributedVec<R, F>,
    ) -> Result<()> {
        match &self.solver {
            LocalSubdomainSolver::Empty => Ok(()),
            LocalSubdomainSolver::Ic0(p) => p.apply(client, r.local(), z.local_mut()),
            LocalSubdomainSolver::Ilu0(p) => p.apply(client, r.local(), z.local_mut()),
            LocalSubdomainSolver::Cholesky(s) => s
                .lock()
                .map_err(|_| LibreSparseError::DeviceError("Cholesky lock poisoned".into()))?
                .solve(client, r.local(), z.local_mut()),
            LocalSubdomainSolver::Lu(s) => s
                .lock()
                .map_err(|_| LibreSparseError::DeviceError("LU lock poisoned".into()))?
                .solve(client, r.local(), z.local_mut()),
        }
    }
}

/// Distributed **Restricted Additive Schwarz (RAS)** preconditioner with 1-layer algebraic overlap.
///
/// Commonly preferred over [`DistBlockJacobiPreconditioner`] for elliptic and convection-diffusion
/// PDEs partitioned across many GPUs: adding a 1-hop overlap layer across subdomain boundaries
/// dramatically reduces Krylov iteration counts (and unlike classical Additive Schwarz, RAS drops
/// remote overlap updates on restriction so it requires only **one** halo exchange per `apply`
/// instead of two, while also converging faster in practice).
///
/// # Algorithm
///
/// - **Setup** ([`Self::from_distributed_csr`]): Each rank exchanges the sparse matrix rows
///   corresponding to its ghost columns (`halo_global_cols`) via `Alltoallv`, assembles the
///   overlapping local submatrix `A_{Ω_p'}` of dimension `n_ext = local_nrows + num_halo` on
///   indices `[0..local_nrows (owned); local_nrows..n_ext (halo)]`, and factorizes it on GPU
///   using exact multifrontal [`SparseLu`] with AMD ordering.
/// - **Apply**: Evaluates `M_RAS⁻¹ r = Σ_p R_p⁰ᵀ A_{Ω_p'}⁻¹ R_p^δ r` by performing a single
///   [`HaloExchangePlan::exchange_vec`] to assemble `r_ext = [r_local; r_halo]`, solving
///   `A_{Ω_p'} z_ext = r_ext` on GPU, and restricting the first `local_nrows` entries back into
///   `z_local` (discarding the overlap halo components).
///
/// Because `M_RAS⁻¹` is generally non-symmetric even when `A` is symmetric, pair
/// `DistRasPreconditioner` with [`dist_gmres_solve`] or [`dist_bicgstab_solve`] rather than
/// [`dist_pcg_solve`].
///
/// # References
///
/// - X.-C. Cai and M. Sarkis, "A restricted additive Schwarz preconditioner for general sparse
///   linear systems," *SIAM J. Sci. Comput.*, 21(2):792–797, 1999.
/// - B. Smith, P. Bjørstad, and W. Gropp, *Domain Decomposition: Parallel Multilevel Methods for
///   Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
/// - A. Toselli and O. Widlund, *Domain Decomposition Methods — Algorithms and Theory*, Springer,
///   2005.
pub struct DistRasPreconditioner<R: Runtime, F: Float> {
    local_nrows: usize,
    num_halo: usize,
    halo: HaloExchangePlan<R>,
    lu: Option<Mutex<SparseLu<R, F>>>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistRasPreconditioner<R, F> {
    /// Construct a 1-layer overlapping Restricted Additive Schwarz preconditioner from a
    /// [`DistributedCsrMatrix`].
    ///
    /// Exchanges the sparse CSR rows for each rank's 1-hop ghost vertices across `comm`, builds
    /// the extended overlapping CSR matrix `A_{Ω_p'}` of order `local_nrows + num_halo`, and
    /// computes its exact GPU multifrontal LU factorization with AMD fill-reducing ordering.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL [`ComputeClient`] for the calling rank's GPU.
    /// - `comm`: [`Communicator`] spanning all `P` ranks.
    /// - `a`: Distributed CSR matrix whose local and 1-hop halo rows define the overlapping
    ///   subdomains.
    ///
    /// # Returns
    ///
    /// A [`DistRasPreconditioner`] ready for use with [`dist_gmres_solve`] or
    /// [`dist_bicgstab_solve`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::SingularMatrix`] if any rank's extended overlapping submatrix
    ///   `A_{Ω_p'}` is singular.
    /// - [`LibreSparseError::InvalidCsr`] if assembling the overlapping CSR matrix fails.
    /// - [`LibreSparseError::DeviceError`] if collective `Alltoallv` row exchange or GPU
    ///   factorization fails.
    ///
    /// # References
    ///
    /// - X.-C. Cai and M. Sarkis, "A restricted additive Schwarz preconditioner for general sparse
    ///   linear systems," *SIAM J. Sci. Comput.*, 21(2):792–797, 1999.
    pub fn from_distributed_csr(
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        a: &DistributedCsrMatrix<R, F>,
    ) -> Result<Self> {
        let p_size = comm.size();
        let lm = a.local_nrows();
        let nh = a.halo.num_halo();
        let n_ext = lm + nh;
        let r0 = a.row_partition.row_start();
        let r1 = a.row_partition.row_end();

        let send_indices_host = if a.halo.total_send == 0 {
            Vec::new()
        } else {
            a.halo.send_local_indices.to_vec(client)?
        };
        let send_local_indices = if send_indices_host.is_empty() {
            DeviceVec::zeros(client, 0)
        } else {
            DeviceVec::from_slice(client, &send_indices_host)
        };
        let halo_copy = HaloExchangePlan {
            send_local_indices,
            send_counts: a.halo.send_counts.clone(),
            send_displs: a.halo.send_displs.clone(),
            recv_counts: a.halo.recv_counts.clone(),
            recv_displs: a.halo.recv_displs.clone(),
            total_send: a.halo.total_send,
            total_recv: a.halo.total_recv,
            halo_global_cols: a.halo.halo_global_cols.clone(),
        };

        // 1. Exchange row lengths (nnz per requested row) for the halo rows.
        let mut send_row_nnz = Vec::with_capacity(a.halo.total_send);
        for &loc_row_u32 in &send_indices_host {
            let lr = loc_row_u32 as usize;
            let len = (a.local_row_ptr[lr + 1] - a.local_row_ptr[lr]) as usize;
            send_row_nnz.push(len);
        }
        let u_bytes = size_of::<usize>();
        let sc_nnz: Vec<usize> = a.halo.send_counts.iter().map(|&c| c * u_bytes).collect();
        let sd_nnz: Vec<usize> = a.halo.send_displs.iter().map(|&d| d * u_bytes).collect();
        let rc_nnz: Vec<usize> = a.halo.recv_counts.iter().map(|&c| c * u_bytes).collect();
        let rd_nnz: Vec<usize> = a.halo.recv_displs.iter().map(|&d| d * u_bytes).collect();
        let mut recv_row_nnz = vec![0usize; nh];
        comm.alltoallv_bytes(
            as_bytes(&send_row_nnz),
            &sc_nnz,
            &sd_nnz,
            as_bytes_mut(&mut recv_row_nnz),
            &rc_nnz,
            &rd_nnz,
        )?;

        // 2. Pack and exchange the column indices & values of the requested halo rows.
        let mut send_entry_counts = vec![0usize; p_size];
        let mut send_entry_displs = vec![0usize; p_size];
        let mut total_send_entries = 0usize;
        for q in 0..p_size {
            send_entry_displs[q] = total_send_entries;
            let s = a.halo.send_displs[q];
            let e = s + a.halo.send_counts[q];
            let sum: usize = send_row_nnz[s..e].iter().sum();
            send_entry_counts[q] = sum;
            total_send_entries += sum;
        }
        let mut recv_entry_counts = vec![0usize; p_size];
        let mut recv_entry_displs = vec![0usize; p_size];
        let mut total_recv_entries = 0usize;
        for q in 0..p_size {
            recv_entry_displs[q] = total_recv_entries;
            let s = a.halo.recv_displs[q];
            let e = s + a.halo.recv_counts[q];
            let sum: usize = recv_row_nnz[s..e].iter().sum();
            recv_entry_counts[q] = sum;
            total_recv_entries += sum;
        }

        let mut send_cols = Vec::with_capacity(total_send_entries);
        let mut send_vals = Vec::with_capacity(total_send_entries);
        for &loc_row_u32 in &send_indices_host {
            let lr = loc_row_u32 as usize;
            let s = a.local_row_ptr[lr] as usize;
            let e = a.local_row_ptr[lr + 1] as usize;
            send_cols.extend_from_slice(&a.local_col_idx[s..e]);
            send_vals.extend_from_slice(&a.local_values[s..e]);
        }

        let i32_bytes = size_of::<i32>();
        let f_bytes = size_of::<F>();
        let sc_c: Vec<usize> = send_entry_counts.iter().map(|&c| c * i32_bytes).collect();
        let sd_c: Vec<usize> = send_entry_displs.iter().map(|&d| d * i32_bytes).collect();
        let rc_c: Vec<usize> = recv_entry_counts.iter().map(|&c| c * i32_bytes).collect();
        let rd_c: Vec<usize> = recv_entry_displs.iter().map(|&d| d * i32_bytes).collect();
        let mut recv_cols = vec![0i32; total_recv_entries];
        comm.alltoallv_bytes(
            as_bytes(&send_cols),
            &sc_c,
            &sd_c,
            as_bytes_mut(&mut recv_cols),
            &rc_c,
            &rd_c,
        )?;

        let sc_v: Vec<usize> = send_entry_counts.iter().map(|&c| c * f_bytes).collect();
        let sd_v: Vec<usize> = send_entry_displs.iter().map(|&d| d * f_bytes).collect();
        let rc_v: Vec<usize> = recv_entry_counts.iter().map(|&c| c * f_bytes).collect();
        let rd_v: Vec<usize> = recv_entry_displs.iter().map(|&d| d * f_bytes).collect();
        let mut recv_vals = vec![F::zero(); total_recv_entries];
        comm.alltoallv_bytes(
            as_bytes(&send_vals),
            &sc_v,
            &sd_v,
            as_bytes_mut(&mut recv_vals),
            &rc_v,
            &rd_v,
        )?;

        if n_ext == 0 {
            return Ok(Self {
                local_nrows: 0,
                num_halo: 0,
                halo: halo_copy,
                lu: None,
            });
        }

        // 3. Assemble overlapping CSR matrix A_ext on indices 0..lm (owned) ++ lm..lm+nh (halo).
        let map_col = |gcol: usize| -> Option<i32> {
            if gcol >= r0 && gcol < r1 {
                Some((gcol - r0) as i32)
            } else {
                a.halo
                    .halo_global_cols
                    .binary_search(&gcol)
                    .ok()
                    .map(|h| (lm + h) as i32)
            }
        };

        let mut ext_rp = Vec::with_capacity(n_ext + 1);
        let mut ext_ci = Vec::new();
        let mut ext_vals = Vec::new();
        ext_rp.push(0i32);

        for lr in 0..lm {
            let s = a.local_row_ptr[lr] as usize;
            let e = a.local_row_ptr[lr + 1] as usize;
            let mut row_entries: Vec<(i32, F)> = Vec::with_capacity(e - s);
            for idx in s..e {
                if let Some(lc) = map_col(a.local_col_idx[idx] as usize) {
                    row_entries.push((lc, a.local_values[idx]));
                }
            }
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in row_entries {
                ext_ci.push(c);
                ext_vals.push(v);
            }
            ext_rp.push(ext_ci.len() as i32);
        }

        let mut off = 0usize;
        for &rnnz in &recv_row_nnz {
            let mut row_entries: Vec<(i32, F)> = Vec::new();
            for k in 0..rnnz {
                let gcol = recv_cols[off + k] as usize;
                if let Some(lc) = map_col(gcol) {
                    row_entries.push((lc, recv_vals[off + k]));
                }
            }
            off += rnnz;
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in row_entries {
                ext_ci.push(c);
                ext_vals.push(v);
            }
            ext_rp.push(ext_ci.len() as i32);
        }

        let a_ext = CsrMatrix::from_host(client, n_ext, n_ext, &ext_rp, &ext_ci, &ext_vals)?;
        let mut lu = SparseLu::analyze_csr(client, &a_ext, Ordering::Amd)?;
        lu.factorize(client, &a_ext)?;

        Ok(Self {
            local_nrows: lm,
            num_halo: nh,
            halo: halo_copy,
            lu: Some(Mutex::new(lu)),
        })
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedPreconditioner<R, F>
    for DistRasPreconditioner<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        r: &DistributedVec<R, F>,
        z: &mut DistributedVec<R, F>,
    ) -> Result<()> {
        let Some(lu_mtx) = &self.lu else {
            if comm.size() > 1 {
                let _ = self.halo.exchange_vec(client, comm, r.local())?;
            }
            return Ok(());
        };
        let mut lu = lu_mtx
            .lock()
            .map_err(|_| LibreSparseError::DeviceError("RAS LU lock poisoned".into()))?;
        if self.num_halo == 0 && comm.size() == 1 {
            return lu.solve(client, r.local(), z.local_mut());
        }
        let r_halo = self.halo.exchange_vec(client, comm, r.local())?;
        let n_ext = self.local_nrows + self.num_halo;
        let r_ext = DeviceVec::<R, F>::zeros(client, n_ext);
        let (cc, cd) = launch_config_1d(n_ext);
        unsafe {
            concat_two_vecs_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                r.local().as_array_arg(),
                r_halo.as_array_arg(),
                r_ext.as_array_arg(),
                self.local_nrows as u32,
                self.num_halo as u32,
            );
        }
        let mut z_ext = DeviceVec::<R, F>::zeros(client, n_ext);
        lu.solve(client, &r_ext, &mut z_ext)?;
        if self.local_nrows > 0 {
            let (cc2, cd2) = launch_config_1d(self.local_nrows);
            unsafe {
                copy_prefix_kernel::launch_unchecked::<F, R>(
                    client,
                    cc2,
                    cd2,
                    z_ext.as_array_arg(),
                    z.local_mut().as_array_arg(),
                    self.local_nrows as u32,
                );
            }
        }
        Ok(())
    }
}

// ============================================================================
// Distributed Krylov Solvers (PCG, GMRES(m), BiCGSTAB)
// ============================================================================

/// Solves a distributed symmetric positive-definite (SPD) linear system `A x = b` using
/// Preconditioned Conjugate Gradient (`PCG`).
///
/// Implements the standard preconditioned Conjugate Gradient recurrence over a
/// [`RowPartition`]-distributed operator [`DistributedLinearOperator`] and SPD
/// [`DistributedPreconditioner`]. Each iteration requires:
///
/// 1. One distributed operator application `A p` (with halo exchange),
/// 2. One distributed preconditioner application `M⁻¹ r`,
/// 3. Three scalar global `Allreduce` reductions (`pᵀ A p`, `‖r‖₂`, and `rᵀ z`), plus local
///    GPU `axpy` / `scal` updates.
///
/// Convergence is tested against the combined stopping criterion
/// `‖r_k‖₂ ≤ max(config.atol, config.rtol · ‖b‖₂)` in the global Euclidean norm. If a
/// non-positive curvature `pᵀ A p ≤ 0` or a non-finite inner product is encountered
/// (indicating an indefinite operator or preconditioner), the solver terminates early and
/// returns `Ok(SolveReport { converged: false, .. })` rather than failing with an error.
///
/// # Parameters
/// - `client`: CubeCL compute client for the rank's GPU.
/// - `comm`: Communicator shared across all participating ranks.
/// - `a`: Distributed symmetric positive-definite linear operator `A`.
/// - `precond`: Distributed SPD preconditioner approximating `A⁻¹` (e.g.,
///   [`DistIdentityPreconditioner`], [`DistJacobiPreconditioner`], or a symmetric
///   [`DistBlockJacobiPreconditioner`]).
/// - `b`: Distributed right-hand side vector `b`, matching `a.partition()`.
/// - `x`: Distributed solution vector containing the initial guess on entry and overwritten
///   in place with the approximate solution on exit; must match `a.partition()`.
/// - `config`: Iteration limit and relative/absolute convergence tolerances ([`IterativeConfig`]).
///
/// # Returns
/// A [`SolveReport`] with convergence status, iteration count, initial and final global
/// residual norms, and relative residual `‖r‖₂ / max(‖b‖₂, 1)`.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `config.validate()` fails or if `b` or `x` does
///   not share `a.partition()`.
/// - Propagates any operator, preconditioner, GPU kernel, or communicator collective errors.
///
/// # References
/// - M. R. Hestenes and E. Stiefel, *Methods of Conjugate Gradients for Solving Linear
///   Systems*, Journal of Research of the National Bureau of Standards, 49(6):409–436, 1952.
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003,
///   Algorithm 9.1 (Preconditioned Conjugate Gradient).
pub fn dist_pcg_solve<R, F, A, M>(
    client: &ComputeClient<R>,
    comm: &dyn Communicator,
    a: &A,
    precond: &M,
    b: &DistributedVec<R, F>,
    x: &mut DistributedVec<R, F>,
    config: IterativeConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: DistributedLinearOperator<R, F>,
    M: DistributedPreconditioner<R, F>,
{
    config.validate()?;
    let part = a.partition().clone();
    if b.partition() != &part || x.partition() != &part {
        return Err(LibreSparseError::InvalidConfig(
            "dist_pcg_solve: partition mismatch".into(),
        ));
    }

    let b_norm = dist_nrm2(client, comm, b)?;
    let tol = config.atol.max(config.rtol * b_norm);

    let mut r = DistributedVec::zeros(client, part.clone());
    let mut z = DistributedVec::zeros(client, part.clone());
    let mut p = DistributedVec::zeros(client, part.clone());
    let mut ap = DistributedVec::zeros(client, part);

    a.apply(client, comm, x, &mut ap)?;
    r.copy_from(client, b)?;
    dist_axpy(client, f_from_f64(-1.0), &ap, &mut r)?;

    let r0_norm = dist_nrm2(client, comm, &r)?;
    let denom = if b_norm > 0.0 { b_norm } else { 1.0 };
    if r0_norm <= tol {
        return Ok(SolveReport {
            converged: true,
            iterations: 0,
            residual_norm: r0_norm,
            initial_residual_norm: r0_norm,
            relative_residual: r0_norm / denom,
        });
    }

    precond.apply(client, comm, &r, &mut z)?;
    p.copy_from(client, &z)?;
    let mut rho = dist_dot(client, comm, &r, &z)?;
    let mut r_norm = r0_norm;

    for iter in 1..=config.max_iters {
        a.apply(client, comm, &p, &mut ap)?;
        let pap = dist_dot(client, comm, &p, &ap)?;
        if !pap.is_finite() || pap <= 0.0 {
            return Ok(SolveReport {
                converged: false,
                iterations: iter,
                residual_norm: r_norm,
                initial_residual_norm: r0_norm,
                relative_residual: r_norm / denom,
            });
        }
        let alpha = rho / pap;
        dist_axpy(client, f_from_f64(alpha), &p, x)?;
        dist_axpy(client, f_from_f64(-alpha), &ap, &mut r)?;

        r_norm = dist_nrm2(client, comm, &r)?;
        if r_norm <= tol {
            return Ok(SolveReport {
                converged: true,
                iterations: iter,
                residual_norm: r_norm,
                initial_residual_norm: r0_norm,
                relative_residual: r_norm / denom,
            });
        }

        precond.apply(client, comm, &r, &mut z)?;
        let rho_new = dist_dot(client, comm, &r, &z)?;
        if !rho_new.is_finite() || rho.abs() <= 0.0 {
            return Ok(SolveReport {
                converged: false,
                iterations: iter,
                residual_norm: r_norm,
                initial_residual_norm: r0_norm,
                relative_residual: r_norm / denom,
            });
        }
        let beta = rho_new / rho;
        dist_scal(client, f_from_f64(beta), &mut p)?;
        dist_axpy(client, F::one(), &z, &mut p)?;
        rho = rho_new;
    }

    Ok(SolveReport {
        converged: r_norm <= tol,
        iterations: config.max_iters,
        residual_norm: r_norm,
        initial_residual_norm: r0_norm,
        relative_residual: r_norm / denom,
    })
}

/// Solves a general non-symmetric distributed linear system `A x = b` using restarted
/// right-preconditioned `GMRES(m)` with single-collective batched Classical Gram–Schmidt
/// orthogonalization.
///
/// Builds an Arnoldi basis `V_m = [v_0, …, v_{m-1}]` for the right-preconditioned Krylov
/// subspace `K_m(A M⁻¹, r_0)` so that the Arnoldi residual norm tracks the true unpreconditioned
/// residual `‖b - A x_k‖₂` directly. To minimize distributed collective latency, each Arnoldi
/// step batches all `j + 1` local inner products `v_iᵀ w` into a **single** `Allreduce` via
/// [`Communicator::allreduce_sum_f64`] (instead of `j + 1` sequential reductions as in
/// Modified Gram–Schmidt). When `config.reorthogonalize` is enabled, a second batched
/// Classical Gram–Schmidt pass (`CGS2`) is performed to maintain near-machine-precision
/// orthogonality with only two collectives per Arnoldi step.
///
/// The upper Hessenberg least-squares problem is updated incrementally on the host using
/// Givens rotations; at convergence or restart `m`, the triangular system is back-solved, the
/// preconditioned update `x ← x + M⁻¹ (V_k y)` is applied, and the true residual `b - A x`
/// is recomputed to guard against finite-precision drift.
///
/// # Parameters
/// - `client`: CubeCL compute client for the rank's GPU.
/// - `comm`: Communicator shared across all participating ranks.
/// - `a`: Distributed linear operator `A` (may be non-symmetric or indefinite).
/// - `precond`: Distributed right preconditioner `M⁻¹` (e.g., [`DistBlockJacobiPreconditioner`],
///   [`DistRasPreconditioner`], [`DistJacobiPreconditioner`], or
///   [`DistIdentityPreconditioner`]).
/// - `b`: Distributed right-hand side vector `b`, matching `a.partition()`.
/// - `x`: Distributed solution vector containing the initial guess on entry and overwritten
///   in place with the approximate solution on exit; must match `a.partition()`.
/// - `config`: Restart dimension `m`, maximum total iterations, tolerances, and `CGS2`
///   reorthogonalization toggle ([`GmresConfig`]).
///
/// # Returns
/// A [`SolveReport`] containing convergence status (checked against the recomputed true
/// residual `‖b - A x‖₂ ≤ max(config.atol, config.rtol · ‖b‖₂)`), total Arnoldi iterations,
/// initial and final residual norms, and relative residual.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `config.restart == 0` or if `b` or `x` does not
///   share `a.partition()`.
/// - Propagates any operator, preconditioner, GPU kernel, host-transfer, or communicator
///   collective errors.
///
/// # References
/// - Y. Saad and M. H. Schultz, *GMRES: A Generalized Minimal Residual Algorithm for Solving
///   Nonsymmetric Linear Systems*, SIAM J. Sci. Stat. Comput., 7(3):856–869, 1986.
/// - J. W. Daniel, W. B. Gragg, L. Kaufman, and G. W. Stewart, *Reorthogonalization and
///   Stable Algorithms for Updating the Gram-Schmidt QR Factorization*, Math. Comp.,
///   30(136):772–795, 1976.
/// - L. Giraud, J. Langou, and M. Rozložník, *The Loss of Orthogonality in the Gram-Schmidt
///   Orthogonalization Process*, Computers & Mathematics with Applications, 50(7):1069–1075,
///   2005.
pub fn dist_gmres_solve<R, F, A, M>(
    client: &ComputeClient<R>,
    comm: &dyn Communicator,
    a: &A,
    precond: &M,
    b: &DistributedVec<R, F>,
    x: &mut DistributedVec<R, F>,
    config: GmresConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: DistributedLinearOperator<R, F>,
    M: DistributedPreconditioner<R, F>,
{
    let part = a.partition().clone();
    if b.partition() != &part || x.partition() != &part {
        return Err(LibreSparseError::InvalidConfig(
            "dist_gmres_solve: partition mismatch".into(),
        ));
    }
    if config.restart == 0 {
        return Err(LibreSparseError::InvalidConfig(
            "GmresConfig::restart must be >= 1".into(),
        ));
    }

    let b_norm = dist_nrm2(client, comm, b)?;
    let tol = config.atol.max(config.rtol * b_norm);
    let denom = if b_norm > 0.0 { b_norm } else { 1.0 };

    let mut w = DistributedVec::zeros(client, part.clone());
    let mut z = DistributedVec::zeros(client, part.clone());
    let mut r = DistributedVec::zeros(client, part.clone());

    a.apply(client, comm, x, &mut w)?;
    r.copy_from(client, b)?;
    dist_axpy(client, f_from_f64(-1.0), &w, &mut r)?;

    let r0_norm = dist_nrm2(client, comm, &r)?;
    if r0_norm <= tol {
        return Ok(SolveReport {
            converged: true,
            iterations: 0,
            residual_norm: r0_norm,
            initial_residual_norm: r0_norm,
            relative_residual: r0_norm / denom,
        });
    }

    let m = config.restart;
    let mut v_basis: Vec<DistributedVec<R, F>> = (0..=m)
        .map(|_| DistributedVec::zeros(client, part.clone()))
        .collect();
    let mut total_iters = 0usize;
    let mut res_norm = r0_norm;

    while total_iters < config.max_iters {
        let beta = res_norm;
        if beta <= tol {
            break;
        }
        v_basis[0].copy_from(client, &r)?;
        dist_scal(client, f_from_f64(1.0 / beta), &mut v_basis[0])?;

        let mut h_mat = vec![0.0f64; (m + 1) * m];
        let mut cs = vec![0.0f64; m];
        let mut sn = vec![0.0f64; m];
        let mut g = vec![0.0f64; m + 1];
        g[0] = beta;

        let mut k_done = 0usize;
        let mut converged_inner = false;

        for j in 0..m {
            if total_iters >= config.max_iters {
                break;
            }
            total_iters += 1;
            k_done = j + 1;

            precond.apply(client, comm, &v_basis[j], &mut z)?;
            a.apply(client, comm, &z, &mut w)?;

            // Classical Gram-Schmidt (batched single Allreduce over j+1 inner products).
            let mut local_dots = vec![0.0f64; j + 1];
            let mut global_dots = vec![0.0f64; j + 1];
            for i in 0..=j {
                local_dots[i] = if w.local_len() == 0 {
                    0.0
                } else {
                    dot(client, v_basis[i].local(), w.local())?
                        .to_host(client)?
                        .to_f64()
                        .unwrap_or(0.0)
                };
            }
            comm.allreduce_sum_f64(&local_dots, &mut global_dots)?;
            for i in 0..=j {
                h_mat[j * (m + 1) + i] = global_dots[i];
                dist_axpy(client, f_from_f64(-global_dots[i]), &v_basis[i], &mut w)?;
            }

            if config.reorthogonalize {
                for i in 0..=j {
                    local_dots[i] = if w.local_len() == 0 {
                        0.0
                    } else {
                        dot(client, v_basis[i].local(), w.local())?
                            .to_host(client)?
                            .to_f64()
                            .unwrap_or(0.0)
                    };
                }
                comm.allreduce_sum_f64(&local_dots, &mut global_dots)?;
                for i in 0..=j {
                    h_mat[j * (m + 1) + i] += global_dots[i];
                    dist_axpy(client, f_from_f64(-global_dots[i]), &v_basis[i], &mut w)?;
                }
            }

            let h_next = dist_nrm2(client, comm, &w)?;
            h_mat[j * (m + 1) + (j + 1)] = h_next;
            if h_next > 0.0 {
                v_basis[j + 1].copy_from(client, &w)?;
                dist_scal(client, f_from_f64(1.0 / h_next), &mut v_basis[j + 1])?;
            }

            for i in 0..j {
                let h_ij = h_mat[j * (m + 1) + i];
                let h_i1j = h_mat[j * (m + 1) + (i + 1)];
                h_mat[j * (m + 1) + i] = cs[i] * h_ij + sn[i] * h_i1j;
                h_mat[j * (m + 1) + (i + 1)] = -sn[i] * h_ij + cs[i] * h_i1j;
            }
            let a_g = h_mat[j * (m + 1) + j];
            let b_g = h_mat[j * (m + 1) + (j + 1)];
            let r_g = a_g.hypot(b_g);
            if r_g > 0.0 {
                cs[j] = a_g / r_g;
                sn[j] = b_g / r_g;
            } else {
                cs[j] = 1.0;
                sn[j] = 0.0;
            }
            h_mat[j * (m + 1) + j] = cs[j] * a_g + sn[j] * b_g;
            h_mat[j * (m + 1) + (j + 1)] = 0.0;

            let g_j = g[j];
            g[j] = cs[j] * g_j;
            g[j + 1] = -sn[j] * g_j;

            res_norm = g[j + 1].abs();
            if res_norm <= tol || h_next == 0.0 {
                converged_inner = res_norm <= tol;
                break;
            }
        }

        let mut y_sol = vec![0.0f64; k_done];
        for i in (0..k_done).rev() {
            let mut sum = g[i];
            for j in (i + 1)..k_done {
                sum -= h_mat[j * (m + 1) + i] * y_sol[j];
            }
            let diag = h_mat[i * (m + 1) + i];
            y_sol[i] = if diag.abs() > 0.0 { sum / diag } else { 0.0 };
        }

        dist_scal(client, F::zero(), &mut w)?;
        for (i, &yi) in y_sol.iter().enumerate() {
            dist_axpy(client, f_from_f64(yi), &v_basis[i], &mut w)?;
        }
        precond.apply(client, comm, &w, &mut z)?;
        dist_axpy(client, F::one(), &z, x)?;

        a.apply(client, comm, x, &mut w)?;
        r.copy_from(client, b)?;
        dist_axpy(client, f_from_f64(-1.0), &w, &mut r)?;
        res_norm = dist_nrm2(client, comm, &r)?;

        if res_norm <= tol || converged_inner {
            return Ok(SolveReport {
                converged: res_norm <= tol,
                iterations: total_iters,
                residual_norm: res_norm,
                initial_residual_norm: r0_norm,
                relative_residual: res_norm / denom,
            });
        }
    }

    Ok(SolveReport {
        converged: res_norm <= tol,
        iterations: total_iters,
        residual_norm: res_norm,
        initial_residual_norm: r0_norm,
        relative_residual: res_norm / denom,
    })
}

/// Solves a general non-symmetric distributed linear system `A x = b` using
/// right-preconditioned Biconjugate Gradient Stabilized (`BiCGSTAB`).
///
/// Combines short-recurrence Petrov–Galerkin Krylov updates (requiring constant `O(n_local)`
/// workspace regardless of iteration count, unlike `GMRES(m)`) with a local 1-step minimal
/// residual (`GMRES(1)`) stabilization pass per iteration. Each iteration performs two
/// preconditioner applications (`M⁻¹ p`, `M⁻¹ s`), two distributed operator applications
/// (`A p̂`, `A ŝ`), and batches the stabilization inner products `(tᵀ s, tᵀ t)` into a single
/// 2-element [`Communicator::allreduce_sum_f64`] collective to reduce synchronization latency.
///
/// Convergence is checked both at the half-step (`‖s‖₂ ≤ tol`) and at the full step
/// (`‖r‖₂ ≤ tol`) where `tol = max(config.atol, config.rtol · ‖b‖₂)`. If a Lanczos or
/// stabilization breakdown occurs (`|ρ| ≤ 1e-300`, `|r̂ᵀ v| ≤ 1e-300`, `tᵀ t ≤ 1e-300`, or
/// `|ω| ≤ 1e-300`), the solver stops cleanly and returns
/// `Ok(SolveReport { converged: false, .. })`.
///
/// # Parameters
/// - `client`: CubeCL compute client for the rank's GPU.
/// - `comm`: Communicator shared across all participating ranks.
/// - `a`: Distributed linear operator `A` (may be non-symmetric or indefinite).
/// - `precond`: Distributed right preconditioner `M⁻¹` (e.g., [`DistBlockJacobiPreconditioner`],
///   [`DistRasPreconditioner`], [`DistJacobiPreconditioner`], or
///   [`DistIdentityPreconditioner`]).
/// - `b`: Distributed right-hand side vector `b`, matching `a.partition()`.
/// - `x`: Distributed solution vector containing the initial guess on entry and overwritten
///   in place with the approximate solution on exit; must match `a.partition()`.
/// - `config`: Iteration limit and relative/absolute convergence tolerances ([`IterativeConfig`]).
///
/// # Returns
/// A [`SolveReport`] reporting convergence status, iteration count, initial and final global
/// residual norms, and relative residual `‖r‖₂ / max(‖b‖₂, 1)`.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `config.validate()` fails or if `b` or `x` does
///   not share `a.partition()`.
/// - Propagates any operator, preconditioner, GPU kernel, host-transfer, or communicator
///   collective errors.
///
/// # References
/// - H. A. van der Vorst, *Bi-CGSTAB: A Fast and Smoothly Converging Variant of Bi-CG for the
///   Solution of Nonsymmetric Linear Systems*, SIAM J. Sci. Stat. Comput., 13(2):631–644, 1992.
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003,
///   Algorithm 7.7 (Preconditioned BiCGSTAB).
pub fn dist_bicgstab_solve<R, F, A, M>(
    client: &ComputeClient<R>,
    comm: &dyn Communicator,
    a: &A,
    precond: &M,
    b: &DistributedVec<R, F>,
    x: &mut DistributedVec<R, F>,
    config: IterativeConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: DistributedLinearOperator<R, F>,
    M: DistributedPreconditioner<R, F>,
{
    config.validate()?;
    let part = a.partition().clone();
    if b.partition() != &part || x.partition() != &part {
        return Err(LibreSparseError::InvalidConfig(
            "dist_bicgstab_solve: partition mismatch".into(),
        ));
    }

    let b_norm = dist_nrm2(client, comm, b)?;
    let tol = config.atol.max(config.rtol * b_norm);
    let denom = if b_norm > 0.0 { b_norm } else { 1.0 };

    let mut r = DistributedVec::zeros(client, part.clone());
    let mut r_hat = DistributedVec::zeros(client, part.clone());
    let mut p = DistributedVec::zeros(client, part.clone());
    let mut p_hat = DistributedVec::zeros(client, part.clone());
    let mut v = DistributedVec::zeros(client, part.clone());
    let mut s = DistributedVec::zeros(client, part.clone());
    let mut s_hat = DistributedVec::zeros(client, part.clone());
    let mut t = DistributedVec::zeros(client, part);

    a.apply(client, comm, x, &mut v)?;
    r.copy_from(client, b)?;
    dist_axpy(client, f_from_f64(-1.0), &v, &mut r)?;

    let r0_norm = dist_nrm2(client, comm, &r)?;
    if r0_norm <= tol {
        return Ok(SolveReport {
            converged: true,
            iterations: 0,
            residual_norm: r0_norm,
            initial_residual_norm: r0_norm,
            relative_residual: r0_norm / denom,
        });
    }

    r_hat.copy_from(client, &r)?;
    let mut rho_prev = 1.0f64;
    let mut alpha = 1.0f64;
    let mut omega = 1.0f64;
    let mut r_norm = r0_norm;

    for iter in 1..=config.max_iters {
        let rho = dist_dot(client, comm, &r_hat, &r)?;
        if !rho.is_finite() || rho.abs() <= 1e-300 {
            return Ok(SolveReport {
                converged: false,
                iterations: iter,
                residual_norm: r_norm,
                initial_residual_norm: r0_norm,
                relative_residual: r_norm / denom,
            });
        }

        if iter == 1 {
            p.copy_from(client, &r)?;
        } else {
            let beta = (rho / rho_prev) * (alpha / omega);
            dist_axpy(client, f_from_f64(-omega), &v, &mut p)?;
            dist_scal(client, f_from_f64(beta), &mut p)?;
            dist_axpy(client, F::one(), &r, &mut p)?;
        }

        precond.apply(client, comm, &p, &mut p_hat)?;
        a.apply(client, comm, &p_hat, &mut v)?;

        let rhat_v = dist_dot(client, comm, &r_hat, &v)?;
        if !rhat_v.is_finite() || rhat_v.abs() <= 1e-300 {
            return Ok(SolveReport {
                converged: false,
                iterations: iter,
                residual_norm: r_norm,
                initial_residual_norm: r0_norm,
                relative_residual: r_norm / denom,
            });
        }
        alpha = rho / rhat_v;

        s.copy_from(client, &r)?;
        dist_axpy(client, f_from_f64(-alpha), &v, &mut s)?;
        let s_norm = dist_nrm2(client, comm, &s)?;
        if s_norm <= tol {
            dist_axpy(client, f_from_f64(alpha), &p_hat, x)?;
            return Ok(SolveReport {
                converged: true,
                iterations: iter,
                residual_norm: s_norm,
                initial_residual_norm: r0_norm,
                relative_residual: s_norm / denom,
            });
        }

        precond.apply(client, comm, &s, &mut s_hat)?;
        a.apply(client, comm, &s_hat, &mut t)?;

        let local_pair = if t.local_len() == 0 {
            [0.0f64, 0.0f64]
        } else {
            [
                dot(client, t.local(), s.local())?
                    .to_host(client)?
                    .to_f64()
                    .unwrap_or(0.0),
                dot(client, t.local(), t.local())?
                    .to_host(client)?
                    .to_f64()
                    .unwrap_or(0.0),
            ]
        };
        let mut global_pair = [0.0f64; 2];
        comm.allreduce_sum_f64(&local_pair, &mut global_pair)?;
        let ts = global_pair[0];
        let tt = global_pair[1];
        if !tt.is_finite() || tt <= 1e-300 {
            return Ok(SolveReport {
                converged: false,
                iterations: iter,
                residual_norm: s_norm,
                initial_residual_norm: r0_norm,
                relative_residual: s_norm / denom,
            });
        }
        omega = ts / tt;

        dist_axpy(client, f_from_f64(alpha), &p_hat, x)?;
        dist_axpy(client, f_from_f64(omega), &s_hat, x)?;

        r.copy_from(client, &s)?;
        dist_axpy(client, f_from_f64(-omega), &t, &mut r)?;

        r_norm = dist_nrm2(client, comm, &r)?;
        if r_norm <= tol {
            return Ok(SolveReport {
                converged: true,
                iterations: iter,
                residual_norm: r_norm,
                initial_residual_norm: r0_norm,
                relative_residual: r_norm / denom,
            });
        }
        if omega.abs() <= 1e-300 {
            return Ok(SolveReport {
                converged: false,
                iterations: iter,
                residual_norm: r_norm,
                initial_residual_norm: r0_norm,
                relative_residual: r_norm / denom,
            });
        }
        rho_prev = rho;
    }

    Ok(SolveReport {
        converged: r_norm <= tol,
        iterations: config.max_iters,
        residual_norm: r_norm,
        initial_residual_norm: r0_norm,
        relative_residual: r_norm / denom,
    })
}
