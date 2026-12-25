//! Multi-GPU and distributed communication primitives ([`Communicator`], [`SingleRankComm`],
//! [`InProcessComm`], [`MpiComm`], CUDA NVLink/PCIe P2P transport, and [`MultiGpuContext`]).
//!
//! This module abstracts collective and irregular sparse data exchange across three deployment
//! topologies:
//! - **Single-GPU (`P = 1`)**: [`SingleRankComm`] provides zero-overhead local copies with no
//!   locks, barriers, or external libraries.
//! - **Single-node multi-GPU (`P = 2..8`)**: [`InProcessComm`] and [`MultiGpuContext`] coordinate
//!   multiple GPUs within a single process via scoped OS threads and a low-latency hybrid
//!   spin-then-yield barrier. On CUDA systems with peer access (NVLink or shared PCIe root
//!   complex), `InProcessComm::new_cuda_p2p` enables zero-host-copy `cuMemcpyPeerAsync`
//!   device-to-device halo transfers.
//! - **Multi-node clusters (MPI)**: [`MpiComm`] dynamically loads `libmpi.so` at runtime via
//!   `dlopen`, supporting both OpenMPI and MPICH / Intel MPI ABIs with zero compile-time MPI
//!   dependency.
//!
//! # References
//!
//! - Message Passing Interface Forum, *MPI: A Message-Passing Interface Standard*, Version 4.0,
//!   2021.
//! - S. Balay et al., *PETSc/TAO Users Manual*, Argonne National Laboratory, 2024.
//! - M. A. Heroux et al., "An overview of the Trilinos project," *ACM Trans. Math. Softw.*,
//!   31(3):397–423, 2005.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cubecl::prelude::*;

use crate::error::{LibreSparseError, Result};

// ============================================================================
// Communicator Trait
// ============================================================================

/// Collective and irregular all-to-all communication backend for distributed and multi-GPU
/// linear algebra.
///
/// Commonly used to decouple distributed sparse BLAS ([`crate::distributed::spblas`]) and
/// domain-decomposition direct solvers ([`crate::distributed::direct`]) from the underlying
/// transport layer so the same solver code runs unchanged on a single GPU, a multi-GPU NVLink
/// workstation, or an MPI cluster.
///
/// Ranks are indexed `0, 1, …, P - 1` where `P = self.size()`. Every collective method
/// (`barrier`, `allreduce_*`, `bcast_bytes`, `allgatherv_bytes`, `alltoallv_bytes`,
/// `try_cuda_p2p_alltoallv`) must be called simultaneously by all `P` ranks in the communicator
/// group.
///
/// # Implementations
///
/// - [`SingleRankComm`]: zero-overhead single-GPU communicator (`size == 1`).
/// - [`InProcessComm`]: multi-GPU communicator inside a single process (threaded across distinct
///   GPUs, with automatic CUDA NVLink / PCIe P2P `cuMemcpyPeerAsync` fast path when available and
///   host-staged fallback on Vulkan/WGPU or single-GPU topologies).
/// - [`MpiComm`]: multi-process / multi-node MPI communicator loaded dynamically from `libmpi.so`
///   (supports both OpenMPI and MPICH ABIs with zero compile-time MPI dependency).
///
/// # References
///
/// - Message Passing Interface Forum, *MPI: A Message-Passing Interface Standard*, Version 4.0,
///   2021.
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 11).
pub trait Communicator: Send + Sync {
    /// Return the zero-based rank index of the calling worker in `0..self.size()`.
    ///
    /// # Returns
    ///
    /// This worker's unique rank `p ∈ {0, …, P - 1}` within the communicator group.
    fn rank(&self) -> usize;

    /// Return the total number of ranks `P ≥ 1` in this communicator group.
    ///
    /// # Returns
    ///
    /// Communicator size `P`.
    fn size(&self) -> usize;

    /// Synchronize all ranks in the communicator until every rank has entered the barrier.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all `P` ranks have reached the barrier.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if the underlying transport (e.g., `MPI_Barrier`) fails
    ///   or is unavailable on the current platform.
    fn barrier(&self) -> Result<()>;

    /// Compute the element-wise global sum reduction `global[i] = Σ_{p=0}^{P-1} local_p[i]`
    /// across all ranks for `f64` slices.
    ///
    /// Used for distributed dot products, Euclidean norms, GMRES orthogonalization inner
    /// products, and double-precision Schur-complement matrix reductions.
    ///
    /// # Parameters
    ///
    /// - `local`: This rank's input slice of length `k`.
    /// - `global`: Output slice of length `k` receiving the element-wise sum across all ranks.
    ///
    /// # Returns
    ///
    /// `Ok(())` after `global` holds the identical reduced sum on every rank.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `local.len() != global.len()`.
    /// - [`LibreSparseError::DeviceError`] if the transport backend fails (e.g., poisoned
    ///   in-process mutex or non-zero `MPI_Allreduce` status).
    fn allreduce_sum_f64(&self, local: &[f64], global: &mut [f64]) -> Result<()>;

    /// Compute the element-wise global sum reduction `global[i] = Σ_{p=0}^{P-1} local_p[i]`
    /// across all ranks for `f32` slices.
    ///
    /// Used for single-precision Schur-complement matrix and right-hand-side reductions.
    ///
    /// # Parameters
    ///
    /// - `local`: This rank's input slice of length `k`.
    /// - `global`: Output slice of length `k` receiving the element-wise sum across all ranks.
    ///
    /// # Returns
    ///
    /// `Ok(())` after `global` holds the identical reduced sum on every rank.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `local.len() != global.len()`.
    /// - [`LibreSparseError::DeviceError`] if the transport backend fails.
    fn allreduce_sum_f32(&self, local: &[f32], global: &mut [f32]) -> Result<()>;

    /// Compute the element-wise global sum reduction `global[i] = Σ_{p=0}^{P-1} local_p[i]`
    /// across all ranks for `u64` slices.
    ///
    /// Used to accumulate global nonzero counts and exact Sylvester inertia triples
    /// `(n_pos, n_neg, n_zero)` across subdomains in distributed LDLᵀ factorizations.
    ///
    /// # Parameters
    ///
    /// - `local`: This rank's input slice of length `k`.
    /// - `global`: Output slice of length `k` receiving the element-wise sum across all ranks.
    ///
    /// # Returns
    ///
    /// `Ok(())` after `global` holds the identical reduced sum on every rank.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `local.len() != global.len()`.
    /// - [`LibreSparseError::DeviceError`] if the transport backend fails.
    fn allreduce_sum_u64(&self, local: &[u64], global: &mut [u64]) -> Result<()>;

    /// Compute the element-wise global maximum `global[i] = max_p local_p[i]` across all ranks
    /// for `f64` slices.
    ///
    /// # Parameters
    ///
    /// - `local`: This rank's input slice of length `k`.
    /// - `global`: Output slice of length `k` receiving the element-wise maximum across all ranks.
    ///
    /// # Returns
    ///
    /// `Ok(())` after `global` holds the identical reduced maxima on every rank.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `local.len() != global.len()`.
    /// - [`LibreSparseError::DeviceError`] if the transport backend fails.
    fn allreduce_max_f64(&self, local: &[f64], global: &mut [f64]) -> Result<()>;

    /// Compute the element-wise global minimum `global[i] = min_p local_p[i]` across all ranks
    /// for `i32` slices.
    ///
    /// Commonly used to propagate collective factorization success/failure flags across all ranks
    /// without deadlocking when a single rank detects a non-positive or singular pivot.
    ///
    /// # Parameters
    ///
    /// - `local`: This rank's input slice of length `k`.
    /// - `global`: Output slice of length `k` receiving the element-wise minimum across all ranks.
    ///
    /// # Returns
    ///
    /// `Ok(())` after `global` holds the identical reduced minima on every rank.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `local.len() != global.len()`.
    /// - [`LibreSparseError::DeviceError`] if the transport backend fails.
    fn allreduce_min_i32(&self, local: &[i32], global: &mut [i32]) -> Result<()>;

    /// Broadcast raw bytes in `buf` from rank `root` to every rank in the communicator.
    ///
    /// Used to distribute rank-0 interface solutions `x_Γ` to all subdomains prior to parallel
    /// interior back-substitution.
    ///
    /// # Parameters
    ///
    /// - `root`: Source rank index in `0..self.size()` whose `buf` contents are broadcast.
    /// - `buf`: On `root`, the source byte buffer; on all other ranks, the destination buffer of
    ///   matching length overwritten with `root`'s data.
    ///
    /// # Returns
    ///
    /// `Ok(())` once every rank holds a copy of `root`'s buffer.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `root >= self.size()`.
    /// - [`LibreSparseError::DimensionMismatch`] if a non-root rank supplies a buffer whose length
    ///   differs from `root`'s buffer (in [`InProcessComm`]).
    /// - [`LibreSparseError::DeviceError`] if the transport backend fails.
    fn bcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()>;

    /// Variable-size `Allgatherv` concatenating each rank's byte slice into `recv` on all ranks.
    ///
    /// Rank `r`'s contribution of `recv_counts[r]` bytes is placed contiguously at offset
    /// `Σ_{q < r} recv_counts[q]` inside `recv`. Used to assemble global vectors and matrices from
    /// 1D row-partitioned or subdomain-partitioned local slices.
    ///
    /// # Parameters
    ///
    /// - `send`: This rank's outgoing byte slice of length `recv_counts[self.rank()]`.
    /// - `recv_counts`: Slice of length `self.size()` specifying the byte count contributed by
    ///   each rank `r`.
    /// - `recv`: Destination byte buffer of length at least `Σ_r recv_counts[r]`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `recv` contains all ranks' concatenated slices on every rank.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] or [`LibreSparseError::DimensionMismatch`] if
    ///   `recv_counts.len() != self.size()` or buffer lengths do not match the declared counts.
    /// - [`LibreSparseError::DeviceError`] if the transport backend fails.
    fn allgatherv_bytes(&self, send: &[u8], recv_counts: &[usize], recv: &mut [u8]) -> Result<()>;

    /// Variable-size `Alltoallv` exchanging arbitrary byte slices between every pair of ranks.
    ///
    /// Rank `p` sends `send[send_displs[q] .. send_displs[q] + send_counts[q]]` to rank `q` and
    /// receives rank `q`'s payload into `recv[recv_displs[q] .. recv_displs[q] + recv_counts[q]]`.
    /// This is the core primitive backing sparse halo-plan discovery, host-staged halo exchanges,
    /// and Restricted Additive Schwarz overlap row exchange.
    ///
    /// # Parameters
    ///
    /// - `send`: Contiguous outgoing byte buffer containing slices for all destination ranks.
    /// - `send_counts`: Slice of length `self.size()` giving the number of bytes sent to each rank.
    /// - `send_displs`: Slice of length `self.size()` giving the byte offset in `send` for each
    ///   destination rank.
    /// - `recv`: Contiguous incoming byte buffer receiving slices from all source ranks.
    /// - `recv_counts`: Slice of length `self.size()` giving the number of bytes expected from
    ///   each rank.
    /// - `recv_displs`: Slice of length `self.size()` giving the byte offset in `recv` for each
    ///   source rank.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all peer-to-peer payloads have been delivered into `recv`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if any metadata slice length differs from
    ///   `self.size()`.
    /// - [`LibreSparseError::DimensionMismatch`] if a source rank's `send_counts[dst]` disagrees
    ///   with the destination rank's `recv_counts[src]`.
    /// - [`LibreSparseError::DeviceError`] if the transport backend fails.
    #[allow(clippy::too_many_arguments)]
    fn alltoallv_bytes(
        &self,
        send: &[u8],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [u8],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<()>;

    /// Report whether direct GPU-to-GPU CUDA peer transfers are enabled on this communicator.
    ///
    /// # Returns
    ///
    /// `true` when all distinct GPU pairs in this communicator have CUDA P2P access enabled and
    /// [`Self::try_cuda_p2p_alltoallv`] can bypass host staging; `false` otherwise.
    fn cuda_p2p_enabled(&self) -> bool {
        false
    }

    /// Return the CUDA device ordinal owned by this rank, if bound to a CUDA P2P communicator.
    ///
    /// # Returns
    ///
    /// `Some(device_id)` when constructed with explicit CUDA ordinals (e.g., via
    /// `InProcessComm::new_cuda_p2p`), or `None` for backend-agnostic communicators.
    fn cuda_device_id(&self) -> Option<i32> {
        None
    }

    /// Attempt a zero-host-copy CUDA P2P `Alltoallv` operating directly on raw `CUdeviceptr`
    /// addresses across peer GPUs.
    ///
    /// Callers must ensure that any GPU kernels writing to `send_dev_ptr` have completed (via
    /// device synchronization) before invoking this method. Each rank batches its incoming
    /// `cuMemcpyPeerAsync` (or `cuMemcpyDtoDAsync` for self-copies) operations onto its own
    /// primary CUDA context and synchronizes once, avoiding CPU memory traffic during tight SpMV
    /// and Krylov iterations.
    ///
    /// # Parameters
    ///
    /// - `send_dev_ptr`: Raw `CUdeviceptr` (as `u64`) of this rank's packed outgoing GPU buffer.
    /// - `send_counts_bytes`: Byte counts sent from this rank to each destination rank `0..P`.
    /// - `send_displs_bytes`: Byte offsets within `send_dev_ptr` for each destination rank `0..P`.
    /// - `recv_dev_ptr`: Raw `CUdeviceptr` (as `u64`) of this rank's incoming GPU halo buffer.
    /// - `recv_counts_bytes`: Byte counts received by this rank from each source rank `0..P`.
    /// - `recv_displs_bytes`: Byte offsets within `recv_dev_ptr` for each source rank `0..P`.
    ///
    /// # Returns
    ///
    /// - `Ok(true)` if the transfer completed directly over NVLink / PCIe P2P.
    /// - `Ok(false)` if P2P is unavailable and the caller should fall back to host-staged
    ///   [`Self::alltoallv_bytes`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if peer send/receive byte counts disagree.
    /// - [`LibreSparseError::DeviceError`] if a CUDA driver API call (`cuCtxPushCurrent`,
    ///   `cuMemcpyPeerAsync`, `cuMemcpyDtoDAsync`, `cuCtxSynchronize`) fails or an internal lock
    ///   is poisoned.
    #[allow(clippy::too_many_arguments)]
    fn try_cuda_p2p_alltoallv(
        &self,
        _send_dev_ptr: u64,
        _send_counts_bytes: &[usize],
        _send_displs_bytes: &[usize],
        _recv_dev_ptr: u64,
        _recv_counts_bytes: &[usize],
        _recv_displs_bytes: &[usize],
    ) -> Result<bool> {
        Ok(false)
    }
}

/// Convenience extension helpers on [`Communicator`] for typed scalar reductions.
pub(crate) fn allreduce_scalar_f64(comm: &dyn Communicator, val: f64) -> Result<f64> {
    let mut out = [0.0f64];
    comm.allreduce_sum_f64(&[val], &mut out)?;
    Ok(out[0])
}

pub(crate) fn allreduce_min_scalar_i32(comm: &dyn Communicator, val: i32) -> Result<i32> {
    let mut out = [i32::MAX];
    comm.allreduce_min_i32(&[val], &mut out)?;
    Ok(out[0])
}

// ============================================================================
// SingleRankComm (size = 1, zero overhead)
// ============================================================================

/// Zero-overhead [`Communicator`] implementation for single-GPU (`size == 1`) execution.
///
/// Commonly used for unit testing distributed algorithms on a single GPU, providing a single-node
/// baseline without MPI or thread spawning, or invoking generic distributed APIs when only one
/// device is available. Every reduction reduces to a local slice copy and [`Communicator::barrier`]
/// is a no-op.
#[derive(Debug, Clone, Copy, Default)]
pub struct SingleRankComm;

impl Communicator for SingleRankComm {
    #[inline]
    fn rank(&self) -> usize {
        0
    }

    #[inline]
    fn size(&self) -> usize {
        1
    }

    #[inline]
    fn barrier(&self) -> Result<()> {
        Ok(())
    }

    fn allreduce_sum_f64(&self, local: &[f64], global: &mut [f64]) -> Result<()> {
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SingleRankComm::allreduce_sum_f64",
                expected: local.len(),
                actual: global.len(),
            });
        }
        global.copy_from_slice(local);
        Ok(())
    }

    fn allreduce_sum_f32(&self, local: &[f32], global: &mut [f32]) -> Result<()> {
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SingleRankComm::allreduce_sum_f32",
                expected: local.len(),
                actual: global.len(),
            });
        }
        global.copy_from_slice(local);
        Ok(())
    }

    fn allreduce_sum_u64(&self, local: &[u64], global: &mut [u64]) -> Result<()> {
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SingleRankComm::allreduce_sum_u64",
                expected: local.len(),
                actual: global.len(),
            });
        }
        global.copy_from_slice(local);
        Ok(())
    }

    fn allreduce_max_f64(&self, local: &[f64], global: &mut [f64]) -> Result<()> {
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SingleRankComm::allreduce_max_f64",
                expected: local.len(),
                actual: global.len(),
            });
        }
        global.copy_from_slice(local);
        Ok(())
    }

    fn allreduce_min_i32(&self, local: &[i32], global: &mut [i32]) -> Result<()> {
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SingleRankComm::allreduce_min_i32",
                expected: local.len(),
                actual: global.len(),
            });
        }
        global.copy_from_slice(local);
        Ok(())
    }

    fn bcast_bytes(&self, root: usize, _buf: &mut [u8]) -> Result<()> {
        if root != 0 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "SingleRankComm::bcast_bytes: root {root} out of range"
            )));
        }
        Ok(())
    }

    fn allgatherv_bytes(&self, send: &[u8], recv_counts: &[usize], recv: &mut [u8]) -> Result<()> {
        if recv_counts.len() != 1 || recv_counts[0] != send.len() || recv.len() < send.len() {
            return Err(LibreSparseError::InvalidConfig(
                "SingleRankComm::allgatherv_bytes: mismatched buffer lengths".into(),
            ));
        }
        recv[..send.len()].copy_from_slice(send);
        Ok(())
    }

    fn alltoallv_bytes(
        &self,
        send: &[u8],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [u8],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<()> {
        if send_counts.len() != 1
            || send_displs.len() != 1
            || recv_counts.len() != 1
            || recv_displs.len() != 1
        {
            return Err(LibreSparseError::InvalidConfig(
                "SingleRankComm::alltoallv_bytes: expected length-1 metadata".into(),
            ));
        }
        let n = send_counts[0];
        if n != recv_counts[0] {
            return Err(LibreSparseError::InvalidConfig(
                "SingleRankComm::alltoallv_bytes: send/recv count mismatch".into(),
            ));
        }
        if n > 0 {
            let sd = send_displs[0];
            let rd = recv_displs[0];
            recv[rd..rd + n].copy_from_slice(&send[sd..sd + n]);
        }
        Ok(())
    }
}

// ============================================================================
// Dynamic CUDA Driver P2P Support (zero build-time CUDA link dependency)
// ============================================================================

#[cfg(feature = "cuda")]
mod cuda_p2p {
    use core::ffi::{c_char, c_int, c_uint, c_void};
    use std::sync::OnceLock;

    use crate::error::{LibreSparseError, Result};

    pub type CuResult = c_int;
    pub const CUDA_SUCCESS: CuResult = 0;
    pub const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CuResult = 704;

    type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
    type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CuResult;
    type FnCuDeviceCanAccessPeer = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> CuResult;
    type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut *mut c_void, c_int) -> CuResult;
    type FnCuCtxPushCurrent = unsafe extern "C" fn(*mut c_void) -> CuResult;
    type FnCuCtxPopCurrent = unsafe extern "C" fn(*mut *mut c_void) -> CuResult;
    type FnCuCtxEnablePeerAccess = unsafe extern "C" fn(*mut c_void, c_uint) -> CuResult;
    type FnCuMemcpyPeerAsync =
        unsafe extern "C" fn(u64, *mut c_void, u64, *mut c_void, usize, *mut c_void) -> CuResult;
    type FnCuMemcpyDtoDAsync = unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> CuResult;
    type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;

    pub struct CudaP2pApi {
        pub init: FnCuInit,
        pub device_get_count: FnCuDeviceGetCount,
        pub device_can_access_peer: FnCuDeviceCanAccessPeer,
        pub primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
        pub ctx_push_current: FnCuCtxPushCurrent,
        pub ctx_pop_current: FnCuCtxPopCurrent,
        pub ctx_enable_peer_access: FnCuCtxEnablePeerAccess,
        pub memcpy_peer_async: FnCuMemcpyPeerAsync,
        pub memcpy_dtod_async: FnCuMemcpyDtoDAsync,
        pub ctx_synchronize: FnCuCtxSynchronize,
    }

    #[cfg(unix)]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    #[cfg(unix)]
    fn load_sym(lib: *mut c_void, name: &[u8]) -> Result<*mut c_void> {
        let p = unsafe { dlsym(lib, name.as_ptr().cast::<c_char>()) };
        if p.is_null() {
            let s = core::str::from_utf8(&name[..name.len().saturating_sub(1)]).unwrap_or("?");
            return Err(LibreSparseError::DeviceError(format!(
                "CUDA P2P: failed to resolve `{s}`"
            )));
        }
        Ok(p)
    }

    #[cfg(unix)]
    fn init_api() -> Result<CudaP2pApi> {
        const RTLD_LAZY: c_int = 1;
        let mut lib: *mut c_void = core::ptr::null_mut();
        for cand in [b"libcuda.so.1\0".as_slice(), b"libcuda.so\0".as_slice()] {
            lib = unsafe { dlopen(cand.as_ptr().cast::<c_char>(), RTLD_LAZY) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return Err(LibreSparseError::DeviceError(
                "CUDA P2P: failed to dlopen libcuda.so.1".into(),
            ));
        }
        unsafe {
            let api = CudaP2pApi {
                init: core::mem::transmute::<*mut c_void, FnCuInit>(load_sym(lib, b"cuInit\0")?),
                device_get_count: core::mem::transmute::<*mut c_void, FnCuDeviceGetCount>(
                    load_sym(lib, b"cuDeviceGetCount\0")?,
                ),
                device_can_access_peer: core::mem::transmute::<*mut c_void, FnCuDeviceCanAccessPeer>(
                    load_sym(lib, b"cuDeviceCanAccessPeer\0")?,
                ),
                primary_ctx_retain: core::mem::transmute::<*mut c_void, FnCuDevicePrimaryCtxRetain>(
                    load_sym(lib, b"cuDevicePrimaryCtxRetain\0")?,
                ),
                ctx_push_current: core::mem::transmute::<*mut c_void, FnCuCtxPushCurrent>(
                    load_sym(lib, b"cuCtxPushCurrent_v2\0")?,
                ),
                ctx_pop_current: core::mem::transmute::<*mut c_void, FnCuCtxPopCurrent>(load_sym(
                    lib,
                    b"cuCtxPopCurrent_v2\0",
                )?),
                ctx_enable_peer_access: core::mem::transmute::<*mut c_void, FnCuCtxEnablePeerAccess>(
                    load_sym(lib, b"cuCtxEnablePeerAccess\0")?,
                ),
                memcpy_peer_async: core::mem::transmute::<*mut c_void, FnCuMemcpyPeerAsync>(
                    load_sym(lib, b"cuMemcpyPeerAsync\0")?,
                ),
                memcpy_dtod_async: core::mem::transmute::<*mut c_void, FnCuMemcpyDtoDAsync>(
                    load_sym(lib, b"cuMemcpyDtoDAsync_v2\0")?,
                ),
                ctx_synchronize: core::mem::transmute::<*mut c_void, FnCuCtxSynchronize>(load_sym(
                    lib,
                    b"cuCtxSynchronize\0",
                )?),
            };
            let rc = (api.init)(0);
            if rc != CUDA_SUCCESS {
                return Err(LibreSparseError::DeviceError(format!(
                    "cuInit failed with code {rc}"
                )));
            }
            Ok(api)
        }
    }

    #[cfg(not(unix))]
    fn init_api() -> Result<CudaP2pApi> {
        Err(LibreSparseError::DeviceError(
            "CUDA P2P dynamic loader is supported on Unix".into(),
        ))
    }

    static API: OnceLock<core::result::Result<CudaP2pApi, String>> = OnceLock::new();

    pub fn api() -> Result<&'static CudaP2pApi> {
        API.get_or_init(|| init_api().map_err(|e| format!("{e}")))
            .as_ref()
            .map_err(|m| LibreSparseError::DeviceError(m.clone()))
    }

    pub fn device_count() -> Result<usize> {
        let drv = api()?;
        let mut count: c_int = 0;
        let rc = unsafe { (drv.device_get_count)(&mut count) };
        if rc != CUDA_SUCCESS {
            return Err(LibreSparseError::DeviceError(format!(
                "cuDeviceGetCount failed with code {rc}"
            )));
        }
        Ok(count.max(0) as usize)
    }

    pub fn can_access_peer(dev: i32, peer: i32) -> Result<bool> {
        if dev == peer {
            return Ok(true);
        }
        let drv = api()?;
        let mut can: c_int = 0;
        let rc = unsafe { (drv.device_can_access_peer)(&mut can, dev, peer) };
        if rc != CUDA_SUCCESS {
            return Err(LibreSparseError::DeviceError(format!(
                "cuDeviceCanAccessPeer({dev}, {peer}) failed with code {rc}"
            )));
        }
        Ok(can != 0)
    }

    pub fn primary_context(dev: i32) -> Result<usize> {
        let drv = api()?;
        let mut ctx: *mut c_void = core::ptr::null_mut();
        let rc = unsafe { (drv.primary_ctx_retain)(&mut ctx, dev) };
        if rc != CUDA_SUCCESS {
            return Err(LibreSparseError::DeviceError(format!(
                "cuDevicePrimaryCtxRetain({dev}) failed with code {rc}"
            )));
        }
        Ok(ctx as usize)
    }

    pub fn enable_peer_access(dev: i32, peer_ctx: usize) -> Result<bool> {
        let drv = api()?;
        let dev_ctx = primary_context(dev)? as *mut c_void;
        let rc_push = unsafe { (drv.ctx_push_current)(dev_ctx) };
        if rc_push != CUDA_SUCCESS {
            return Ok(false);
        }
        let rc_en = unsafe { (drv.ctx_enable_peer_access)(peer_ctx as *mut c_void, 0) };
        let mut popped: *mut c_void = core::ptr::null_mut();
        let _ = unsafe { (drv.ctx_pop_current)(&mut popped) };
        Ok(rc_en == CUDA_SUCCESS || rc_en == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED)
    }

    /// Submit a batch of peer-to-peer GPU copies into `dst_dev`/`dst_ctx` asynchronously and
    /// synchronize once (single `cuCtxPushCurrent` + `cuCtxSynchronize` + `cuCtxPopCurrent`).
    ///
    /// Each transfer tuple is `(dst_ptr, src_dev, src_ctx, src_ptr, bytes)`.
    pub fn memcpy_peers_batch(
        dst_dev: i32,
        dst_ctx: usize,
        transfers: &[(u64, i32, usize, u64, usize)],
    ) -> Result<()> {
        if transfers.is_empty() {
            return Ok(());
        }
        let drv = api()?;
        let rc_push = unsafe { (drv.ctx_push_current)(dst_ctx as *mut c_void) };
        if rc_push != CUDA_SUCCESS {
            return Err(LibreSparseError::DeviceError(format!(
                "cuCtxPushCurrent({dst_dev}) failed with code {rc_push}"
            )));
        }
        let mut copy_err: Option<(i32, usize, CuResult)> = None;
        for &(dst_ptr, src_dev, src_ctx, src_ptr, bytes) in transfers {
            if bytes == 0 {
                continue;
            }
            let rc_copy = if dst_dev == src_dev {
                unsafe { (drv.memcpy_dtod_async)(dst_ptr, src_ptr, bytes, core::ptr::null_mut()) }
            } else {
                unsafe {
                    (drv.memcpy_peer_async)(
                        dst_ptr,
                        dst_ctx as *mut c_void,
                        src_ptr,
                        src_ctx as *mut c_void,
                        bytes,
                        core::ptr::null_mut(),
                    )
                }
            };
            if rc_copy != CUDA_SUCCESS {
                copy_err = Some((src_dev, bytes, rc_copy));
                break;
            }
        }
        let rc_sync = unsafe { (drv.ctx_synchronize)() };
        let mut popped: *mut c_void = core::ptr::null_mut();
        let _ = unsafe { (drv.ctx_pop_current)(&mut popped) };
        if let Some((src_dev, bytes, rc_copy)) = copy_err {
            return Err(LibreSparseError::DeviceError(format!(
                "CUDA peer copy ({src_dev} -> {dst_dev}, {bytes} B) failed with code {rc_copy}"
            )));
        }
        if rc_sync != CUDA_SUCCESS {
            return Err(LibreSparseError::DeviceError(format!(
                "cuCtxSynchronize({dst_dev}) failed with code {rc_sync}"
            )));
        }
        Ok(())
    }
}

/// Query the number of available NVIDIA CUDA GPUs visible on this host.
///
/// Dynamically loads `libcuda.so.1` via `dlopen`, initializes the CUDA driver API (`cuInit(0)`),
/// and calls `cuDeviceGetCount`. Commonly used before constructing a [`MultiGpuContext`] via
/// `MultiGpuContext::from_cuda_ordinals` or `MultiGpuContext::all_cuda_gpus`.
///
/// # Returns
///
/// Number of CUDA-capable GPUs `N ≥ 0` reported by the driver.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] if `libcuda.so.1` cannot be loaded, required driver
///   symbols cannot be resolved, or `cuInit` / `cuDeviceGetCount` returns a non-zero error code
///   (or on non-Unix platforms).
#[cfg(feature = "cuda")]
pub fn cuda_device_count() -> Result<usize> {
    cuda_p2p::device_count()
}

/// Query the `N × N` CUDA peer-to-peer (P2P) accessibility matrix across all visible GPUs.
///
/// Entry `matrix[i][j]` is `true` when GPU `i` can directly access GPU `j`'s device memory over
/// NVLink or a shared PCIe root complex (as reported by `cuDeviceCanAccessPeer`, with
/// `matrix[i][i] == true`). Commonly used to diagnose multi-GPU interconnect topology and verify
/// whether [`InProcessComm`] can use the zero-host-copy CUDA P2P halo fast path.
///
/// # Returns
///
/// An `N × N` boolean adjacency matrix of length `cuda_device_count()`, where `matrix[i][j]`
/// indicates direct peer access from device `i` to device `j`.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] if the CUDA driver API cannot be initialized or
///   `cuDeviceGetCount` / `cuDeviceCanAccessPeer` fails.
#[cfg(feature = "cuda")]
pub fn cuda_peer_matrix() -> Result<Vec<Vec<bool>>> {
    let n = cuda_p2p::device_count()?;
    let mut mat = vec![vec![false; n]; n];
    for (i, row) in mat.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = cuda_p2p::can_access_peer(i as i32, j as i32)?;
        }
    }
    Ok(mat)
}

// ============================================================================
// InProcessComm (multi-GPU threaded communicator inside a single process)
// ============================================================================

/// Low-latency hybrid spin-then-yield barrier for multi-GPU in-process SPMD collectives.
///
/// Avoids Linux `futex` sleep/wake overhead (~50–200 µs on multi-socket hosts) during tight GPU
/// SpMV / Krylov inner loops while still yielding cleanly when ranks wait on longer GPU kernels.
struct SpinBarrier {
    num_threads: usize,
    arrived: AtomicUsize,
    generation: AtomicUsize,
}

impl SpinBarrier {
    fn new(num_threads: usize) -> Self {
        Self {
            num_threads: num_threads.max(1),
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn wait(&self) {
        if self.num_threads <= 1 {
            return;
        }
        let epoch = self.generation.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.num_threads {
            self.arrived.store(0, Ordering::Relaxed);
            self.generation
                .store(epoch.wrapping_add(1), Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.generation.load(Ordering::Acquire) == epoch {
                if spins < 4096 {
                    core::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }
}

#[derive(Default)]
struct InProcessSlots {
    f64_slots: Vec<Vec<f64>>,
    f32_slots: Vec<Vec<f32>>,
    u64_slots: Vec<Vec<u64>>,
    i32_slots: Vec<Vec<i32>>,
    byte_slots: Vec<Vec<u8>>,
    /// Per-rank `(send_dev_ptr, send_displs_bytes)` registered for zero-host-copy CUDA P2P.
    p2p_send_ptrs: Vec<(u64, Vec<usize>, Vec<usize>)>,
}

struct InProcessShared {
    size: usize,
    barrier: SpinBarrier,
    slots: Mutex<InProcessSlots>,
    cuda_device_ids: Option<Vec<i32>>,
    #[cfg(feature = "cuda")]
    cuda_ctxs: Option<Vec<usize>>,
    p2p_all_pairs: bool,
}

/// Thread-safe in-process multi-GPU [`Communicator`] for single-node multi-GPU servers.
///
/// Commonly paired with [`MultiGpuContext`] to scale sparse Krylov and direct solvers across
/// `2–8` GPUs on a single workstation or NVLink node without `mpirun` or process-spawning
/// boilerplate. Internally coordinates worker threads through shared memory slots guarded by a
/// hybrid spin-then-yield barrier (spinning briefly to avoid Linux `futex` latency during tight
/// Krylov iterations before yielding on longer GPU kernels).
///
/// Constructed via [`InProcessComm::new`] (backend-agnostic host-staged collectives across CUDA,
/// Vulkan/WGPU, or simulated multi-rank tests on a single GPU) or `InProcessComm::new_cuda_p2p`
/// (which additionally enables direct GPU-to-GPU `cuMemcpyPeerAsync` transfers across NVLink or
/// same-root-complex PCIe peers with zero host copies).
///
/// # References
///
/// - NVIDIA Corporation, *CUDA Driver API: Peer Device Memory Access (`cuDeviceCanAccessPeer`,
///   `cuCtxEnablePeerAccess`, `cuMemcpyPeerAsync`)*.
#[derive(Clone)]
pub struct InProcessComm {
    rank: usize,
    shared: Arc<InProcessShared>,
}

impl core::fmt::Debug for InProcessComm {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("InProcessComm")
            .field("rank", &self.rank)
            .field("size", &self.shared.size)
            .field("cuda_p2p", &self.shared.p2p_all_pairs)
            .finish()
    }
}

impl InProcessComm {
    /// Create a connected group of `size` in-process [`InProcessComm`] endpoints with ranks
    /// `0..size`.
    ///
    /// All collectives use shared host buffers synchronized by a hybrid spin-then-yield barrier,
    /// making this constructor portable across all CubeCL backends (CUDA, Vulkan/WGPU, CPU) and
    /// ideal for simulated multi-rank testing on a single device.
    ///
    /// # Parameters
    ///
    /// - `size`: Number of ranks `P ≥ 1` in the communicator group.
    ///
    /// # Returns
    ///
    /// A `Vec<InProcessComm>` of length `size` where element `r` has `rank() == r` and
    /// `size() == size`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `size == 0`.
    pub fn new(size: usize) -> Result<Vec<Self>> {
        if size == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "InProcessComm::new: communicator size must be >= 1".into(),
            ));
        }
        let shared = Arc::new(InProcessShared {
            size,
            barrier: SpinBarrier::new(size),
            slots: Mutex::new(InProcessSlots {
                f64_slots: vec![Vec::new(); size],
                f32_slots: vec![Vec::new(); size],
                u64_slots: vec![Vec::new(); size],
                i32_slots: vec![Vec::new(); size],
                byte_slots: vec![Vec::new(); size],
                p2p_send_ptrs: vec![(0, Vec::new(), Vec::new()); size],
            }),
            cuda_device_ids: None,
            #[cfg(feature = "cuda")]
            cuda_ctxs: None,
            p2p_all_pairs: false,
        });
        Ok((0..size)
            .map(|rank| Self {
                rank,
                shared: Arc::clone(&shared),
            })
            .collect())
    }

    /// Create an in-process CUDA communicator bound to `device_ids` (one CUDA device ordinal per
    /// rank) with automatic NVLink / PCIe P2P negotiation.
    ///
    /// When `device_ids` contains at least two distinct physical GPUs, this constructor retains
    /// each device's primary CUDA context, probes `cuDeviceCanAccessPeer`, and calls
    /// `cuCtxEnablePeerAccess` for every distinct pair `(i, j)`. If all pairs support peer access,
    /// [`Communicator::cuda_p2p_enabled`] returns `true` and
    /// [`Communicator::try_cuda_p2p_alltoallv`] transfers halo buffers directly between GPU
    /// memories via batched `cuMemcpyPeerAsync` with zero host copies; otherwise it transparently
    /// falls back to host-staged [`Communicator::alltoallv_bytes`].
    ///
    /// # Parameters
    ///
    /// - `device_ids`: Non-empty vector of CUDA device ordinals of length `P`, where
    ///   `device_ids[r]` is the GPU assigned to rank `r` (repeated ordinals such as `vec![0, 0]`
    ///   are allowed for simulated multi-rank execution and disable P2P).
    ///
    /// # Returns
    ///
    /// A `Vec<InProcessComm>` of length `device_ids.len()` where rank `r` is bound to
    /// `device_ids[r]`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `device_ids` is empty.
    #[cfg(feature = "cuda")]
    pub fn new_cuda_p2p(device_ids: Vec<i32>) -> Result<Vec<Self>> {
        let size = device_ids.len();
        if size == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "InProcessComm::new_cuda_p2p: device_ids must be non-empty".into(),
            ));
        }

        let mut distinct = device_ids.clone();
        distinct.sort_unstable();
        distinct.dedup();

        // Only enable cross-device P2P when there are >= 2 distinct physical CUDA GPUs.
        let (cuda_ctxs, p2p_all_pairs) = if distinct.len() >= 2 {
            let mut ctxs = Vec::with_capacity(size);
            let mut ok = true;
            for &d in &device_ids {
                match cuda_p2p::primary_context(d) {
                    Ok(c) => ctxs.push(c),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                'outer: for i in 0..size {
                    for j in 0..size {
                        if device_ids[i] == device_ids[j] {
                            continue;
                        }
                        let can = cuda_p2p::can_access_peer(device_ids[i], device_ids[j])
                            .unwrap_or(false);
                        if !can
                            || !cuda_p2p::enable_peer_access(device_ids[i], ctxs[j])
                                .unwrap_or(false)
                        {
                            ok = false;
                            break 'outer;
                        }
                    }
                }
            }
            if ok {
                (Some(ctxs), true)
            } else {
                (None, false)
            }
        } else {
            (None, false)
        };

        let shared = Arc::new(InProcessShared {
            size,
            barrier: SpinBarrier::new(size),
            slots: Mutex::new(InProcessSlots {
                f64_slots: vec![Vec::new(); size],
                f32_slots: vec![Vec::new(); size],
                u64_slots: vec![Vec::new(); size],
                i32_slots: vec![Vec::new(); size],
                byte_slots: vec![Vec::new(); size],
                p2p_send_ptrs: vec![(0, Vec::new(), Vec::new()); size],
            }),
            cuda_device_ids: Some(device_ids),
            cuda_ctxs,
            p2p_all_pairs,
        });
        Ok((0..size)
            .map(|rank| Self {
                rank,
                shared: Arc::clone(&shared),
            })
            .collect())
    }
}

impl Communicator for InProcessComm {
    #[inline]
    fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    fn size(&self) -> usize {
        self.shared.size
    }

    fn barrier(&self) -> Result<()> {
        self.shared.barrier.wait();
        Ok(())
    }

    fn allreduce_sum_f64(&self, local: &[f64], global: &mut [f64]) -> Result<()> {
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "InProcessComm::allreduce_sum_f64",
                expected: local.len(),
                actual: global.len(),
            });
        }
        {
            let mut slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            slots.f64_slots[self.rank].clear();
            slots.f64_slots[self.rank].extend_from_slice(local);
        }
        self.shared.barrier.wait();
        {
            let slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            global.fill(0.0);
            for s in slots.f64_slots.iter().take(self.shared.size) {
                for (g, &v) in global.iter_mut().zip(s.iter()) {
                    *g += v;
                }
            }
        }
        self.shared.barrier.wait();
        Ok(())
    }

    fn allreduce_sum_f32(&self, local: &[f32], global: &mut [f32]) -> Result<()> {
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "InProcessComm::allreduce_sum_f32",
                expected: local.len(),
                actual: global.len(),
            });
        }
        {
            let mut slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            slots.f32_slots[self.rank].clear();
            slots.f32_slots[self.rank].extend_from_slice(local);
        }
        self.shared.barrier.wait();
        {
            let slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            global.fill(0.0);
            for s in slots.f32_slots.iter().take(self.shared.size) {
                for (g, &v) in global.iter_mut().zip(s.iter()) {
                    *g += v;
                }
            }
        }
        self.shared.barrier.wait();
        Ok(())
    }

    fn allreduce_sum_u64(&self, local: &[u64], global: &mut [u64]) -> Result<()> {
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "InProcessComm::allreduce_sum_u64",
                expected: local.len(),
                actual: global.len(),
            });
        }
        {
            let mut slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            slots.u64_slots[self.rank].clear();
            slots.u64_slots[self.rank].extend_from_slice(local);
        }
        self.shared.barrier.wait();
        {
            let slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            global.fill(0);
            for s in slots.u64_slots.iter().take(self.shared.size) {
                for (g, &v) in global.iter_mut().zip(s.iter()) {
                    *g += v;
                }
            }
        }
        self.shared.barrier.wait();
        Ok(())
    }

    fn allreduce_max_f64(&self, local: &[f64], global: &mut [f64]) -> Result<()> {
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "InProcessComm::allreduce_max_f64",
                expected: local.len(),
                actual: global.len(),
            });
        }
        {
            let mut slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            slots.f64_slots[self.rank].clear();
            slots.f64_slots[self.rank].extend_from_slice(local);
        }
        self.shared.barrier.wait();
        {
            let slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            global.fill(f64::NEG_INFINITY);
            for s in slots.f64_slots.iter().take(self.shared.size) {
                for (g, &v) in global.iter_mut().zip(s.iter()) {
                    if v > *g {
                        *g = v;
                    }
                }
            }
        }
        self.shared.barrier.wait();
        Ok(())
    }

    fn allreduce_min_i32(&self, local: &[i32], global: &mut [i32]) -> Result<()> {
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "InProcessComm::allreduce_min_i32",
                expected: local.len(),
                actual: global.len(),
            });
        }
        {
            let mut slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            slots.i32_slots[self.rank].clear();
            slots.i32_slots[self.rank].extend_from_slice(local);
        }
        self.shared.barrier.wait();
        {
            let slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            global.fill(i32::MAX);
            for s in slots.i32_slots.iter().take(self.shared.size) {
                for (g, &v) in global.iter_mut().zip(s.iter()) {
                    if v < *g {
                        *g = v;
                    }
                }
            }
        }
        self.shared.barrier.wait();
        Ok(())
    }

    fn bcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        if root >= self.shared.size {
            return Err(LibreSparseError::InvalidConfig(format!(
                "InProcessComm::bcast_bytes: root {root} >= size {}",
                self.shared.size
            )));
        }
        if self.rank == root {
            let mut slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            slots.byte_slots[root].clear();
            slots.byte_slots[root].extend_from_slice(buf);
        }
        self.shared.barrier.wait();
        if self.rank != root {
            let slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            let src = &slots.byte_slots[root];
            if src.len() != buf.len() {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "InProcessComm::bcast_bytes",
                    expected: src.len(),
                    actual: buf.len(),
                });
            }
            buf.copy_from_slice(src);
        }
        self.shared.barrier.wait();
        Ok(())
    }

    fn allgatherv_bytes(&self, send: &[u8], recv_counts: &[usize], recv: &mut [u8]) -> Result<()> {
        if recv_counts.len() != self.shared.size {
            return Err(LibreSparseError::DimensionMismatch {
                context: "InProcessComm::allgatherv_bytes",
                expected: self.shared.size,
                actual: recv_counts.len(),
            });
        }
        {
            let mut slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            slots.byte_slots[self.rank].clear();
            slots.byte_slots[self.rank].extend_from_slice(send);
        }
        self.shared.barrier.wait();
        {
            let slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            let mut off = 0usize;
            for (r, &cnt) in recv_counts.iter().enumerate() {
                let s = &slots.byte_slots[r];
                if s.len() != cnt {
                    return Err(LibreSparseError::DimensionMismatch {
                        context: "InProcessComm::allgatherv_bytes (rank slice)",
                        expected: cnt,
                        actual: s.len(),
                    });
                }
                recv[off..off + cnt].copy_from_slice(s);
                off += cnt;
            }
        }
        self.shared.barrier.wait();
        Ok(())
    }

    fn alltoallv_bytes(
        &self,
        send: &[u8],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [u8],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<()> {
        let p = self.shared.size;
        if send_counts.len() != p
            || send_displs.len() != p
            || recv_counts.len() != p
            || recv_displs.len() != p
        {
            return Err(LibreSparseError::InvalidConfig(
                "InProcessComm::alltoallv_bytes: metadata length != comm size".into(),
            ));
        }
        // Pack `(send_displ, send_count)` per destination inside this rank's byte slot using a
        // simple contiguous copy: store full `send` slice + metadata in `p2p_send_ptrs` fields.
        {
            let mut slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            slots.byte_slots[self.rank].clear();
            slots.byte_slots[self.rank].extend_from_slice(send);
            slots.p2p_send_ptrs[self.rank] = (0, send_counts.to_vec(), send_displs.to_vec());
        }
        self.shared.barrier.wait();
        {
            let slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            for src_r in 0..p {
                let rcnt = recv_counts[src_r];
                if rcnt == 0 {
                    continue;
                }
                let (_, ref scnts, ref sdispls) = slots.p2p_send_ptrs[src_r];
                let scnt = scnts[self.rank];
                let sdispl = sdispls[self.rank];
                if scnt != rcnt {
                    return Err(LibreSparseError::DimensionMismatch {
                        context: "InProcessComm::alltoallv_bytes",
                        expected: rcnt,
                        actual: scnt,
                    });
                }
                let rdispl = recv_displs[src_r];
                let src_buf = &slots.byte_slots[src_r];
                recv[rdispl..rdispl + rcnt].copy_from_slice(&src_buf[sdispl..sdispl + rcnt]);
            }
        }
        self.shared.barrier.wait();
        Ok(())
    }

    fn cuda_p2p_enabled(&self) -> bool {
        self.shared.p2p_all_pairs
    }

    fn cuda_device_id(&self) -> Option<i32> {
        self.shared
            .cuda_device_ids
            .as_ref()
            .and_then(|v| v.get(self.rank).copied())
    }

    #[cfg(feature = "cuda")]
    fn try_cuda_p2p_alltoallv(
        &self,
        send_dev_ptr: u64,
        send_counts_bytes: &[usize],
        send_displs_bytes: &[usize],
        recv_dev_ptr: u64,
        recv_counts_bytes: &[usize],
        recv_displs_bytes: &[usize],
    ) -> Result<bool> {
        if !self.shared.p2p_all_pairs {
            return Ok(false);
        }
        let Some(ref dev_ids) = self.shared.cuda_device_ids else {
            return Ok(false);
        };
        let Some(ref ctxs) = self.shared.cuda_ctxs else {
            return Ok(false);
        };

        let p = self.shared.size;
        {
            let mut slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            slots.p2p_send_ptrs[self.rank] = (
                send_dev_ptr,
                send_counts_bytes.to_vec(),
                send_displs_bytes.to_vec(),
            );
        }
        self.shared.barrier.wait();

        // Snapshot peer pointers without holding the mutex during CUDA P2P copies.
        let peers: Vec<(u64, usize, usize)> = {
            let slots = self.shared.slots.lock().map_err(|_| {
                LibreSparseError::DeviceError("InProcessComm mutex poisoned".into())
            })?;
            (0..p)
                .map(|src_r| {
                    let (ptr, ref scnts, ref sdispls) = slots.p2p_send_ptrs[src_r];
                    (ptr, scnts[self.rank], sdispls[self.rank])
                })
                .collect()
        };

        let dst_dev = dev_ids[self.rank];
        let dst_ctx = ctxs[self.rank];
        let mut copy_err: Option<LibreSparseError> = None;
        let mut batch: Vec<(u64, i32, usize, u64, usize)> = Vec::with_capacity(p);
        for (src_r, &(src_base_ptr, scnt, sdispl)) in peers.iter().enumerate() {
            let rcnt = recv_counts_bytes[src_r];
            if rcnt == 0 {
                continue;
            }
            if scnt != rcnt {
                copy_err = Some(LibreSparseError::DimensionMismatch {
                    context: "InProcessComm::try_cuda_p2p_alltoallv",
                    expected: rcnt,
                    actual: scnt,
                });
                break;
            }
            let rdispl = recv_displs_bytes[src_r];
            batch.push((
                recv_dev_ptr + rdispl as u64,
                dev_ids[src_r],
                ctxs[src_r],
                src_base_ptr + sdispl as u64,
                rcnt,
            ));
        }
        if copy_err.is_none()
            && !batch.is_empty()
            && let Err(e) = cuda_p2p::memcpy_peers_batch(dst_dev, dst_ctx, &batch)
        {
            copy_err = Some(e);
        }

        // Always participate in the closing barrier before returning any error so peer threads do
        // not deadlock.
        self.shared.barrier.wait();
        if let Some(e) = copy_err {
            return Err(e);
        }
        Ok(true)
    }
}

// ============================================================================
// MpiComm (Dynamic libmpi.so Loader — OpenMPI & MPICH compatible)
// ============================================================================

#[cfg(unix)]
mod mpi_dyn {
    use core::ffi::{c_char, c_int, c_void};
    use std::sync::OnceLock;

    use crate::error::{LibreSparseError, Result};

    pub const MPI_SUCCESS: c_int = 0;
    pub const MPI_THREAD_FUNNELED: c_int = 1;

    // OpenMPI ABI uses pointer-sized handles (`*mut c_void`).
    type OmpiComm = *mut c_void;
    type OmpiDatatype = *mut c_void;
    type OmpiOp = *mut c_void;

    // MPICH / Intel MPI ABI uses 32-bit `c_int` handles.
    type MpichComm = c_int;
    type MpichDatatype = c_int;
    type MpichOp = c_int;

    type FnMpiInitialized = unsafe extern "C" fn(*mut c_int) -> c_int;
    type FnMpiFinalized = unsafe extern "C" fn(*mut c_int) -> c_int;
    type FnMpiInitThread =
        unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char, c_int, *mut c_int) -> c_int;
    type FnMpiFinalize = unsafe extern "C" fn() -> c_int;

    pub enum MpiAbi {
        OpenMpi {
            comm_world: OmpiComm,
            dt_byte: OmpiDatatype,
            dt_int32: OmpiDatatype,
            dt_uint64: OmpiDatatype,
            dt_f32: OmpiDatatype,
            dt_f64: OmpiDatatype,
            op_sum: OmpiOp,
            op_max: OmpiOp,
            op_min: OmpiOp,
            comm_rank: unsafe extern "C" fn(OmpiComm, *mut c_int) -> c_int,
            comm_size: unsafe extern "C" fn(OmpiComm, *mut c_int) -> c_int,
            barrier: unsafe extern "C" fn(OmpiComm) -> c_int,
            allreduce: unsafe extern "C" fn(
                *const c_void,
                *mut c_void,
                c_int,
                OmpiDatatype,
                OmpiOp,
                OmpiComm,
            ) -> c_int,
            bcast: unsafe extern "C" fn(*mut c_void, c_int, OmpiDatatype, c_int, OmpiComm) -> c_int,
            allgatherv: unsafe extern "C" fn(
                *const c_void,
                c_int,
                OmpiDatatype,
                *mut c_void,
                *const c_int,
                *const c_int,
                OmpiDatatype,
                OmpiComm,
            ) -> c_int,
            alltoallv: unsafe extern "C" fn(
                *const c_void,
                *const c_int,
                *const c_int,
                OmpiDatatype,
                *mut c_void,
                *const c_int,
                *const c_int,
                OmpiDatatype,
                OmpiComm,
            ) -> c_int,
        },
        Mpich {
            comm_world: MpichComm,
            dt_byte: MpichDatatype,
            dt_int32: MpichDatatype,
            dt_uint64: MpichDatatype,
            dt_f32: MpichDatatype,
            dt_f64: MpichDatatype,
            op_sum: MpichOp,
            op_max: MpichOp,
            op_min: MpichOp,
            comm_rank: unsafe extern "C" fn(MpichComm, *mut c_int) -> c_int,
            comm_size: unsafe extern "C" fn(MpichComm, *mut c_int) -> c_int,
            barrier: unsafe extern "C" fn(MpichComm) -> c_int,
            allreduce: unsafe extern "C" fn(
                *const c_void,
                *mut c_void,
                c_int,
                MpichDatatype,
                MpichOp,
                MpichComm,
            ) -> c_int,
            bcast:
                unsafe extern "C" fn(*mut c_void, c_int, MpichDatatype, c_int, MpichComm) -> c_int,
            allgatherv: unsafe extern "C" fn(
                *const c_void,
                c_int,
                MpichDatatype,
                *mut c_void,
                *const c_int,
                *const c_int,
                MpichDatatype,
                MpichComm,
            ) -> c_int,
            alltoallv: unsafe extern "C" fn(
                *const c_void,
                *const c_int,
                *const c_int,
                MpichDatatype,
                *mut c_void,
                *const c_int,
                *const c_int,
                MpichDatatype,
                MpichComm,
            ) -> c_int,
        },
    }

    // SAFETY: MPI function pointers and predefined static MPI handles are process-global immutable
    // addresses resolved once from `libmpi.so`.
    unsafe impl Send for MpiAbi {}
    unsafe impl Sync for MpiAbi {}

    pub struct MpiLib {
        pub initialized: FnMpiInitialized,
        pub finalized: FnMpiFinalized,
        pub init_thread: FnMpiInitThread,
        pub finalize: FnMpiFinalize,
        pub abi: MpiAbi,
    }

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    fn sym(lib: *mut c_void, name: &[u8]) -> Result<*mut c_void> {
        let p = unsafe { dlsym(lib, name.as_ptr().cast::<c_char>()) };
        if p.is_null() {
            let s = core::str::from_utf8(&name[..name.len().saturating_sub(1)]).unwrap_or("?");
            return Err(LibreSparseError::DeviceError(format!(
                "MpiComm: failed to resolve symbol `{s}` from libmpi"
            )));
        }
        Ok(p)
    }

    fn load_lib() -> Result<MpiLib> {
        // RTLD_NOW | RTLD_GLOBAL (OpenMPI MCA plugins require libmpi symbols in global scope).
        const RTLD_NOW: c_int = 2;
        const RTLD_GLOBAL: c_int = 0x100;
        let candidates: [&[u8]; 4] = [
            b"libmpi.so.40\0",
            b"libmpi.so.12\0",
            b"libmpi.so\0",
            b"libmpich.so\0",
        ];
        let mut lib: *mut c_void = core::ptr::null_mut();
        for cand in candidates {
            lib = unsafe { dlopen(cand.as_ptr().cast::<c_char>(), RTLD_NOW | RTLD_GLOBAL) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return Err(LibreSparseError::DeviceError(
                "MpiComm: failed to dlopen libmpi.so (OpenMPI or MPICH not found)".into(),
            ));
        }

        unsafe {
            let initialized = core::mem::transmute::<*mut c_void, FnMpiInitialized>(sym(
                lib,
                b"MPI_Initialized\0",
            )?);
            let finalized =
                core::mem::transmute::<*mut c_void, FnMpiFinalized>(sym(lib, b"MPI_Finalized\0")?);
            let init_thread = core::mem::transmute::<*mut c_void, FnMpiInitThread>(sym(
                lib,
                b"MPI_Init_thread\0",
            )?);
            let finalize =
                core::mem::transmute::<*mut c_void, FnMpiFinalize>(sym(lib, b"MPI_Finalize\0")?);

            let ompi_world = dlsym(lib, c"ompi_mpi_comm_world".as_ptr());
            let abi = if !ompi_world.is_null() {
                MpiAbi::OpenMpi {
                    comm_world: ompi_world,
                    dt_byte: sym(lib, b"ompi_mpi_byte\0")?,
                    dt_int32: sym(lib, b"ompi_mpi_int32_t\0")?,
                    dt_uint64: sym(lib, b"ompi_mpi_uint64_t\0")?,
                    dt_f32: sym(lib, b"ompi_mpi_float\0")?,
                    dt_f64: sym(lib, b"ompi_mpi_double\0")?,
                    op_sum: sym(lib, b"ompi_mpi_op_sum\0")?,
                    op_max: sym(lib, b"ompi_mpi_op_max\0")?,
                    op_min: sym(lib, b"ompi_mpi_op_min\0")?,
                    comm_rank: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(OmpiComm, *mut c_int) -> c_int,
                    >(sym(lib, b"MPI_Comm_rank\0")?),
                    comm_size: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(OmpiComm, *mut c_int) -> c_int,
                    >(sym(lib, b"MPI_Comm_size\0")?),
                    barrier: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(OmpiComm) -> c_int,
                    >(sym(lib, b"MPI_Barrier\0")?),
                    allreduce: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(
                            *const c_void,
                            *mut c_void,
                            c_int,
                            OmpiDatatype,
                            OmpiOp,
                            OmpiComm,
                        ) -> c_int,
                    >(sym(lib, b"MPI_Allreduce\0")?),
                    bcast: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(
                            *mut c_void,
                            c_int,
                            OmpiDatatype,
                            c_int,
                            OmpiComm,
                        ) -> c_int,
                    >(sym(lib, b"MPI_Bcast\0")?),
                    allgatherv: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(
                            *const c_void,
                            c_int,
                            OmpiDatatype,
                            *mut c_void,
                            *const c_int,
                            *const c_int,
                            OmpiDatatype,
                            OmpiComm,
                        ) -> c_int,
                    >(sym(lib, b"MPI_Allgatherv\0")?),
                    alltoallv: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(
                            *const c_void,
                            *const c_int,
                            *const c_int,
                            OmpiDatatype,
                            *mut c_void,
                            *const c_int,
                            *const c_int,
                            OmpiDatatype,
                            OmpiComm,
                        ) -> c_int,
                    >(sym(lib, b"MPI_Alltoallv\0")?),
                }
            } else {
                // Standard MPICH / Intel MPI / MVAPICH predefined ABI constants.
                MpiAbi::Mpich {
                    comm_world: 0x4400_0000_i32,
                    dt_byte: 0x4c00_010d_i32,
                    dt_int32: 0x4c00_043b_i32,
                    dt_uint64: 0x4c00_0840_i32,
                    dt_f32: 0x4c00_040a_i32,
                    dt_f64: 0x4c00_080b_i32,
                    op_sum: 0x5800_0003_i32,
                    op_max: 0x5800_0001_i32,
                    op_min: 0x5800_0002_i32,
                    comm_rank: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(MpichComm, *mut c_int) -> c_int,
                    >(sym(lib, b"MPI_Comm_rank\0")?),
                    comm_size: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(MpichComm, *mut c_int) -> c_int,
                    >(sym(lib, b"MPI_Comm_size\0")?),
                    barrier: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(MpichComm) -> c_int,
                    >(sym(lib, b"MPI_Barrier\0")?),
                    allreduce: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(
                            *const c_void,
                            *mut c_void,
                            c_int,
                            MpichDatatype,
                            MpichOp,
                            MpichComm,
                        ) -> c_int,
                    >(sym(lib, b"MPI_Allreduce\0")?),
                    bcast: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(
                            *mut c_void,
                            c_int,
                            MpichDatatype,
                            c_int,
                            MpichComm,
                        ) -> c_int,
                    >(sym(lib, b"MPI_Bcast\0")?),
                    allgatherv: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(
                            *const c_void,
                            c_int,
                            MpichDatatype,
                            *mut c_void,
                            *const c_int,
                            *const c_int,
                            MpichDatatype,
                            MpichComm,
                        ) -> c_int,
                    >(sym(lib, b"MPI_Allgatherv\0")?),
                    alltoallv: core::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(
                            *const c_void,
                            *const c_int,
                            *const c_int,
                            MpichDatatype,
                            *mut c_void,
                            *const c_int,
                            *const c_int,
                            MpichDatatype,
                            MpichComm,
                        ) -> c_int,
                    >(sym(lib, b"MPI_Alltoallv\0")?),
                }
            };

            Ok(MpiLib {
                initialized,
                finalized,
                init_thread,
                finalize,
                abi,
            })
        }
    }

    static LIB: OnceLock<core::result::Result<MpiLib, String>> = OnceLock::new();

    pub fn lib() -> Result<&'static MpiLib> {
        LIB.get_or_init(|| load_lib().map_err(|e| format!("{e}")))
            .as_ref()
            .map_err(|m| LibreSparseError::DeviceError(m.clone()))
    }

    #[inline]
    pub fn check(rc: c_int, op: &str) -> Result<()> {
        if rc == MPI_SUCCESS {
            Ok(())
        } else {
            Err(LibreSparseError::DeviceError(format!(
                "MPI call `{op}` failed with error code {rc}"
            )))
        }
    }
}

/// Multi-process / multi-node MPI [`Communicator`] dynamically loaded from `libmpi.so` at runtime.
///
/// Commonly used to scale `libresparse`'s distributed Krylov and Schur-complement direct solvers
/// across multi-node HPC clusters (launched with `mpirun`, `mpiexec`, or `srun`) where each MPI
/// rank controls a dedicated GPU. Unlike crates that link `libmpi` at build time, `MpiComm`
/// resolves symbols via `dlopen` (`libmpi.so.40`, `libmpi.so.12`, `libmpi.so`, or `libmpich.so`)
/// and automatically detects whether the runtime follows the **OpenMPI** pointer-handle ABI
/// (`ompi_mpi_comm_world`) or the **MPICH / Intel MPI / MVAPICH** 32-bit integer-handle ABI,
/// requiring zero compile-time MPI headers or linker flags.
///
/// When running on a GPU-aware MPI distribution, host-staged collectives work out of the box
/// across InfiniBand / Slingshot fabrics while single-node multi-GPU workloads can alternatively
/// use [`MultiGpuContext`] + [`InProcessComm`] for NVLink P2P without MPI.
///
/// # Lifecycle
///
/// If MPI was not yet initialized when [`MpiComm::init_world`] is called, `MpiComm` invokes
/// `MPI_Init_thread(..., MPI_THREAD_FUNNELED, ...)` and calls `MPI_Finalize` on `Drop`. If the
/// host application already initialized MPI, `MpiComm` attaches to `MPI_COMM_WORLD` without
/// finalizing MPI when dropped.
///
/// # References
///
/// - Message Passing Interface Forum, *MPI: A Message-Passing Interface Standard*, Version 4.0,
///   2021.
pub struct MpiComm {
    rank: usize,
    size: usize,
    owns_init: bool,
}

impl core::fmt::Debug for MpiComm {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MpiComm")
            .field("rank", &self.rank)
            .field("size", &self.size)
            .finish()
    }
}

impl MpiComm {
    /// Probe whether a compatible MPI shared library (`libmpi.so` / `libmpich.so`) can be
    /// dynamically loaded on this host.
    ///
    /// # Returns
    ///
    /// `true` on Unix hosts where a supported OpenMPI or MPICH shared library is present and all
    /// required MPI collective symbols resolve cleanly; `false` otherwise (including non-Unix
    /// platforms).
    pub fn is_available() -> bool {
        #[cfg(unix)]
        {
            mpi_dyn::lib().is_ok()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// Dynamically load `libmpi.so`, initialize MPI if needed, and wrap `MPI_COMM_WORLD`.
    ///
    /// Queries `MPI_Initialized` first: if MPI has not been started yet, calls
    /// `MPI_Init_thread` requesting `MPI_THREAD_FUNNELED` and marks this handle as owning
    /// finalization (so `Drop` invokes `MPI_Finalize`). If the caller or runtime already called
    /// `MPI_Init` / `MPI_Init_thread`, this constructor attaches to `MPI_COMM_WORLD` without
    /// calling `MPI_Finalize` on drop.
    ///
    /// # Returns
    ///
    /// An [`MpiComm`] handle configured with the calling process's `MPI_Comm_rank` and
    /// `MPI_Comm_size` on `MPI_COMM_WORLD`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if called on a non-Unix platform, if `libmpi.so` /
    ///   `libmpich.so` cannot be loaded via `dlopen`, if any required MPI symbol fails to resolve,
    ///   or if `MPI_Initialized`, `MPI_Init_thread`, `MPI_Comm_rank`, or `MPI_Comm_size` returns a
    ///   non-zero MPI error code.
    pub fn init_world() -> Result<Self> {
        #[cfg(not(unix))]
        {
            Err(LibreSparseError::DeviceError(
                "MpiComm dynamic loader is currently supported on Unix platforms".into(),
            ))
        }
        #[cfg(unix)]
        {
            use core::ffi::c_int;
            let m = mpi_dyn::lib()?;
            let mut is_init: c_int = 0;
            mpi_dyn::check(unsafe { (m.initialized)(&mut is_init) }, "MPI_Initialized")?;
            let owns_init = if is_init == 0 {
                let mut provided: c_int = 0;
                mpi_dyn::check(
                    unsafe {
                        (m.init_thread)(
                            core::ptr::null_mut(),
                            core::ptr::null_mut(),
                            mpi_dyn::MPI_THREAD_FUNNELED,
                            &mut provided,
                        )
                    },
                    "MPI_Init_thread",
                )?;
                true
            } else {
                false
            };

            let mut rank: c_int = 0;
            let mut size: c_int = 1;
            match &m.abi {
                mpi_dyn::MpiAbi::OpenMpi {
                    comm_world,
                    comm_rank,
                    comm_size,
                    ..
                } => {
                    mpi_dyn::check(
                        unsafe { comm_rank(*comm_world, &mut rank) },
                        "MPI_Comm_rank",
                    )?;
                    mpi_dyn::check(
                        unsafe { comm_size(*comm_world, &mut size) },
                        "MPI_Comm_size",
                    )?;
                }
                mpi_dyn::MpiAbi::Mpich {
                    comm_world,
                    comm_rank,
                    comm_size,
                    ..
                } => {
                    mpi_dyn::check(
                        unsafe { comm_rank(*comm_world, &mut rank) },
                        "MPI_Comm_rank",
                    )?;
                    mpi_dyn::check(
                        unsafe { comm_size(*comm_world, &mut size) },
                        "MPI_Comm_size",
                    )?;
                }
            }
            Ok(Self {
                rank: rank as usize,
                size: size as usize,
                owns_init,
            })
        }
    }
}

impl Drop for MpiComm {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.owns_init
            && let Ok(m) = mpi_dyn::lib()
        {
            let mut is_fin: core::ffi::c_int = 0;
            if unsafe { (m.finalized)(&mut is_fin) } == mpi_dyn::MPI_SUCCESS && is_fin == 0 {
                let _ = unsafe { (m.finalize)() };
            }
        }
    }
}

#[cfg(unix)]
impl Communicator for MpiComm {
    #[inline]
    fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    fn size(&self) -> usize {
        self.size
    }

    fn barrier(&self) -> Result<()> {
        let m = mpi_dyn::lib()?;
        match &m.abi {
            mpi_dyn::MpiAbi::OpenMpi {
                comm_world,
                barrier,
                ..
            } => mpi_dyn::check(unsafe { barrier(*comm_world) }, "MPI_Barrier"),
            mpi_dyn::MpiAbi::Mpich {
                comm_world,
                barrier,
                ..
            } => mpi_dyn::check(unsafe { barrier(*comm_world) }, "MPI_Barrier"),
        }
    }

    fn allreduce_sum_f64(&self, local: &[f64], global: &mut [f64]) -> Result<()> {
        use core::ffi::{c_int, c_void};
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MpiComm::allreduce_sum_f64",
                expected: local.len(),
                actual: global.len(),
            });
        }
        if local.is_empty() {
            return Ok(());
        }
        let m = mpi_dyn::lib()?;
        let cnt = local.len() as c_int;
        match &m.abi {
            mpi_dyn::MpiAbi::OpenMpi {
                comm_world,
                dt_f64,
                op_sum,
                allreduce,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allreduce(
                        local.as_ptr().cast::<c_void>(),
                        global.as_mut_ptr().cast::<c_void>(),
                        cnt,
                        *dt_f64,
                        *op_sum,
                        *comm_world,
                    )
                },
                "MPI_Allreduce(f64, SUM)",
            ),
            mpi_dyn::MpiAbi::Mpich {
                comm_world,
                dt_f64,
                op_sum,
                allreduce,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allreduce(
                        local.as_ptr().cast::<c_void>(),
                        global.as_mut_ptr().cast::<c_void>(),
                        cnt,
                        *dt_f64,
                        *op_sum,
                        *comm_world,
                    )
                },
                "MPI_Allreduce(f64, SUM)",
            ),
        }
    }

    fn allreduce_sum_f32(&self, local: &[f32], global: &mut [f32]) -> Result<()> {
        use core::ffi::{c_int, c_void};
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MpiComm::allreduce_sum_f32",
                expected: local.len(),
                actual: global.len(),
            });
        }
        if local.is_empty() {
            return Ok(());
        }
        let m = mpi_dyn::lib()?;
        let cnt = local.len() as c_int;
        match &m.abi {
            mpi_dyn::MpiAbi::OpenMpi {
                comm_world,
                dt_f32,
                op_sum,
                allreduce,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allreduce(
                        local.as_ptr().cast::<c_void>(),
                        global.as_mut_ptr().cast::<c_void>(),
                        cnt,
                        *dt_f32,
                        *op_sum,
                        *comm_world,
                    )
                },
                "MPI_Allreduce(f32, SUM)",
            ),
            mpi_dyn::MpiAbi::Mpich {
                comm_world,
                dt_f32,
                op_sum,
                allreduce,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allreduce(
                        local.as_ptr().cast::<c_void>(),
                        global.as_mut_ptr().cast::<c_void>(),
                        cnt,
                        *dt_f32,
                        *op_sum,
                        *comm_world,
                    )
                },
                "MPI_Allreduce(f32, SUM)",
            ),
        }
    }

    fn allreduce_sum_u64(&self, local: &[u64], global: &mut [u64]) -> Result<()> {
        use core::ffi::{c_int, c_void};
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MpiComm::allreduce_sum_u64",
                expected: local.len(),
                actual: global.len(),
            });
        }
        if local.is_empty() {
            return Ok(());
        }
        let m = mpi_dyn::lib()?;
        let cnt = local.len() as c_int;
        match &m.abi {
            mpi_dyn::MpiAbi::OpenMpi {
                comm_world,
                dt_uint64,
                op_sum,
                allreduce,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allreduce(
                        local.as_ptr().cast::<c_void>(),
                        global.as_mut_ptr().cast::<c_void>(),
                        cnt,
                        *dt_uint64,
                        *op_sum,
                        *comm_world,
                    )
                },
                "MPI_Allreduce(u64, SUM)",
            ),
            mpi_dyn::MpiAbi::Mpich {
                comm_world,
                dt_uint64,
                op_sum,
                allreduce,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allreduce(
                        local.as_ptr().cast::<c_void>(),
                        global.as_mut_ptr().cast::<c_void>(),
                        cnt,
                        *dt_uint64,
                        *op_sum,
                        *comm_world,
                    )
                },
                "MPI_Allreduce(u64, SUM)",
            ),
        }
    }

    fn allreduce_max_f64(&self, local: &[f64], global: &mut [f64]) -> Result<()> {
        use core::ffi::{c_int, c_void};
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MpiComm::allreduce_max_f64",
                expected: local.len(),
                actual: global.len(),
            });
        }
        if local.is_empty() {
            return Ok(());
        }
        let m = mpi_dyn::lib()?;
        let cnt = local.len() as c_int;
        match &m.abi {
            mpi_dyn::MpiAbi::OpenMpi {
                comm_world,
                dt_f64,
                op_max,
                allreduce,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allreduce(
                        local.as_ptr().cast::<c_void>(),
                        global.as_mut_ptr().cast::<c_void>(),
                        cnt,
                        *dt_f64,
                        *op_max,
                        *comm_world,
                    )
                },
                "MPI_Allreduce(f64, MAX)",
            ),
            mpi_dyn::MpiAbi::Mpich {
                comm_world,
                dt_f64,
                op_max,
                allreduce,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allreduce(
                        local.as_ptr().cast::<c_void>(),
                        global.as_mut_ptr().cast::<c_void>(),
                        cnt,
                        *dt_f64,
                        *op_max,
                        *comm_world,
                    )
                },
                "MPI_Allreduce(f64, MAX)",
            ),
        }
    }

    fn allreduce_min_i32(&self, local: &[i32], global: &mut [i32]) -> Result<()> {
        use core::ffi::{c_int, c_void};
        if local.len() != global.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MpiComm::allreduce_min_i32",
                expected: local.len(),
                actual: global.len(),
            });
        }
        if local.is_empty() {
            return Ok(());
        }
        let m = mpi_dyn::lib()?;
        let cnt = local.len() as c_int;
        match &m.abi {
            mpi_dyn::MpiAbi::OpenMpi {
                comm_world,
                dt_int32,
                op_min,
                allreduce,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allreduce(
                        local.as_ptr().cast::<c_void>(),
                        global.as_mut_ptr().cast::<c_void>(),
                        cnt,
                        *dt_int32,
                        *op_min,
                        *comm_world,
                    )
                },
                "MPI_Allreduce(i32, MIN)",
            ),
            mpi_dyn::MpiAbi::Mpich {
                comm_world,
                dt_int32,
                op_min,
                allreduce,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allreduce(
                        local.as_ptr().cast::<c_void>(),
                        global.as_mut_ptr().cast::<c_void>(),
                        cnt,
                        *dt_int32,
                        *op_min,
                        *comm_world,
                    )
                },
                "MPI_Allreduce(i32, MIN)",
            ),
        }
    }

    fn bcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        use core::ffi::{c_int, c_void};
        if buf.is_empty() {
            return Ok(());
        }
        let m = mpi_dyn::lib()?;
        match &m.abi {
            mpi_dyn::MpiAbi::OpenMpi {
                comm_world,
                dt_byte,
                bcast,
                ..
            } => mpi_dyn::check(
                unsafe {
                    bcast(
                        buf.as_mut_ptr().cast::<c_void>(),
                        buf.len() as c_int,
                        *dt_byte,
                        root as c_int,
                        *comm_world,
                    )
                },
                "MPI_Bcast",
            ),
            mpi_dyn::MpiAbi::Mpich {
                comm_world,
                dt_byte,
                bcast,
                ..
            } => mpi_dyn::check(
                unsafe {
                    bcast(
                        buf.as_mut_ptr().cast::<c_void>(),
                        buf.len() as c_int,
                        *dt_byte,
                        root as c_int,
                        *comm_world,
                    )
                },
                "MPI_Bcast",
            ),
        }
    }

    fn allgatherv_bytes(&self, send: &[u8], recv_counts: &[usize], recv: &mut [u8]) -> Result<()> {
        use core::ffi::{c_int, c_void};
        if recv_counts.len() != self.size {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MpiComm::allgatherv_bytes",
                expected: self.size,
                actual: recv_counts.len(),
            });
        }
        let rcnts: Vec<c_int> = recv_counts.iter().map(|&c| c as c_int).collect();
        let mut rdispls = Vec::with_capacity(self.size);
        let mut off = 0i32;
        for &c in &rcnts {
            rdispls.push(off);
            off += c;
        }
        let m = mpi_dyn::lib()?;
        match &m.abi {
            mpi_dyn::MpiAbi::OpenMpi {
                comm_world,
                dt_byte,
                allgatherv,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allgatherv(
                        send.as_ptr().cast::<c_void>(),
                        send.len() as c_int,
                        *dt_byte,
                        recv.as_mut_ptr().cast::<c_void>(),
                        rcnts.as_ptr(),
                        rdispls.as_ptr(),
                        *dt_byte,
                        *comm_world,
                    )
                },
                "MPI_Allgatherv",
            ),
            mpi_dyn::MpiAbi::Mpich {
                comm_world,
                dt_byte,
                allgatherv,
                ..
            } => mpi_dyn::check(
                unsafe {
                    allgatherv(
                        send.as_ptr().cast::<c_void>(),
                        send.len() as c_int,
                        *dt_byte,
                        recv.as_mut_ptr().cast::<c_void>(),
                        rcnts.as_ptr(),
                        rdispls.as_ptr(),
                        *dt_byte,
                        *comm_world,
                    )
                },
                "MPI_Allgatherv",
            ),
        }
    }

    fn alltoallv_bytes(
        &self,
        send: &[u8],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [u8],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<()> {
        use core::ffi::{c_int, c_void};
        let scnts: Vec<c_int> = send_counts.iter().map(|&c| c as c_int).collect();
        let sdispls: Vec<c_int> = send_displs.iter().map(|&d| d as c_int).collect();
        let rcnts: Vec<c_int> = recv_counts.iter().map(|&c| c as c_int).collect();
        let rdispls: Vec<c_int> = recv_displs.iter().map(|&d| d as c_int).collect();
        let m = mpi_dyn::lib()?;
        match &m.abi {
            mpi_dyn::MpiAbi::OpenMpi {
                comm_world,
                dt_byte,
                alltoallv,
                ..
            } => mpi_dyn::check(
                unsafe {
                    alltoallv(
                        send.as_ptr().cast::<c_void>(),
                        scnts.as_ptr(),
                        sdispls.as_ptr(),
                        *dt_byte,
                        recv.as_mut_ptr().cast::<c_void>(),
                        rcnts.as_ptr(),
                        rdispls.as_ptr(),
                        *dt_byte,
                        *comm_world,
                    )
                },
                "MPI_Alltoallv",
            ),
            mpi_dyn::MpiAbi::Mpich {
                comm_world,
                dt_byte,
                alltoallv,
                ..
            } => mpi_dyn::check(
                unsafe {
                    alltoallv(
                        send.as_ptr().cast::<c_void>(),
                        scnts.as_ptr(),
                        sdispls.as_ptr(),
                        *dt_byte,
                        recv.as_mut_ptr().cast::<c_void>(),
                        rcnts.as_ptr(),
                        rdispls.as_ptr(),
                        *dt_byte,
                        *comm_world,
                    )
                },
                "MPI_Alltoallv",
            ),
        }
    }
}

#[cfg(not(unix))]
impl Communicator for MpiComm {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        self.size
    }
    fn barrier(&self) -> Result<()> {
        Err(LibreSparseError::DeviceError(
            "MpiComm unsupported on non-Unix".into(),
        ))
    }
    fn allreduce_sum_f64(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
        Err(LibreSparseError::DeviceError(
            "MpiComm unsupported on non-Unix".into(),
        ))
    }
    fn allreduce_sum_f32(&self, _: &[f32], _: &mut [f32]) -> Result<()> {
        Err(LibreSparseError::DeviceError(
            "MpiComm unsupported on non-Unix".into(),
        ))
    }
    fn allreduce_sum_u64(&self, _: &[u64], _: &mut [u64]) -> Result<()> {
        Err(LibreSparseError::DeviceError(
            "MpiComm unsupported on non-Unix".into(),
        ))
    }
    fn allreduce_max_f64(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
        Err(LibreSparseError::DeviceError(
            "MpiComm unsupported on non-Unix".into(),
        ))
    }
    fn allreduce_min_i32(&self, _: &[i32], _: &mut [i32]) -> Result<()> {
        Err(LibreSparseError::DeviceError(
            "MpiComm unsupported on non-Unix".into(),
        ))
    }
    fn bcast_bytes(&self, _: usize, _: &mut [u8]) -> Result<()> {
        Err(LibreSparseError::DeviceError(
            "MpiComm unsupported on non-Unix".into(),
        ))
    }
    fn allgatherv_bytes(&self, _: &[u8], _: &[usize], _: &mut [u8]) -> Result<()> {
        Err(LibreSparseError::DeviceError(
            "MpiComm unsupported on non-Unix".into(),
        ))
    }
    fn alltoallv_bytes(
        &self,
        _: &[u8],
        _: &[usize],
        _: &[usize],
        _: &mut [u8],
        _: &[usize],
        _: &[usize],
    ) -> Result<()> {
        Err(LibreSparseError::DeviceError(
            "MpiComm unsupported on non-Unix".into(),
        ))
    }
}

// ============================================================================
// MultiGpuContext<R> (Single-Process Multi-GPU SPMD Orchestrator)
// ============================================================================

/// Single-process multi-GPU SPMD execution context (`cuDSS MG` / `cuSPARSE Mg` style).
///
/// Commonly used on single-node multi-GPU workstations and NVLink servers (e.g., 2–8× NVIDIA
/// GPUs or heterogeneous Vulkan discrete + integrated GPUs) to drive distributed Krylov solvers
/// ([`crate::distributed::dist_pcg_solve`], [`crate::distributed::dist_gmres_solve`]) and
/// multi-GPU direct solvers ([`crate::distributed::MultiGpuSparseCholesky`],
/// [`crate::distributed::MultiGpuSparseLdlt`], [`crate::distributed::MultiGpuSparseLu`]) without
/// MPI launcher setup.
///
/// Owns `P ≥ 1` CubeCL `Client` handles paired with a connected group of `P`
/// [`InProcessComm`] endpoints. On CUDA builds, `MultiGpuContext::from_cuda_ordinals` and
/// `MultiGpuContext::all_cuda_gpus` automatically negotiate direct NVLink / PCIe P2P memory access
/// across all distinct GPU pairs.
pub struct MultiGpuContext {
    clients: Vec<Client>,
    comms: Vec<InProcessComm>,
}

impl MultiGpuContext {
    /// Build a multi-GPU context from an explicit list of CubeCL `Client` handles.
    ///
    /// Pairs the `P = clients.len()` clients with a host-staged [`InProcessComm`] group created
    /// via [`InProcessComm::new`]. On CUDA systems where NVLink/PCIe P2P is desired, prefer
    /// `MultiGpuContext::from_cuda_ordinals` or `MultiGpuContext::all_cuda_gpus`.
    ///
    /// # Parameters
    ///
    /// - `clients`: Non-empty vector of `P ≥ 1` CubeCL [`Client`] handles (one per rank;
    ///   multiple entries may point to the same physical GPU for simulated multi-rank testing).
    ///
    /// # Returns
    ///
    /// A [`MultiGpuContext`] owning `clients` and `P` connected [`InProcessComm`] endpoints.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `clients` is empty.
    pub fn from_clients(clients: Vec<Client>) -> Result<Self> {
        if clients.is_empty() {
            return Err(LibreSparseError::InvalidConfig(
                "MultiGpuContext::from_clients: at least one client is required".into(),
            ));
        }
        let comms = InProcessComm::new(clients.len())?;
        Ok(Self { clients, comms })
    }

    /// Return the number of GPU ranks `P ≥ 1` managed by this context.
    ///
    /// # Returns
    ///
    /// Total rank count `P`.
    #[inline]
    pub fn num_devices(&self) -> usize {
        self.clients.len()
    }

    /// Return the slice of underlying CubeCL [`Client`] handles indexed by rank
    /// `0..self.num_devices()`.
    ///
    /// # Returns
    ///
    /// Slice of length `P` containing rank `r`'s GPU client at index `r`.
    #[inline]
    pub fn clients(&self) -> &[Client] {
        &self.clients
    }

    /// Return the slice of connected [`InProcessComm`] endpoints indexed by rank
    /// `0..self.num_devices()`.
    ///
    /// # Returns
    ///
    /// Slice of length `P` containing rank `r`'s communicator endpoint at index `r`.
    #[inline]
    pub fn comms(&self) -> &[InProcessComm] {
        &self.comms
    }

    /// Report whether direct CUDA GPU-to-GPU P2P transfers are active across all device pairs.
    ///
    /// # Returns
    ///
    /// `true` if constructed on at least two distinct peer-accessible CUDA GPUs with P2P enabled;
    /// `false` otherwise.
    #[inline]
    pub fn cuda_p2p_enabled(&self) -> bool {
        self.comms[0].cuda_p2p_enabled()
    }

    /// Report whether every participating GPU rank supports native `f64` (FP64) compute kernels.
    ///
    /// # Returns
    ///
    /// `true` if all ranks expose hardware FP64 (`shaderFloat64` on Vulkan, or CUDA/HIP);
    /// `false` if any rank lacks FP64 support.
    #[inline]
    pub fn supports_f64(&self) -> bool {
        self.clients
            .iter()
            .all(crate::context::client_supports_float::<f64>)
    }

    /// Execute an SPMD closure concurrently across all `P` GPUs using scoped OS threads.
    ///
    /// When `P == 1`, runs `f` inline on the calling thread with zero thread-spawning overhead.
    /// When `P > 1`, spawns `P` scoped threads (`std::thread::scope`), invoking
    /// `f(rank, &clients[rank], &comms[rank])` concurrently for each `rank ∈ {0, …, P - 1}` and
    /// joining all threads before returning.
    ///
    /// # Parameters
    ///
    /// - `f`: `Sync` closure receiving `(rank, client, comm)` for each GPU rank and returning
    ///   `Result<T>`. Every rank must participate symmetrically in any collectives invoked on
    ///   `comm`.
    ///
    /// # Returns
    ///
    /// A `Vec<T>` of length `P` containing each rank's return value in rank order `0..P`.
    ///
    /// # Errors
    ///
    /// - Propagates the first `Err` returned by any rank's invocation of `f`.
    /// - [`LibreSparseError::DeviceError`] if any worker thread panics.
    pub fn run_spmd<T, F>(&self, f: F) -> Result<Vec<T>>
    where
        T: Send,
        F: Fn(usize, &Client, &InProcessComm) -> Result<T> + Sync,
    {
        let p = self.clients.len();
        if p == 1 {
            return Ok(vec![f(0, &self.clients[0], &self.comms[0])?]);
        }
        let mut results: Vec<Option<Result<T>>> = (0..p).map(|_| None).collect();
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(p);
            for rank in 0..p {
                let client = &self.clients[rank];
                let comm = &self.comms[rank];
                let f_ref = &f;
                handles.push(s.spawn(move || f_ref(rank, client, comm)));
            }
            for (rank, h) in handles.into_iter().enumerate() {
                let res = h.join().unwrap_or_else(|_| {
                    Err(LibreSparseError::DeviceError(format!(
                        "MultiGpuContext worker thread {rank} panicked"
                    )))
                });
                results[rank] = Some(res);
            }
        });
        results.into_iter().map(|r| r.unwrap()).collect()
    }
}

#[cfg(feature = "cuda")]
impl MultiGpuContext {
    /// Create a multi-GPU CUDA context on the specified CUDA device ordinals with automatic
    /// NVLink / PCIe P2P enablement.
    ///
    /// Instantiates one CubeCL `CudaRuntime` client per ordinal and initializes
    /// [`InProcessComm::new_cuda_p2p`]. Repeated ordinals (such as `&[0, 0]`) are supported for
    /// simulated multi-rank testing on a single GPU and automatically fall back to host-staged
    /// collectives.
    ///
    /// # Parameters
    ///
    /// - `ordinals`: Non-empty slice of 0-based CUDA device ordinals (e.g., `&[0, 1]` or
    ///   `&[0, 1, 2, 3]`).
    ///
    /// # Returns
    ///
    /// A CUDA [`MultiGpuContext`] spanning `ordinals`, with direct P2P enabled whenever all
    /// distinct GPU pairs support peer access.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `ordinals` is empty.
    pub fn from_cuda_ordinals(ordinals: &[usize]) -> Result<Self> {
        if ordinals.is_empty() {
            return Err(LibreSparseError::InvalidConfig(
                "MultiGpuContext::from_cuda_ordinals: ordinals must be non-empty".into(),
            ));
        }
        use cubecl::__private::Runtime;
        let clients: Vec<_> = ordinals
            .iter()
            .map(|&ord| cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(ord)))
            .collect();
        let dev_ids: Vec<i32> = ordinals.iter().map(|&ord| ord as i32).collect();
        let comms = InProcessComm::new_cuda_p2p(dev_ids)?;
        Ok(Self { clients, comms })
    }

    /// Create a multi-GPU CUDA context spanning all visible NVIDIA GPUs (`0..cuda_device_count()`).
    ///
    /// Queries [`cuda_device_count`] and delegates to [`Self::from_cuda_ordinals`], automatically
    /// enabling NVLink / PCIe P2P across all peer-capable devices.
    ///
    /// # Returns
    ///
    /// A CUDA [`MultiGpuContext`] covering every GPU visible to the CUDA driver.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if the CUDA driver cannot be queried or reports zero
    ///   CUDA devices.
    pub fn all_cuda_gpus() -> Result<Self> {
        let count = cuda_device_count()?;
        if count == 0 {
            return Err(LibreSparseError::DeviceError(
                "MultiGpuContext::all_cuda_gpus: no CUDA devices found".into(),
            ));
        }
        let ordinals: Vec<usize> = (0..count).collect();
        Self::from_cuda_ordinals(&ordinals)
    }
}

#[cfg(feature = "hip")]
impl MultiGpuContext {
    /// Create a multi-GPU AMD HIP / ROCm context on the specified device ordinals.
    ///
    /// Instantiates one CubeCL `HipRuntime` client per ordinal and connects them with
    /// [`InProcessComm`].
    ///
    /// # Parameters
    ///
    /// - `ordinals`: Non-empty slice of 0-based AMD HIP GPU device ordinals.
    ///
    /// # Returns
    ///
    /// A HIP [`MultiGpuContext`] spanning `ordinals`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `ordinals` is empty.
    pub fn from_hip_ordinals(ordinals: &[usize]) -> Result<Self> {
        if ordinals.is_empty() {
            return Err(LibreSparseError::InvalidConfig(
                "MultiGpuContext::from_hip_ordinals: ordinals must be non-empty".into(),
            ));
        }
        use cubecl::__private::Runtime as _;
        let clients: Vec<_> = ordinals
            .iter()
            .map(|&ord| cubecl::hip::HipRuntime::client(&cubecl::hip::AmdDevice::new(ord)))
            .collect();
        Self::from_clients(clients)
    }
}

#[cfg(all(feature = "metal-native", target_vendor = "apple"))]
impl MultiGpuContext {
    /// Create a multi-GPU native Apple Metal context from an explicit list of
    /// [`cubecl::metal::MetalDevice`] targets.
    ///
    /// # Parameters
    ///
    /// - `devices`: Non-empty slice of [`cubecl::metal::MetalDevice`] targets (one per rank).
    ///
    /// # Returns
    ///
    /// A native Metal [`MultiGpuContext`] bound to `devices`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `devices` is empty.
    pub fn from_metal_devices(devices: &[cubecl::metal::MetalDevice]) -> Result<Self> {
        if devices.is_empty() {
            return Err(LibreSparseError::InvalidConfig(
                "MultiGpuContext::from_metal_devices: devices must be non-empty".into(),
            ));
        }
        use cubecl::__private::Runtime as _;
        let clients: Vec<_> = devices
            .iter()
            .map(cubecl::metal::MetalRuntime::client)
            .collect();
        Self::from_clients(clients)
    }
}

#[cfg(feature = "wgpu")]
impl MultiGpuContext {
    /// Create a multi-GPU WGPU/Vulkan/Metal context from an explicit list of
    /// [`cubecl::wgpu::WgpuDevice`] targets.
    ///
    /// Supports both homogeneous multi-GPU Vulkan rigs and heterogeneous combinations such as
    /// `&[WgpuDevice::DiscreteGpu(0), WgpuDevice::IntegratedGpu(0)]`, using host-staged
    /// [`InProcessComm`] collectives.
    ///
    /// # Parameters
    ///
    /// - `devices`: Non-empty slice of [`cubecl::wgpu::WgpuDevice`] targets (one per rank).
    ///
    /// # Returns
    ///
    /// A WGPU [`MultiGpuContext`] bound to `devices`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `devices` is empty.
    pub fn from_wgpu_devices(devices: &[cubecl::wgpu::WgpuDevice]) -> Result<Self> {
        if devices.is_empty() {
            return Err(LibreSparseError::InvalidConfig(
                "MultiGpuContext::from_wgpu_devices: devices must be non-empty".into(),
            ));
        }
        use cubecl::__private::Runtime as _;
        let clients: Vec<_> = devices
            .iter()
            .map(cubecl::wgpu::WgpuRuntime::<cubecl::wgpu::AutoCompiler>::client)
            .collect();
        Self::from_clients(clients)
    }
}
