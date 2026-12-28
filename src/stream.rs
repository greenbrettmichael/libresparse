//! Portable multi-stream execution adapter for `libresparse`.
//!
//! Provides a clean, safe-to-call multi-stream abstraction ([`StreamPool`]) that encapsulates
//! CubeCL 0.11's internal multi-stream machinery (`StreamId`, `Client::set_stream`, and
//! `MultiStream::resolve` cross-stream event synchronization) so callers across dense and sparse
//! solvers never touch `unsafe` stream plumbing directly.
//!
//! Once CubeCL ships an official safe multi-stream & event API
//! (<https://github.com/tracel-ai/cubecl/issues/2571>), only this module needs to be swapped.
//!
//! ## Backend Behavior
//! - **CUDA (`--features cuda`)**: Allocates fixed worker slots (`base_stream_id + 1 + slot`)
//!   mapping to real `CU_STREAM_NON_BLOCKING` hardware streams in CubeCL's 128-stream pool.
//!   Cross-stream dependencies (`wait_*`) emit device-side `cuEventRecord` + `cuStreamWaitEvent`
//!   with **zero host synchronization** by binding a 4-byte pooled cursor token from the source
//!   stream into a 1-thread no-op fence kernel on the destination stream.
//! - **WGPU / Vulkan SPIR-V / WGSL**: `cubecl-wgpu`'s `SchedulerMultiStream` multiplexes all
//!   streams onto a single `wgpu::Queue`, so this adapter degrades cleanly to a zero-overhead
//!   single-stream passthrough of the caller's `Client`.
//! - Set `LIBRESPARSE_SINGLE_STREAM=1` in the environment to force single-stream execution on all
//!   backends (useful for A/B benchmarking or debugging stream ordering).

use std::sync::OnceLock;

use cubecl::prelude::*;
use cubecl_environment::stream::StreamId;

/// 1-thread no-op fence kernel launched on the destination stream with a freshly allocated 4-byte
/// token handle from the source stream. Because `token` carries the source stream's latest cursor,
/// `cubecl-runtime`'s `MultiStream::resolve` automatically inserts a hardware
/// `cuEventRecord(src)` + `cuStreamWaitEvent(dst)` barrier without blocking the host.
#[cube(launch_unchecked)]
fn stream_fence_kernel(token: &[u32]) {
    if UNIT_POS_X == 1u32 {
        let _ = token[0];
    }
}

fn single_stream_forced() -> bool {
    static FORCED: OnceLock<bool> = OnceLock::new();
    *FORCED.get_or_init(|| {
        std::env::var("LIBRESPARSE_SINGLE_STREAM")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// Checks whether the CubeCL [`Client`] backend supports true hardware multi-stream concurrency.
///
/// Currently returns `true` for `CudaRuntime` clients (when compiled with `--features cuda`),
/// unless the environment variable `LIBRESPARSE_SINGLE_STREAM` is set to `1` or `true` (cached on
/// first query via `OnceLock`). Returns `false` on WebGPU/Vulkan/CPU runtimes where queues
/// are serialized.
///
/// # Returns
/// `true` if distinct hardware worker streams will be created by [`StreamPool::new`], or
/// `false` if all work falls back to the caller's primary stream.
pub fn multi_stream_supported(client: &Client) -> bool {
    if single_stream_forced() {
        return false;
    }
    #[cfg(feature = "cuda")]
    {
        if client.service_id().service
            == core::any::TypeId::of::<
                <cubecl::cuda::CudaRuntime as cubecl::__private::Runtime>::Server,
            >()
        {
            return true;
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = client;
    false
}

/// Lightweight pool of a primary caller stream plus `k` auxiliary hardware worker streams.
///
/// Commonly used by supernodal sparse direct factorizations (concurrently factoring
/// independent elimination-tree branches), variable-batched dense kernels, overlapping
/// domain-decomposition subdomains, and custom multi-stream GPU pipelines to overlap small
/// independent kernels without host synchronization.
///
/// Reuses fixed relative stream slots (`StreamId::current().value + 1 + slot`, capped at 16
/// workers) so repeated solver calls share the same small set of CUDA streams and pooled
/// memory allocators without leaking streams or bloating VRAM. On backends without hardware
/// multi-stream support (such as WGPU), every worker accessor transparently aliases the
/// primary stream and all cross-stream waits become zero-cost no-ops.
pub struct StreamPool {
    primary: Client,
    workers: Vec<Client>,
    enabled: bool,
}

impl StreamPool {
    /// Creates a stream pool anchored on `primary` with up to `num_workers` auxiliary worker
    /// streams.
    ///
    /// Worker count is clamped to `16` to avoid exhausting CubeCL's 128-stream CUDA pool.
    /// On backends where [`multi_stream_supported`] returns `false` (or when
    /// `num_workers == 0`), no auxiliary streams are created: all worker accessors return
    /// `primary` and all cross-stream waits are zero-cost no-ops.
    ///
    /// # Parameters
    /// - `primary`: Caller's CubeCL [`Client`] representing the primary stream.
    /// - `num_workers`: Desired number of auxiliary hardware worker streams (clamped to `16`).
    ///
    /// # Returns
    /// A configured [`StreamPool`] ready to dispatch concurrent work and device-side fences.
    pub fn new(primary: &Client, num_workers: usize) -> Self {
        let enabled = num_workers > 0 && multi_stream_supported(primary) && !primary.is_capturing();
        if !enabled {
            return Self {
                primary: primary.clone(),
                workers: Vec::new(),
                enabled: false,
            };
        }

        // Anchor worker IDs relative to the calling thread's current StreamId so worker slots
        // never collide with `primary` modulo CubeCL's `max_streams` (default 128).
        let base = StreamId::current().value;
        let clamped_workers = num_workers.min(16);
        let mut workers = Vec::with_capacity(clamped_workers);
        for slot in 0..clamped_workers {
            let mut c = primary.clone();
            let sid = StreamId {
                value: base.wrapping_add(1 + slot as u64),
            };
            // SAFETY: CubeCL 0.10's `CudaServer` manages a 128-stream `MultiStream` pool of
            // `CU_STREAM_NON_BLOCKING` streams and resolves cross-stream dependencies via
            // explicit `wait_*` fences emitted by this adapter.
            unsafe {
                c.set_stream(sid);
            }
            workers.push(c);
        }

        Self {
            primary: primary.clone(),
            workers,
            enabled: true,
        }
    }

    /// Returns `true` when distinct hardware worker streams are active in this pool.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`StreamPool`].
    ///
    /// # Returns
    /// `true` if multi-stream execution is active, or `false` when operating in single-stream
    /// fallback mode.
    #[inline]
    pub fn is_multi_stream(&self) -> bool {
        self.enabled
    }

    /// Returns the number of active auxiliary worker streams (`0` in single-stream fallback mode).
    ///
    /// # Parameters
    /// - `self`: Reference to this [`StreamPool`].
    ///
    /// # Returns
    /// Number of auxiliary worker streams (`0..=16`).
    #[inline]
    pub fn num_workers(&self) -> usize {
        self.workers.len()
    }

    /// Returns a reference to the primary (caller's) stream [`Client`].
    ///
    /// # Parameters
    /// - `self`: Reference to this [`StreamPool`].
    ///
    /// # Returns
    /// Borrowed [`Client`] bound to the primary stream.
    #[inline]
    pub fn primary(&self) -> &Client {
        &self.primary
    }

    /// Returns a reference to auxiliary worker stream `idx`, or [`Self::primary`] when running
    /// in single-stream fallback mode.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`StreamPool`].
    /// - `idx`: 0-based worker stream index (`idx < self.num_workers()` when
    ///   [`Self::is_multi_stream`] is `true`).
    ///
    /// # Returns
    /// Borrowed [`Client`] bound to worker stream `idx` (or `primary` if single-stream).
    ///
    /// # Panics
    /// Panics if [`Self::is_multi_stream`] is `true` and `idx >= self.num_workers()`.
    #[inline]
    pub fn worker(&self, idx: usize) -> &Client {
        if self.enabled {
            &self.workers[idx]
        } else {
            &self.primary
        }
    }

    /// Insert a device-side dependency so all subsequent work on `dst` waits for all previously
    /// enqueued work on `src` (zero host synchronization).
    ///
    /// Note: Must be called immediately after the last kernel on `src` that `dst` depends on,
    /// before submitting independent overlapping work to `src`.
    #[inline]
    fn emit_fence(src: &Client, dst: &Client) {
        // Allocating a 4-byte handle on `src` increments `src`'s logical cursor and stamps the
        // handle with `(src_stream, src_cursor)`. Binding that handle on `dst` forces CubeCL's
        // `MultiStream::resolve` to record a CUDA event on `src` right now and wait on it on `dst`.
        let token = src.empty(4);
        unsafe {
            stream_fence_kernel::launch_unchecked(
                dst,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(token, 1),
            );
        }
    }

    /// Inserts a device-side barrier making `worker(worker_idx)` wait for all prior work
    /// submitted to [`Self::primary`] without blocking the host thread.
    ///
    /// No-op in single-stream fallback mode.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`StreamPool`].
    /// - `worker_idx`: 0-based index of the waiting worker stream (`< self.num_workers()` when
    ///   multi-stream is enabled).
    ///
    /// # Panics
    /// Panics if [`Self::is_multi_stream`] is `true` and `worker_idx >= self.num_workers()`.
    #[inline]
    pub fn wait_worker_on_primary(&self, worker_idx: usize) {
        if self.enabled {
            Self::emit_fence(&self.primary, &self.workers[worker_idx]);
        }
    }

    /// Inserts a device-side barrier making [`Self::primary`] wait for all prior work
    /// submitted to `worker(worker_idx)` without blocking the host thread.
    ///
    /// No-op in single-stream fallback mode.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`StreamPool`].
    /// - `worker_idx`: 0-based index of the source worker stream (`< self.num_workers()` when
    ///   multi-stream is enabled).
    ///
    /// # Panics
    /// Panics if [`Self::is_multi_stream`] is `true` and `worker_idx >= self.num_workers()`.
    #[inline]
    pub fn wait_primary_on_worker(&self, worker_idx: usize) {
        if self.enabled {
            Self::emit_fence(&self.workers[worker_idx], &self.primary);
        }
    }

    /// Inserts a device-side barrier making `worker(dst_idx)` wait for all prior work
    /// submitted to `worker(src_idx)` without blocking the host thread.
    ///
    /// No-op in single-stream fallback mode or when `dst_idx == src_idx`.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`StreamPool`].
    /// - `dst_idx`: 0-based index of the waiting (destination) worker stream.
    /// - `src_idx`: 0-based index of the producing (source) worker stream.
    ///
    /// # Panics
    /// Panics if [`Self::is_multi_stream`] is `true`, `dst_idx != src_idx`, and either index is
    /// `>= self.num_workers()`.
    #[inline]
    pub fn wait_worker_on_worker(&self, dst_idx: usize, src_idx: usize) {
        if self.enabled && dst_idx != src_idx {
            Self::emit_fence(&self.workers[src_idx], &self.workers[dst_idx]);
        }
    }

    /// Inserts device-side barriers making [`Self::primary`] wait on every auxiliary worker
    /// stream so subsequent work on the caller's stream observes all worker results without
    /// blocking the host thread.
    ///
    /// No-op in single-stream fallback mode.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`StreamPool`].
    #[inline]
    pub fn join_all(&self) {
        if self.enabled {
            for w in &self.workers {
                Self::emit_fence(w, &self.primary);
            }
        }
    }

    /// Fans out `num_jobs` mutually independent GPU jobs round-robin across [`Self::primary`]
    /// and up to `self.num_workers()` auxiliary worker streams, emitting device-side fork and
    /// join fences **only** for worker streams that actually receive work.
    ///
    /// Before launching jobs, each active worker stream waits on `primary` so it observes all
    /// previously submitted setup work. After launching all jobs, `primary` waits on every
    /// active worker stream. When single-stream or `num_jobs <= 1`, executes directly on
    /// `primary` with zero fence overhead.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`StreamPool`].
    /// - `num_jobs`: Total number of independent indexed jobs (`0..num_jobs`).
    /// - `job`: Closure invoked once per index `idx in 0..num_jobs` with the assigned stream's
    ///   [`Client`] and job index `idx`. Concurrent jobs must not race on shared
    ///   mutable device buffers.
    pub fn fork_join_indexed<F>(&self, num_jobs: usize, mut job: F)
    where
        F: FnMut(&Client, usize),
    {
        if !self.enabled || num_jobs <= 1 {
            for idx in 0..num_jobs {
                job(&self.primary, idx);
            }
            return;
        }
        let active_workers = (num_jobs - 1).min(self.workers.len());
        let total_streams = 1 + active_workers;
        for w in 0..active_workers {
            self.wait_worker_on_primary(w);
        }
        for idx in 0..num_jobs {
            let slot = idx % total_streams;
            let c = if slot == 0 {
                &self.primary
            } else {
                &self.workers[slot - 1]
            };
            job(c, idx);
        }
        for w in 0..active_workers {
            self.wait_primary_on_worker(w);
        }
    }
}
