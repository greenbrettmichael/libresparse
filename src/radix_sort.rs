//! Portable CubeCL GPU 4-bit LSD radix sort, Blelloch exclusive prefix sum, and deterministic
//! COO-to-CSR sparse matrix assembly.
//!
//! Each radix pass processes 4 bits (16 buckets) across 256-element workgroups in three phases:
//! 1. **Per-block 16-bucket histogram** (`16 buckets × 16 chunks = 256` active threads, zero
//!    atomics, 2 KB shared memory).
//! 2. **Global hierarchical Blelloch exclusive scan** over the bucket-major histogram table.
//! 3. **Stable scatter** computing exact intra-block ranks in shared memory and scattering
//!    `(key, value)` pairs to globally sorted positions.
//!
//! All kernels use pure 32-bit integer arithmetic, strictly workgroup-uniform barriers, zero
//! atomic operations, and `≤ 2 KB` shared memory per workgroup — producing identical,
//! bit-reproducible output across CUDA, Vulkan SPIR-V, and WebGPU/WGSL backends.
//!
//! # References
//! - Blelloch, G. E. (1990). *Prefix Sums and Their Applications*. Technical Report
//!   CMU-CS-90-190, School of Computer Science, Carnegie Mellon University.
//! - Merrill, D., & Grimshaw, A. (2011). High Performance and Scalable Radix Sorting: A Case
//!   Study of Implementing Dynamic Parallelism for GPU Computing. *Parallel Processing Letters*,
//!   21(2), 245–272.

use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::error::{LibreSparseError, Result};
use crate::types::{CsrMatrix, DeviceVec, MAX_GRID_BLOCKS, launch_config_1d};

const RADIX_BLOCK: usize = 256;
const RADIX_BUCKETS: usize = 16;
const SCAN_BLOCK: usize = 256;

/// Compute a 2D CubeCount `(gx, gy, 1)` covering `num_blocks` logical blocks while staying strictly
/// below WebGPU's 65,535 per-dimension dispatch limit.
#[inline]
pub(crate) fn grid_2d_for_blocks(num_blocks: usize) -> (CubeCount, u32) {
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

/// Blelloch workgroup-level exclusive prefix sum of `u32` (256 elements per block, 1 KB SMEM).
#[cube(launch_unchecked)]
#[allow(clippy::manual_is_multiple_of)]
fn scan_block_u32_kernel(
    input: &[u32],
    output: &mut [u32],
    block_sums: &mut [u32],
    n_u32: u32,
    num_blocks_u32: u32,
    grid_x_u32: u32,
) {
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let num_blocks = num_blocks_u32 as usize;
    if bid >= num_blocks {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let idx = bid * SCAN_BLOCK + tid;

    let mut s = Shared::<[u32]>::new_slice(SCAN_BLOCK);
    let mut v_in = 0u32;
    if idx < n {
        v_in = input[idx];
    }
    s[tid] = v_in;
    sync_cube();

    // Up-sweep (reduce) phase over 256 = 2^8 elements.
    #[unroll]
    for shift in 0..8usize {
        let offset = 1usize << shift;
        let stride = offset * 2;
        if (tid + 1) % stride == 0 {
            let a = s[tid];
            let b = s[tid - offset];
            s[tid] = a + b;
        }
        sync_cube();
    }

    if tid == 0 {
        block_sums[bid] = s[SCAN_BLOCK - 1];
        s[SCAN_BLOCK - 1] = 0u32;
    }
    sync_cube();

    // Down-sweep phase.
    #[unroll]
    for step in 0..8usize {
        let d = (SCAN_BLOCK / 2) >> step;
        let stride = d * 2;
        if (tid + 1) % stride == 0 {
            let t = s[tid - d];
            let cur = s[tid];
            s[tid - d] = cur;
            s[tid] = cur + t;
        }
        sync_cube();
    }

    if idx < n {
        output[idx] = s[tid];
    }
}

/// Add scanned per-block prefix offsets back into each 256-element block.
#[cube(launch_unchecked)]
fn scan_add_offsets_u32_kernel(
    data: &mut [u32],
    block_offsets: &[u32],
    n_u32: u32,
    num_blocks_u32: u32,
    grid_x_u32: u32,
) {
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    if bid >= num_blocks_u32 as usize {
        terminate!();
    }
    let idx = bid * SCAN_BLOCK + (UNIT_POS_X as usize);
    if idx < n_u32 as usize {
        data[idx] = data[idx] + block_offsets[bid];
    }
}

/// Compute an exclusive prefix sum of `n` `u32` elements entirely on device.
///
/// `input` and `output` may alias only if not needed simultaneously; for safety pass distinct
/// handles.
pub(crate) fn exclusive_scan_u32(client: &Client, input: &Handle, output: &Handle, n: usize) {
    if n == 0 {
        return;
    }
    let num_blocks = n.div_ceil(SCAN_BLOCK);
    let block_sums = client.empty(num_blocks.max(1) * size_of::<u32>());
    let (grid, gx) = grid_2d_for_blocks(num_blocks);

    unsafe {
        scan_block_u32_kernel::launch_unchecked(
            client,
            grid,
            CubeDim::new_1d(SCAN_BLOCK as u32),
            BufferArg::from_raw_parts(input.clone(), n),
            BufferArg::from_raw_parts(output.clone(), n),
            BufferArg::from_raw_parts(block_sums.clone(), num_blocks.max(1)),
            n as u32,
            num_blocks as u32,
            gx,
        );
    }

    if num_blocks > 1 {
        let scanned_sums = client.empty(num_blocks * size_of::<u32>());
        exclusive_scan_u32(client, &block_sums, &scanned_sums, num_blocks);
        let (grid2, gx2) = grid_2d_for_blocks(num_blocks);
        unsafe {
            scan_add_offsets_u32_kernel::launch_unchecked(
                client,
                grid2,
                CubeDim::new_1d(SCAN_BLOCK as u32),
                BufferArg::from_raw_parts(output.clone(), n),
                BufferArg::from_raw_parts(scanned_sums, num_blocks),
                n as u32,
                num_blocks as u32,
                gx2,
            );
        }
    }
}

/// Single-block (`n <= 256`) Blelloch exclusive scan directly writing `i32` and a compact
/// 3- or 4-`u32` summary (`[meta[0], meta[1], scanned[n-1], (extra[n-1])]`).
#[cube(launch_unchecked)]
#[allow(clippy::manual_is_multiple_of, clippy::too_many_arguments)]
fn scan_block_u32_to_i32_summary_kernel(
    input: &[u32],
    meta: &[u32],
    extra_scanned: &[u32],
    output_i32: &mut [i32],
    summary: &mut [u32],
    n_u32: u32,
    #[comptime] has_extra: bool,
) {
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;

    let mut s = Shared::<[u32]>::new_slice(SCAN_BLOCK);
    let mut v_in = 0u32;
    if tid < n {
        v_in = input[tid];
    }
    s[tid] = v_in;
    sync_cube();

    #[unroll]
    for shift in 0..8usize {
        let offset = 1usize << shift;
        let stride = offset * 2;
        if (tid + 1) % stride == 0 {
            let a = s[tid];
            let b = s[tid - offset];
            s[tid] = a + b;
        }
        sync_cube();
    }

    if tid == 0 {
        s[SCAN_BLOCK - 1] = 0u32;
    }
    sync_cube();

    #[unroll]
    for step in 0..8usize {
        let d = (SCAN_BLOCK / 2) >> step;
        let stride = d * 2;
        if (tid + 1) % stride == 0 {
            let t = s[tid - d];
            let cur = s[tid];
            s[tid - d] = cur;
            s[tid] = cur + t;
        }
        sync_cube();
    }

    if tid < n {
        let val = s[tid];
        output_i32[tid] = val as i32;
        if tid + 1 == n {
            summary[0] = meta[0];
            summary[1] = meta[1];
            summary[2] = val;
            if has_extra {
                summary[3] = extra_scanned[tid];
            }
        }
    }
}

/// Fused offset-add + `u32 -> i32` conversion + compact 3- or 4-`u32` summary writeback.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scan_add_offsets_to_i32_summary_kernel(
    scanned: &[u32],
    block_offsets: &[u32],
    meta: &[u32],
    extra_scanned: &[u32],
    output_i32: &mut [i32],
    summary: &mut [u32],
    n_u32: u32,
    num_blocks_u32: u32,
    grid_x_u32: u32,
    #[comptime] has_extra: bool,
) {
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    if bid >= num_blocks_u32 as usize {
        terminate!();
    }
    let idx = bid * SCAN_BLOCK + (UNIT_POS_X as usize);
    let n = n_u32 as usize;
    if idx < n {
        let val = scanned[idx] + block_offsets[bid];
        output_i32[idx] = val as i32;
        if idx + 1 == n {
            summary[0] = meta[0];
            summary[1] = meta[1];
            summary[2] = val;
            if has_extra {
                summary[3] = extra_scanned[idx];
            }
        }
    }
}

/// Compute an exclusive prefix sum of `n` `u32` elements directly into `output_i32`, and write
/// `[meta[0], meta[1], output_i32[n - 1], (extra_scanned[n - 1])]` into `summary` so callers can
/// read all scalar metadata in one 12- or 16-byte device-to-host transfer.
pub(crate) fn exclusive_scan_u32_to_i32_summary(
    client: &Client,
    input: &Handle,
    output_i32: &Handle,
    meta: &Handle,
    extra_scanned: Option<&Handle>,
    summary: &Handle,
    n: usize,
) {
    if n == 0 {
        return;
    }
    let has_extra = extra_scanned.is_some();
    let (extra_handle, extra_len) = match extra_scanned {
        Some(h) => (h.clone(), n),
        None => (meta.clone(), 2),
    };
    let summary_len = if has_extra { 4 } else { 3 };
    let num_blocks = n.div_ceil(SCAN_BLOCK);

    if num_blocks == 1 {
        unsafe {
            scan_block_u32_to_i32_summary_kernel::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(SCAN_BLOCK as u32),
                BufferArg::from_raw_parts(input.clone(), n),
                BufferArg::from_raw_parts(meta.clone(), 2),
                BufferArg::from_raw_parts(extra_handle, extra_len),
                BufferArg::from_raw_parts(output_i32.clone(), n),
                BufferArg::from_raw_parts(summary.clone(), summary_len),
                n as u32,
                has_extra,
            );
        }
        return;
    }

    let temp_scanned = client.empty(n * size_of::<u32>());
    let block_sums = client.empty(num_blocks * size_of::<u32>());
    let (grid, gx) = grid_2d_for_blocks(num_blocks);
    unsafe {
        scan_block_u32_kernel::launch_unchecked(
            client,
            grid.clone(),
            CubeDim::new_1d(SCAN_BLOCK as u32),
            BufferArg::from_raw_parts(input.clone(), n),
            BufferArg::from_raw_parts(temp_scanned.clone(), n),
            BufferArg::from_raw_parts(block_sums.clone(), num_blocks),
            n as u32,
            num_blocks as u32,
            gx,
        );
    }

    let scanned_sums = client.empty(num_blocks * size_of::<u32>());
    exclusive_scan_u32(client, &block_sums, &scanned_sums, num_blocks);
    unsafe {
        scan_add_offsets_to_i32_summary_kernel::launch_unchecked(
            client,
            grid,
            CubeDim::new_1d(SCAN_BLOCK as u32),
            BufferArg::from_raw_parts(temp_scanned, n),
            BufferArg::from_raw_parts(scanned_sums, num_blocks),
            BufferArg::from_raw_parts(meta.clone(), 2),
            BufferArg::from_raw_parts(extra_handle, extra_len),
            BufferArg::from_raw_parts(output_i32.clone(), n),
            BufferArg::from_raw_parts(summary.clone(), summary_len),
            n as u32,
            num_blocks as u32,
            gx,
            has_extra,
        );
    }
}

/// Pass 1 of 4-bit LSD radix sort: compute 16-bucket histograms per 256-element block with
/// 100% thread utilization, zero atomics, and 2 KB shared memory.
#[cube(launch_unchecked)]
fn radix_histogram_kernel(
    keys: &[u32],
    block_hist: &mut [u32],
    n_u32: u32,
    num_blocks_u32: u32,
    grid_x_u32: u32,
    shift_u32: u32,
) {
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let num_blocks = num_blocks_u32 as usize;
    if bid >= num_blocks {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let idx = bid * RADIX_BLOCK + tid;

    let mut s_digits = Shared::<[u32]>::new_slice(RADIX_BLOCK);
    let mut s_part = Shared::<[u32]>::new_slice(RADIX_BLOCK);

    let mut d_in = 16u32;
    if idx < n_u32 as usize {
        d_in = (keys[idx] >> shift_u32) & 15u32;
    }
    s_digits[tid] = d_in;
    sync_cube();

    // 16 buckets x 16 chunks = 256 threads active.
    let bucket = tid / 16;
    let chunk = tid % 16;
    let base = chunk * 16;
    let target = bucket as u32;
    let mut cnt = 0u32;
    let mut k = 0usize;
    while k < 16 {
        if s_digits[base + k] == target {
            cnt += 1u32;
        }
        k += 1;
    }
    s_part[bucket * 16 + chunk] = cnt;
    sync_cube();

    // First 16 threads sum the 16 chunk counts for their bucket and write bucket-major output.
    if tid < RADIX_BUCKETS {
        let mut total = 0u32;
        let mut c = 0usize;
        while c < 16 {
            total += s_part[tid * 16 + c];
            c += 1;
        }
        block_hist[tid * num_blocks + bid] = total;
    }
}

/// Pass 3 of 4-bit LSD radix sort: compute stable intra-block ranks in 2 KB SMEM and scatter
/// `(key, val)` pairs to their exact globally-sorted destinations.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn radix_scatter_kernel(
    keys_in: &[u32],
    vals_in: &[u32],
    global_off: &[u32],
    keys_out: &mut [u32],
    vals_out: &mut [u32],
    n_u32: u32,
    num_blocks_u32: u32,
    grid_x_u32: u32,
    shift_u32: u32,
) {
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let num_blocks = num_blocks_u32 as usize;
    if bid >= num_blocks {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let idx = bid * RADIX_BLOCK + tid;
    let valid = idx < n_u32 as usize;

    let mut s_digits = Shared::<[u32]>::new_slice(RADIX_BLOCK);
    let mut s_chunk_off = Shared::<[u32]>::new_slice(RADIX_BLOCK);

    let mut key = 0u32;
    let mut val = 0u32;
    let mut digit = 16u32;
    if valid {
        key = keys_in[idx];
        val = vals_in[idx];
        digit = (key >> shift_u32) & 15u32;
    }
    s_digits[tid] = digit;
    sync_cube();

    // Count occurrences of each bucket in each 16-element chunk (256 threads active).
    let bucket = tid / 16;
    let chunk = tid % 16;
    let c_base = chunk * 16;
    let target = bucket as u32;
    let mut cnt = 0u32;
    let mut k = 0usize;
    while k < 16 {
        if s_digits[c_base + k] == target {
            cnt += 1u32;
        }
        k += 1;
    }
    s_chunk_off[bucket * 16 + chunk] = cnt;
    sync_cube();

    // Exclusive scan of the 16 chunk counts per bucket (16 threads active).
    if tid < RADIX_BUCKETS {
        let row_base = tid * 16;
        let mut running = 0u32;
        let mut c = 0usize;
        while c < 16 {
            let v = s_chunk_off[row_base + c];
            s_chunk_off[row_base + c] = running;
            running += v;
            c += 1;
        }
    }
    sync_cube();

    // Stable scatter: rank = prior-chunk count + earlier matches in own 16-element chunk.
    if valid {
        let my_chunk = tid / 16;
        let my_pos = tid % 16;
        let my_base = my_chunk * 16;
        let d_usize = digit as usize;
        let mut intra = 0u32;
        let mut j = 0usize;
        while j < my_pos {
            if s_digits[my_base + j] == digit {
                intra += 1u32;
            }
            j += 1;
        }
        let local_rank = s_chunk_off[d_usize * 16 + my_chunk] + intra;
        let dst = (global_off[d_usize * num_blocks + bid] + local_rank) as usize;
        keys_out[dst] = key;
        vals_out[dst] = val;
    }
}

/// Internal handle-level stable GPU 4-bit LSD radix sort of `n` `(u32 key, u32 value)` pairs.
pub(crate) fn radix_sort_u32_pairs_handles(
    client: &Client,
    keys_in: &Handle,
    vals_in: &Handle,
    n: usize,
    num_bits: u32,
) -> (Handle, Handle) {
    if n == 0 {
        return (
            client.empty(size_of::<u32>()),
            client.empty(size_of::<u32>()),
        );
    }

    let passes = num_bits.clamp(4, 32).div_ceil(4);
    let num_blocks = n.div_ceil(RADIX_BLOCK);
    let hist_len = RADIX_BUCKETS * num_blocks;

    let k_a = client.empty(n * size_of::<u32>());
    let v_a = client.empty(n * size_of::<u32>());
    let k_b = client.empty(n * size_of::<u32>());
    let v_b = client.empty(n * size_of::<u32>());
    let block_hist = client.empty(hist_len * size_of::<u32>());
    let global_off = client.empty(hist_len * size_of::<u32>());

    let (grid, gx) = grid_2d_for_blocks(num_blocks);

    for pass in 0..passes {
        let shift = pass * 4;
        let (src_k, src_v, dst_k, dst_v) = if pass == 0 {
            (keys_in, vals_in, &k_a, &v_a)
        } else if pass % 2 == 1 {
            (&k_a, &v_a, &k_b, &v_b)
        } else {
            (&k_b, &v_b, &k_a, &v_a)
        };

        // 1. Histogram.
        unsafe {
            radix_histogram_kernel::launch_unchecked(
                client,
                grid.clone(),
                CubeDim::new_1d(RADIX_BLOCK as u32),
                BufferArg::from_raw_parts(src_k.clone(), n),
                BufferArg::from_raw_parts(block_hist.clone(), hist_len),
                n as u32,
                num_blocks as u32,
                gx,
                shift,
            );
        }

        // 2. Global exclusive scan across all 16 * num_blocks buckets.
        exclusive_scan_u32(client, &block_hist, &global_off, hist_len);

        // 3. Stable scatter.
        unsafe {
            radix_scatter_kernel::launch_unchecked(
                client,
                grid.clone(),
                CubeDim::new_1d(RADIX_BLOCK as u32),
                BufferArg::from_raw_parts(src_k.clone(), n),
                BufferArg::from_raw_parts(src_v.clone(), n),
                BufferArg::from_raw_parts(global_off.clone(), hist_len),
                BufferArg::from_raw_parts(dst_k.clone(), n),
                BufferArg::from_raw_parts(dst_v.clone(), n),
                n as u32,
                num_blocks as u32,
                gx,
                shift,
            );
        }
    }

    if passes % 2 == 1 {
        // Last write went to (k_a, v_a).
        (k_a, v_a)
    } else {
        // Last write went to (k_b, v_b).
        (k_b, v_b)
    }
}

/// Performs a stable GPU 4-bit LSD radix sort of `(u32 key, u32 value)` device vectors in
/// ascending key order over the lowest `num_bits` bits.
///
/// Executes `ceil(num_bits.clamp(4, 32) / 4)` radix passes (each processing 4 bits / 16 buckets)
/// using a 3-phase histogram → Blelloch exclusive scan → stable scatter pipeline with zero
/// atomics and `≤ 2 KB` shared memory per workgroup. Equal keys preserve their original
/// relative ordering across all GPU backends.
///
/// # References
/// - Merrill, D., & Grimshaw, A. (2011). High Performance and Scalable Radix Sorting: A Case
///   Study of Implementing Dynamic Parallelism for GPU Computing. *Parallel Processing Letters*,
///   21(2), 245–272.
/// - Blelloch, G. E. (1990). *Prefix Sums and Their Applications*. CMU-CS-90-190.
///
/// # Parameters
/// - `client`: CubeCL [`Client`] used to enqueue GPU kernels.
/// - `keys_in`: Input device vector of `n` unsigned 32-bit sort keys (left unmodified).
/// - `vals_in`: Input device vector of `n` associated `u32` payload values (left unmodified).
/// - `num_bits`: Number of least-significant key bits to sort (clamped to `4..=32` and rounded
///   up to a multiple of `4`; pass `32` for full `u32` keys).
///
/// # Returns
/// A tuple `(sorted_keys, sorted_vals)` of newly allocated [`DeviceVec`]s of length `n` sorted
/// stably in ascending key order.
///
/// # Errors
/// Returns [`LibreSparseError::DimensionMismatch`] if `keys_in.len() != vals_in.len()`.
pub fn radix_sort_u32_pairs_device(
    client: &Client,
    keys_in: &DeviceVec<u32>,
    vals_in: &DeviceVec<u32>,
    num_bits: u32,
) -> Result<(DeviceVec<u32>, DeviceVec<u32>)> {
    if keys_in.len() != vals_in.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "radix_sort_u32_pairs_device",
            expected: keys_in.len(),
            actual: vals_in.len(),
        });
    }
    let n = keys_in.len();
    let (sk, sv) =
        radix_sort_u32_pairs_handles(client, keys_in.handle(), vals_in.handle(), n, num_bits);
    Ok((DeviceVec::from_handle(sk, n), DeviceVec::from_handle(sv, n)))
}

/// Host-slice convenience wrapper for the portable GPU 4-bit LSD radix sort of
/// `(u32 key, u32 value)` pairs.
///
/// Uploads `keys` and `values` to the GPU, executes a full 32-bit stable ascending sort via
/// [`radix_sort_u32_pairs_device`], and downloads the sorted results back to host memory.
///
/// # References
/// - Merrill, D., & Grimshaw, A. (2011). High Performance and Scalable Radix Sorting: A Case
///   Study of Implementing Dynamic Parallelism for GPU Computing. *Parallel Processing Letters*,
///   21(2), 245–272.
/// - Blelloch, G. E. (1990). *Prefix Sums and Their Applications*. CMU-CS-90-190.
///
/// # Parameters
/// - `client`: CubeCL [`Client`] used to upload, sort on GPU, and read back results.
/// - `keys`: Host slice of `n` unsigned 32-bit sort keys.
/// - `values`: Host slice of `n` associated `u32` payload values.
///
/// # Returns
/// A tuple `(sorted_keys, sorted_values)` of host `Vec<u32>` buffers stably sorted in
/// ascending order of `keys`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `keys.len() != values.len()`.
/// - [`LibreSparseError::DeviceError`] if reading the sorted device buffers back to host fails.
pub fn radix_sort_u32_pairs(
    client: &Client,
    keys: &[u32],
    values: &[u32],
) -> Result<(Vec<u32>, Vec<u32>)> {
    if keys.len() != values.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "radix_sort_u32_pairs",
            expected: keys.len(),
            actual: values.len(),
        });
    }
    let n = keys.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let k_dev = DeviceVec::from_slice(client, keys);
    let v_dev = DeviceVec::from_slice(client, values);
    let (sk, sv) = radix_sort_u32_pairs_device(client, &k_dev, &v_dev, 32)?;
    Ok((sk.to_vec(client)?, sv.to_vec(client)?))
}

// ============================================================================
// Deterministic GPU COO-to-CSR Assembly
// ============================================================================

#[cube(launch_unchecked)]
fn iota_u32_kernel(out: &mut [u32], n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        out[i] = i as u32;
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn gather_i32_to_u32_kernel(src: &[i32], perm: &[u32], dst: &mut [u32], n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let p = perm[i] as usize;
        dst[i] = src[p] as u32;
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn gather_coo_sorted_kernel<F: Float>(
    rows_in: &[i32],
    cols_in: &[i32],
    vals_in: &[F],
    perm: &[u32],
    rows_out: &mut [i32],
    cols_out: &mut [i32],
    vals_out: &mut [F],
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let p = perm[i] as usize;
        rows_out[i] = rows_in[p];
        cols_out[i] = cols_in[p];
        vals_out[i] = vals_in[p];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn mark_unique_runs_kernel(rows: &[i32], cols: &[i32], is_head: &mut [u32], n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        if i == 0 {
            is_head[i] = 1u32;
        } else {
            let changed = rows[i] != rows[i - 1] || cols[i] != cols[i - 1];
            is_head[i] = if changed { 1u32 } else { 0u32 };
        }
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn record_run_bounds_kernel(
    is_head: &[u32],
    run_id: &[u32],
    run_starts: &mut [u32],
    n_u32: u32,
    nnz_unique_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        if is_head[i] != 0u32 {
            let uid = run_id[i] as usize;
            run_starts[uid] = i as u32;
        }
        i += stride;
    }
    if ABSOLUTE_POS == 0 {
        run_starts[nnz_unique_u32 as usize] = n_u32;
    }
}

/// Deterministically merge duplicate `(row, col)` entries by summing each sorted run in fixed
/// ascending index order.
#[cube(launch_unchecked)]
fn merge_unique_entries_kernel<F: Float>(
    s_rows: &[i32],
    s_cols: &[i32],
    s_vals: &[F],
    run_starts: &[u32],
    u_rows: &mut [i32],
    csr_cols: &mut [i32],
    csr_vals: &mut [F],
    nnz_unique_u32: u32,
) {
    let mut u = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nnz_unique_u32 as usize;
    while u < limit {
        let start = run_starts[u] as usize;
        let end = run_starts[u + 1] as usize;
        let mut acc = F::new(0.0_f32);
        let mut k = start;
        while k < end {
            acc += s_vals[k];
            k += 1;
        }
        u_rows[u] = s_rows[start];
        csr_cols[u] = s_cols[start];
        csr_vals[u] = acc;
        u += stride;
    }
}

/// Construct `row_ptr[0..=nrows]` from sorted `u_rows[0..nnz_unique]` via lock-free binary search
/// (handles empty rows automatically with zero atomics).
#[cube(launch_unchecked)]
fn build_row_ptr_kernel(u_rows: &[i32], row_ptr: &mut [i32], nrows_u32: u32, nnz_unique_u32: u32) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let nnz = nnz_unique_u32 as usize;
    while r <= nrows {
        let target = r as i32;
        let mut lo = 0usize;
        let mut hi = nnz;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if u_rows[mid] < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        row_ptr[r] = lo as i32;
        r += stride;
    }
}

#[cube(launch_unchecked)]
fn read_total_unique_kernel(is_head: &[u32], run_id: &[u32], out_total: &mut [u32], last_idx: u32) {
    if ABSOLUTE_POS == 0 {
        let idx = last_idx as usize;
        out_total[0] = run_id[idx] + is_head[idx];
    }
}

#[inline]
pub(crate) fn bits_needed(max_exclusive: usize) -> u32 {
    if max_exclusive <= 1 {
        4
    } else {
        let max_val = (max_exclusive - 1) as u32;
        (32 - max_val.leading_zeros()).max(4)
    }
}

/// Assembles a canonically sorted, duplicate-merged 0-based [`CsrMatrix`] directly on the GPU
/// from device-resident COO triplet vectors `(rows, cols, values)`.
///
/// Entries are stably sorted lexicographically by `(row, col)` using two passes of the
/// portable GPU 4-bit LSD radix sort (sorting first by `col` using `bits_needed(ncols)` bits,
/// then stably by `row` using `bits_needed(nrows)` bits). Contiguous duplicate `(row, col)`
/// runs are identified via a Blelloch exclusive prefix sum and summed in fixed ascending
/// original input order for bit-reproducible output across CUDA, Vulkan, and WebGPU. Finally,
/// `row_ptr[0..=nrows]` is constructed via lock-free parallel binary search.
///
/// Note that callers using `coo_to_csr_device` directly are responsible for ensuring all
/// device-resident `rows` lie in `0..nrows` and all `cols` lie in `0..ncols`; use
/// [`coo_to_csr`] when uploading unvalidated host arrays.
///
/// # References
/// - Merrill, D., & Grimshaw, A. (2011). High Performance and Scalable Radix Sorting: A Case
///   Study of Implementing Dynamic Parallelism for GPU Computing. *Parallel Processing Letters*,
///   21(2), 245–272.
/// - Blelloch, G. E. (1990). *Prefix Sums and Their Applications*. CMU-CS-90-190.
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM, §3.4.
///
/// # Parameters
/// - `client`: CubeCL [`Client`] used to enqueue GPU assembly kernels.
/// - `nrows`: Number of rows of the resulting sparse matrix.
/// - `ncols`: Number of columns of the resulting sparse matrix.
/// - `rows`: Device vector of `nnz_coo` 0-based row indices (`0 <= rows[k] < nrows`).
/// - `cols`: Device vector of `nnz_coo` 0-based column indices (`0 <= cols[k] < ncols`).
/// - `values`: Device vector of `nnz_coo` numeric values matching `rows` and `cols`.
///
/// # Returns
/// A canonically sorted (`is_sorted() == true`), duplicate-free 0-based [`CsrMatrix`] of
/// shape `nrows × ncols` residing in device memory.
///
/// # Errors
/// - [`LibreSparseError::InvalidCsr`] if `rows`, `cols`, and `values` do not have identical
///   lengths.
/// - [`LibreSparseError::DeviceError`] if reading back the single `u32` unique-entry count
///   from device memory fails.
pub fn coo_to_csr_device<F: Float + CubeElement>(
    client: &Client,
    nrows: usize,
    ncols: usize,
    rows: &DeviceVec<i32>,
    cols: &DeviceVec<i32>,
    values: &DeviceVec<F>,
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "coo_to_csr_device")?;
    let nnz_coo = rows.len();
    if cols.len() != nnz_coo || values.len() != nnz_coo {
        return Err(LibreSparseError::InvalidCsr(format!(
            "COO device vector lengths mismatch: rows={}, cols={}, values={}",
            rows.len(),
            cols.len(),
            values.len()
        )));
    }
    if nnz_coo == 0 {
        let zeros = vec![0i32; nrows + 1];
        return CsrMatrix::from_host(client, nrows, ncols, &zeros, &[], &[]);
    }

    let (cc, cd) = launch_config_1d(nnz_coo);

    // 1. Initialize identity permutation [0, 1, ..., nnz_coo - 1].
    let perm0 = client.empty(nnz_coo * size_of::<u32>());
    unsafe {
        iota_u32_kernel::launch_unchecked(
            client,
            cc.clone(),
            cd,
            BufferArg::from_raw_parts(perm0.clone(), nnz_coo),
            nnz_coo as u32,
        );
    }

    // 2. Stable LSD radix sort by column index.
    let col_bits = bits_needed(ncols);
    let (_sorted_cols, perm1) =
        radix_sort_u32_pairs_handles(client, cols.handle(), &perm0, nnz_coo, col_bits);

    // 3. Gather row indices in column-sorted order, then stably LSD radix sort by row index.
    let rows_by_col = client.empty(nnz_coo * size_of::<u32>());
    unsafe {
        gather_i32_to_u32_kernel::launch_unchecked(
            client,
            cc.clone(),
            cd,
            rows.as_array_arg(),
            BufferArg::from_raw_parts(perm1.clone(), nnz_coo),
            BufferArg::from_raw_parts(rows_by_col.clone(), nnz_coo),
            nnz_coo as u32,
        );
    }
    let row_bits = bits_needed(nrows);
    let (_sorted_rows, perm2) =
        radix_sort_u32_pairs_handles(client, &rows_by_col, &perm1, nnz_coo, row_bits);

    // 4. Gather sorted (row, col, val).
    let s_rows = client.empty(nnz_coo * size_of::<i32>());
    let s_cols = client.empty(nnz_coo * size_of::<i32>());
    let s_vals = client.empty(nnz_coo * size_of::<F>());
    unsafe {
        gather_coo_sorted_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            rows.as_array_arg(),
            cols.as_array_arg(),
            values.as_array_arg(),
            BufferArg::from_raw_parts(perm2, nnz_coo),
            BufferArg::from_raw_parts(s_rows.clone(), nnz_coo),
            BufferArg::from_raw_parts(s_cols.clone(), nnz_coo),
            BufferArg::from_raw_parts(s_vals.clone(), nnz_coo),
            nnz_coo as u32,
        );
    }

    // 5. Identify unique (row, col) runs and compute their indices via exclusive prefix sum.
    let is_head = client.empty(nnz_coo * size_of::<u32>());
    unsafe {
        mark_unique_runs_kernel::launch_unchecked(
            client,
            cc.clone(),
            cd,
            BufferArg::from_raw_parts(s_rows.clone(), nnz_coo),
            BufferArg::from_raw_parts(s_cols.clone(), nnz_coo),
            BufferArg::from_raw_parts(is_head.clone(), nnz_coo),
            nnz_coo as u32,
        );
    }
    let run_id = client.empty(nnz_coo * size_of::<u32>());
    exclusive_scan_u32(client, &is_head, &run_id, nnz_coo);

    // Read the single u32 unique entry count to size the final CSR buffers tightly.
    let total_buf = client.empty(size_of::<u32>());
    unsafe {
        read_total_unique_kernel::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(is_head.clone(), nnz_coo),
            BufferArg::from_raw_parts(run_id.clone(), nnz_coo),
            BufferArg::from_raw_parts(total_buf.clone(), 1),
            (nnz_coo - 1) as u32,
        );
    }
    let total_bytes = client
        .read_one(total_buf)
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let nnz_unique = u32::from_bytes(&total_bytes)[0] as usize;

    // 6. Record unique run boundaries and deterministically sum duplicate values.
    let run_starts = client.empty((nnz_unique + 1) * size_of::<u32>());
    unsafe {
        record_run_bounds_kernel::launch_unchecked(
            client,
            cc,
            cd,
            BufferArg::from_raw_parts(is_head, nnz_coo),
            BufferArg::from_raw_parts(run_id, nnz_coo),
            BufferArg::from_raw_parts(run_starts.clone(), nnz_unique + 1),
            nnz_coo as u32,
            nnz_unique as u32,
        );
    }

    let u_rows = client.empty(nnz_unique.max(1) * size_of::<i32>());
    let csr_cols = client.empty(nnz_unique.max(1) * size_of::<i32>());
    let csr_vals = client.empty(nnz_unique.max(1) * size_of::<F>());
    let (cc_u, cd_u) = launch_config_1d(nnz_unique);
    unsafe {
        merge_unique_entries_kernel::launch_unchecked::<F>(
            client,
            cc_u,
            cd_u,
            BufferArg::from_raw_parts(s_rows, nnz_coo),
            BufferArg::from_raw_parts(s_cols, nnz_coo),
            BufferArg::from_raw_parts(s_vals, nnz_coo),
            BufferArg::from_raw_parts(run_starts, nnz_unique + 1),
            BufferArg::from_raw_parts(u_rows.clone(), nnz_unique.max(1)),
            BufferArg::from_raw_parts(csr_cols.clone(), nnz_unique.max(1)),
            BufferArg::from_raw_parts(csr_vals.clone(), nnz_unique.max(1)),
            nnz_unique as u32,
        );
    }

    // 7. Build row_ptr[0..=nrows] via lock-free binary search on u_rows.
    let row_ptr = client.empty((nrows + 1) * size_of::<i32>());
    let (cc_r, cd_r) = launch_config_1d(nrows + 1);
    unsafe {
        build_row_ptr_kernel::launch_unchecked(
            client,
            cc_r,
            cd_r,
            BufferArg::from_raw_parts(u_rows, nnz_unique.max(1)),
            BufferArg::from_raw_parts(row_ptr.clone(), nrows + 1),
            nrows as u32,
            nnz_unique as u32,
        );
    }

    Ok(CsrMatrix::from_raw_parts_unchecked(
        nrows, ncols, nnz_unique, row_ptr, csr_cols, csr_vals,
    ))
}

/// Validates host COO triplets `(rows, cols, values)` and assembles a canonically sorted,
/// duplicate-merged 0-based [`CsrMatrix`] on the GPU via portable radix sort.
///
/// Performs eager host-side bounds and length validation, uploads the triplet arrays, and
/// delegates sorting, duplicate summation, and `row_ptr` construction to [`coo_to_csr_device`].
///
/// # References
/// - Merrill, D., & Grimshaw, A. (2011). High Performance and Scalable Radix Sorting: A Case
///   Study of Implementing Dynamic Parallelism for GPU Computing. *Parallel Processing Letters*,
///   21(2), 245–272.
/// - Blelloch, G. E. (1990). *Prefix Sums and Their Applications*. CMU-CS-90-190.
///
/// # Parameters
/// - `client`: CubeCL [`Client`] used to upload triplets and enqueue GPU assembly kernels.
/// - `nrows`: Number of rows of the resulting sparse matrix.
/// - `ncols`: Number of columns of the resulting sparse matrix.
/// - `rows`: Host slice of `nnz_coo` 0-based row indices (`0 <= rows[k] < nrows`).
/// - `cols`: Host slice of `nnz_coo` 0-based column indices (`0 <= cols[k] < ncols`).
/// - `values`: Host slice of `nnz_coo` numeric values matching `rows` and `cols`.
///
/// # Returns
/// A canonically sorted (`is_sorted() == true`), duplicate-free 0-based [`CsrMatrix`] of
/// shape `nrows × ncols` residing in device memory.
///
/// # Errors
/// - [`LibreSparseError::InvalidCsr`] if `rows`, `cols`, and `values` differ in length or if
///   any row or column index is negative or out of bounds.
/// - [`LibreSparseError::DeviceError`] if reading back the unique-entry count from GPU fails.
pub fn coo_to_csr<F: Float + CubeElement>(
    client: &Client,
    nrows: usize,
    ncols: usize,
    rows: &[i32],
    cols: &[i32],
    values: &[F],
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "coo_to_csr")?;
    if rows.len() != cols.len() || rows.len() != values.len() {
        return Err(LibreSparseError::InvalidCsr(format!(
            "COO array lengths mismatch: rows={}, cols={}, values={}",
            rows.len(),
            cols.len(),
            values.len()
        )));
    }
    for (k, (&r, &c)) in rows.iter().zip(cols.iter()).enumerate() {
        if r < 0 || (r as usize) >= nrows {
            return Err(LibreSparseError::InvalidCsr(format!(
                "COO rows[{k}] = {r} is out of bounds for nrows = {nrows}"
            )));
        }
        if c < 0 || (c as usize) >= ncols {
            return Err(LibreSparseError::InvalidCsr(format!(
                "COO cols[{k}] = {c} is out of bounds for ncols = {ncols}"
            )));
        }
    }
    let nnz_coo = rows.len();
    if nnz_coo == 0 {
        let zeros = vec![0i32; nrows + 1];
        return CsrMatrix::from_host(client, nrows, ncols, &zeros, &[], &[]);
    }

    let rows_dev = DeviceVec::from_slice(client, rows);
    let cols_dev = DeviceVec::from_slice(client, cols);
    let vals_dev = DeviceVec::from_slice(client, values);
    coo_to_csr_device(client, nrows, ncols, &rows_dev, &cols_dev, &vals_dev)
}

#[cube(launch_unchecked)]
fn csr_expand_rows_kernel(row_ptr: &[i32], rows_out: &mut [i32], nrows_u32: u32, nnz_u32: u32) {
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    let nrows = nrows_u32 as usize;
    while k < nnz {
        // Upper-bound binary search: largest `r` in 0..nrows such that row_ptr[r] <= k.
        let mut lo = 0usize;
        let mut hi = nrows;
        let ki = k as i32;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if row_ptr[mid] <= ki {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        rows_out[k] = lo as i32;
        k += stride;
    }
}

impl<F: Float + CubeElement> CsrMatrix<F> {
    /// Returns a canonically sorted copy of this [`CsrMatrix`] with strictly ascending column
    /// indices per row and any duplicate `(row, col)` entries deterministically summed on GPU.
    ///
    /// If `self.is_sorted()` is already `true` (or `self.nnz() == 0`), takes a fast path that
    /// shares the immutable `row_ptr`/`col_ind` handles, clones `values` on device, and
    /// preserves `pattern_id`. Otherwise, expands `row_ptr` into explicit row indices via
    /// parallel upper-bound binary search and re-assembles the matrix through
    /// [`coo_to_csr_device`].
    ///
    /// Useful after ingesting unsorted CSR data (e.g., from external formats) before calling
    /// routines that require sorted rows such as [`crate::csr_geam`] or [`crate::CsrGeamPlan`].
    ///
    /// # References
    /// - Merrill, D., & Grimshaw, A. (2011). High Performance and Scalable Radix Sorting: A Case
    ///   Study of Implementing Dynamic Parallelism for GPU Computing. *Parallel Processing Letters*,
    ///   21(2), 245–272.
    ///
    /// # Parameters
    /// - `self`: Input 0-based [`CsrMatrix`] residing in device memory (possibly unsorted or
    ///   containing duplicate `(row, col)` entries).
    /// - `client`: CubeCL [`Client`] used to enqueue GPU sorting and assembly kernels.
    ///
    /// # Returns
    /// A canonically sorted (`is_sorted() == true`) [`CsrMatrix`] with duplicate entries summed.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if reading back the unique-entry count from GPU
    /// fails during unsorted re-assembly.
    pub fn sort_indices(&self, client: &Client) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "sort_indices")?;
        let nrows = self.nrows();
        let ncols = self.ncols();
        let nnz = self.nnz();
        if self.is_sorted() || nnz == 0 {
            let vals_src = DeviceVec::<F>::from_handle(self.values_handle().clone(), nnz);
            let vals_copy = vals_src.clone_device(client);
            return Ok(CsrMatrix::from_raw_parts_with_meta(
                nrows,
                ncols,
                nnz,
                self.pattern_id(),
                true,
                self.row_ptr_handle().clone(),
                self.col_ind_handle().clone(),
                vals_copy.into_handle(),
            ));
        }

        let rows_dev = DeviceVec::<i32>::uninit(client, nnz);
        let (cc, cd) = launch_config_1d(nnz);
        unsafe {
            csr_expand_rows_kernel::launch_unchecked(
                client,
                cc,
                cd,
                self.row_ptr_arg(),
                rows_dev.as_array_arg(),
                nrows as u32,
                nnz as u32,
            );
        }
        let cols_dev = DeviceVec::<i32>::from_handle(self.col_ind_handle().clone(), nnz);
        let vals_dev = DeviceVec::<F>::from_handle(self.values_handle().clone(), nnz);
        coo_to_csr_device(client, nrows, ncols, &rows_dev, &cols_dev, &vals_dev)
    }
}
