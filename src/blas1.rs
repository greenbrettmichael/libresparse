//! BLAS Level-1 vector operations, multi-stage GPU reductions, and fused PCG update kernels.

use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceScalar, DeviceVec, WORKGROUP_SIZE, launch_config_1d};

/// Workgroup size for tree reductions (power of two).
const REDUCE_BLOCK_SIZE: u32 = WORKGROUP_SIZE;

/// Maximum number of workgroups launched in a single reduction stage.
///
/// Kept small enough to saturate modern GPUs while guaranteeing at most 2–3 reduction stages
/// even for vectors with tens of millions of elements, and staying well below WebGPU's
/// 65,535 workgroup limit per dimension.
const MAX_REDUCE_BLOCKS: u32 = 1024;

#[inline]
fn reduce_blocks(n: usize) -> u32 {
    (n as u64)
        .div_ceil(REDUCE_BLOCK_SIZE as u64)
        .clamp(1, MAX_REDUCE_BLOCKS as u64) as u32
}

// ============================================================================
// Elementwise BLAS-1 kernels
// ============================================================================

#[cube(launch)]
fn scal_kernel<F: Float + CubeElement>(x: &mut Array<F>, alpha: F, n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        x[i] = alpha * x[i];
        i += stride;
    }
}

#[cube(launch)]
fn scal_device_kernel<F: Float>(x: &mut Array<F>, alpha: &Array<F>, n: u32) {
    let a = alpha[0];
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        x[i] = a * x[i];
        i += stride;
    }
}

#[cube(launch)]
fn axpy_kernel<F: Float + CubeElement>(x: &Array<F>, y: &mut Array<F>, alpha: F, n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        y[i] = alpha * x[i] + y[i];
        i += stride;
    }
}

#[cube(launch)]
fn axpy_device_kernel<F: Float>(x: &Array<F>, y: &mut Array<F>, alpha: &Array<F>, n: u32) {
    let a = alpha[0];
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        y[i] = a * x[i] + y[i];
        i += stride;
    }
}

#[cube(launch)]
fn hadamard_mul_kernel<F: Float>(a: &Array<F>, b: &Array<F>, out: &mut Array<F>, n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        out[i] = a[i] * b[i];
        i += stride;
    }
}

// ============================================================================
// Multi-stage parallel tree reduction kernels (dot, inf_norm, iamax)
// ============================================================================

#[cube(launch)]
fn dot_stage1_kernel<F: Float>(
    x: &Array<F>,
    y: &Array<F>,
    out: &mut Array<F>,
    n: u32,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut acc = F::new(0.0);
    while i < limit {
        acc += x[i] * y[i];
        i += stride;
    }

    let mut sdata = SharedMemory::<F>::new(block_size);
    sdata[tid] = acc;
    sync_cube();

    #[unroll]
    for step in 0..8usize {
        let s = block_size >> (step + 1);
        if tid < s {
            let lhs = sdata[tid];
            let rhs = sdata[tid + s];
            sdata[tid] = lhs + rhs;
        }
        sync_cube();
    }

    if tid == 0 {
        out[CUBE_POS_X as usize] = sdata[0];
    }
}

#[cube(launch)]
fn reduce_sum_stage_kernel<F: Float>(
    input: &Array<F>,
    out: &mut Array<F>,
    n: u32,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut acc = F::new(0.0);
    while i < limit {
        acc += input[i];
        i += stride;
    }

    let mut sdata = SharedMemory::<F>::new(block_size);
    sdata[tid] = acc;
    sync_cube();

    #[unroll]
    for step in 0..8usize {
        let s = block_size >> (step + 1);
        if tid < s {
            let lhs = sdata[tid];
            let rhs = sdata[tid + s];
            sdata[tid] = lhs + rhs;
        }
        sync_cube();
    }

    if tid == 0 {
        out[CUBE_POS_X as usize] = sdata[0];
    }
}

#[cube(launch)]
fn iamax_stage1_kernel<F: Float>(
    x: &Array<F>,
    out_vals: &mut Array<F>,
    out_idxs: &mut Array<u32>,
    n: u32,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut best_val = F::new(-1.0);
    let mut best_idx = 0xFFFF_FFFFu32;

    while i < limit {
        let v = F::abs(x[i]);
        let idx = i as u32;
        if v > best_val || (v == best_val && idx < best_idx) {
            best_val = v;
            best_idx = idx;
        }
        i += stride;
    }

    let mut svals = SharedMemory::<F>::new(block_size);
    let mut sidxs = SharedMemory::<u32>::new(block_size);
    svals[tid] = best_val;
    sidxs[tid] = best_idx;
    sync_cube();

    #[unroll]
    for step in 0..8usize {
        let s = block_size >> (step + 1);
        if tid < s {
            let cur_val = svals[tid];
            let cur_idx = sidxs[tid];
            let oth_val = svals[tid + s];
            let oth_idx = sidxs[tid + s];
            if oth_val > cur_val || (oth_val == cur_val && oth_idx < cur_idx) {
                svals[tid] = oth_val;
                sidxs[tid] = oth_idx;
            }
        }
        sync_cube();
    }

    if tid == 0 {
        out_vals[CUBE_POS_X as usize] = svals[0];
        out_idxs[CUBE_POS_X as usize] = sidxs[0];
    }
}

#[cube(launch)]
fn iamax_stage2_kernel<F: Float>(
    in_vals: &Array<F>,
    in_idxs: &Array<u32>,
    out_vals: &mut Array<F>,
    out_idxs: &mut Array<u32>,
    n: u32,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut best_val = F::new(-1.0);
    let mut best_idx = 0xFFFF_FFFFu32;

    while i < limit {
        let v = in_vals[i];
        let idx = in_idxs[i];
        if v > best_val || (v == best_val && idx < best_idx) {
            best_val = v;
            best_idx = idx;
        }
        i += stride;
    }

    let mut svals = SharedMemory::<F>::new(block_size);
    let mut sidxs = SharedMemory::<u32>::new(block_size);
    svals[tid] = best_val;
    sidxs[tid] = best_idx;
    sync_cube();

    #[unroll]
    for step in 0..8usize {
        let s = block_size >> (step + 1);
        if tid < s {
            let cur_val = svals[tid];
            let cur_idx = sidxs[tid];
            let oth_val = svals[tid + s];
            let oth_idx = sidxs[tid + s];
            if oth_val > cur_val || (oth_val == cur_val && oth_idx < cur_idx) {
                svals[tid] = oth_val;
                sidxs[tid] = oth_idx;
            }
        }
        sync_cube();
    }

    if tid == 0 {
        out_vals[CUBE_POS_X as usize] = svals[0];
        out_idxs[CUBE_POS_X as usize] = sidxs[0];
    }
}

// ============================================================================
// Fused PCG scalar & vector update kernels
// ============================================================================

#[cube(launch)]
fn compute_alpha_kernel<F: Float>(rho: &Array<F>, pap: &Array<F>, alpha: &mut Array<F>) {
    if ABSOLUTE_POS == 0 {
        let r = rho[0];
        let d = pap[0];
        let zero = F::new(0.0);
        if d == zero {
            alpha[0] = zero;
        } else {
            alpha[0] = r / d;
        }
    }
}

#[cube(launch)]
fn compute_alpha_checked_kernel<F: Float>(
    rho: &Array<F>,
    pap: &Array<F>,
    alpha: &mut Array<F>,
    breakdown: &mut Array<u32>,
) {
    if ABSOLUTE_POS == 0 {
        let r = rho[0];
        let d = pap[0];
        let zero = F::new(0.0);
        if r == zero && d == zero {
            alpha[0] = zero;
        } else if d <= zero {
            breakdown[0] = 1u32;
            alpha[0] = zero;
        } else {
            alpha[0] = r / d;
        }
    }
}

#[cube(launch)]
fn compute_beta_kernel<F: Float>(rho_new: &Array<F>, rho_old: &Array<F>, beta: &mut Array<F>) {
    if ABSOLUTE_POS == 0 {
        let r_new = rho_new[0];
        let r_old = rho_old[0];
        let zero = F::new(0.0);
        if r_old == zero {
            beta[0] = zero;
        } else {
            beta[0] = r_new / r_old;
        }
    }
}

#[cube(launch)]
fn pcg_update_x_r_kernel<F: Float>(
    alpha: &Array<F>,
    p: &Array<F>,
    ap: &Array<F>,
    x: &mut Array<F>,
    r: &mut Array<F>,
    n: u32,
) {
    let a = alpha[0];
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        x[i] = x[i] + a * p[i];
        r[i] = r[i] - a * ap[i];
        i += stride;
    }
}

#[cube(launch)]
fn pcg_update_p_kernel<F: Float>(beta: &Array<F>, z: &Array<F>, p: &mut Array<F>, n: u32) {
    let b = beta[0];
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        p[i] = z[i] + b * p[i];
        i += stride;
    }
}

// ============================================================================
// Reusable reduction workspace (avoids allocations inside iterative solvers)
// ============================================================================

/// Pre-allocated device scratch buffers for allocation-free repeated [`dot_into_with_scratch`] calls.
pub struct DotScratch<R: Runtime, F: Float> {
    buf_a: DeviceVec<R, F>,
    buf_b: DeviceVec<R, F>,
}

impl<R: Runtime, F: Float + CubeElement> DotScratch<R, F> {
    /// Allocate scratch buffers large enough to reduce vectors of length `n`.
    pub fn new(client: &ComputeClient<R>, n: usize) -> Self {
        let blocks = reduce_blocks(n) as usize;
        let second = reduce_blocks(blocks) as usize;
        Self {
            buf_a: DeviceVec::uninit(client, blocks.max(1)),
            buf_b: DeviceVec::uninit(client, second.max(1)),
        }
    }
}

// ============================================================================
// Public BLAS-1 API
// ============================================================================

/// Scale a device vector in place using a host scalar: `x <- alpha * x`.
pub fn scal<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    alpha: F,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    if x.is_empty() {
        return Ok(());
    }
    let (cube_count, cube_dim) = launch_config_1d(x.len());
    scal_kernel::launch::<F, R>(
        client,
        cube_count,
        cube_dim,
        x.as_array_arg(),
        alpha,
        x.len() as u32,
    );
    Ok(())
}

/// Scale a device vector in place using a device-resident scalar: `x <- alpha * x`.
pub fn scal_device<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    alpha: &DeviceScalar<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    if x.is_empty() {
        return Ok(());
    }
    let (cube_count, cube_dim) = launch_config_1d(x.len());
    scal_device_kernel::launch::<F, R>(
        client,
        cube_count,
        cube_dim,
        x.as_array_arg(),
        alpha.as_array_arg(),
        x.len() as u32,
    );
    Ok(())
}

/// Scaled vector addition using a host scalar: `y <- alpha * x + y`.
pub fn axpy<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    alpha: F,
    x: &DeviceVec<R, F>,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    if x.len() != y.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "axpy",
            expected: y.len(),
            actual: x.len(),
        });
    }
    if x.is_empty() {
        return Ok(());
    }
    let (cube_count, cube_dim) = launch_config_1d(x.len());
    axpy_kernel::launch::<F, R>(
        client,
        cube_count,
        cube_dim,
        x.as_array_arg(),
        y.as_array_arg(),
        alpha,
        x.len() as u32,
    );
    Ok(())
}

/// Scaled vector addition using a device-resident scalar: `y <- alpha * x + y`.
pub fn axpy_device<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    alpha: &DeviceScalar<R, F>,
    x: &DeviceVec<R, F>,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    if x.len() != y.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "axpy_device",
            expected: y.len(),
            actual: x.len(),
        });
    }
    if x.is_empty() {
        return Ok(());
    }
    let (cube_count, cube_dim) = launch_config_1d(x.len());
    axpy_device_kernel::launch::<F, R>(
        client,
        cube_count,
        cube_dim,
        x.as_array_arg(),
        y.as_array_arg(),
        alpha.as_array_arg(),
        x.len() as u32,
    );
    Ok(())
}

/// Elementwise product: `out[i] <- a[i] * b[i]`.
pub fn hadamard_mul<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &DeviceVec<R, F>,
    b: &DeviceVec<R, F>,
    out: &mut DeviceVec<R, F>,
) -> Result<()> {
    if a.len() != b.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "hadamard_mul (a vs b)",
            expected: a.len(),
            actual: b.len(),
        });
    }
    if a.len() != out.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "hadamard_mul (out)",
            expected: a.len(),
            actual: out.len(),
        });
    }
    if a.is_empty() {
        return Ok(());
    }
    let (cube_count, cube_dim) = launch_config_1d(a.len());
    hadamard_mul_kernel::launch::<F, R>(
        client,
        cube_count,
        cube_dim,
        a.as_array_arg(),
        b.as_array_arg(),
        out.as_array_arg(),
        a.len() as u32,
    );
    Ok(())
}

/// Compute the inner product `x^T y` into a pre-allocated [`DeviceScalar`] using pre-allocated
/// [`DotScratch`] workspace (zero allocations and zero host synchronization).
pub fn dot_into_with_scratch<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
    y: &DeviceVec<R, F>,
    out: &mut DeviceScalar<R, F>,
    scratch: &mut DotScratch<R, F>,
) -> Result<()> {
    if x.len() != y.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dot",
            expected: x.len(),
            actual: y.len(),
        });
    }
    let n = x.len();
    if n == 0 {
        out.set(client, F::new(0.0));
        return Ok(());
    }

    let blocks1 = reduce_blocks(n);
    let block_size = REDUCE_BLOCK_SIZE as usize;

    if blocks1 == 1 {
        dot_stage1_kernel::launch::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            x.as_array_arg(),
            y.as_array_arg(),
            out.as_array_arg(),
            n as u32,
            block_size,
        );
        return Ok(());
    }

    // Ensure scratch buffers are large enough if called with a larger vector than originally sized.
    if scratch.buf_a.len() < blocks1 as usize {
        scratch.buf_a = DeviceVec::uninit(client, blocks1 as usize);
    }

    dot_stage1_kernel::launch::<F, R>(
        client,
        CubeCount::Static(blocks1, 1, 1),
        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
        x.as_array_arg(),
        y.as_array_arg(),
        scratch.buf_a.as_array_arg(),
        n as u32,
        block_size,
    );

    let mut cur_n = blocks1 as usize;
    let mut read_from_a = true;

    while cur_n > 1 {
        let next_blocks = reduce_blocks(cur_n);
        if next_blocks == 1 {
            let src_arg = if read_from_a {
                scratch.buf_a.as_array_arg()
            } else {
                scratch.buf_b.as_array_arg()
            };
            reduce_sum_stage_kernel::launch::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                src_arg,
                out.as_array_arg(),
                cur_n as u32,
                block_size,
            );
            break;
        }

        if read_from_a {
            if scratch.buf_b.len() < next_blocks as usize {
                scratch.buf_b = DeviceVec::uninit(client, next_blocks as usize);
            }
            reduce_sum_stage_kernel::launch::<F, R>(
                client,
                CubeCount::Static(next_blocks, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                scratch.buf_a.as_array_arg(),
                scratch.buf_b.as_array_arg(),
                cur_n as u32,
                block_size,
            );
        } else {
            if scratch.buf_a.len() < next_blocks as usize {
                scratch.buf_a = DeviceVec::uninit(client, next_blocks as usize);
            }
            reduce_sum_stage_kernel::launch::<F, R>(
                client,
                CubeCount::Static(next_blocks, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                scratch.buf_b.as_array_arg(),
                scratch.buf_a.as_array_arg(),
                cur_n as u32,
                block_size,
            );
        }
        read_from_a = !read_from_a;
        cur_n = next_blocks as usize;
    }

    Ok(())
}

/// Compute the inner product `x^T y` into an existing [`DeviceScalar`].
pub fn dot_into<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
    y: &DeviceVec<R, F>,
    out: &mut DeviceScalar<R, F>,
) -> Result<()> {
    let mut scratch = DotScratch::new(client, x.len());
    dot_into_with_scratch(client, x, y, out, &mut scratch)
}

/// Compute the inner product `x^T y`, returning a GPU-resident [`DeviceScalar`].
pub fn dot<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
    y: &DeviceVec<R, F>,
) -> Result<DeviceScalar<R, F>> {
    let mut out = DeviceScalar::uninit(client);
    dot_into(client, x, y, &mut out)?;
    Ok(out)
}

/// Helper running multi-stage `(max_abs, argmax)` reduction into device buffers of length 1.
fn iamax_reduce_device<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
    out_val: &mut DeviceScalar<R, F>,
    out_idx: &Handle,
) {
    let n = x.len();
    let blocks1 = reduce_blocks(n);
    let block_size = REDUCE_BLOCK_SIZE as usize;

    let out_idx_arg = || unsafe { ArrayArg::from_raw_parts(out_idx.clone(), 1) };

    if blocks1 == 1 {
        iamax_stage1_kernel::launch::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            x.as_array_arg(),
            out_val.as_array_arg(),
            out_idx_arg(),
            n as u32,
            block_size,
        );
        return;
    }

    let mut vals_a = DeviceVec::<R, F>::uninit(client, blocks1 as usize);
    let mut idxs_a = client.empty((blocks1 as usize) * size_of::<u32>());
    let mut idxs_a_len = blocks1 as usize;

    iamax_stage1_kernel::launch::<F, R>(
        client,
        CubeCount::Static(blocks1, 1, 1),
        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
        x.as_array_arg(),
        vals_a.as_array_arg(),
        unsafe { ArrayArg::from_raw_parts(idxs_a.clone(), idxs_a_len) },
        n as u32,
        block_size,
    );

    let mut cur_n = blocks1 as usize;
    let mut vals_b: Option<DeviceVec<R, F>> = None;
    let mut idxs_b: Option<(Handle, usize)> = None;
    let mut read_from_a = true;

    while cur_n > 1 {
        let next_blocks = reduce_blocks(cur_n);
        if next_blocks == 1 {
            let (src_vals, src_idxs) = if read_from_a {
                (
                    vals_a.as_array_arg(),
                    unsafe { ArrayArg::from_raw_parts(idxs_a.clone(), idxs_a_len) },
                )
            } else {
                let vb = vals_b.as_ref().expect("vals_b initialized");
                let (ib, ib_len) = idxs_b.as_ref().expect("idxs_b initialized");
                (
                    vb.as_array_arg(),
                    unsafe { ArrayArg::from_raw_parts(ib.clone(), *ib_len) },
                )
            };
            iamax_stage2_kernel::launch::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                src_vals,
                src_idxs,
                out_val.as_array_arg(),
                out_idx_arg(),
                cur_n as u32,
                block_size,
            );
            break;
        }

        if read_from_a {
            let vb = vals_b.get_or_insert_with(|| DeviceVec::uninit(client, next_blocks as usize));
            let (ib, ib_len) = idxs_b.get_or_insert_with(|| {
                (
                    client.empty((next_blocks as usize) * size_of::<u32>()),
                    next_blocks as usize,
                )
            });
            iamax_stage2_kernel::launch::<F, R>(
                client,
                CubeCount::Static(next_blocks, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vals_a.as_array_arg(),
                unsafe { ArrayArg::from_raw_parts(idxs_a.clone(), idxs_a_len) },
                vb.as_array_arg(),
                unsafe { ArrayArg::from_raw_parts(ib.clone(), *ib_len) },
                cur_n as u32,
                block_size,
            );
        } else {
            if vals_a.len() < next_blocks as usize {
                vals_a = DeviceVec::uninit(client, next_blocks as usize);
                idxs_a = client.empty((next_blocks as usize) * size_of::<u32>());
                idxs_a_len = next_blocks as usize;
            }
            let vb = vals_b.as_ref().expect("vals_b initialized");
            let (ib, ib_len) = idxs_b.as_ref().expect("idxs_b initialized");
            iamax_stage2_kernel::launch::<F, R>(
                client,
                CubeCount::Static(next_blocks, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vb.as_array_arg(),
                unsafe { ArrayArg::from_raw_parts(ib.clone(), *ib_len) },
                vals_a.as_array_arg(),
                unsafe { ArrayArg::from_raw_parts(idxs_a.clone(), idxs_a_len) },
                cur_n as u32,
                block_size,
            );
        }
        read_from_a = !read_from_a;
        cur_n = next_blocks as usize;
    }
}

/// Compute `||x||_inf = max_i |x_i|` into an existing [`DeviceScalar`] without host sync.
pub fn inf_norm_into<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
    out: &mut DeviceScalar<R, F>,
) -> Result<()> {
    if x.is_empty() {
        out.set(client, F::new(0.0));
        return Ok(());
    }
    let idx_handle = client.empty(size_of::<u32>());
    iamax_reduce_device(client, x, out, &idx_handle);
    Ok(())
}

/// Compute `||x||_inf = max_i |x_i|`, returning a GPU-resident [`DeviceScalar`].
pub fn inf_norm<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
) -> Result<DeviceScalar<R, F>> {
    let mut out = DeviceScalar::uninit(client);
    inf_norm_into(client, x, &mut out)?;
    Ok(out)
}

/// Find the 0-based index and magnitude `(argmax_i |x_i|, max_i |x_i|)` via multi-stage GPU reduction.
///
/// Ties are broken deterministically in favor of the smallest index (matching standard BLAS `iamax`).
pub fn iamax<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
) -> Result<(usize, F)> {
    if x.is_empty() {
        return Err(LibreSparseError::EmptyInput("iamax"));
    }
    let mut val_scalar = DeviceScalar::uninit(client);
    let idx_handle = client.empty(size_of::<u32>());
    iamax_reduce_device(client, x, &mut val_scalar, &idx_handle);

    let max_val = val_scalar.to_host(client)?;
    let idx_bytes = client
        .read_one(idx_handle)
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let idx = *u32::from_bytes(&idx_bytes)
        .first()
        .ok_or_else(|| LibreSparseError::DeviceError("short iamax index read".to_string()))?;

    Ok((idx as usize, max_val))
}

// ============================================================================
// Public fused PCG kernels
// ============================================================================

/// Compute `alpha <- rho / pap` on device (zero host sync).
///
/// If `pap == 0`, sets `alpha = 0` so already-converged iterates are preserved cleanly.
pub fn compute_alpha<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    rho: &DeviceScalar<R, F>,
    pap: &DeviceScalar<R, F>,
    alpha: &mut DeviceScalar<R, F>,
) {
    compute_alpha_kernel::launch::<F, R>(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        rho.as_array_arg(),
        pap.as_array_arg(),
        alpha.as_array_arg(),
    );
}

/// Device-side `alpha <- rho / pap` that records non-positive curvature (`pap <= 0 && rho != 0`)
/// into a 1-element `u32` breakdown flag without forcing a host sync.
pub(crate) fn compute_alpha_checked<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    rho: &DeviceScalar<R, F>,
    pap: &DeviceScalar<R, F>,
    alpha: &mut DeviceScalar<R, F>,
    breakdown: &Handle,
) {
    compute_alpha_checked_kernel::launch::<F, R>(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        rho.as_array_arg(),
        pap.as_array_arg(),
        alpha.as_array_arg(),
        unsafe { ArrayArg::from_raw_parts(breakdown.clone(), 1) },
    );
}

/// Compute `beta <- rho_new / rho_old` on device (zero host sync).
///
/// If `rho_old == 0`, sets `beta = 0`.
pub fn compute_beta<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    rho_new: &DeviceScalar<R, F>,
    rho_old: &DeviceScalar<R, F>,
    beta: &mut DeviceScalar<R, F>,
) {
    compute_beta_kernel::launch::<F, R>(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        rho_new.as_array_arg(),
        rho_old.as_array_arg(),
        beta.as_array_arg(),
    );
}

/// Fused PCG iterate and residual update using a device-resident `alpha`:
/// `x <- x + alpha * p` and `r <- r - alpha * ap`.
pub fn pcg_update_x_r<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    alpha: &DeviceScalar<R, F>,
    p: &DeviceVec<R, F>,
    ap: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    r: &mut DeviceVec<R, F>,
) -> Result<()> {
    let n = x.len();
    if p.len() != n || ap.len() != n || r.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "pcg_update_x_r",
            expected: n,
            actual: if p.len() != n {
                p.len()
            } else if ap.len() != n {
                ap.len()
            } else {
                r.len()
            },
        });
    }
    if n == 0 {
        return Ok(());
    }
    let (cube_count, cube_dim) = launch_config_1d(n);
    pcg_update_x_r_kernel::launch::<F, R>(
        client,
        cube_count,
        cube_dim,
        alpha.as_array_arg(),
        p.as_array_arg(),
        ap.as_array_arg(),
        x.as_array_arg(),
        r.as_array_arg(),
        n as u32,
    );
    Ok(())
}

/// Fused PCG search-direction update using a device-resident `beta`:
/// `p <- z + beta * p`.
pub fn pcg_update_p<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    beta: &DeviceScalar<R, F>,
    z: &DeviceVec<R, F>,
    p: &mut DeviceVec<R, F>,
) -> Result<()> {
    let n = p.len();
    if z.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "pcg_update_p",
            expected: n,
            actual: z.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }
    let (cube_count, cube_dim) = launch_config_1d(n);
    pcg_update_p_kernel::launch::<F, R>(
        client,
        cube_count,
        cube_dim,
        beta.as_array_arg(),
        z.as_array_arg(),
        p.as_array_arg(),
        n as u32,
    );
    Ok(())
}
