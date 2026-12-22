//! BLAS Level-1 vector operations, multi-stage GPU reductions, and fused PCG update kernels.

use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::error::{LibreSparseError, Result};
use crate::types::{
    DeviceScalar, DeviceVec, WORKGROUP_SIZE, best_vector_size, launch_config_1d,
    plane_reduction_dim,
};

/// Workgroup size for tree reductions (power of two).
pub(crate) const REDUCE_BLOCK_SIZE: u32 = WORKGROUP_SIZE;

/// Maximum number of workgroups launched in a single reduction stage.
///
/// 1024 blocks saturates high-SM GPUs with minimal wave-tail loss while guaranteeing that the
/// second reduction stage always fits in a single workgroup (`1024 <= MAX_REDUCE_BLOCKS`).
pub(crate) const MAX_REDUCE_BLOCKS: u32 = 1024;

/// Run a single-block reduction when the vectorized input fits in one workgroup.
const SINGLE_BLOCK_MAX_VECS: usize = REDUCE_BLOCK_SIZE as usize;

/// Launch config for 4x contiguous-chunk unrolled streaming BLAS-1 kernels (`scal`, `axpy`,
/// `hadamard_mul`), where each workgroup processes `4 * WORKGROUP_SIZE` contiguous vectors.
#[inline]
fn launch_config_stream_1d(n_vecs: usize) -> (CubeCount, CubeDim) {
    launch_config_1d(n_vecs.div_ceil(4))
}

#[inline]
pub(crate) fn reduce_blocks_vecs(n_vecs: usize) -> u32 {
    if n_vecs <= SINGLE_BLOCK_MAX_VECS {
        return 1;
    }
    (n_vecs as u64)
        .div_ceil(REDUCE_BLOCK_SIZE as u64)
        .clamp(1, MAX_REDUCE_BLOCKS as u64) as u32
}

#[inline]
fn reduce_blocks_scalar(n: usize) -> u32 {
    if n <= MAX_REDUCE_BLOCKS as usize {
        return 1;
    }
    (n as u64)
        .div_ceil(REDUCE_BLOCK_SIZE as u64)
        .clamp(1, MAX_REDUCE_BLOCKS as u64) as u32
}

#[inline]
pub(crate) fn plane_reduce_params<R: Runtime>(client: &ComputeClient<R>) -> (bool, usize) {
    match plane_reduction_dim(client) {
        Some(p) => (true, (REDUCE_BLOCK_SIZE / p) as usize),
        None => (false, 1),
    }
}

// ============================================================================
// Reusable workgroup reduction primitives (plane-accelerated + smem fallback)
// ============================================================================

/// Reduce one scalar per thread across the workgroup via addition.
///
/// The final sum is returned to thread `UNIT_POS_X == 0`.
#[cube]
pub(crate) fn block_reduce_sum<F: Float>(
    acc: F,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) -> F {
    if comptime!(use_plane) {
        let warp_sum = plane_sum(acc);
        let lane = UNIT_POS_PLANE as usize;
        let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;
        let mut smem = SharedMemory::<F>::new(num_warps);
        if lane == 0 {
            smem[warp_id] = warp_sum;
        }
        sync_cube();
        let mut res = F::new(0.0);
        if warp_id == 0 {
            let v = if lane < num_warps {
                smem[lane]
            } else {
                F::new(0.0)
            };
            res = plane_sum(v);
        }
        res
    } else {
        let tid = UNIT_POS_X as usize;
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
        sdata[0]
    }
}

/// Reduce one non-negative scalar per thread across the workgroup via maximum.
///
/// The final maximum is returned to thread `UNIT_POS_X == 0`.
#[cube]
pub(crate) fn block_reduce_max<F: Float>(
    acc: F,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) -> F {
    if comptime!(use_plane) {
        let warp_max = plane_max(acc);
        let lane = UNIT_POS_PLANE as usize;
        let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;
        let mut smem = SharedMemory::<F>::new(num_warps);
        if lane == 0 {
            smem[warp_id] = warp_max;
        }
        sync_cube();
        let mut res = F::new(0.0);
        if warp_id == 0 {
            let v = if lane < num_warps {
                smem[lane]
            } else {
                F::new(0.0)
            };
            res = plane_max(v);
        }
        res
    } else {
        let tid = UNIT_POS_X as usize;
        let mut sdata = SharedMemory::<F>::new(block_size);
        sdata[tid] = acc;
        sync_cube();

        #[unroll]
        for step in 0..8usize {
            let s = block_size >> (step + 1);
            if tid < s {
                let lhs = sdata[tid];
                let rhs = sdata[tid + s];
                sdata[tid] = F::max(lhs, rhs);
            }
            sync_cube();
        }
        sdata[0]
    }
}

// ============================================================================
// Elementwise vectorized BLAS-1 kernels
// ============================================================================

#[cube(launch_unchecked)]
fn scal_kernel<F: Float + CubeElement, N: Size>(
    x: &mut Array<Vector<F, N>>,
    alpha: F,
    n_vecs: u32,
) {
    let a = Vector::<F, N>::new(alpha);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        x[i] = a * x[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn scal_device_kernel<F: Float, N: Size>(
    x: &mut Array<Vector<F, N>>,
    alpha: &Array<F>,
    n_vecs: u32,
) {
    let a = Vector::<F, N>::new(alpha[0]);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        x[i] = a * x[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn axpy_kernel<F: Float + CubeElement, N: Size>(
    x: &Array<Vector<F, N>>,
    y: &mut Array<Vector<F, N>>,
    alpha: F,
    n_vecs: u32,
) {
    let a = Vector::<F, N>::new(alpha);
    let dim = CUBE_DIM_X as usize;
    let dim2 = dim * 2;
    let dim3 = dim * 3;
    let chunk = dim * 4;
    let mut base = (CUBE_POS_X as usize) * chunk + (UNIT_POS_X as usize);
    let grid_step = (CUBE_COUNT_X as usize) * chunk;
    let limit = n_vecs as usize;
    while base + dim3 < limit {
        let x0 = x[base];
        let y0 = y[base];
        let x1 = x[base + dim];
        let y1 = y[base + dim];
        let x2 = x[base + dim2];
        let y2 = y[base + dim2];
        let x3 = x[base + dim3];
        let y3 = y[base + dim3];
        y[base] = a * x0 + y0;
        y[base + dim] = a * x1 + y1;
        y[base + dim2] = a * x2 + y2;
        y[base + dim3] = a * x3 + y3;
        base += grid_step;
    }
    if base < limit {
        y[base] = a * x[base] + y[base];
        if base + dim < limit {
            y[base + dim] = a * x[base + dim] + y[base + dim];
            if base + dim2 < limit {
                y[base + dim2] = a * x[base + dim2] + y[base + dim2];
            }
        }
    }
}

#[cube(launch_unchecked)]
fn axpy_device_kernel<F: Float, N: Size>(
    x: &Array<Vector<F, N>>,
    y: &mut Array<Vector<F, N>>,
    alpha: &Array<F>,
    n_vecs: u32,
) {
    let a = Vector::<F, N>::new(alpha[0]);
    let dim = CUBE_DIM_X as usize;
    let dim2 = dim * 2;
    let dim3 = dim * 3;
    let chunk = dim * 4;
    let mut base = (CUBE_POS_X as usize) * chunk + (UNIT_POS_X as usize);
    let grid_step = (CUBE_COUNT_X as usize) * chunk;
    let limit = n_vecs as usize;
    while base + dim3 < limit {
        let x0 = x[base];
        let y0 = y[base];
        let x1 = x[base + dim];
        let y1 = y[base + dim];
        let x2 = x[base + dim2];
        let y2 = y[base + dim2];
        let x3 = x[base + dim3];
        let y3 = y[base + dim3];
        y[base] = a * x0 + y0;
        y[base + dim] = a * x1 + y1;
        y[base + dim2] = a * x2 + y2;
        y[base + dim3] = a * x3 + y3;
        base += grid_step;
    }
    if base < limit {
        y[base] = a * x[base] + y[base];
        if base + dim < limit {
            y[base + dim] = a * x[base + dim] + y[base + dim];
            if base + dim2 < limit {
                y[base + dim2] = a * x[base + dim2] + y[base + dim2];
            }
        }
    }
}

#[cube(launch_unchecked)]
fn hadamard_mul_kernel<F: Float, N: Size>(
    a: &Array<Vector<F, N>>,
    b: &Array<Vector<F, N>>,
    out: &mut Array<Vector<F, N>>,
    n_vecs: u32,
) {
    let dim = CUBE_DIM_X as usize;
    let dim2 = dim * 2;
    let dim3 = dim * 3;
    let chunk = dim * 4;
    let mut base = (CUBE_POS_X as usize) * chunk + (UNIT_POS_X as usize);
    let grid_step = (CUBE_COUNT_X as usize) * chunk;
    let limit = n_vecs as usize;
    while base + dim3 < limit {
        let a0 = a[base];
        let b0 = b[base];
        let a1 = a[base + dim];
        let b1 = b[base + dim];
        let a2 = a[base + dim2];
        let b2 = b[base + dim2];
        let a3 = a[base + dim3];
        let b3 = b[base + dim3];
        out[base] = a0 * b0;
        out[base + dim] = a1 * b1;
        out[base + dim2] = a2 * b2;
        out[base + dim3] = a3 * b3;
        base += grid_step;
    }
    if base < limit {
        out[base] = a[base] * b[base];
        if base + dim < limit {
            out[base + dim] = a[base + dim] * b[base + dim];
            if base + dim2 < limit {
                out[base + dim2] = a[base + dim2] * b[base + dim2];
            }
        }
    }
}

// ============================================================================
// Multi-stage parallel reduction kernels (dot, inf_norm, iamax)
// ============================================================================

#[cube(launch_unchecked)]
fn dot_stage1_kernel<F: Float, N: Size>(
    x: &Array<Vector<F, N>>,
    y: &Array<Vector<F, N>>,
    out: &mut Array<F>,
    n_vecs: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let dim = CUBE_DIM_X as usize;
    let dim2 = dim * 2;
    let dim3 = dim * 3;
    let chunk = dim * 4;
    let mut base = (CUBE_POS_X as usize) * chunk + (UNIT_POS_X as usize);
    let grid_step = (CUBE_COUNT_X as usize) * chunk;
    let limit = n_vecs as usize;

    let mut acc0 = Vector::<F, N>::new(F::new(0.0));
    let mut acc1 = Vector::<F, N>::new(F::new(0.0));
    let mut acc2 = Vector::<F, N>::new(F::new(0.0));
    let mut acc3 = Vector::<F, N>::new(F::new(0.0));
    while base + dim3 < limit {
        acc0 += x[base] * y[base];
        acc1 += x[base + dim] * y[base + dim];
        acc2 += x[base + dim2] * y[base + dim2];
        acc3 += x[base + dim3] * y[base + dim3];
        base += grid_step;
    }
    if base < limit {
        acc0 += x[base] * y[base];
        if base + dim < limit {
            acc1 += x[base + dim] * y[base + dim];
            if base + dim2 < limit {
                acc2 += x[base + dim2] * y[base + dim2];
            }
        }
    }
    let acc_vec = (acc0 + acc1) + (acc2 + acc3);

    let mut acc = F::new(0.0);
    #[unroll]
    for k in 0..N::value() {
        acc += acc_vec[k];
    }

    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out[CUBE_POS_X as usize] = total;
    }
}

#[cube(launch_unchecked)]
fn reduce_sum_stage_kernel<F: Float>(
    input: &Array<F>,
    out: &mut Array<F>,
    n: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut acc = F::new(0.0);
    while i < limit {
        acc += input[i];
        i += stride;
    }

    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out[CUBE_POS_X as usize] = total;
    }
}

#[cube(launch_unchecked)]
fn reduce_sum_dual_stage_kernel<F: Float>(
    in_a: &Array<F>,
    in_b: &Array<F>,
    out_a: &mut Array<F>,
    out_b: &mut Array<F>,
    n: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut acc_a = F::new(0.0);
    let mut acc_b = F::new(0.0);
    while i < limit {
        acc_a += in_a[i];
        acc_b += in_b[i];
        i += stride;
    }

    let total_a = block_reduce_sum::<F>(acc_a, block_size, use_plane, num_warps);
    let total_b = block_reduce_sum::<F>(acc_b, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out_a[CUBE_POS_X as usize] = total_a;
        out_b[CUBE_POS_X as usize] = total_b;
    }
}

#[cube(launch_unchecked)]
fn inf_norm_stage1_kernel<F: Float, N: Size>(
    x: &Array<Vector<F, N>>,
    out: &mut Array<F>,
    n_vecs: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let dim = CUBE_DIM_X as usize;
    let dim2 = dim * 2;
    let dim3 = dim * 3;
    let chunk = dim * 4;
    let mut base = (CUBE_POS_X as usize) * chunk + (UNIT_POS_X as usize);
    let grid_step = (CUBE_COUNT_X as usize) * chunk;
    let limit = n_vecs as usize;

    let mut best0 = Vector::<F, N>::new(F::new(0.0));
    let mut best1 = Vector::<F, N>::new(F::new(0.0));
    while base + dim3 < limit {
        let v0 = x[base];
        let v1 = x[base + dim];
        let v2 = x[base + dim2];
        let v3 = x[base + dim3];
        #[unroll]
        for k in 0..N::value() {
            best0[k] = F::max(best0[k], F::max(F::abs(v0[k]), F::abs(v2[k])));
            best1[k] = F::max(best1[k], F::max(F::abs(v1[k]), F::abs(v3[k])));
        }
        base += grid_step;
    }
    if base < limit {
        let v0 = x[base];
        #[unroll]
        for k in 0..N::value() {
            best0[k] = F::max(best0[k], F::abs(v0[k]));
        }
        if base + dim < limit {
            let v1 = x[base + dim];
            #[unroll]
            for k in 0..N::value() {
                best1[k] = F::max(best1[k], F::abs(v1[k]));
            }
            if base + dim2 < limit {
                let v2 = x[base + dim2];
                #[unroll]
                for k in 0..N::value() {
                    best0[k] = F::max(best0[k], F::abs(v2[k]));
                }
            }
        }
    }

    let mut best = F::new(0.0);
    #[unroll]
    for k in 0..N::value() {
        best = F::max(best, F::max(best0[k], best1[k]));
    }

    let total = block_reduce_max::<F>(best, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out[CUBE_POS_X as usize] = total;
    }
}

#[cube(launch_unchecked)]
fn reduce_max_stage_kernel<F: Float>(
    input: &Array<F>,
    out: &mut Array<F>,
    n: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut best = F::new(0.0);
    while i < limit {
        best = F::max(best, input[i]);
        i += stride;
    }

    let total = block_reduce_max::<F>(best, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out[CUBE_POS_X as usize] = total;
    }
}

/// Reduce `(val, idx)` across a workgroup, picking the largest `val` with smallest-index
/// tie-breaking, and write the block winner from thread 0.
#[cube]
fn block_reduce_argmax_write<F: Float>(
    best_val: F,
    best_idx: u32,
    out_vals: &mut Array<F>,
    out_idxs: &mut Array<u32>,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    if comptime!(use_plane) {
        let lane = UNIT_POS_PLANE as usize;
        let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;
        let w_max = plane_max(best_val);
        let mut cand_idx = 0xFFFF_FFFFu32;
        if best_val == w_max {
            cand_idx = best_idx;
        }
        let w_idx = plane_min(cand_idx);

        let mut svals = SharedMemory::<F>::new(num_warps);
        let mut sidxs = SharedMemory::<u32>::new(num_warps);
        if lane == 0 {
            svals[warp_id] = w_max;
            sidxs[warp_id] = w_idx;
        }
        sync_cube();

        if warp_id == 0 {
            let mut v = F::new(-1.0);
            let mut idx = 0xFFFF_FFFFu32;
            if lane < num_warps {
                v = svals[lane];
                idx = sidxs[lane];
            }
            let b_max = plane_max(v);
            let mut b_cand = 0xFFFF_FFFFu32;
            if v == b_max {
                b_cand = idx;
            }
            let b_idx = plane_min(b_cand);
            if lane == 0 {
                out_vals[CUBE_POS_X as usize] = b_max;
                out_idxs[CUBE_POS_X as usize] = b_idx;
            }
        }
    } else {
        let tid = UNIT_POS_X as usize;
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
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn iamax_stage1_kernel<F: Float, N: Size>(
    x: &Array<Vector<F, N>>,
    out_vals: &mut Array<F>,
    out_idxs: &mut Array<u32>,
    n_vecs: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let dim = CUBE_DIM_X as usize;
    let chunk = dim * 2;
    let mut base_i = (CUBE_POS_X as usize) * chunk + (UNIT_POS_X as usize);
    let grid_step = (CUBE_COUNT_X as usize) * chunk;
    let limit = n_vecs as usize;

    let mut best_val = F::new(-1.0);
    let mut best_idx = 0xFFFF_FFFFu32;

    while base_i + dim < limit {
        let v0 = x[base_i];
        let v1 = x[base_i + dim];
        let mut m0 = F::abs(v0[0]);
        let mut m1 = F::abs(v1[0]);
        #[unroll]
        for k in 1..N::value() {
            m0 = F::max(m0, F::abs(v0[k]));
            m1 = F::max(m1, F::abs(v1[k]));
        }
        if m0 >= best_val {
            let base = (base_i * N::value()) as u32;
            #[unroll]
            for k in 0..N::value() {
                let av = F::abs(v0[k]);
                let idx = base + (k as u32);
                if av > best_val || (av == best_val && idx < best_idx) {
                    best_val = av;
                    best_idx = idx;
                }
            }
        }
        if m1 >= best_val {
            let base = ((base_i + dim) * N::value()) as u32;
            #[unroll]
            for k in 0..N::value() {
                let av = F::abs(v1[k]);
                let idx = base + (k as u32);
                if av > best_val || (av == best_val && idx < best_idx) {
                    best_val = av;
                    best_idx = idx;
                }
            }
        }
        base_i += grid_step;
    }
    if base_i < limit {
        let v = x[base_i];
        let mut mv = F::abs(v[0]);
        #[unroll]
        for k in 1..N::value() {
            mv = F::max(mv, F::abs(v[k]));
        }
        if mv >= best_val {
            let base = (base_i * N::value()) as u32;
            #[unroll]
            for k in 0..N::value() {
                let av = F::abs(v[k]);
                let idx = base + (k as u32);
                if av > best_val || (av == best_val && idx < best_idx) {
                    best_val = av;
                    best_idx = idx;
                }
            }
        }
    }

    block_reduce_argmax_write::<F>(
        best_val, best_idx, out_vals, out_idxs, block_size, use_plane, num_warps,
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn iamax_stage2_kernel<F: Float>(
    in_vals: &Array<F>,
    in_idxs: &Array<u32>,
    out_vals: &mut Array<F>,
    out_idxs: &mut Array<u32>,
    n: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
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

    block_reduce_argmax_write::<F>(
        best_val, best_idx, out_vals, out_idxs, block_size, use_plane, num_warps,
    );
}

// ============================================================================
// Fused PCG scalar & vector update kernels
// ============================================================================

#[cube(launch_unchecked)]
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

#[cube(launch_unchecked)]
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

#[cube(launch_unchecked)]
fn pcg_update_x_r_kernel<F: Float, N: Size>(
    alpha: &Array<F>,
    p: &Array<Vector<F, N>>,
    ap: &Array<Vector<F, N>>,
    x: &mut Array<Vector<F, N>>,
    r: &mut Array<Vector<F, N>>,
    n_vecs: u32,
) {
    let a = Vector::<F, N>::new(alpha[0]);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        x[i] = x[i] + a * p[i];
        r[i] = r[i] - a * ap[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn pcg_update_x_r_from_scalars_kernel<F: Float, N: Size>(
    rho: &Array<F>,
    pap: &Array<F>,
    breakdown: &mut Array<u32>,
    p: &Array<Vector<F, N>>,
    ap: &Array<Vector<F, N>>,
    x: &mut Array<Vector<F, N>>,
    r: &mut Array<Vector<F, N>>,
    n_vecs: u32,
) {
    let r0 = rho[0];
    let d0 = pap[0];
    let zero = F::new(0.0);
    let a_scalar = if r0 == zero && d0 == zero {
        zero
    } else if d0 <= zero {
        if ABSOLUTE_POS == 0 {
            breakdown[0] = 1u32;
        }
        zero
    } else {
        r0 / d0
    };
    let a = Vector::<F, N>::new(a_scalar);

    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        x[i] = x[i] + a * p[i];
        r[i] = r[i] - a * ap[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn pcg_update_p_kernel<F: Float, N: Size>(
    beta: &Array<F>,
    z: &Array<Vector<F, N>>,
    p: &mut Array<Vector<F, N>>,
    n_vecs: u32,
) {
    let b = Vector::<F, N>::new(beta[0]);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        p[i] = z[i] + b * p[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn pcg_update_p_from_rho_kernel<F: Float, N: Size>(
    rho_new: &Array<F>,
    rho_old: &Array<F>,
    z: &Array<Vector<F, N>>,
    p: &mut Array<Vector<F, N>>,
    n_vecs: u32,
) {
    let r_old = rho_old[0];
    let zero = F::new(0.0);
    let b_scalar = if r_old == zero {
        zero
    } else {
        rho_new[0] / r_old
    };
    let b = Vector::<F, N>::new(b_scalar);

    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        p[i] = z[i] + b * p[i];
        i += stride;
    }
}

/// Fused Jacobi-PCG step: computes `alpha = rho / pap` (recording non-positive curvature),
/// updates `x <- x + alpha * p`, `r <- r - alpha * ap`, `z <- inv_diag * r`, and reduces
/// `<r, z>` (plus `<r, r>` when `compute_rr` is true) in a single pass.
#[cube(launch_unchecked)]
fn pcg_update_x_r_jacobi_dot_kernel<F: Float, N: Size>(
    rho: &Array<F>,
    pap: &Array<F>,
    breakdown: &mut Array<u32>,
    p: &Array<Vector<F, N>>,
    ap: &Array<Vector<F, N>>,
    inv_diag: &Array<Vector<F, N>>,
    x: &mut Array<Vector<F, N>>,
    r: &mut Array<Vector<F, N>>,
    z: &mut Array<Vector<F, N>>,
    out_rz: &mut Array<F>,
    out_rr: &mut Array<F>,
    n_vecs: u32,
    #[comptime] compute_rr: bool,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let r0 = rho[0];
    let d0 = pap[0];
    let zero = F::new(0.0);
    let a_scalar = if r0 == zero && d0 == zero {
        zero
    } else if d0 <= zero {
        if ABSOLUTE_POS == 0 {
            breakdown[0] = 1u32;
        }
        zero
    } else {
        r0 / d0
    };
    let a = Vector::<F, N>::new(a_scalar);

    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;

    let mut acc_rz = Vector::<F, N>::new(F::new(0.0));
    let mut acc_rr = Vector::<F, N>::new(F::new(0.0));

    while i < limit {
        let p_v = p[i];
        let ap_v = ap[i];
        let x_new = x[i] + a * p_v;
        let r_new = r[i] - a * ap_v;
        let z_new = inv_diag[i] * r_new;
        x[i] = x_new;
        r[i] = r_new;
        z[i] = z_new;
        acc_rz += r_new * z_new;
        if comptime!(compute_rr) {
            acc_rr += r_new * r_new;
        }
        i += stride;
    }

    let mut sum_rz = F::new(0.0);
    #[unroll]
    for k in 0..N::value() {
        sum_rz += acc_rz[k];
    }
    let block_rz = block_reduce_sum::<F>(sum_rz, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out_rz[CUBE_POS_X as usize] = block_rz;
    }

    if comptime!(compute_rr) {
        let mut sum_rr = F::new(0.0);
        #[unroll]
        for k in 0..N::value() {
            sum_rr += acc_rr[k];
        }
        let block_rr = block_reduce_sum::<F>(sum_rr, block_size, use_plane, num_warps);
        if UNIT_POS_X == 0 {
            out_rr[CUBE_POS_X as usize] = block_rr;
        }
    }
}

/// Fused Identity-PCG step: computes `alpha = rho / pap`, updates `x`, `r`, `z = r`,
/// and reduces `<r, r>` once (providing both `rho_new` and `||r||^2`).
#[cube(launch_unchecked)]
fn pcg_update_x_r_identity_dot_kernel<F: Float, N: Size>(
    rho: &Array<F>,
    pap: &Array<F>,
    breakdown: &mut Array<u32>,
    p: &Array<Vector<F, N>>,
    ap: &Array<Vector<F, N>>,
    x: &mut Array<Vector<F, N>>,
    r: &mut Array<Vector<F, N>>,
    z: &mut Array<Vector<F, N>>,
    out_rr: &mut Array<F>,
    n_vecs: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let r0 = rho[0];
    let d0 = pap[0];
    let zero = F::new(0.0);
    let a_scalar = if r0 == zero && d0 == zero {
        zero
    } else if d0 <= zero {
        if ABSOLUTE_POS == 0 {
            breakdown[0] = 1u32;
        }
        zero
    } else {
        r0 / d0
    };
    let a = Vector::<F, N>::new(a_scalar);

    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;

    let mut acc_rr = Vector::<F, N>::new(F::new(0.0));
    while i < limit {
        let x_new = x[i] + a * p[i];
        let r_new = r[i] - a * ap[i];
        x[i] = x_new;
        r[i] = r_new;
        z[i] = r_new;
        acc_rr += r_new * r_new;
        i += stride;
    }

    let mut sum_rr = F::new(0.0);
    #[unroll]
    for k in 0..N::value() {
        sum_rr += acc_rr[k];
    }
    let block_rr = block_reduce_sum::<F>(sum_rr, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out_rr[CUBE_POS_X as usize] = block_rr;
    }
}

// ============================================================================
// Reusable reduction workspace (avoids allocations inside iterative solvers)
// ============================================================================

/// Pre-allocated device scratch buffers for allocation-free repeated [`dot_into_with_scratch`]
/// and fused solver reduction calls.
pub struct DotScratch<R: Runtime, F: Float> {
    pub(crate) buf_a: DeviceVec<R, F>,
    pub(crate) buf_b: DeviceVec<R, F>,
    pub(crate) rr_buf_a: DeviceVec<R, F>,
    pub(crate) rr_buf_b: DeviceVec<R, F>,
}

impl<R: Runtime, F: Float + CubeElement> DotScratch<R, F> {
    /// Allocate scratch buffers large enough to reduce vectors of length `n`.
    pub fn new(client: &ComputeClient<R>, n: usize) -> Self {
        let blocks = reduce_blocks_scalar(n).max(1) as usize;
        let second = reduce_blocks_scalar(blocks).max(1) as usize;
        Self {
            buf_a: DeviceVec::uninit(client, blocks),
            buf_b: DeviceVec::uninit(client, second),
            rr_buf_a: DeviceVec::uninit(client, blocks),
            rr_buf_b: DeviceVec::uninit(client, second),
        }
    }

    #[inline]
    pub(crate) fn ensure_capacity(&mut self, client: &ComputeClient<R>, blocks: usize) {
        if self.buf_a.len() < blocks {
            self.buf_a = DeviceVec::uninit(client, blocks);
        }
        if self.rr_buf_a.len() < blocks {
            self.rr_buf_a = DeviceVec::uninit(client, blocks);
        }
    }
}

/// Complete a multi-stage sum reduction starting from `cur_n` partial block sums already stored
/// in `scratch.buf_a`.
pub(crate) fn finish_reduce_sum<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    mut cur_n: usize,
    out: &mut DeviceScalar<R, F>,
    scratch: &mut DotScratch<R, F>,
) {
    let block_size = REDUCE_BLOCK_SIZE as usize;
    let (use_plane, num_warps) = plane_reduce_params(client);
    let mut read_from_a = true;

    while cur_n > 1 {
        let next_blocks = reduce_blocks_scalar(cur_n);
        if next_blocks == 1 {
            let src_arg = if read_from_a {
                scratch.buf_a.as_array_arg()
            } else {
                scratch.buf_b.as_array_arg()
            };
            unsafe {
                reduce_sum_stage_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    src_arg,
                    out.as_array_arg(),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
            break;
        }

        if read_from_a {
            if scratch.buf_b.len() < next_blocks as usize {
                scratch.buf_b = DeviceVec::uninit(client, next_blocks as usize);
            }
            unsafe {
                reduce_sum_stage_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(next_blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    scratch.buf_a.as_array_arg(),
                    scratch.buf_b.as_array_arg(),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
        } else {
            if scratch.buf_a.len() < next_blocks as usize {
                scratch.buf_a = DeviceVec::uninit(client, next_blocks as usize);
            }
            unsafe {
                reduce_sum_stage_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(next_blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    scratch.buf_b.as_array_arg(),
                    scratch.buf_a.as_array_arg(),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
        }
        read_from_a = !read_from_a;
        cur_n = next_blocks as usize;
    }
}

/// Complete two parallel multi-stage sum reductions from `scratch.buf_a` and `scratch.rr_buf_a`
/// in fused dual-reduction launches.
pub(crate) fn finish_reduce_sum_dual<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    mut cur_n: usize,
    out_a: &mut DeviceScalar<R, F>,
    out_b: &mut DeviceScalar<R, F>,
    scratch: &mut DotScratch<R, F>,
) {
    let block_size = REDUCE_BLOCK_SIZE as usize;
    let (use_plane, num_warps) = plane_reduce_params(client);
    let mut read_from_a = true;

    while cur_n > 1 {
        let next_blocks = reduce_blocks_scalar(cur_n);
        if next_blocks == 1 {
            let (src_a, src_b) = if read_from_a {
                (scratch.buf_a.as_array_arg(), scratch.rr_buf_a.as_array_arg())
            } else {
                (scratch.buf_b.as_array_arg(), scratch.rr_buf_b.as_array_arg())
            };
            unsafe {
                reduce_sum_dual_stage_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    src_a,
                    src_b,
                    out_a.as_array_arg(),
                    out_b.as_array_arg(),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
            break;
        }

        if read_from_a {
            if scratch.buf_b.len() < next_blocks as usize {
                scratch.buf_b = DeviceVec::uninit(client, next_blocks as usize);
            }
            if scratch.rr_buf_b.len() < next_blocks as usize {
                scratch.rr_buf_b = DeviceVec::uninit(client, next_blocks as usize);
            }
            unsafe {
                reduce_sum_dual_stage_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(next_blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    scratch.buf_a.as_array_arg(),
                    scratch.rr_buf_a.as_array_arg(),
                    scratch.buf_b.as_array_arg(),
                    scratch.rr_buf_b.as_array_arg(),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
        } else {
            if scratch.buf_a.len() < next_blocks as usize {
                scratch.buf_a = DeviceVec::uninit(client, next_blocks as usize);
            }
            if scratch.rr_buf_a.len() < next_blocks as usize {
                scratch.rr_buf_a = DeviceVec::uninit(client, next_blocks as usize);
            }
            unsafe {
                reduce_sum_dual_stage_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(next_blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    scratch.buf_b.as_array_arg(),
                    scratch.rr_buf_b.as_array_arg(),
                    scratch.buf_a.as_array_arg(),
                    scratch.rr_buf_a.as_array_arg(),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
        }
        read_from_a = !read_from_a;
        cur_n = next_blocks as usize;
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
    let vec_size = best_vector_size::<F>(x.len());
    let n_vecs = x.len() / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    unsafe {
        scal_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            x.as_array_arg(),
            alpha,
            n_vecs as u32,
        );
    }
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
    let vec_size = best_vector_size::<F>(x.len());
    let n_vecs = x.len() / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    unsafe {
        scal_device_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            x.as_array_arg(),
            alpha.as_array_arg(),
            n_vecs as u32,
        );
    }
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
    let vec_size = best_vector_size::<F>(x.len());
    let n_vecs = x.len() / vec_size;
    let (cube_count, cube_dim) = launch_config_stream_1d(n_vecs);
    unsafe {
        axpy_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            x.as_array_arg(),
            y.as_array_arg(),
            alpha,
            n_vecs as u32,
        );
    }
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
    let vec_size = best_vector_size::<F>(x.len());
    let n_vecs = x.len() / vec_size;
    let (cube_count, cube_dim) = launch_config_stream_1d(n_vecs);
    unsafe {
        axpy_device_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            x.as_array_arg(),
            y.as_array_arg(),
            alpha.as_array_arg(),
            n_vecs as u32,
        );
    }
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
    let vec_size = best_vector_size::<F>(a.len());
    let n_vecs = a.len() / vec_size;
    let (cube_count, cube_dim) = launch_config_stream_1d(n_vecs);
    unsafe {
        hadamard_mul_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            a.as_array_arg(),
            b.as_array_arg(),
            out.as_array_arg(),
            n_vecs as u32,
        );
    }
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

    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let blocks1 = reduce_blocks_vecs(n_vecs);
    let block_size = REDUCE_BLOCK_SIZE as usize;
    let (use_plane, num_warps) = plane_reduce_params(client);

    if blocks1 == 1 {
        unsafe {
            dot_stage1_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vec_size,
                x.as_array_arg(),
                y.as_array_arg(),
                out.as_array_arg(),
                n_vecs as u32,
                block_size,
                use_plane,
                num_warps,
            );
        }
        return Ok(());
    }

    scratch.ensure_capacity(client, blocks1 as usize);

    unsafe {
        dot_stage1_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(blocks1, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            vec_size,
            x.as_array_arg(),
            y.as_array_arg(),
            scratch.buf_a.as_array_arg(),
            n_vecs as u32,
            block_size,
            use_plane,
            num_warps,
        );
    }

    finish_reduce_sum(client, blocks1 as usize, out, scratch);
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
    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let blocks1 = reduce_blocks_vecs(n_vecs);
    let block_size = REDUCE_BLOCK_SIZE as usize;
    let (use_plane, num_warps) = plane_reduce_params(client);

    let out_idx_arg = || unsafe { ArrayArg::from_raw_parts(out_idx.clone(), 1) };

    if blocks1 == 1 {
        unsafe {
            iamax_stage1_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vec_size,
                x.as_array_arg(),
                out_val.as_array_arg(),
                out_idx_arg(),
                n_vecs as u32,
                block_size,
                use_plane,
                num_warps,
            );
        }
        return;
    }

    let mut vals_a = DeviceVec::<R, F>::uninit(client, blocks1 as usize);
    let mut idxs_a = client.empty((blocks1 as usize) * size_of::<u32>());
    let mut idxs_a_len = blocks1 as usize;

    unsafe {
        iamax_stage1_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(blocks1, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            vec_size,
            x.as_array_arg(),
            vals_a.as_array_arg(),
            ArrayArg::from_raw_parts(idxs_a.clone(), idxs_a_len),
            n_vecs as u32,
            block_size,
            use_plane,
            num_warps,
        );
    }

    let mut cur_n = blocks1 as usize;
    let mut vals_b: Option<DeviceVec<R, F>> = None;
    let mut idxs_b: Option<(Handle, usize)> = None;
    let mut read_from_a = true;

    while cur_n > 1 {
        let next_blocks = reduce_blocks_scalar(cur_n);
        if next_blocks == 1 {
            let (src_vals, src_idxs) = if read_from_a {
                (vals_a.as_array_arg(), unsafe {
                    ArrayArg::from_raw_parts(idxs_a.clone(), idxs_a_len)
                })
            } else {
                let vb = vals_b.as_ref().expect("vals_b initialized");
                let (ib, ib_len) = idxs_b.as_ref().expect("idxs_b initialized");
                (vb.as_array_arg(), unsafe {
                    ArrayArg::from_raw_parts(ib.clone(), *ib_len)
                })
            };
            unsafe {
                iamax_stage2_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    src_vals,
                    src_idxs,
                    out_val.as_array_arg(),
                    out_idx_arg(),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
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
            unsafe {
                iamax_stage2_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(next_blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    vals_a.as_array_arg(),
                    ArrayArg::from_raw_parts(idxs_a.clone(), idxs_a_len),
                    vb.as_array_arg(),
                    ArrayArg::from_raw_parts(ib.clone(), *ib_len),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
        } else {
            if vals_a.len() < next_blocks as usize {
                vals_a = DeviceVec::uninit(client, next_blocks as usize);
                idxs_a = client.empty((next_blocks as usize) * size_of::<u32>());
                idxs_a_len = next_blocks as usize;
            }
            let vb = vals_b.as_ref().expect("vals_b initialized");
            let (ib, ib_len) = idxs_b.as_ref().expect("idxs_b initialized");
            unsafe {
                iamax_stage2_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(next_blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    vb.as_array_arg(),
                    ArrayArg::from_raw_parts(ib.clone(), *ib_len),
                    vals_a.as_array_arg(),
                    ArrayArg::from_raw_parts(idxs_a.clone(), idxs_a_len),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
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
    let n = x.len();
    if n == 0 {
        out.set(client, F::new(0.0));
        return Ok(());
    }

    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let blocks1 = reduce_blocks_vecs(n_vecs);
    let block_size = REDUCE_BLOCK_SIZE as usize;
    let (use_plane, num_warps) = plane_reduce_params(client);

    if blocks1 == 1 {
        unsafe {
            inf_norm_stage1_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vec_size,
                x.as_array_arg(),
                out.as_array_arg(),
                n_vecs as u32,
                block_size,
                use_plane,
                num_warps,
            );
        }
        return Ok(());
    }

    let mut buf_a = DeviceVec::<R, F>::uninit(client, blocks1 as usize);
    unsafe {
        inf_norm_stage1_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(blocks1, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            vec_size,
            x.as_array_arg(),
            buf_a.as_array_arg(),
            n_vecs as u32,
            block_size,
            use_plane,
            num_warps,
        );
    }

    let mut cur_n = blocks1 as usize;
    let mut buf_b: Option<DeviceVec<R, F>> = None;
    let mut read_from_a = true;

    while cur_n > 1 {
        let next_blocks = reduce_blocks_scalar(cur_n);
        if next_blocks == 1 {
            let src_arg = if read_from_a {
                buf_a.as_array_arg()
            } else {
                buf_b.as_ref().expect("buf_b initialized").as_array_arg()
            };
            unsafe {
                reduce_max_stage_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    src_arg,
                    out.as_array_arg(),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
            break;
        }

        if read_from_a {
            let b = buf_b.get_or_insert_with(|| DeviceVec::uninit(client, next_blocks as usize));
            unsafe {
                reduce_max_stage_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(next_blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    buf_a.as_array_arg(),
                    b.as_array_arg(),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
        } else {
            if buf_a.len() < next_blocks as usize {
                buf_a = DeviceVec::uninit(client, next_blocks as usize);
            }
            let b = buf_b.as_ref().expect("buf_b initialized");
            unsafe {
                reduce_max_stage_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(next_blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    b.as_array_arg(),
                    buf_a.as_array_arg(),
                    cur_n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
        }
        read_from_a = !read_from_a;
        cur_n = next_blocks as usize;
    }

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
// Public & internal fused PCG kernels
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
    unsafe {
        compute_alpha_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            rho.as_array_arg(),
            pap.as_array_arg(),
            alpha.as_array_arg(),
        );
    }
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
    unsafe {
        compute_beta_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            rho_new.as_array_arg(),
            rho_old.as_array_arg(),
            beta.as_array_arg(),
        );
    }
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
    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    unsafe {
        pcg_update_x_r_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            alpha.as_array_arg(),
            p.as_array_arg(),
            ap.as_array_arg(),
            x.as_array_arg(),
            r.as_array_arg(),
            n_vecs as u32,
        );
    }
    Ok(())
}

/// Fused PCG iterate/residual update computing `alpha = rho / pap` and breakdown check in-kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pcg_update_x_r_from_scalars<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    rho: &DeviceScalar<R, F>,
    pap: &DeviceScalar<R, F>,
    breakdown: &Handle,
    p: &DeviceVec<R, F>,
    ap: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    r: &mut DeviceVec<R, F>,
) -> Result<()> {
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    unsafe {
        pcg_update_x_r_from_scalars_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            rho.as_array_arg(),
            pap.as_array_arg(),
            ArrayArg::from_raw_parts(breakdown.clone(), 1),
            p.as_array_arg(),
            ap.as_array_arg(),
            x.as_array_arg(),
            r.as_array_arg(),
            n_vecs as u32,
        );
    }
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
    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    unsafe {
        pcg_update_p_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            beta.as_array_arg(),
            z.as_array_arg(),
            p.as_array_arg(),
            n_vecs as u32,
        );
    }
    Ok(())
}

/// Fused PCG search-direction update computing `beta = rho_new / rho_old` in-kernel.
pub(crate) fn pcg_update_p_from_rho<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    rho_new: &DeviceScalar<R, F>,
    rho_old: &DeviceScalar<R, F>,
    z: &DeviceVec<R, F>,
    p: &mut DeviceVec<R, F>,
) -> Result<()> {
    let n = p.len();
    if n == 0 {
        return Ok(());
    }
    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    unsafe {
        pcg_update_p_from_rho_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            rho_new.as_array_arg(),
            rho_old.as_array_arg(),
            z.as_array_arg(),
            p.as_array_arg(),
            n_vecs as u32,
        );
    }
    Ok(())
}

/// Single-pass fused Jacobi-PCG update: computes `alpha = rho / pap`, updates `x`, `r`,
/// `z = inv_diag * r`, and reduces `rho_new = <r, z>` (plus `rr = <r, r>` if requested).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pcg_update_x_r_jacobi_dot<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    rho: &DeviceScalar<R, F>,
    pap: &DeviceScalar<R, F>,
    breakdown: &Handle,
    p: &DeviceVec<R, F>,
    ap: &DeviceVec<R, F>,
    inv_diag: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    r: &mut DeviceVec<R, F>,
    z: &mut DeviceVec<R, F>,
    rho_new: &mut DeviceScalar<R, F>,
    rr_out: Option<&mut DeviceScalar<R, F>>,
    scratch: &mut DotScratch<R, F>,
) -> Result<()> {
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let blocks1 = reduce_blocks_vecs(n_vecs);
    let block_size = REDUCE_BLOCK_SIZE as usize;
    let (use_plane, num_warps) = plane_reduce_params(client);
    let compute_rr = rr_out.is_some();

    if blocks1 == 1 {
        let rr_arg = match &rr_out {
            Some(rr) => rr.as_array_arg(),
            None => scratch.rr_buf_a.as_array_arg(),
        };
        unsafe {
            pcg_update_x_r_jacobi_dot_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vec_size,
                rho.as_array_arg(),
                pap.as_array_arg(),
                ArrayArg::from_raw_parts(breakdown.clone(), 1),
                p.as_array_arg(),
                ap.as_array_arg(),
                inv_diag.as_array_arg(),
                x.as_array_arg(),
                r.as_array_arg(),
                z.as_array_arg(),
                rho_new.as_array_arg(),
                rr_arg,
                n_vecs as u32,
                compute_rr,
                block_size,
                use_plane,
                num_warps,
            );
        }
        return Ok(());
    }

    scratch.ensure_capacity(client, blocks1 as usize);

    unsafe {
        pcg_update_x_r_jacobi_dot_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(blocks1, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            vec_size,
            rho.as_array_arg(),
            pap.as_array_arg(),
            ArrayArg::from_raw_parts(breakdown.clone(), 1),
            p.as_array_arg(),
            ap.as_array_arg(),
            inv_diag.as_array_arg(),
            x.as_array_arg(),
            r.as_array_arg(),
            z.as_array_arg(),
            scratch.buf_a.as_array_arg(),
            scratch.rr_buf_a.as_array_arg(),
            n_vecs as u32,
            compute_rr,
            block_size,
            use_plane,
            num_warps,
        );
    }

    if let Some(rr) = rr_out {
        finish_reduce_sum_dual(client, blocks1 as usize, rho_new, rr, scratch);
    } else {
        finish_reduce_sum(client, blocks1 as usize, rho_new, scratch);
    }
    Ok(())
}

/// Single-pass fused Identity-PCG update: computes `alpha = rho / pap`, updates `x`, `r`, `z = r`,
/// and reduces `<r, r>` once into `rho_new` (and copies to `rr_out` if requested).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pcg_update_x_r_identity_dot<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    rho: &DeviceScalar<R, F>,
    pap: &DeviceScalar<R, F>,
    breakdown: &Handle,
    p: &DeviceVec<R, F>,
    ap: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    r: &mut DeviceVec<R, F>,
    z: &mut DeviceVec<R, F>,
    rho_new: &mut DeviceScalar<R, F>,
    rr_out: Option<&mut DeviceScalar<R, F>>,
    scratch: &mut DotScratch<R, F>,
) -> Result<()> {
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let blocks1 = reduce_blocks_vecs(n_vecs);
    let block_size = REDUCE_BLOCK_SIZE as usize;
    let (use_plane, num_warps) = plane_reduce_params(client);

    if blocks1 == 1 {
        unsafe {
            pcg_update_x_r_identity_dot_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vec_size,
                rho.as_array_arg(),
                pap.as_array_arg(),
                ArrayArg::from_raw_parts(breakdown.clone(), 1),
                p.as_array_arg(),
                ap.as_array_arg(),
                x.as_array_arg(),
                r.as_array_arg(),
                z.as_array_arg(),
                rho_new.as_array_arg(),
                n_vecs as u32,
                block_size,
                use_plane,
                num_warps,
            );
        }
    } else {
        scratch.ensure_capacity(client, blocks1 as usize);
        unsafe {
            pcg_update_x_r_identity_dot_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(blocks1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vec_size,
                rho.as_array_arg(),
                pap.as_array_arg(),
                ArrayArg::from_raw_parts(breakdown.clone(), 1),
                p.as_array_arg(),
                ap.as_array_arg(),
                x.as_array_arg(),
                r.as_array_arg(),
                z.as_array_arg(),
                scratch.buf_a.as_array_arg(),
                n_vecs as u32,
                block_size,
                use_plane,
                num_warps,
            );
        }
        finish_reduce_sum(client, blocks1 as usize, rho_new, scratch);
    }

    if let Some(rr) = rr_out {
        rr.copy_from(client, rho_new);
    }
    Ok(())
}

// ============================================================================
// Tier 4 BLAS-1 Extensions (axpby, nrm2, mixed-precision cast, LM damping)
// ============================================================================

#[cube(launch_unchecked)]
fn axpby_kernel<F: Float + CubeElement, N: Size>(
    x: &Array<Vector<F, N>>,
    y: &mut Array<Vector<F, N>>,
    alpha: F,
    beta: F,
    n_vecs: u32,
    #[comptime] beta_is_zero: bool,
) {
    let va = Vector::<F, N>::new(alpha);
    let vb = Vector::<F, N>::new(beta);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        if comptime!(beta_is_zero) {
            y[i] = va * x[i];
        } else {
            y[i] = va * x[i] + vb * y[i];
        }
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn scalar_sqrt_kernel<F: Float>(x: &mut Array<F>) {
    if ABSOLUTE_POS == 0 {
        x[0] = F::sqrt(x[0]);
    }
}

#[cube(launch_unchecked)]
fn cast_vec_kernel<Src: Float, Dst: Float>(src: &Array<Src>, dst: &mut Array<Dst>, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_u32 as usize;
    while i < limit {
        dst[i] = Dst::cast_from(src[i]);
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn add_diag_sq_mul_kernel<F: Float, N: Size>(
    d: &Array<Vector<F, N>>,
    x: &Array<Vector<F, N>>,
    y: &mut Array<Vector<F, N>>,
    n_vecs: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        let di = d[i];
        y[i] = y[i] + di * di * x[i];
        i += stride;
    }
}

/// General linear combination: `y <- alpha * x + beta * y` with BLAS `beta == 0` overwrite semantics.
pub fn axpby<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: F,
    x: &DeviceVec<R, F>,
    beta: F,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    if x.len() != y.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "axpby",
            expected: y.len(),
            actual: x.len(),
        });
    }
    if x.is_empty() {
        return Ok(());
    }
    let vec_size = best_vector_size::<F>(x.len());
    let n_vecs = x.len() / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    let beta_is_zero = beta == <F as num_traits::Zero>::zero();
    unsafe {
        axpby_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            x.as_array_arg(),
            y.as_array_arg(),
            alpha,
            beta,
            n_vecs as u32,
            beta_is_zero,
        );
    }
    Ok(())
}

/// Euclidean 2-norm written into a device scalar: `out <- ||x||_2`.
pub fn nrm2_into<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
    out: &mut DeviceScalar<R, F>,
) -> Result<()> {
    dot_into(client, x, x, out)?;
    unsafe {
        scalar_sqrt_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            out.as_array_arg(),
        );
    }
    Ok(())
}

/// Euclidean 2-norm returned on host: `||x||_2`.
pub fn nrm2<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
) -> Result<F> {
    if x.is_empty() {
        return Ok(<F as num_traits::Zero>::zero());
    }
    let d = dot(client, x, x)?.to_host(client)?;
    Ok(<F as num_traits::Float>::sqrt(d))
}

/// Cast a device vector elementwise from `Src` to `Dst` (e.g., `f64 <-> f32`) into `dst`.
pub fn cast_vec_into<R: Runtime, Src: Float + CubeElement, Dst: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DeviceVec<R, Src>,
    dst: &mut DeviceVec<R, Dst>,
) -> Result<()> {
    if src.len() != dst.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "cast_vec_into",
            expected: dst.len(),
            actual: src.len(),
        });
    }
    if src.is_empty() {
        return Ok(());
    }
    let (cc, cd) = launch_config_1d(src.len());
    unsafe {
        cast_vec_kernel::launch_unchecked::<Src, Dst, R>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            dst.as_array_arg(),
            src.len() as u32,
        );
    }
    Ok(())
}

/// Allocate and return a device vector cast elementwise from `Src` to `Dst` (e.g., `f64 <-> f32`).
pub fn cast_vec<R: Runtime, Src: Float + CubeElement, Dst: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DeviceVec<R, Src>,
) -> DeviceVec<R, Dst> {
    let mut dst = DeviceVec::<R, Dst>::uninit(client, src.len());
    let _ = cast_vec_into(client, src, &mut dst);
    dst
}

/// Add diagonal squared damping term: `y[i] <- y[i] + d[i]^2 * x[i]`.
pub fn add_diag_sq_mul<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    d: &DeviceVec<R, F>,
    x: &DeviceVec<R, F>,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    if d.len() != x.len() || x.len() != y.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "add_diag_sq_mul",
            expected: y.len(),
            actual: d.len().min(x.len()),
        });
    }
    if x.is_empty() {
        return Ok(());
    }
    let vec_size = best_vector_size::<F>(x.len());
    let n_vecs = x.len() / vec_size;
    let (cc, cd) = launch_config_1d(n_vecs);
    unsafe {
        add_diag_sq_mul_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            vec_size,
            d.as_array_arg(),
            x.as_array_arg(),
            y.as_array_arg(),
            n_vecs as u32,
        );
    }
    Ok(())
}

