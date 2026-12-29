//! BLAS Level-1 vector operations, multi-stage GPU reductions, and fused PCG update kernels.
//!
//! This module implements GPU-accelerated vector primitives over [`DeviceVec`] and
//! [`DeviceScalar`] buffers using 128-bit vectorized streaming loads/stores (`4 × f32` or
//! `2 × f64`), 4x unrolled grid-stride loops, and two-stage parallel tree reductions
//! (warp/plane shuffle accelerated on CUDA and Vulkan SPIR-V, with a portable shared-memory
//! fallback for WebGPU/WGSL).
//!
//! # Operations
//! - **Streaming elementwise**: [`scal`], [`scal_device`], [`axpy`], [`axpy_device`],
//!   [`axpby`], [`hadamard_mul`], [`add_diag_sq_mul`], [`cast_vec`], [`cast_vec_into`].
//! - **Multi-stage reductions**: [`dot`], [`dot_into`], [`dot_into_with_scratch`] (paired with
//!   reusable [`DotScratch`]), [`nrm2`], [`nrm2_into`], [`inf_norm`], [`inf_norm_into`],
//!   [`iamax`].
//! - **Fused Krylov/PCG kernels**: [`compute_alpha`], [`compute_beta`], [`pcg_update_x_r`],
//!   [`pcg_update_p`] for zero-host-sync Preconditioned Conjugate Gradient loops.
//!
//! # References
//! - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
//!   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
//!   University Press.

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
pub(crate) fn plane_reduce_params(client: &Client) -> (bool, usize) {
    match plane_reduction_dim(client) {
        Some(p) => (true, (REDUCE_BLOCK_SIZE / p) as usize),
        None => (false, 1),
    }
}

// ============================================================================
// Reusable workgroup reduction primitives (plane-accelerated + smem fallback)
// ============================================================================

/// Pure-arithmetic natural logarithm `ln(x)` for positive finite `x > 0`.
///
/// Uses exact power-of-2 range reduction and a degree-7 Padé/artanh polynomial on
/// `[sqrt(0.5), sqrt(2)]` (~7 digits of accuracy) without calling `F::ln`, avoiding
/// CUDA `libdevice.10.bc` dependencies on machines without a full CUDA toolkit.
#[cube]
pub(crate) fn cube_ln_pos<F: Float>(x: F) -> F {
    let mut m = x;
    let mut k = F::new(0.0_f32);

    // Handle large/small f64 magnitudes (> 2^64 or < 2^-64) with bounded steps.
    let mut steps = 0u32;
    while m >= F::new(18_446_744_073_709_551_616.0_f32) && steps < 20u32 {
        m *= F::new(5.421_011e-20_f32);
        k += F::new(64.0_f32);
        steps += 1u32;
    }
    let mut steps_lo = 0u32;
    while m < F::new(5.421_011e-20_f32) && steps_lo < 20u32 {
        m *= F::new(18_446_744_073_709_551_616.0_f32);
        k -= F::new(64.0_f32);
        steps_lo += 1u32;
    }

    if m >= F::new(4_294_967_296.0_f32) {
        m *= F::new(2.328_306_4e-10_f32);
        k += F::new(32.0_f32);
    } else if m < F::new(2.328_306_4e-10_f32) {
        m *= F::new(4_294_967_296.0_f32);
        k -= F::new(32.0_f32);
    }
    if m >= F::new(65_536.0_f32) {
        m *= F::new(1.525_878_9e-5_f32);
        k += F::new(16.0_f32);
    } else if m < F::new(1.525_878_9e-5_f32) {
        m *= F::new(65_536.0_f32);
        k -= F::new(16.0_f32);
    }
    if m >= F::new(256.0_f32) {
        m *= F::new(0.003_906_25_f32);
        k += F::new(8.0_f32);
    } else if m < F::new(0.003_906_25_f32) {
        m *= F::new(256.0_f32);
        k -= F::new(8.0_f32);
    }
    if m >= F::new(16.0_f32) {
        m *= F::new(0.062_5_f32);
        k += F::new(4.0_f32);
    } else if m < F::new(0.062_5_f32) {
        m *= F::new(16.0_f32);
        k -= F::new(4.0_f32);
    }
    if m >= F::new(4.0_f32) {
        m *= F::new(0.25_f32);
        k += F::new(2.0_f32);
    } else if m < F::new(0.25_f32) {
        m *= F::new(4.0_f32);
        k -= F::new(2.0_f32);
    }
    if m >= F::new(core::f32::consts::SQRT_2) {
        m *= F::new(0.5_f32);
        k += F::new(1.0_f32);
    } else if m < F::new(core::f32::consts::FRAC_1_SQRT_2) {
        m *= F::new(2.0_f32);
        k -= F::new(1.0_f32);
    }

    let one = F::new(1.0_f32);
    let t = (m - one) / (m + one);
    let t2 = t * t;
    let poly = one
        + t2 * (F::new(0.333_333_34_f32) + t2 * (F::new(0.2_f32) + t2 * F::new(0.142_857_15_f32)));
    k * F::new(core::f32::consts::LN_2) + F::new(2.0_f32) * t * poly
}

/// Pure-arithmetic exponential `exp(y)` for bounded `y ∈ [-28, 28]` (returns `0.0` outside).
///
/// Uses binary range reduction by multiples of `ln(2)` and a degree-6 Taylor polynomial on
/// `[-ln(2)/2, ln(2)/2]` (~7 digits of accuracy) without calling `F::exp`, avoiding
/// CUDA `libdevice.10.bc` dependencies.
#[cube]
pub(crate) fn cube_exp_bounded<F: Float>(y: F) -> F {
    let mut out = F::new(0.0_f32);
    if y >= F::new(-28.0_f32) && y <= F::new(28.0_f32) {
        let mut r = y;
        let mut scale = F::new(1.0_f32);

        // 32 * ln(2) = 22.1807098
        if r >= F::new(22.180_71_f32) {
            r -= F::new(22.180_71_f32);
            scale *= F::new(4_294_967_296.0_f32);
        } else if r <= F::new(-22.180_71_f32) {
            r += F::new(22.180_71_f32);
            scale *= F::new(2.328_306_4e-10_f32);
        }
        // 16 * ln(2) = 11.0903549
        if r >= F::new(11.090_355_f32) {
            r -= F::new(11.090_355_f32);
            scale *= F::new(65_536.0_f32);
        } else if r <= F::new(-11.090_355_f32) {
            r += F::new(11.090_355_f32);
            scale *= F::new(1.525_878_9e-5_f32);
        }
        // 8 * ln(2) = 5.5451774
        if r >= F::new(5.545_177_5_f32) {
            r -= F::new(5.545_177_5_f32);
            scale *= F::new(256.0_f32);
        } else if r <= F::new(-5.545_177_5_f32) {
            r += F::new(5.545_177_5_f32);
            scale *= F::new(0.003_906_25_f32);
        }
        // 4 * ln(2) = 2.7725887
        if r >= F::new(2.772_588_7_f32) {
            r -= F::new(2.772_588_7_f32);
            scale *= F::new(16.0_f32);
        } else if r <= F::new(-2.772_588_7_f32) {
            r += F::new(2.772_588_7_f32);
            scale *= F::new(0.062_5_f32);
        }
        // 2 * ln(2) = 1.3862944
        if r >= F::new(1.386_294_4_f32) {
            r -= F::new(1.386_294_4_f32);
            scale *= F::new(4.0_f32);
        } else if r <= F::new(-1.386_294_4_f32) {
            r += F::new(1.386_294_4_f32);
            scale *= F::new(0.25_f32);
        }
        // 1 * ln(2)
        if r >= F::new(core::f32::consts::LN_2) {
            r -= F::new(core::f32::consts::LN_2);
            scale *= F::new(2.0_f32);
        } else if r <= F::new(-core::f32::consts::LN_2) {
            r += F::new(core::f32::consts::LN_2);
            scale *= F::new(0.5_f32);
        }
        // Final half-step to ensure |r| <= ln(2)/2 = 0.3465736
        if r >= F::new(0.346_573_6_f32) {
            r -= F::new(core::f32::consts::LN_2);
            scale *= F::new(2.0_f32);
        } else if r <= F::new(-0.346_573_6_f32) {
            r += F::new(core::f32::consts::LN_2);
            scale *= F::new(0.5_f32);
        }

        let one = F::new(1.0_f32);
        let p = one
            + r * (one
                + r * (F::new(0.5_f32)
                    + r * (F::new(0.166_666_67_f32)
                        + r * (F::new(0.041_666_668_f32)
                            + r * (F::new(0.008_333_334_f32) + r * F::new(0.001_388_889_f32))))));
        out = scale * p;
    }
    out
}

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
        let mut smem = Shared::<[F]>::new_slice(num_warps);
        if lane == 0 {
            smem[warp_id] = warp_sum;
        }
        sync_cube();
        let mut res = F::new(0.0_f32);
        if warp_id == 0 {
            let v = if lane < num_warps {
                smem[lane]
            } else {
                F::new(0.0_f32)
            };
            res = plane_sum(v);
        }
        res
    } else {
        let tid = UNIT_POS_X as usize;
        let mut sdata = Shared::<[F]>::new_slice(block_size);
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
        let mut smem = Shared::<[F]>::new_slice(num_warps);
        if lane == 0 {
            smem[warp_id] = warp_max;
        }
        sync_cube();
        let mut res = F::new(0.0_f32);
        if warp_id == 0 {
            let v = if lane < num_warps {
                smem[lane]
            } else {
                F::new(0.0_f32)
            };
            res = plane_max(v);
        }
        res
    } else {
        let tid = UNIT_POS_X as usize;
        let mut sdata = Shared::<[F]>::new_slice(block_size);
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
    x: &mut [Vector<F, N>],
    alpha: InputScalar,
    n_vecs: u32,
) {
    let alpha = alpha.get::<F>();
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
        let x1 = x[base + dim];
        let x2 = x[base + dim2];
        let x3 = x[base + dim3];
        x[base] = a * x0;
        x[base + dim] = a * x1;
        x[base + dim2] = a * x2;
        x[base + dim3] = a * x3;
        base += grid_step;
    }
    if base < limit {
        x[base] = a * x[base];
        if base + dim < limit {
            x[base + dim] = a * x[base + dim];
            if base + dim2 < limit {
                x[base + dim2] = a * x[base + dim2];
            }
        }
    }
}

#[cube(launch_unchecked)]
fn scal_device_kernel<F: Float, N: Size>(x: &mut [Vector<F, N>], alpha: &[F], n_vecs: u32) {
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
        let x1 = x[base + dim];
        let x2 = x[base + dim2];
        let x3 = x[base + dim3];
        x[base] = a * x0;
        x[base + dim] = a * x1;
        x[base + dim2] = a * x2;
        x[base + dim3] = a * x3;
        base += grid_step;
    }
    if base < limit {
        x[base] = a * x[base];
        if base + dim < limit {
            x[base + dim] = a * x[base + dim];
            if base + dim2 < limit {
                x[base + dim2] = a * x[base + dim2];
            }
        }
    }
}

#[cube(launch_unchecked)]
fn axpy_kernel<F: Float + CubeElement, N: Size>(
    x: &[Vector<F, N>],
    y: &mut [Vector<F, N>],
    alpha: InputScalar,
    n_vecs: u32,
) {
    let alpha = alpha.get::<F>();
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
    x: &[Vector<F, N>],
    y: &mut [Vector<F, N>],
    alpha: &[F],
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
    a: &[Vector<F, N>],
    b: &[Vector<F, N>],
    out: &mut [Vector<F, N>],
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
    x: &[Vector<F, N>],
    y: &[Vector<F, N>],
    out: &mut [F],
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

    let mut acc0 = Vector::<F, N>::new(F::new(0.0_f32));
    let mut acc1 = Vector::<F, N>::new(F::new(0.0_f32));
    let mut acc2 = Vector::<F, N>::new(F::new(0.0_f32));
    let mut acc3 = Vector::<F, N>::new(F::new(0.0_f32));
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

    let mut acc = F::new(0.0_f32);
    #[unroll]
    for k in 0..N::value() {
        acc += acc_vec.extract(k);
    }

    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out[CUBE_POS_X as usize] = total;
    }
}

#[cube(launch_unchecked)]
fn nrm2_stage1_kernel<F: Float, N: Size>(
    x: &[Vector<F, N>],
    out: &mut [F],
    n_vecs: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] take_sqrt: bool,
) {
    let dim = CUBE_DIM_X as usize;
    let dim2 = dim * 2;
    let dim3 = dim * 3;
    let chunk = dim * 4;
    let mut base = (CUBE_POS_X as usize) * chunk + (UNIT_POS_X as usize);
    let grid_step = (CUBE_COUNT_X as usize) * chunk;
    let limit = n_vecs as usize;

    let mut acc0 = Vector::<F, N>::new(F::new(0.0_f32));
    let mut acc1 = Vector::<F, N>::new(F::new(0.0_f32));
    let mut acc2 = Vector::<F, N>::new(F::new(0.0_f32));
    let mut acc3 = Vector::<F, N>::new(F::new(0.0_f32));
    while base + dim3 < limit {
        let v0 = x[base];
        let v1 = x[base + dim];
        let v2 = x[base + dim2];
        let v3 = x[base + dim3];
        acc0 += v0 * v0;
        acc1 += v1 * v1;
        acc2 += v2 * v2;
        acc3 += v3 * v3;
        base += grid_step;
    }
    if base < limit {
        let v0 = x[base];
        acc0 += v0 * v0;
        if base + dim < limit {
            let v1 = x[base + dim];
            acc1 += v1 * v1;
            if base + dim2 < limit {
                let v2 = x[base + dim2];
                acc2 += v2 * v2;
            }
        }
    }
    let acc_vec = (acc0 + acc1) + (acc2 + acc3);

    let mut acc = F::new(0.0_f32);
    #[unroll]
    for k in 0..N::value() {
        acc += acc_vec.extract(k);
    }

    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out[CUBE_POS_X as usize] = if comptime!(take_sqrt) {
            F::sqrt(total)
        } else {
            total
        };
    }
}

#[cube(launch_unchecked)]
fn reduce_sum_sqrt_final_kernel<F: Float>(
    input: &[F],
    out: &mut [F],
    n: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut acc = F::new(0.0_f32);
    while i < limit {
        acc += input[i];
        i += stride;
    }

    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out[0] = F::sqrt(total);
    }
}

#[cube(launch_unchecked)]
fn reduce_sum_stage_kernel<F: Float>(
    input: &[F],
    out: &mut [F],
    n: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut acc = F::new(0.0_f32);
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
    in_a: &[F],
    in_b: &[F],
    out_a: &mut [F],
    out_b: &mut [F],
    n: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut acc_a = F::new(0.0_f32);
    let mut acc_b = F::new(0.0_f32);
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
    x: &[Vector<F, N>],
    out: &mut [F],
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

    let mut best0 = Vector::<F, N>::new(F::new(0.0_f32));
    let mut best1 = Vector::<F, N>::new(F::new(0.0_f32));
    while base + dim3 < limit {
        let v0 = x[base];
        let v1 = x[base + dim];
        let v2 = x[base + dim2];
        let v3 = x[base + dim3];
        #[unroll]
        for k in 0..N::value() {
            best0.insert(
                k,
                F::max(
                    best0.extract(k),
                    F::max(F::abs(v0.extract(k)), F::abs(v2.extract(k))),
                ),
            );
            best1.insert(
                k,
                F::max(
                    best1.extract(k),
                    F::max(F::abs(v1.extract(k)), F::abs(v3.extract(k))),
                ),
            );
        }
        base += grid_step;
    }
    if base < limit {
        let v0 = x[base];
        #[unroll]
        for k in 0..N::value() {
            best0.insert(k, F::max(best0.extract(k), F::abs(v0.extract(k))));
        }
        if base + dim < limit {
            let v1 = x[base + dim];
            #[unroll]
            for k in 0..N::value() {
                best1.insert(k, F::max(best1.extract(k), F::abs(v1.extract(k))));
            }
            if base + dim2 < limit {
                let v2 = x[base + dim2];
                #[unroll]
                for k in 0..N::value() {
                    best0.insert(k, F::max(best0.extract(k), F::abs(v2.extract(k))));
                }
            }
        }
    }

    let mut best = F::new(0.0_f32);
    #[unroll]
    for k in 0..N::value() {
        best = F::max(best, F::max(best0.extract(k), best1.extract(k)));
    }

    let total = block_reduce_max::<F>(best, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out[CUBE_POS_X as usize] = total;
    }
}

#[cube(launch_unchecked)]
fn reduce_max_stage_kernel<F: Float>(
    input: &[F],
    out: &mut [F],
    n: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut best = F::new(0.0_f32);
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
    out_vals: &mut [F],
    out_idxs: &mut [u32],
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

        let mut svals = Shared::<[F]>::new_slice(num_warps);
        let mut sidxs = Shared::<[u32]>::new_slice(num_warps);
        if lane == 0 {
            svals[warp_id] = w_max;
            sidxs[warp_id] = w_idx;
        }
        sync_cube();

        if warp_id == 0 {
            let mut v = F::new(-1.0_f32);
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
        let mut svals = Shared::<[F]>::new_slice(block_size);
        let mut sidxs = Shared::<[u32]>::new_slice(block_size);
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
    x: &[Vector<F, N>],
    out_vals: &mut [F],
    out_idxs: &mut [u32],
    n_vecs: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let dim = CUBE_DIM_X as usize;
    let dim2 = dim * 2;
    let dim3 = dim * 3;
    let chunk = dim * 4;
    let mut base_i = (CUBE_POS_X as usize) * chunk + (UNIT_POS_X as usize);
    let grid_step = (CUBE_COUNT_X as usize) * chunk;
    let limit = n_vecs as usize;

    let mut best_val = F::new(-1.0_f32);
    let mut best_idx = 0xFFFF_FFFFu32;

    while base_i + dim3 < limit {
        let v0 = x[base_i];
        let v1 = x[base_i + dim];
        let v2 = x[base_i + dim2];
        let v3 = x[base_i + dim3];
        let mut m0 = F::abs(v0.extract(0usize));
        let mut m1 = F::abs(v1.extract(0usize));
        let mut m2 = F::abs(v2.extract(0usize));
        let mut m3 = F::abs(v3.extract(0usize));
        #[unroll]
        for k in 1..N::value() {
            m0 = F::max(m0, F::abs(v0.extract(k)));
            m1 = F::max(m1, F::abs(v1.extract(k)));
            m2 = F::max(m2, F::abs(v2.extract(k)));
            m3 = F::max(m3, F::abs(v3.extract(k)));
        }
        let m_all = F::max(F::max(m0, m1), F::max(m2, m3));
        // Because base_i advances monotonically in ascending index order, any equal value
        // encountered later has a strictly larger index and loses BLAS smallest-index ties.
        if m_all > best_val {
            if m0 > best_val {
                let base = (base_i * N::value()) as u32;
                #[unroll]
                for k in 0..N::value() {
                    let av = F::abs(v0.extract(k));
                    if av > best_val {
                        best_val = av;
                        best_idx = base + (k as u32);
                    }
                }
            }
            if m1 > best_val {
                let base = ((base_i + dim) * N::value()) as u32;
                #[unroll]
                for k in 0..N::value() {
                    let av = F::abs(v1.extract(k));
                    if av > best_val {
                        best_val = av;
                        best_idx = base + (k as u32);
                    }
                }
            }
            if m2 > best_val {
                let base = ((base_i + dim2) * N::value()) as u32;
                #[unroll]
                for k in 0..N::value() {
                    let av = F::abs(v2.extract(k));
                    if av > best_val {
                        best_val = av;
                        best_idx = base + (k as u32);
                    }
                }
            }
            if m3 > best_val {
                let base = ((base_i + dim3) * N::value()) as u32;
                #[unroll]
                for k in 0..N::value() {
                    let av = F::abs(v3.extract(k));
                    if av > best_val {
                        best_val = av;
                        best_idx = base + (k as u32);
                    }
                }
            }
        }
        base_i += grid_step;
    }
    if base_i < limit {
        let v0 = x[base_i];
        let base = (base_i * N::value()) as u32;
        #[unroll]
        for k in 0..N::value() {
            let av = F::abs(v0.extract(k));
            if av > best_val {
                best_val = av;
                best_idx = base + (k as u32);
            }
        }
        if base_i + dim < limit {
            let v1 = x[base_i + dim];
            let base1 = ((base_i + dim) * N::value()) as u32;
            #[unroll]
            for k in 0..N::value() {
                let av = F::abs(v1.extract(k));
                if av > best_val {
                    best_val = av;
                    best_idx = base1 + (k as u32);
                }
            }
            if base_i + dim2 < limit {
                let v2 = x[base_i + dim2];
                let base2 = ((base_i + dim2) * N::value()) as u32;
                #[unroll]
                for k in 0..N::value() {
                    let av = F::abs(v2.extract(k));
                    if av > best_val {
                        best_val = av;
                        best_idx = base2 + (k as u32);
                    }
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
    in_vals: &[F],
    in_idxs: &[u32],
    out_vals: &mut [F],
    out_idxs: &mut [u32],
    n: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;

    let mut best_val = F::new(-1.0_f32);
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
fn compute_alpha_kernel<F: Float>(rho: &[F], pap: &[F], alpha: &mut [F]) {
    if ABSOLUTE_POS == 0 {
        let r = rho[0];
        let d = pap[0];
        let zero = F::new(0.0_f32);
        if d == zero {
            alpha[0] = zero;
        } else {
            alpha[0] = r / d;
        }
    }
}

#[cube(launch_unchecked)]
fn compute_beta_kernel<F: Float>(rho_new: &[F], rho_old: &[F], beta: &mut [F]) {
    if ABSOLUTE_POS == 0 {
        let r_new = rho_new[0];
        let r_old = rho_old[0];
        let zero = F::new(0.0_f32);
        if r_old == zero {
            beta[0] = zero;
        } else {
            beta[0] = r_new / r_old;
        }
    }
}

#[cube(launch_unchecked)]
fn pcg_update_x_r_kernel<F: Float, N: Size>(
    alpha: &[F],
    p: &[Vector<F, N>],
    ap: &[Vector<F, N>],
    x: &mut [Vector<F, N>],
    r: &mut [Vector<F, N>],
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
    rho: &[F],
    pap: &[F],
    breakdown: &mut [u32],
    p: &[Vector<F, N>],
    ap: &[Vector<F, N>],
    x: &mut [Vector<F, N>],
    r: &mut [Vector<F, N>],
    n_vecs: u32,
) {
    let r0 = rho[0];
    let d0 = pap[0];
    let zero = F::new(0.0_f32);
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
    beta: &[F],
    z: &[Vector<F, N>],
    p: &mut [Vector<F, N>],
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
    rho_new: &[F],
    rho_old: &[F],
    z: &[Vector<F, N>],
    p: &mut [Vector<F, N>],
    n_vecs: u32,
) {
    let r_old = rho_old[0];
    let zero = F::new(0.0_f32);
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
    rho: &[F],
    pap: &[F],
    breakdown: &mut [u32],
    p: &[Vector<F, N>],
    ap: &[Vector<F, N>],
    inv_diag: &[Vector<F, N>],
    x: &mut [Vector<F, N>],
    r: &mut [Vector<F, N>],
    z: &mut [Vector<F, N>],
    out_rz: &mut [F],
    out_rr: &mut [F],
    n_vecs: u32,
    #[comptime] compute_rr: bool,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let r0 = rho[0];
    let d0 = pap[0];
    let zero = F::new(0.0_f32);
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

    let mut acc_rz = Vector::<F, N>::new(F::new(0.0_f32));
    let mut acc_rr = Vector::<F, N>::new(F::new(0.0_f32));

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

    let mut sum_rz = F::new(0.0_f32);
    #[unroll]
    for k in 0..N::value() {
        sum_rz += acc_rz.extract(k);
    }
    let block_rz = block_reduce_sum::<F>(sum_rz, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out_rz[CUBE_POS_X as usize] = block_rz;
    }

    if comptime!(compute_rr) {
        let mut sum_rr = F::new(0.0_f32);
        #[unroll]
        for k in 0..N::value() {
            sum_rr += acc_rr.extract(k);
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
    rho: &[F],
    pap: &[F],
    breakdown: &mut [u32],
    p: &[Vector<F, N>],
    ap: &[Vector<F, N>],
    x: &mut [Vector<F, N>],
    r: &mut [Vector<F, N>],
    z: &mut [Vector<F, N>],
    out_rr: &mut [F],
    n_vecs: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let r0 = rho[0];
    let d0 = pap[0];
    let zero = F::new(0.0_f32);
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

    let mut acc_rr = Vector::<F, N>::new(F::new(0.0_f32));
    while i < limit {
        let x_new = x[i] + a * p[i];
        let r_new = r[i] - a * ap[i];
        x[i] = x_new;
        r[i] = r_new;
        z[i] = r_new;
        acc_rr += r_new * r_new;
        i += stride;
    }

    let mut sum_rr = F::new(0.0_f32);
    #[unroll]
    for k in 0..N::value() {
        sum_rr += acc_rr.extract(k);
    }
    let block_rr = block_reduce_sum::<F>(sum_rr, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out_rr[CUBE_POS_X as usize] = block_rr;
    }
}

// ============================================================================
// Reusable reduction workspace (avoids allocations inside iterative solvers)
// ============================================================================

/// Pre-allocated device scratch buffers for allocation-free multi-stage GPU reductions.
///
/// Used with [`dot_into_with_scratch`] and internal fused Krylov/PCG kernels to eliminate
/// per-iteration GPU buffer allocations inside tight iterative solver loops (such as PCG,
/// GMRES, BiCGSTAB, and LSMR).
///
/// Internally holds ping-pong partial-sum buffers sized to the maximum number of workgroups
/// launched in stage 1 (up to 1024 blocks) and automatically grows if later passed a larger
/// vector.
pub struct DotScratch<F: Float> {
    pub(crate) buf_a: DeviceVec<F>,
    pub(crate) buf_b: DeviceVec<F>,
    pub(crate) rr_buf_a: DeviceVec<F>,
    pub(crate) rr_buf_b: DeviceVec<F>,
}

impl<F: Float + CubeElement> DotScratch<F> {
    /// Allocate reduction scratch buffers sized for vectors of length `n`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to allocate the device buffers.
    /// - `n`: Expected vector length. The workspace automatically resizes if subsequently
    ///   used with a longer vector.
    ///
    /// # Returns
    /// A newly allocated [`DotScratch`] workspace ready for repeated calls to
    /// [`dot_into_with_scratch`].
    pub fn new(client: &Client, n: usize) -> Self {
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
    pub(crate) fn ensure_capacity(&mut self, client: &Client, blocks: usize) {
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
pub(crate) fn finish_reduce_sum<F: Float + CubeElement>(
    client: &Client,
    mut cur_n: usize,
    out: &mut DeviceScalar<F>,
    scratch: &mut DotScratch<F>,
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
                reduce_sum_stage_kernel::launch_unchecked::<F>(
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
                reduce_sum_stage_kernel::launch_unchecked::<F>(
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
                reduce_sum_stage_kernel::launch_unchecked::<F>(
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
pub(crate) fn finish_reduce_sum_dual<F: Float + CubeElement>(
    client: &Client,
    mut cur_n: usize,
    out_a: &mut DeviceScalar<F>,
    out_b: &mut DeviceScalar<F>,
    scratch: &mut DotScratch<F>,
) {
    let block_size = REDUCE_BLOCK_SIZE as usize;
    let (use_plane, num_warps) = plane_reduce_params(client);
    let mut read_from_a = true;

    while cur_n > 1 {
        let next_blocks = reduce_blocks_scalar(cur_n);
        if next_blocks == 1 {
            let (src_a, src_b) = if read_from_a {
                (
                    scratch.buf_a.as_array_arg(),
                    scratch.rr_buf_a.as_array_arg(),
                )
            } else {
                (
                    scratch.buf_b.as_array_arg(),
                    scratch.rr_buf_b.as_array_arg(),
                )
            };
            unsafe {
                reduce_sum_dual_stage_kernel::launch_unchecked::<F>(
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
                reduce_sum_dual_stage_kernel::launch_unchecked::<F>(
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
                reduce_sum_dual_stage_kernel::launch_unchecked::<F>(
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

/// Scale a device vector in place by a host scalar: `x ← α x` (BLAS `SCAL`).
///
/// Launches a 128-bit vectorized grid-stride kernel (`4 × f32` or `2 × f64` per thread when
/// `x.len()` is aligned) with zero host synchronization. An empty vector is a no-op.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `alpha`: Host scalar multiplier `α`.
/// - `x`: Device vector overwritten in place with `α x`.
///
/// # Returns
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
/// This function is currently infallible for valid inputs and always returns `Ok(())`.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn scal<F: Float + CubeElement>(client: &Client, alpha: F, x: &mut DeviceVec<F>) -> Result<()> {
    crate::context::require_float_support::<F>(client, "scal")?;
    if x.is_empty() {
        return Ok(());
    }
    let vec_size = best_vector_size::<F>(x.len());
    let n_vecs = x.len() / vec_size;
    let (cube_count, cube_dim) = launch_config_stream_1d(n_vecs);
    unsafe {
        scal_kernel::launch_unchecked::<F>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            x.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            n_vecs as u32,
        );
    }
    Ok(())
}

/// Scale a device vector in place by a device-resident scalar: `x ← α x`.
///
/// Equivalent to [`scal`], except `α` is read directly from GPU memory so callers in
/// iterative solvers avoid a device-to-host synchronization stall.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `alpha`: Device-resident scalar `α` (length-1 GPU buffer).
/// - `x`: Device vector overwritten in place with `α x`.
///
/// # Returns
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
/// This function is currently infallible for valid inputs and always returns `Ok(())`.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn scal_device<F: Float + CubeElement>(
    client: &Client,
    alpha: &DeviceScalar<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "scal_device")?;
    if x.is_empty() {
        return Ok(());
    }
    let vec_size = best_vector_size::<F>(x.len());
    let n_vecs = x.len() / vec_size;
    let (cube_count, cube_dim) = launch_config_stream_1d(n_vecs);
    unsafe {
        scal_device_kernel::launch_unchecked::<F>(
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

/// Scaled vector addition with a host scalar: `y ← α x + y` (BLAS `AXPY`).
///
/// Uses a 4x contiguous-chunk unrolled, 128-bit vectorized streaming kernel to saturate GPU
/// memory bandwidth with zero host synchronization. Empty vectors are a no-op.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `alpha`: Host scalar multiplier `α`.
/// - `x`: Read-only input device vector of length `n`.
/// - `y`: Input/output device vector of length `n`, updated in place to `α x + y`.
///
/// # Returns
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != y.len()`.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn axpy<F: Float + CubeElement>(
    client: &Client,
    alpha: F,
    x: &DeviceVec<F>,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "axpy")?;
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
        axpy_kernel::launch_unchecked::<F>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            x.as_array_arg(),
            y.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            n_vecs as u32,
        );
    }
    Ok(())
}

/// Scaled vector addition with a device-resident scalar: `y ← α x + y`.
///
/// Equivalent to [`axpy`], reading `α` directly from a GPU-resident [`DeviceScalar`] to avoid
/// host synchronization inside Krylov and optimization loops.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `alpha`: Device-resident scalar multiplier `α`.
/// - `x`: Read-only input device vector of length `n`.
/// - `y`: Input/output device vector of length `n`, updated in place to `α x + y`.
///
/// # Returns
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != y.len()`.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn axpy_device<F: Float + CubeElement>(
    client: &Client,
    alpha: &DeviceScalar<F>,
    x: &DeviceVec<F>,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "axpy_device")?;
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
        axpy_device_kernel::launch_unchecked::<F>(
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

/// Elementwise (Hadamard) vector product: `out[i] ← a[i] · b[i]`.
///
/// Commonly used for applying diagonal (Jacobi) preconditioners and column/row scalings.
/// Uses a 4x unrolled 128-bit vectorized streaming kernel. Empty vectors are a no-op.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `a`: First input device vector of length `n`.
/// - `b`: Second input device vector of length `n`.
/// - `out`: Output device vector of length `n` overwritten with `a ⊙ b`.
///
/// # Returns
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a.len() != b.len()` or `a.len() != out.len()`.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
///   University Press.
pub fn hadamard_mul<F: Float + CubeElement>(
    client: &Client,
    a: &DeviceVec<F>,
    b: &DeviceVec<F>,
    out: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "hadamard_mul")?;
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
        hadamard_mul_kernel::launch_unchecked::<F>(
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

/// Compute the inner product `out ← xᵀ y` into a pre-allocated [`DeviceScalar`] using
/// reusable [`DotScratch`] buffers (BLAS `DOT`, zero allocations and zero host sync).
///
/// Executes a 4x unrolled 128-bit vectorized stage-1 reduction (using hardware warp/plane
/// `plane_sum` where available or a shared-memory binary tree fallback), followed by a single
/// stage-2 workgroup reduction when `x` spans multiple workgroups. For empty vectors, writes `0`.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the reduction kernels are enqueued.
/// - `x`: First input device vector of length `n`.
/// - `y`: Second input device vector of length `n`.
/// - `out`: Pre-allocated [`DeviceScalar`] overwritten with `xᵀ y`.
/// - `scratch`: Reusable [`DotScratch`] workspace holding intermediate partial sums.
///
/// # Returns
/// `Ok(())` once the reduction kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != y.len()`.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
///   University Press.
pub fn dot_into_with_scratch<F: Float + CubeElement>(
    client: &Client,
    x: &DeviceVec<F>,
    y: &DeviceVec<F>,
    out: &mut DeviceScalar<F>,
    scratch: &mut DotScratch<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "dot_into_with_scratch")?;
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
            dot_stage1_kernel::launch_unchecked::<F>(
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
        dot_stage1_kernel::launch_unchecked::<F>(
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

/// Compute the inner product `out ← xᵀ y` into an existing [`DeviceScalar`] (BLAS `DOT`).
///
/// Allocates a temporary [`DotScratch`] workspace and delegates to [`dot_into_with_scratch`].
/// For repeated calls inside iterative solver loops, prefer [`dot_into_with_scratch`] with a
/// persistent [`DotScratch`].
///
/// # Parameters
/// - `client`: CubeCL compute client on which the reduction kernels are enqueued.
/// - `x`: First input device vector of length `n`.
/// - `y`: Second input device vector of length `n`.
/// - `out`: Pre-allocated [`DeviceScalar`] overwritten with `xᵀ y`.
///
/// # Returns
/// `Ok(())` once the reduction kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != y.len()`.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn dot_into<F: Float + CubeElement>(
    client: &Client,
    x: &DeviceVec<F>,
    y: &DeviceVec<F>,
    out: &mut DeviceScalar<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "dot_into")?;
    let mut scratch = DotScratch::new(client, x.len());
    dot_into_with_scratch(client, x, y, out, &mut scratch)
}

/// Compute the inner product `xᵀ y`, returning a newly allocated GPU-resident [`DeviceScalar`]
/// (BLAS `DOT`).
///
/// Runs entirely on the device with zero host synchronization; call `DeviceScalar::to_host`
/// on the returned handle if a host-side value is required.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the reduction kernels are enqueued.
/// - `x`: First input device vector of length `n`.
/// - `y`: Second input device vector of length `n`.
///
/// # Returns
/// A GPU-resident [`DeviceScalar`] containing `xᵀ y` (`0` when `x` and `y` are empty).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != y.len()`.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn dot<F: Float + CubeElement>(
    client: &Client,
    x: &DeviceVec<F>,
    y: &DeviceVec<F>,
) -> Result<DeviceScalar<F>> {
    crate::context::require_float_support::<F>(client, "dot")?;
    let mut out = DeviceScalar::uninit(client);
    dot_into(client, x, y, &mut out)?;
    Ok(out)
}

/// Helper running multi-stage `(max_abs, argmax)` reduction into device buffers of length 1.
fn iamax_reduce_device<F: Float + CubeElement>(
    client: &Client,
    x: &DeviceVec<F>,
    out_val: &mut DeviceScalar<F>,
    out_idx: &Handle,
) {
    let n = x.len();
    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let blocks1 = reduce_blocks_vecs(n_vecs);
    let block_size = REDUCE_BLOCK_SIZE as usize;
    let (use_plane, num_warps) = plane_reduce_params(client);

    let out_idx_arg = || unsafe { BufferArg::from_raw_parts(out_idx.clone(), 1) };

    if blocks1 == 1 {
        unsafe {
            iamax_stage1_kernel::launch_unchecked::<F>(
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

    let mut vals_a = DeviceVec::<F>::uninit(client, blocks1 as usize);
    let mut idxs_a = client.empty((blocks1 as usize) * size_of::<u32>());
    let mut idxs_a_len = blocks1 as usize;

    unsafe {
        iamax_stage1_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks1, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            vec_size,
            x.as_array_arg(),
            vals_a.as_array_arg(),
            BufferArg::from_raw_parts(idxs_a.clone(), idxs_a_len),
            n_vecs as u32,
            block_size,
            use_plane,
            num_warps,
        );
    }

    let mut cur_n = blocks1 as usize;
    let mut vals_b: Option<DeviceVec<F>> = None;
    let mut idxs_b: Option<(Handle, usize)> = None;
    let mut read_from_a = true;

    while cur_n > 1 {
        let next_blocks = reduce_blocks_scalar(cur_n);
        if next_blocks == 1 {
            let (src_vals, src_idxs) = if read_from_a {
                (vals_a.as_array_arg(), unsafe {
                    BufferArg::from_raw_parts(idxs_a.clone(), idxs_a_len)
                })
            } else {
                let vb = vals_b.as_ref().expect("vals_b initialized");
                let (ib, ib_len) = idxs_b.as_ref().expect("idxs_b initialized");
                (vb.as_array_arg(), unsafe {
                    BufferArg::from_raw_parts(ib.clone(), *ib_len)
                })
            };
            unsafe {
                iamax_stage2_kernel::launch_unchecked::<F>(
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
                iamax_stage2_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(next_blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    vals_a.as_array_arg(),
                    BufferArg::from_raw_parts(idxs_a.clone(), idxs_a_len),
                    vb.as_array_arg(),
                    BufferArg::from_raw_parts(ib.clone(), *ib_len),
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
                iamax_stage2_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(next_blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    vb.as_array_arg(),
                    BufferArg::from_raw_parts(ib.clone(), *ib_len),
                    vals_a.as_array_arg(),
                    BufferArg::from_raw_parts(idxs_a.clone(), idxs_a_len),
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

/// Compute the infinity norm `out ← ‖x‖∞ = max_i |x_i|` into an existing [`DeviceScalar`]
/// without host synchronization.
///
/// Uses a 4x unrolled 128-bit vectorized stage-1 max-abs reduction followed by a multi-stage
/// tree reduction (plane-accelerated on CUDA/Vulkan or shared-memory tree fallback on WGSL).
/// Writes `0` when `x` is empty.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the reduction kernels are enqueued.
/// - `x`: Input device vector of length `n`.
/// - `out`: Pre-allocated [`DeviceScalar`] overwritten with `max_i |x_i|`.
///
/// # Returns
/// `Ok(())` once the reduction kernels are enqueued.
///
/// # Errors
/// This function is currently infallible for valid inputs and always returns `Ok(())`.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
///   University Press.
pub fn inf_norm_into<F: Float + CubeElement>(
    client: &Client,
    x: &DeviceVec<F>,
    out: &mut DeviceScalar<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "inf_norm_into")?;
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
            inf_norm_stage1_kernel::launch_unchecked::<F>(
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

    let mut buf_a = DeviceVec::<F>::uninit(client, blocks1 as usize);
    unsafe {
        inf_norm_stage1_kernel::launch_unchecked::<F>(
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
    let mut buf_b: Option<DeviceVec<F>> = None;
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
                reduce_max_stage_kernel::launch_unchecked::<F>(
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
                reduce_max_stage_kernel::launch_unchecked::<F>(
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
                reduce_max_stage_kernel::launch_unchecked::<F>(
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

/// Compute the infinity norm `‖x‖∞ = max_i |x_i|`, returning a newly allocated GPU-resident
/// [`DeviceScalar`].
///
/// Delegates to [`inf_norm_into`] with zero host synchronization. Returns `0` for empty vectors.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the reduction kernels are enqueued.
/// - `x`: Input device vector of length `n`.
///
/// # Returns
/// A GPU-resident [`DeviceScalar`] holding `max_i |x_i|`.
///
/// # Errors
/// This function is currently infallible for valid inputs and always returns `Ok(_)`.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
///   University Press.
pub fn inf_norm<F: Float + CubeElement>(
    client: &Client,
    x: &DeviceVec<F>,
) -> Result<DeviceScalar<F>> {
    crate::context::require_float_support::<F>(client, "inf_norm")?;
    let mut out = DeviceScalar::uninit(client);
    inf_norm_into(client, x, &mut out)?;
    Ok(out)
}

/// Find the 0-based index and magnitude `(argmax_i |x_i|, max_i |x_i|)` via multi-stage GPU
/// reduction (BLAS `IAMAX`).
///
/// Ties are broken deterministically in favor of the smallest index, matching standard BLAS
/// `IAMAX` semantics. Synchronizes with the GPU to return the winning index and value on the
/// host.
///
/// # Parameters
/// - `client`: CubeCL compute client used to launch the reduction and read back the result.
/// - `x`: Non-empty input device vector of length `n`.
///
/// # Returns
/// A tuple `(index, max_abs)` where `index` is the 0-based smallest index attaining
/// `max_abs = |x[index]|`.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `x` is empty.
/// - [`LibreSparseError::DeviceError`] if reading the winning index or value from the device fails.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn iamax<F: Float + CubeElement>(client: &Client, x: &DeviceVec<F>) -> Result<(usize, F)> {
    crate::context::require_float_support::<F>(client, "iamax")?;
    if x.is_empty() {
        return Err(LibreSparseError::EmptyInput("iamax"));
    }
    let mut val_scalar = DeviceScalar::uninit(client);
    let idx_handle = client.empty(size_of::<u32>());
    iamax_reduce_device(client, x, &mut val_scalar, &idx_handle);

    let bufs = client
        .read(vec![val_scalar.handle().clone(), idx_handle])
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let max_val = *F::from_bytes(&bufs[0])
        .first()
        .ok_or_else(|| LibreSparseError::DeviceError("short iamax value read".to_string()))?;
    let idx = *u32::from_bytes(&bufs[1])
        .first()
        .ok_or_else(|| LibreSparseError::DeviceError("short iamax index read".to_string()))?;

    Ok((idx as usize, max_val))
}

// ============================================================================
// Public & internal fused PCG kernels
// ============================================================================

/// Compute the PCG step length `α ← ρ / (pᵀ A p)` on the device without host synchronization.
///
/// Runs a single-thread device kernel so iterative Conjugate Gradient loops can keep scalar
/// ratios entirely on GPU. If `pap == 0`, writes `α = 0` so already-converged iterates are
/// preserved without producing `NaN`.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `rho`: Device-resident numerator `ρ = rᵀ z`.
/// - `pap`: Device-resident denominator `pᵀ A p`.
/// - `alpha`: Output [`DeviceScalar`] overwritten with `ρ / pap` (or `0` if `pap == 0`).
///
/// # References
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §11.5.
pub fn compute_alpha<F: Float + CubeElement>(
    client: &Client,
    rho: &DeviceScalar<F>,
    pap: &DeviceScalar<F>,
    alpha: &mut DeviceScalar<F>,
) {
    assert!(
        crate::context::client_supports_float::<F>(client),
        "compute_alpha: f64 is not supported by the active GPU device (missing hardware shaderFloat64)"
    );
    unsafe {
        compute_alpha_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            rho.as_array_arg(),
            pap.as_array_arg(),
            alpha.as_array_arg(),
        );
    }
}

/// Compute the PCG direction momentum `β ← ρ_new / ρ_old` on the device without host
/// synchronization.
///
/// If `rho_old == 0`, writes `β = 0` to avoid division by zero on exact convergence.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `rho_new`: Device-resident new preconditioned residual inner product `r_{k+1}ᵀ z_{k+1}`.
/// - `rho_old`: Device-resident previous inner product `r_kᵀ z_k`.
/// - `beta`: Output [`DeviceScalar`] overwritten with `ρ_new / ρ_old` (or `0` if `ρ_old == 0`).
///
/// # References
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §11.5.
pub fn compute_beta<F: Float + CubeElement>(
    client: &Client,
    rho_new: &DeviceScalar<F>,
    rho_old: &DeviceScalar<F>,
    beta: &mut DeviceScalar<F>,
) {
    assert!(
        crate::context::client_supports_float::<F>(client),
        "compute_beta: f64 is not supported by the active GPU device (missing hardware shaderFloat64)"
    );
    unsafe {
        compute_beta_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            rho_new.as_array_arg(),
            rho_old.as_array_arg(),
            beta.as_array_arg(),
        );
    }
}

/// Fused PCG iterate and residual update using a device-resident step length `α`:
/// `x ← x + α p` and `r ← r - α A p`.
///
/// Combines both vector updates into a single 128-bit vectorized kernel launch, halving
/// launch overhead and sharing the load of `α` across both streams. Empty vectors are a no-op.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `alpha`: Device-resident step length `α`.
/// - `p`: Search-direction vector of length `n`.
/// - `ap`: Matrix-vector product `A p` of length `n`.
/// - `x`: Solution iterate vector of length `n`, updated in place to `x + α p`.
/// - `r`: Residual vector of length `n`, updated in place to `r - α (A p)`.
///
/// # Returns
/// `Ok(())` once the fused kernel is enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `p`, `ap`, `x`, and `r` do not all have the
///   same length.
///
/// # References
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
pub fn pcg_update_x_r<F: Float + CubeElement>(
    client: &Client,
    alpha: &DeviceScalar<F>,
    p: &DeviceVec<F>,
    ap: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    r: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "pcg_update_x_r")?;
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
        pcg_update_x_r_kernel::launch_unchecked::<F>(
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
pub(crate) fn pcg_update_x_r_from_scalars<F: Float + CubeElement>(
    client: &Client,
    rho: &DeviceScalar<F>,
    pap: &DeviceScalar<F>,
    breakdown: &Handle,
    p: &DeviceVec<F>,
    ap: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    r: &mut DeviceVec<F>,
) -> Result<()> {
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    unsafe {
        pcg_update_x_r_from_scalars_kernel::launch_unchecked::<F>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            rho.as_array_arg(),
            pap.as_array_arg(),
            BufferArg::from_raw_parts(breakdown.clone(), 1),
            p.as_array_arg(),
            ap.as_array_arg(),
            x.as_array_arg(),
            r.as_array_arg(),
            n_vecs as u32,
        );
    }
    Ok(())
}

/// Fused PCG search-direction update using a device-resident momentum `β`: `p ← z + β p`.
///
/// Executes in a single 128-bit vectorized pass without host synchronization. Empty vectors
/// are a no-op.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `beta`: Device-resident scalar momentum `β`.
/// - `z`: Preconditioned residual vector of length `n`.
/// - `p`: Search-direction vector of length `n`, overwritten in place with `z + β p`.
///
/// # Returns
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `z.len() != p.len()`.
///
/// # References
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
pub fn pcg_update_p<F: Float + CubeElement>(
    client: &Client,
    beta: &DeviceScalar<F>,
    z: &DeviceVec<F>,
    p: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "pcg_update_p")?;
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
        pcg_update_p_kernel::launch_unchecked::<F>(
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
pub(crate) fn pcg_update_p_from_rho<F: Float + CubeElement>(
    client: &Client,
    rho_new: &DeviceScalar<F>,
    rho_old: &DeviceScalar<F>,
    z: &DeviceVec<F>,
    p: &mut DeviceVec<F>,
) -> Result<()> {
    let n = p.len();
    if n == 0 {
        return Ok(());
    }
    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    unsafe {
        pcg_update_p_from_rho_kernel::launch_unchecked::<F>(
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
pub(crate) fn pcg_update_x_r_jacobi_dot<F: Float + CubeElement>(
    client: &Client,
    rho: &DeviceScalar<F>,
    pap: &DeviceScalar<F>,
    breakdown: &Handle,
    p: &DeviceVec<F>,
    ap: &DeviceVec<F>,
    inv_diag: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    r: &mut DeviceVec<F>,
    z: &mut DeviceVec<F>,
    rho_new: &mut DeviceScalar<F>,
    rr_out: Option<&mut DeviceScalar<F>>,
    scratch: &mut DotScratch<F>,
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
            pcg_update_x_r_jacobi_dot_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vec_size,
                rho.as_array_arg(),
                pap.as_array_arg(),
                BufferArg::from_raw_parts(breakdown.clone(), 1),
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
        pcg_update_x_r_jacobi_dot_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks1, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            vec_size,
            rho.as_array_arg(),
            pap.as_array_arg(),
            BufferArg::from_raw_parts(breakdown.clone(), 1),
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
pub(crate) fn pcg_update_x_r_identity_dot<F: Float + CubeElement>(
    client: &Client,
    rho: &DeviceScalar<F>,
    pap: &DeviceScalar<F>,
    breakdown: &Handle,
    p: &DeviceVec<F>,
    ap: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    r: &mut DeviceVec<F>,
    z: &mut DeviceVec<F>,
    rho_new: &mut DeviceScalar<F>,
    rr_out: Option<&mut DeviceScalar<F>>,
    scratch: &mut DotScratch<F>,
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
            pcg_update_x_r_identity_dot_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vec_size,
                rho.as_array_arg(),
                pap.as_array_arg(),
                BufferArg::from_raw_parts(breakdown.clone(), 1),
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
            pcg_update_x_r_identity_dot_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(blocks1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vec_size,
                rho.as_array_arg(),
                pap.as_array_arg(),
                BufferArg::from_raw_parts(breakdown.clone(), 1),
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
    x: &[Vector<F, N>],
    y: &mut [Vector<F, N>],
    alpha: InputScalar,
    beta: InputScalar,
    n_vecs: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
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
fn cast_vec_kernel<Src: Float, Dst: Float>(src: &[Src], dst: &mut [Dst], n_u32: u32) {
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
    d: &[Vector<F, N>],
    x: &[Vector<F, N>],
    y: &mut [Vector<F, N>],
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

/// General scaled vector combination: `y ← α x + β y` (BLAS-like `AXPBY`).
///
/// Follows BLAS `β == 0` overwrite semantics: when `beta == 0`, `y` is overwritten with `α x`
/// without reading the existing contents of `y` (so uninitialized or `NaN` entries in `y` are
/// safely discarded). Launches a 128-bit vectorized grid-stride kernel. Empty vectors are a
/// no-op.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `alpha`: Scalar multiplier `α` applied to `x`.
/// - `x`: Read-only input device vector of length `n`.
/// - `beta`: Scalar multiplier `β` applied to `y`. When `0`, `y` is not read.
/// - `y`: Input/output device vector of length `n`, updated in place to `α x + β y`.
///
/// # Returns
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != y.len()`.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn axpby<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: F,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "axpby")?;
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
        axpby_kernel::launch_unchecked::<F>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            x.as_array_arg(),
            y.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            n_vecs as u32,
            beta_is_zero,
        );
    }
    Ok(())
}

/// Compute the Euclidean 2-norm `out ← ‖x‖₂ = √(xᵀ x)` into a device-resident [`DeviceScalar`]
/// (BLAS `NRM2`, zero host synchronization).
///
/// Computes `xᵀ x` via [`dot_into`] and applies an in-place single-thread device square root.
/// Writes `0` when `x` is empty.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the reduction and square-root kernels are enqueued.
/// - `x`: Input device vector of length `n`.
/// - `out`: Pre-allocated [`DeviceScalar`] overwritten with `‖x‖₂`.
///
/// # Returns
/// `Ok(())` once the kernels are enqueued.
///
/// # Errors
/// This function is currently infallible for valid inputs and always returns `Ok(())`.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn nrm2_into<F: Float + CubeElement>(
    client: &Client,
    x: &DeviceVec<F>,
    out: &mut DeviceScalar<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "nrm2_into")?;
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
            nrm2_stage1_kernel::launch_unchecked::<F>(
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
                true,
            );
        }
        return Ok(());
    }

    let buf_a = DeviceVec::<F>::uninit(client, blocks1 as usize);
    unsafe {
        nrm2_stage1_kernel::launch_unchecked::<F>(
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
            false,
        );
        reduce_sum_sqrt_final_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            buf_a.as_array_arg(),
            out.as_array_arg(),
            blocks1,
            block_size,
            use_plane,
            num_warps,
        );
    }
    Ok(())
}

/// Compute the Euclidean 2-norm `‖x‖₂ = √(xᵀ x)` and return it on the host (BLAS `NRM2`).
///
/// Evaluates `‖x‖₂` on the GPU via [`nrm2_into`] and reads the resulting scalar back to the host.
/// Returns `0` for an empty vector without launching a kernel.
///
/// # Parameters
/// - `client`: CubeCL compute client used to run the reduction and read back the scalar.
/// - `x`: Input device vector of length `n`.
///
/// # Returns
/// The host scalar `‖x‖₂`.
///
/// # Errors
/// - [`LibreSparseError::DeviceError`] if reading the reduced norm from the device fails.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn nrm2<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &DeviceVec<F>,
) -> Result<F> {
    crate::context::require_float_support::<F>(client, "nrm2")?;
    if x.is_empty() {
        return Ok(<F as num_traits::Zero>::zero());
    }
    let mut out = DeviceScalar::uninit(client);
    nrm2_into(client, x, &mut out)?;
    out.to_host(client)
}

/// Cast a device vector elementwise from precision `Src` to `Dst` (e.g., `f64 → f32` or
/// `f32 → f64`) into a pre-allocated destination buffer `dst`.
///
/// Used extensively by mixed-precision iterative refinement (`crate::refinement`) to convert
/// residuals and correction vectors on GPU without host round-trips. Empty vectors are a no-op.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the cast kernel is enqueued.
/// - `src`: Source device vector of element type `Src` and length `n`.
/// - `dst`: Destination device vector of element type `Dst` and length `n`, overwritten with
///   cast elements of `src`.
///
/// # Returns
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `src.len() != dst.len()`.
///
/// # References
/// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM.
pub fn cast_vec_into<Src: Float + CubeElement, Dst: Float + CubeElement>(
    client: &Client,
    src: &DeviceVec<Src>,
    dst: &mut DeviceVec<Dst>,
) -> Result<()> {
    crate::context::require_float_support::<Src>(client, "cast_vec_into")?;
    crate::context::require_float_support::<Dst>(client, "cast_vec_into")?;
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
        cast_vec_kernel::launch_unchecked::<Src, Dst>(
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

/// Allocate and return a device vector cast elementwise from precision `Src` to `Dst`
/// (e.g., `f64 ↔ f32`).
///
/// Convenience wrapper around [`cast_vec_into`] that allocates a fresh `DeviceVec<R, Dst>` of
/// length `src.len()`.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate the output buffer and run the cast kernel.
/// - `src`: Source device vector of element type `Src`.
///
/// # Returns
/// A newly allocated `DeviceVec<R, Dst>` containing the elementwise-cast entries of `src`.
///
/// # References
/// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM.
pub fn cast_vec<Src: Float + CubeElement, Dst: Float + CubeElement>(
    client: &Client,
    src: &DeviceVec<Src>,
) -> DeviceVec<Dst> {
    let mut dst = DeviceVec::<Dst>::uninit(client, src.len());
    let _ = cast_vec_into(client, src, &mut dst);
    dst
}

/// Add a squared diagonal damping contribution in place: `y[i] ← y[i] + d[i]² · x[i]`.
///
/// Computes `y ← y + diag(d)² x` in a single 128-bit vectorized pass without materializing a
/// temporary squared vector. Commonly used in Levenberg-Marquardt and Tikhonov-damped normal
/// equation operators `(Jᵀ J + Dᵀ D) x`. Empty vectors are a no-op.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `d`: Diagonal damping vector of length `n` (whose entries are squared elementwise).
/// - `x`: Input vector of length `n`.
/// - `y`: Accumulator vector of length `n`, updated in place to `y + (d ⊙ d) ⊙ x`.
///
/// # Returns
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `d`, `x`, and `y` do not all have the same
///   length.
///
/// # References
/// - Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.), §10.3
///   (Levenberg-Marquardt method). Springer.
pub fn add_diag_sq_mul<F: Float + CubeElement>(
    client: &Client,
    d: &DeviceVec<F>,
    x: &DeviceVec<F>,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "add_diag_sq_mul")?;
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
        add_diag_sq_mul_kernel::launch_unchecked::<F>(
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
