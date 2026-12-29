//! GPU tridiagonal (`gtsv2`) and pentadiagonal (`gpsv`) banded direct linear solvers.
//!
//! Portable drop-in replacements for NVIDIA `cuSPARSE` banded direct solvers across CUDA,
//! Vulkan (`wgpu-spirv`), and WebGPU/WGSL (`wgpu`), targeting ADI PDE sweeps, spline
//! interpolation, 4th-order finite-difference / biharmonic stencils, and compact Padé schemes:
//!
//! - **Real Tridiagonal Solvers**:
//!   - [`gtsv2_nopivot`], [`gtsv2_nopivot_strided_batch`]: multi-regime no-pivot solver combining
//!     shared-memory Parallel Cyclic Reduction (PCR, `m <= 256`), single-CTA Wang-style two-sided
//!     register Thomas + SMEM PCR (`257 <= m <= 1024`), coalesced `16 × 16` SMEM-tiled batched
//!     Thomas (`m > 1024`, `batch_count >= 64`), and recursive boundary-only separator
//!     partitioning (`m > 1024`, `batch_count < 64`).
//!   - [`gtsv2`], [`gtsv2_strided_batch`]: partial-pivoted tridiagonal solver combining
//!     asynchronous multi-level separator-partitioned partial pivoting (for large single or
//!     small-batch systems) with per-system partial-pivoted Gaussian elimination storing 3 upper
//!     diagonals `(u₀, u₁, u₂)`. Numerically stable even for indefinite or zero-diagonal systems.
//! - **Complex Tridiagonal Solvers** (split-SoA [`ComplexDeviceVec`]):
//!   - [`zgtsv2_nopivot`], [`zgtsv2_nopivot_strided_batch`]: complex batched Thomas algorithm
//!     without pivoting.
//!   - [`zgtsv2`], [`zgtsv2_strided_batch`]: complex batched partial-pivoted elimination
//!     comparing squared magnitudes `|b|² >= |a|²`.
//! - **Real & Complex Batched Pentadiagonal Solvers**:
//!   - [`gpsv_strided_batch`]: coalesced `16 × 16` SMEM-tiled batched Doolittle/Crout
//!     5-diagonal LU solver without pivoting.
//!   - [`zgpsv_strided_batch`]: complex split-SoA 5-diagonal Doolittle/Crout LU solver packed to
//!     stay within WebGPU/WGSL storage-buffer limits (`<= 4` storage buffers per kernel).
//!
//! # Storage Layout & Boundary Conventions
//!
//! For strided-batched routines solving `batch_count` independent `m × m` systems, system `k`
//! (`0 <= k < batch_count`) occupies entries `k * batch_stride .. k * batch_stride + m` of each
//! diagonal vector and the in-place right-hand side / solution vector `x`. Out-of-band boundary
//! slots (`dl[0]` and `du[m - 1]` for tridiagonal; additionally `ds[0..2]` and `dw[m - 2..m]`
//! for pentadiagonal) are ignored and never need to be zeroed by the caller.
//!
//! # References
//!
//! - R. W. Hockney (1965), *A Fast Direct Solution of Poisson's Equation Using Fourier Analysis*,
//!   J. ACM 12(1), 95–113 (Cyclic Reduction).
//! - R. W. Hockney & C. R. Jesshope (1981), *Parallel Computers: Architecture, Programming and
//!   Algorithms*, Adam Hilger (Parallel Cyclic Reduction).
//! - H. H. Wang (1981), *A Parallel Method for Tridiagonal Equations*, ACM Trans. Math. Softw.
//!   7(2), 170–183 (partitioned two-sided elimination / separator method).
//! - Y. Zhang, J. Cohen & J. D. Owens (2010), *Fast Tridiagonal Solvers on the GPU*, Proc. 15th
//!   ACM SIGPLAN Symp. on Principles and Practice of Parallel Programming (PPoPP '10), 127–136.
//! - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations*, 4th ed., Johns Hopkins
//!   University Press, §4.3 (Banded Systems and Tridiagonal/Pentadiagonal LU Factorization).

use cubecl::prelude::*;

use crate::complex::ComplexDeviceVec;
use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceVec, WORKGROUP_SIZE};

const MAX_GRID_X: usize = 32_768;
/// Systems of length `<= PCR_SMEM_MAX_N` execute 100% inside shared memory (1 CTA per system).
const PCR_SMEM_MAX_N: usize = 256;
/// Systems of length `257..=1024` execute in 1 zero-allocation CTA per system via 2-sided Thomas + SMEM PCR.
const WANG_CTA_MAX_N: usize = 1024;
/// Separator partitioning stride for large no-pivot systems (`<= 33` interior rows per thread).
const NOPIV_SEP_STEP: usize = 33;
/// Fine separator stride for large `f64` pivoted systems (`<= 8` interior slots/thread, halves
/// serial FP64 divisions while keeping 2 recursion levels via coarse Level 1).
const PIV_SEP_STEP_FINE: usize = 9;
const PIV_SEP_SLOTS_FINE: usize = PIV_SEP_STEP_FINE - 1;
/// Coarse separator stride for `f32` and medium `f64` pivoted systems (`<= 15` interior slots/thread).
const PIV_SEP_STEP_COARSE: usize = 16;
const PIV_SEP_SLOTS_COARSE: usize = PIV_SEP_STEP_COARSE - 1;
/// Base-case threshold for single-thread SMEM pivoted tridiagonal solve.
const PIV_SMEM_MAX_N: usize = 32;
/// Base-case threshold for single-CTA 32-thread Wang-style parallel SMEM pivoted solve (`<= 512`).
const PIV_CTA_THREADS: usize = 32;
const PIV_CTA_MAX_N: usize = 512;
const PIV_CTA_SLOTS: usize = (PIV_CTA_MAX_N / PIV_CTA_THREADS) - 1;
/// Single-warp CTA size for SMEM-resident separator elimination & back-substitution.
const SEP_CTA_SIZE: usize = 32;
/// Two-warp CTA size for SMEM-resident pivoted back-substitution when SMEM <= 16 KB.
const SEP_CTA_SIZE_WIDE: usize = 64;
const BAND_B_TILE: usize = 16;
const BAND_T_TILE: usize = 16;
const BAND_T_STRIDE: usize = BAND_T_TILE + 1;

#[inline]
fn grid_2d_for_blocks(num_blocks: usize) -> CubeCount {
    let gx = num_blocks.clamp(1, MAX_GRID_X);
    let gy = num_blocks.div_ceil(gx).max(1);
    CubeCount::Static(gx as u32, gy as u32, 1)
}

#[inline]
fn grid_2d_for_threads(total: usize, wg: u32) -> (CubeCount, CubeDim) {
    let blocks = total.div_ceil(wg as usize).max(1);
    (grid_2d_for_blocks(blocks), CubeDim::new_1d(wg))
}

#[allow(clippy::too_many_arguments)]
fn validate_tridiag_dims(
    context: &'static str,
    m: usize,
    batch_count: usize,
    stride: usize,
    dl_len: usize,
    d_len: usize,
    du_len: usize,
    x_len: usize,
) -> Result<()> {
    if m == 0 || batch_count == 0 {
        return Ok(());
    }
    if stride < m {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: m,
            actual: stride,
        });
    }
    let required = (batch_count - 1) * stride + m;
    for actual in [dl_len, d_len, du_len, x_len] {
        if actual < required {
            return Err(LibreSparseError::DimensionMismatch {
                context,
                expected: required,
                actual,
            });
        }
    }
    Ok(())
}

// ============================================================================
// 1. Real Tridiagonal Solvers (PCR + Batched Thomas + Partial-Pivoted Thomas)
// ============================================================================

/// Shared-memory Parallel Cyclic Reduction (PCR) for `m <= 256` (1 CTA per batch system,
/// 256 threads/CTA, 4 * 256 SMEM elements = 4 KB `f32` / 8 KB `f64`).
/// Storage buffers: 4 (`dl`, `d`, `du`, `x`).
#[cube(launch_unchecked)]
fn gtsv2_pcr_smem_kernel<F: Float + CubeElement>(
    dl: &[F],
    d: &[F],
    du: &[F],
    x: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= batch_count as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let n = m as usize;
    let base = bidx * (stride as usize);

    let mut sa = Shared::<[F]>::new_slice(PCR_SMEM_MAX_N);
    let mut sb = Shared::<[F]>::new_slice(PCR_SMEM_MAX_N);
    let mut sc = Shared::<[F]>::new_slice(PCR_SMEM_MAX_N);
    let mut sx = Shared::<[F]>::new_slice(PCR_SMEM_MAX_N);

    if tid < n {
        sa[tid] = if tid == 0 {
            F::new(0.0_f32)
        } else {
            dl[base + tid]
        };
        sb[tid] = d[base + tid];
        sc[tid] = if tid + 1 == n {
            F::new(0.0_f32)
        } else {
            du[base + tid]
        };
        sx[tid] = x[base + tid];
    } else {
        sa[tid] = F::new(0.0_f32);
        sb[tid] = F::new(1.0_f32);
        sc[tid] = F::new(0.0_f32);
        sx[tid] = F::new(0.0_f32);
    }
    sync_cube();

    let mut delta = 1usize;
    while delta < n {
        let mut na = F::new(0.0_f32);
        let mut nb = F::new(1.0_f32);
        let mut nc = F::new(0.0_f32);
        let mut nx = F::new(0.0_f32);

        if tid < n {
            let a_i = sa[tid];
            let b_i = sb[tid];
            let c_i = sc[tid];
            let x_i = sx[tid];

            let mut k1 = F::new(0.0_f32);
            let mut a_l = F::new(0.0_f32);
            let mut c_l = F::new(0.0_f32);
            let mut x_l = F::new(0.0_f32);
            if tid >= delta {
                let left = tid - delta;
                k1 = a_i / sb[left];
                a_l = sa[left];
                c_l = sc[left];
                x_l = sx[left];
            }

            let mut k2 = F::new(0.0_f32);
            let mut a_r = F::new(0.0_f32);
            let mut c_r = F::new(0.0_f32);
            let mut x_r = F::new(0.0_f32);
            if tid + delta < n {
                let right = tid + delta;
                k2 = c_i / sb[right];
                a_r = sa[right];
                c_r = sc[right];
                x_r = sx[right];
            }

            na = -k1 * a_l;
            nb = b_i - k1 * c_l - k2 * a_r;
            nc = -k2 * c_r;
            nx = x_i - k1 * x_l - k2 * x_r;
        }
        sync_cube();
        if tid < n {
            sa[tid] = na;
            sb[tid] = nb;
            sc[tid] = nc;
            sx[tid] = nx;
        }
        sync_cube();
        delta *= 2;
    }

    if tid < n {
        x[base + tid] = sx[tid] / sb[tid];
    }
}

/// Single-launch, zero-allocation 1-CTA-per-system GPU tridiagonal solver (no pivoting) for
/// `257 <= m <= 1024` (any `batch_count >= 1`).
///
/// Each CTA of `p_parts` threads (`128` for `257..=511`, `256` for `512..=1024`) partitions one
/// system into `p_parts` tiny interior blocks (`<= 4` rows/thread) separated by `p_parts - 1`
/// separator rows, eliminates both edges of each interior block in registers (2-sided Thomas),
/// solves the `(p_parts - 1)`-equation reduced separator system via SMEM PCR (`7–8` barriers),
/// and finishes each interior block in SMEM (`<= 14.4 KB` f64 / `7.2 KB` f32, WGSL-safe).
/// Storage buffers: 4 (`dl`, `d`, `du`, `x`).
#[cube(launch_unchecked)]
fn gtsv2_nopivot_cta_wang_kernel<F: Float + CubeElement>(
    dl: &[F],
    d: &[F],
    du: &[F],
    x: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
    #[comptime] p_parts: u32,
    #[comptime] work_cap: u32,
) {
    let b = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if b >= batch_count as usize {
        terminate!();
    }
    let t = UNIT_POS_X as usize;
    let p_u = p_parts as usize;
    let n = m as usize;
    let base = b * (stride as usize);

    let base_step = n / p_u;
    let rem = n % p_u;
    let mut start_t = rem * (base_step + 1);
    let mut len_t = base_step;
    if t < rem {
        start_t = t * (base_step + 1);
        len_t = base_step + 1;
    } else {
        start_t += (t - rem) * base_step;
    }
    let end_t = start_t + len_t;
    let l_idx = start_t;
    let mut r_idx = end_t;
    if t + 1 < p_u {
        r_idx = end_t - 1;
    }

    let mut s_dl = Shared::<[F]>::new_slice(p_parts as usize);
    let mut s_d = Shared::<[F]>::new_slice(p_parts as usize);
    let mut s_du = Shared::<[F]>::new_slice(p_parts as usize);
    let mut s_x = Shared::<[F]>::new_slice(p_parts as usize);
    let mut s_work = Shared::<[F]>::new_slice(work_cap as usize);

    // 1a. Forward register Thomas sweep on [l_idx, r_idx) -> exact right-edge (y_r, u_r, v_r).
    let inv0 = F::new(1.0_f32) / d[base + l_idx];
    let mut cp_prev = if l_idx + 1 < r_idx {
        du[base + l_idx] * inv0
    } else {
        F::new(0.0_f32)
    };
    let mut y_r = x[base + l_idx] * inv0;
    let mut u_r = if t > 0 {
        dl[base + l_idx] * inv0
    } else {
        F::new(0.0_f32)
    };
    let mut v_r = if l_idx + 1 == r_idx && t + 1 < p_u {
        du[base + l_idx] * inv0
    } else {
        F::new(0.0_f32)
    };
    let mut i = l_idx + 1;
    while i < r_idx {
        let a_i = dl[base + i];
        let inv = F::new(1.0_f32) / (d[base + i] - a_i * cp_prev);
        cp_prev = if i + 1 < r_idx {
            du[base + i] * inv
        } else {
            F::new(0.0_f32)
        };
        y_r = (x[base + i] - a_i * y_r) * inv;
        u_r = (-a_i * u_r) * inv;
        if i + 1 == r_idx && t + 1 < p_u {
            v_r = du[base + i] * inv;
        }
        i += 1;
    }

    // 1b. Reverse register Thomas sweep on [l_idx, r_idx) -> exact left-edge (y_l, u_l, v_l).
    if t > 0 {
        let last = r_idx - 1;
        let inv_last = F::new(1.0_f32) / d[base + last];
        let mut ap_prev = if last > l_idx {
            dl[base + last] * inv_last
        } else {
            F::new(0.0_f32)
        };
        let mut y_l = x[base + last] * inv_last;
        let mut v_l = if t + 1 < p_u {
            du[base + last] * inv_last
        } else {
            F::new(0.0_f32)
        };
        let mut u_l = if last == l_idx {
            dl[base + last] * inv_last
        } else {
            F::new(0.0_f32)
        };
        let mut back = last;
        while back > l_idx {
            let idx = back - 1;
            let c_i = du[base + idx];
            let inv = F::new(1.0_f32) / (d[base + idx] - c_i * ap_prev);
            ap_prev = if idx > l_idx {
                dl[base + idx] * inv
            } else {
                F::new(0.0_f32)
            };
            y_l = (x[base + idx] - c_i * y_l) * inv;
            v_l = (-c_i * v_l) * inv;
            if idx == l_idx {
                u_l = dl[base + idx] * inv;
            }
            back -= 1;
        }
        s_work[t] = y_l;
        s_work[p_u + t] = u_l;
        s_work[2 * p_u + t] = v_l;
    }
    sync_cube();

    // 2. Assemble reduced (p_u - 1)-equation separator system directly into SMEM.
    let ns = p_u - 1;
    if t < ns {
        let sep = r_idx;
        let a_s = dl[base + sep];
        let b_s = d[base + sep];
        let c_s = du[base + sep];
        let rhs_s = x[base + sep];
        let yl_n = s_work[t + 1];
        let ul_n = s_work[p_u + t + 1];
        let vl_n = s_work[2 * p_u + t + 1];
        s_dl[t] = if t > 0 { -a_s * u_r } else { F::new(0.0_f32) };
        s_d[t] = b_s - a_s * v_r - c_s * ul_n;
        s_du[t] = if t + 1 < ns {
            -c_s * vl_n
        } else {
            F::new(0.0_f32)
        };
        s_x[t] = rhs_s - a_s * y_r - c_s * yl_n;
    } else {
        s_dl[t] = F::new(0.0_f32);
        s_d[t] = F::new(1.0_f32);
        s_du[t] = F::new(0.0_f32);
        s_x[t] = F::new(0.0_f32);
    }
    sync_cube();

    // 3. SMEM Parallel Cyclic Reduction on `ns` separator equations (`7–8` barriers total).
    let mut delta = 1usize;
    while delta < ns {
        let mut na = F::new(0.0_f32);
        let mut nb = s_d[t];
        let mut nc = F::new(0.0_f32);
        let mut nx = s_x[t];
        if t < ns {
            let a_i = s_dl[t];
            let c_i = s_du[t];
            if t >= delta {
                let left = t - delta;
                let alpha = -a_i / s_d[left];
                na = alpha * s_dl[left];
                nb += alpha * s_du[left];
                nx += alpha * s_x[left];
            }
            if t + delta < ns {
                let right = t + delta;
                let gamma = -c_i / s_d[right];
                nc = gamma * s_du[right];
                nb += gamma * s_dl[right];
                nx += gamma * s_x[right];
            }
        }
        sync_cube();
        if t < ns {
            s_dl[t] = na;
            s_d[t] = nb;
            s_du[t] = nc;
            s_x[t] = nx;
        }
        sync_cube();
        delta *= 2;
    }
    if t < ns {
        s_x[t] /= s_d[t];
    }
    sync_cube();

    // 4. Write separator values and finish each <= 4-row interior block using s_work for c_prime.
    let x_left = if t > 0 { s_x[t - 1] } else { F::new(0.0_f32) };
    let x_right = if t < ns { s_x[t] } else { F::new(0.0_f32) };
    if t < ns {
        x[base + r_idx] = x_right;
    }

    let mut rhs0 = x[base + l_idx];
    if t > 0 {
        rhs0 -= dl[base + l_idx] * x_left;
    }
    if l_idx + 1 == r_idx && t < ns {
        rhs0 -= du[base + l_idx] * x_right;
    }
    let inv_f0 = F::new(1.0_f32) / d[base + l_idx];
    let mut cp = if l_idx + 1 < r_idx {
        du[base + l_idx] * inv_f0
    } else {
        F::new(0.0_f32)
    };
    let mut yv = rhs0 * inv_f0;
    s_work[l_idx - t] = cp;
    x[base + l_idx] = yv;

    i = l_idx + 1;
    while i < r_idx {
        let a_i = dl[base + i];
        let mut rhs_i = x[base + i];
        if i + 1 == r_idx && t < ns {
            rhs_i -= du[base + i] * x_right;
        }
        let inv = F::new(1.0_f32) / (d[base + i] - a_i * cp);
        cp = if i + 1 < r_idx {
            du[base + i] * inv
        } else {
            F::new(0.0_f32)
        };
        yv = (rhs_i - a_i * yv) * inv;
        s_work[i - t] = cp;
        x[base + i] = yv;
        i += 1;
    }

    let mut back = r_idx - 1;
    while back > l_idx {
        let idx = back - 1;
        yv = x[base + idx] - s_work[idx - t] * yv;
        x[base + idx] = yv;
        back -= 1;
    }
}

/// Stage 1 (no pivoting, large `m > 1024`): 2-sided register Thomas elimination writing only the
/// 10-float boundary summary `[y_l, u_l, v_l, y_r, u_r, v_r, dl_s, d_s, du_s, x_s]` per block
/// (zero `yuv`, zero `work_cp` global buffers).
/// Storage buffers: 5 (`dl`, `d`, `du`, `x`, `bounds`).
#[cube(launch_unchecked)]
fn gtsv2_sep_elim_nopivot_bounds_kernel<F: Float + CubeElement>(
    dl: &[F],
    d: &[F],
    du: &[F],
    x: &[F],
    bounds: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
    part_step: u32,
    num_parts: u32,
) {
    let gblk = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let np = num_parts as usize;
    if gblk >= (batch_count as usize) * np {
        terminate!();
    }
    let bidx = gblk / np;
    let k = gblk % np;
    let n = m as usize;
    let s = part_step as usize;
    let base = bidx * (stride as usize);

    let mut l_idx = 0usize;
    if k > 0 {
        l_idx = k * s;
    }
    let mut r_idx = n;
    if k + 1 < np {
        r_idx = (k + 1) * s - 1;
    }

    // Forward register sweep -> right edge (y_r, u_r, v_r).
    let inv0 = F::new(1.0_f32) / d[base + l_idx];
    let mut cp_prev = if l_idx + 1 < r_idx {
        du[base + l_idx] * inv0
    } else {
        F::new(0.0_f32)
    };
    let mut y_r = x[base + l_idx] * inv0;
    let mut u_r = if k > 0 {
        dl[base + l_idx] * inv0
    } else {
        F::new(0.0_f32)
    };
    let mut v_r = if l_idx + 1 == r_idx && k + 1 < np {
        du[base + l_idx] * inv0
    } else {
        F::new(0.0_f32)
    };
    let mut i = l_idx + 1;
    while i < r_idx {
        let a_i = dl[base + i];
        let inv = F::new(1.0_f32) / (d[base + i] - a_i * cp_prev);
        cp_prev = if i + 1 < r_idx {
            du[base + i] * inv
        } else {
            F::new(0.0_f32)
        };
        y_r = (x[base + i] - a_i * y_r) * inv;
        u_r = (-a_i * u_r) * inv;
        if i + 1 == r_idx && k + 1 < np {
            v_r = du[base + i] * inv;
        }
        i += 1;
    }

    // Reverse register sweep -> left edge (y_l, u_l, v_l).
    let mut y_l = F::new(0.0_f32);
    let mut u_l = F::new(0.0_f32);
    let mut v_l = F::new(0.0_f32);
    if k > 0 {
        let last = r_idx - 1;
        let inv_last = F::new(1.0_f32) / d[base + last];
        let mut ap_prev = if last > l_idx {
            dl[base + last] * inv_last
        } else {
            F::new(0.0_f32)
        };
        y_l = x[base + last] * inv_last;
        v_l = if k + 1 < np {
            du[base + last] * inv_last
        } else {
            F::new(0.0_f32)
        };
        if last == l_idx {
            u_l = dl[base + last] * inv_last;
        }
        let mut back = last;
        while back > l_idx {
            let idx = back - 1;
            let c_i = du[base + idx];
            let inv = F::new(1.0_f32) / (d[base + idx] - c_i * ap_prev);
            ap_prev = if idx > l_idx {
                dl[base + idx] * inv
            } else {
                F::new(0.0_f32)
            };
            y_l = (x[base + idx] - c_i * y_l) * inv;
            v_l = (-c_i * v_l) * inv;
            if idx == l_idx {
                u_l = dl[base + idx] * inv;
            }
            back -= 1;
        }
    }

    let p = gblk * 10;
    bounds[p] = y_l;
    bounds[p + 1] = u_l;
    bounds[p + 2] = v_l;
    bounds[p + 3] = y_r;
    bounds[p + 4] = u_r;
    bounds[p + 5] = v_r;
    if k + 1 < np {
        let sep = r_idx;
        bounds[p + 6] = dl[base + sep];
        bounds[p + 7] = d[base + sep];
        bounds[p + 8] = du[base + sep];
        bounds[p + 9] = x[base + sep];
    }
}

/// Stage 3 (no pivoting, large `m > 1024`): SMEM-resident interior Thomas back-substitution
/// (`CTA = 32`, `<= 33` rows/thread -> `8.4 KB` f64 / `4.2 KB` f32 SMEM).
/// Storage buffers: 5 (`dl`, `d`, `du`, `x_red`, `x`).
#[cube(launch_unchecked)]
fn gtsv2_sep_backsub_nopivot_smem_kernel<F: Float + CubeElement>(
    dl: &[F],
    d: &[F],
    du: &[F],
    x_red: &[F],
    x: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
    part_step: u32,
    num_parts: u32,
) {
    let gblk = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let np = num_parts as usize;
    if gblk >= (batch_count as usize) * np {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let bidx = gblk / np;
    let k = gblk % np;
    let n = m as usize;
    let s = part_step as usize;
    let ns = np - 1;
    let base = bidx * (stride as usize);
    let rbase = bidx * ns;

    let mut l_idx = 0usize;
    if k > 0 {
        l_idx = k * s;
    }
    let mut r_idx = n;
    if k + 1 < np {
        r_idx = (k + 1) * s - 1;
    }

    let x_left = if k > 0 {
        x_red[rbase + k - 1]
    } else {
        F::new(0.0_f32)
    };
    let x_right = if k < ns {
        x_red[rbase + k]
    } else {
        F::new(0.0_f32)
    };
    if k < ns {
        x[base + r_idx] = x_right;
    }

    let mut s_cp = Shared::<[F]>::new_slice(SEP_CTA_SIZE * NOPIV_SEP_STEP);
    let cbase = tid * NOPIV_SEP_STEP;

    let mut rhs0 = x[base + l_idx];
    if k > 0 {
        rhs0 -= dl[base + l_idx] * x_left;
    }
    if l_idx + 1 == r_idx && k < ns {
        rhs0 -= du[base + l_idx] * x_right;
    }
    let inv0 = F::new(1.0_f32) / d[base + l_idx];
    let mut cp = if l_idx + 1 < r_idx {
        du[base + l_idx] * inv0
    } else {
        F::new(0.0_f32)
    };
    let mut yv = rhs0 * inv0;
    s_cp[cbase] = cp;
    x[base + l_idx] = yv;

    let mut i = l_idx + 1;
    while i < r_idx {
        let a_i = dl[base + i];
        let mut rhs_i = x[base + i];
        if i + 1 == r_idx && k < ns {
            rhs_i -= du[base + i] * x_right;
        }
        let inv = F::new(1.0_f32) / (d[base + i] - a_i * cp);
        cp = if i + 1 < r_idx {
            du[base + i] * inv
        } else {
            F::new(0.0_f32)
        };
        yv = (rhs_i - a_i * yv) * inv;
        s_cp[cbase + (i - l_idx)] = cp;
        x[base + i] = yv;
        i += 1;
    }

    let mut back = r_idx - 1;
    while back > l_idx {
        let idx = back - 1;
        yv = x[base + idx] - s_cp[cbase + (idx - l_idx)] * yv;
        x[base + idx] = yv;
        back -= 1;
    }
}

/// Stage 1 (partial pivoting): zero-SMEM 2-sided register partial-pivoted separator elimination
/// (`WORKGROUP_SIZE = 256` threads/CTA, full GPU occupancy, zero `yuv`/`work` global buffers).
/// Forward pivoted sweep yields exact right-edge `(y_r, u_r, v_r)` and reverse pivoted sweep on
/// `J T_k J` yields exact left-edge `(y_l, u_l, v_l)` directly in registers.
/// Storage buffers: 6 (`dl`, `d`, `du`, `x`, `bounds`, `fail_flag`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gtsv2_piv_sep_elim_reg_kernel<F: Float + CubeElement>(
    dl: &[F],
    d: &[F],
    du: &[F],
    x: &[F],
    bounds: &mut [F],
    fail_flag: &mut [u32],
    m: u32,
    stride: u32,
    batch_count: u32,
    num_parts: u32,
    #[comptime] part_step: usize,
) {
    let gblk = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let np = num_parts as usize;
    if gblk >= (batch_count as usize) * np {
        terminate!();
    }
    if fail_flag[0] != 0u32 {
        terminate!();
    }
    let bidx = gblk / np;
    let k = gblk % np;
    let n = m as usize;
    let base = bidx * (stride as usize);

    let mut l_idx = 0usize;
    if k > 0 {
        l_idx = k * part_step;
    }
    let mut r_idx = n;
    if k + 1 < np {
        r_idx = (k + 1) * part_step - 1;
    }
    let len = r_idx - l_idx;
    let piv_tol = F::new(1e-12_f32);
    let p_out = gblk * 10;

    if len == 1 {
        let b0 = d[base + l_idx];
        if F::abs(b0) <= piv_tol {
            fail_flag[0] = 1u32;
        } else {
            let inv = F::new(1.0_f32) / b0;
            let y0 = x[base + l_idx] * inv;
            let u0 = if k > 0 {
                dl[base + l_idx] * inv
            } else {
                F::new(0.0_f32)
            };
            let v0 = if k + 1 < np {
                du[base + l_idx] * inv
            } else {
                F::new(0.0_f32)
            };
            bounds[p_out] = y0;
            bounds[p_out + 1] = u0;
            bounds[p_out + 2] = v0;
            bounds[p_out + 3] = y0;
            bounds[p_out + 4] = u0;
            bounds[p_out + 5] = v0;
            if k + 1 < np {
                let sep = r_idx;
                bounds[p_out + 6] = dl[base + sep];
                bounds[p_out + 7] = d[base + sep];
                bounds[p_out + 8] = du[base + sep];
                bounds[p_out + 9] = x[base + sep];
            }
        }
        terminate!();
    }

    // 1. Forward partial-pivoted sweep in registers -> exact right-edge (y_r, u_r, v_r).
    let mut failed = false;
    let mut b_cur = d[base + l_idx];
    let mut c_cur = du[base + l_idx];
    let mut y_cur = x[base + l_idx];
    let mut u_cur = if k > 0 {
        dl[base + l_idx]
    } else {
        F::new(0.0_f32)
    };
    let mut v_cur = F::new(0.0_f32);

    let mut j = 0usize;
    while j + 1 < len {
        let row_n = base + l_idx + j + 1;
        let a_next = dl[row_n];
        let b_next = d[row_n];
        let c_next = if j + 2 < len {
            du[row_n]
        } else {
            F::new(0.0_f32)
        };
        let y_next = x[row_n];
        let v_next = if j + 2 == len && k + 1 < np {
            du[row_n]
        } else {
            F::new(0.0_f32)
        };

        if F::abs(b_cur) >= F::abs(a_next) {
            if F::abs(b_cur) <= piv_tol {
                fail_flag[0] = 1u32;
                failed = true;
            } else {
                let mult = a_next / b_cur;
                b_cur = b_next - mult * c_cur;
                c_cur = c_next;
                y_cur = y_next - mult * y_cur;
                u_cur = -mult * u_cur;
                v_cur = v_next - mult * v_cur;
            }
        } else if F::abs(a_next) <= piv_tol {
            fail_flag[0] = 1u32;
            failed = true;
        } else {
            let mult = b_cur / a_next;
            let nb = c_cur - mult * b_next;
            let nc = -mult * c_next;
            let ny = y_cur - mult * y_next;
            let nv = v_cur - mult * v_next;
            b_cur = nb;
            c_cur = nc;
            y_cur = ny;
            v_cur = nv;
        }
        if !failed {
            j += 1;
        } else {
            j = len;
        }
    }
    if failed || F::abs(b_cur) <= piv_tol {
        fail_flag[0] = 1u32;
        terminate!();
    }
    let inv_r = F::new(1.0_f32) / b_cur;
    let y_r = y_cur * inv_r;
    let u_r = u_cur * inv_r;
    let v_r = v_cur * inv_r;

    // 2. Reverse partial-pivoted sweep in registers (on J T_k J) -> exact left-edge (y_l, u_l, v_l).
    let mut y_l = F::new(0.0_f32);
    let mut u_l = F::new(0.0_f32);
    let mut v_l = F::new(0.0_f32);
    if k > 0 {
        let last = r_idx - 1;
        b_cur = d[base + last];
        c_cur = dl[base + last];
        y_cur = x[base + last];
        u_cur = F::new(0.0_f32);
        v_cur = if k + 1 < np {
            du[base + last]
        } else {
            F::new(0.0_f32)
        };

        let mut p = 0usize;
        while p + 1 < len {
            let row_n = base + last - (p + 1);
            let a_next = du[row_n];
            let b_next = d[row_n];
            let c_next = if p + 2 < len {
                dl[row_n]
            } else {
                F::new(0.0_f32)
            };
            let y_next = x[row_n];
            let u_next = if p + 2 == len {
                dl[row_n]
            } else {
                F::new(0.0_f32)
            };

            if F::abs(b_cur) >= F::abs(a_next) {
                if F::abs(b_cur) <= piv_tol {
                    fail_flag[0] = 1u32;
                    failed = true;
                } else {
                    let mult = a_next / b_cur;
                    b_cur = b_next - mult * c_cur;
                    c_cur = c_next;
                    y_cur = y_next - mult * y_cur;
                    u_cur = u_next - mult * u_cur;
                    v_cur = -mult * v_cur;
                }
            } else if F::abs(a_next) <= piv_tol {
                fail_flag[0] = 1u32;
                failed = true;
            } else {
                let mult = b_cur / a_next;
                let nb = c_cur - mult * b_next;
                let nc = -mult * c_next;
                let ny = y_cur - mult * y_next;
                let nu = u_cur - mult * u_next;
                b_cur = nb;
                c_cur = nc;
                y_cur = ny;
                u_cur = nu;
            }
            if !failed {
                p += 1;
            } else {
                p = len;
            }
        }
        if !failed && F::abs(b_cur) > piv_tol {
            let inv_l = F::new(1.0_f32) / b_cur;
            y_l = y_cur * inv_l;
            u_l = u_cur * inv_l;
            v_l = v_cur * inv_l;
        } else {
            fail_flag[0] = 1u32;
            failed = true;
        }
    }

    if !failed {
        bounds[p_out] = y_l;
        bounds[p_out + 1] = u_l;
        bounds[p_out + 2] = v_l;
        bounds[p_out + 3] = y_r;
        bounds[p_out + 4] = u_r;
        bounds[p_out + 5] = v_r;
        if k + 1 < np {
            let sep = r_idx;
            bounds[p_out + 6] = dl[base + sep];
            bounds[p_out + 7] = d[base + sep];
            bounds[p_out + 8] = du[base + sep];
            bounds[p_out + 9] = x[base + sep];
        }
    }
}

/// Stage 3 (partial pivoting): SMEM-resident interior pivoted solve with known separator values
/// (parameterized `cta_size`/`slots`, always `<= 16 KB` SMEM). Stores reciprocal pivots `1/piv`
/// in `s_u0` to halve divisions during back-substitution.
/// Guarded by `fail_flag[0]` so `x` is left completely untouched if any level triggers fallback.
/// Storage buffers: 6 (`dl`, `d`, `du`, `x_red`, `fail_flag`, `x`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gtsv2_piv_sep_backsub_smem_kernel<F: Float + CubeElement>(
    dl: &[F],
    d: &[F],
    du: &[F],
    x_red: &[F],
    fail_flag: &[u32],
    x: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
    num_parts: u32,
    #[comptime] part_step: usize,
    #[comptime] slots: usize,
    #[comptime] cta_size: usize,
) {
    let gblk = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let np = num_parts as usize;
    if gblk >= (batch_count as usize) * np {
        terminate!();
    }
    if fail_flag[0] != 0u32 {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let bidx = gblk / np;
    let k = gblk % np;
    let n = m as usize;
    let ns = np - 1;
    let base = bidx * (stride as usize);
    let rbase = bidx * ns;

    let mut l_idx = 0usize;
    if k > 0 {
        l_idx = k * part_step;
    }
    let mut r_idx = n;
    if k + 1 < np {
        r_idx = (k + 1) * part_step - 1;
    }
    let len = r_idx - l_idx;

    let x_left = if k > 0 {
        x_red[rbase + k - 1]
    } else {
        F::new(0.0_f32)
    };
    let x_right = if k < ns {
        x_red[rbase + k]
    } else {
        F::new(0.0_f32)
    };
    if k < ns {
        x[base + r_idx] = x_right;
    }

    let mut rhs0 = x[base + l_idx];
    if k > 0 {
        rhs0 -= dl[base + l_idx] * x_left;
    }
    if len == 1 {
        if k < ns {
            rhs0 -= du[base + l_idx] * x_right;
        }
        x[base + l_idx] = rhs0 / d[base + l_idx];
        terminate!();
    }

    let mut s_u0 = Shared::<[F]>::new_slice(cta_size * slots);
    let mut s_u1 = Shared::<[F]>::new_slice(cta_size * slots);
    let mut s_u2 = Shared::<[F]>::new_slice(cta_size * slots);
    let mut s_y = Shared::<[F]>::new_slice(cta_size * slots);
    let sbase = tid * slots;

    let mut b_cur = d[base + l_idx];
    let mut c_cur = du[base + l_idx];
    let mut y_cur = rhs0;

    let mut j = 0usize;
    while j + 1 < len {
        let row_n = base + l_idx + j + 1;
        let a_next = dl[row_n];
        let b_next = d[row_n];
        let c_next = if j + 2 < len {
            du[row_n]
        } else {
            F::new(0.0_f32)
        };
        let mut y_next = x[row_n];
        if j + 2 == len && k < ns {
            y_next -= du[row_n] * x_right;
        }

        let si = sbase + j;
        if F::abs(b_cur) >= F::abs(a_next) {
            let inv_p = F::new(1.0_f32) / b_cur;
            let mult = a_next * inv_p;
            s_u0[si] = inv_p;
            s_u1[si] = c_cur;
            s_u2[si] = F::new(0.0_f32);
            s_y[si] = y_cur;

            b_cur = b_next - mult * c_cur;
            c_cur = c_next;
            y_cur = y_next - mult * y_cur;
        } else {
            let inv_p = F::new(1.0_f32) / a_next;
            let mult = b_cur * inv_p;
            s_u0[si] = inv_p;
            s_u1[si] = b_next;
            s_u2[si] = c_next;
            s_y[si] = y_next;

            let nb = c_cur - mult * b_next;
            let nc = -mult * c_next;
            let ny = y_cur - mult * y_next;
            b_cur = nb;
            c_cur = nc;
            y_cur = ny;
        }
        j += 1;
    }

    let mut xp1 = y_cur / b_cur;
    let mut xp2 = F::new(0.0_f32);
    x[base + r_idx - 1] = xp1;

    let mut back = len - 1;
    while back > 0 {
        let idx = back - 1;
        let si = sbase + idx;
        let xv = (s_y[si] - s_u1[si] * xp1 - s_u2[si] * xp2) * s_u0[si];
        x[base + l_idx + idx] = xv;
        xp2 = xp1;
        xp1 = xv;
        back -= 1;
    }
}

/// Base-case SMEM partial-pivoted solver for `m <= 32` (`1` CTA per batch system, `1 KB` f64 /
/// `0.5 KB` f32 SMEM, guarded by `fail_flag[0]`).
/// Storage buffers: 5 (`dl`, `d`, `du`, `fail_flag`, `x`).
#[cube(launch_unchecked)]
fn gtsv2_pivoted_smem_kernel<F: Float + CubeElement>(
    dl: &[F],
    d: &[F],
    du: &[F],
    fail_flag: &[u32],
    x: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= batch_count as usize || UNIT_POS_X != 0u32 {
        terminate!();
    }
    if fail_flag[0] != 0u32 {
        terminate!();
    }
    let n = m as usize;
    let base = bidx * (stride as usize);
    if n == 1 {
        x[base] /= d[base];
        terminate!();
    }

    let mut s_u0 = Shared::<[F]>::new_slice(PIV_SMEM_MAX_N);
    let mut s_u1 = Shared::<[F]>::new_slice(PIV_SMEM_MAX_N);
    let mut s_u2 = Shared::<[F]>::new_slice(PIV_SMEM_MAX_N);
    let mut s_y = Shared::<[F]>::new_slice(PIV_SMEM_MAX_N);

    let mut b_cur = d[base];
    let mut c_cur = du[base];
    let mut e_cur = F::new(0.0_f32);
    let mut rhs_cur = x[base];

    let mut i = 0usize;
    while i + 1 < n {
        let a_next = dl[base + i + 1];
        let b_next = d[base + i + 1];
        let c_next = if i + 2 < n {
            du[base + i + 1]
        } else {
            F::new(0.0_f32)
        };
        let rhs_next = x[base + i + 1];

        if F::abs(b_cur) >= F::abs(a_next) {
            let inv_p = F::new(1.0_f32) / b_cur;
            let mult = a_next * inv_p;
            s_u0[i] = inv_p;
            s_u1[i] = c_cur;
            s_u2[i] = e_cur;
            s_y[i] = rhs_cur;

            b_cur = b_next - mult * c_cur;
            c_cur = c_next - mult * e_cur;
            e_cur = F::new(0.0_f32);
            rhs_cur = rhs_next - mult * rhs_cur;
        } else {
            let inv_p = F::new(1.0_f32) / a_next;
            let mult = b_cur * inv_p;
            s_u0[i] = inv_p;
            s_u1[i] = b_next;
            s_u2[i] = c_next;
            s_y[i] = rhs_next;

            let nb = c_cur - mult * b_next;
            let nc = e_cur - mult * c_next;
            let ny = rhs_cur - mult * rhs_next;
            b_cur = nb;
            c_cur = nc;
            e_cur = F::new(0.0_f32);
            rhs_cur = ny;
        }
        i += 1;
    }

    let mut xp1 = rhs_cur / b_cur;
    let mut xp2 = F::new(0.0_f32);
    x[base + n - 1] = xp1;

    let mut back = n - 1;
    while back > 0 {
        let idx = back - 1;
        let xv = (s_y[idx] - s_u1[idx] * xp1 - s_u2[idx] * xp2) * s_u0[idx];
        x[base + idx] = xv;
        xp2 = xp1;
        xp1 = xv;
        back -= 1;
    }
}

/// Single-CTA 32-thread Wang-style parallel SMEM partial-pivoted tridiagonal solver for
/// `33 <= m <= 512` (`15.6 KB` f64 / `7.8 KB` f32 SMEM, WGSL-safe, zero global allocations).
///
/// Splits the system into `<= 32` partitions (`<= 16` rows/thread), performs parallel 2-sided
/// register partial-pivoted elimination, assembles and solves the `<= 31`-row separator system in
/// SMEM, and runs parallel SMEM-resident interior back-substitution. Guarded by `fail_flag[0]` so
/// `x` is left untouched if any sub-block or separator pivot falls below `1e-12`.
/// Storage buffers: 5 (`dl`, `d`, `du`, `fail_flag`, `x`).
#[cube(launch_unchecked)]
#[allow(clippy::manual_div_ceil)]
fn gtsv2_piv_wang_cta_kernel<F: Float + CubeElement>(
    dl: &[F],
    d: &[F],
    du: &[F],
    fail_flag: &mut [u32],
    x: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= batch_count as usize {
        terminate!();
    }
    if fail_flag[0] != 0u32 {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let n = m as usize;
    let base = bidx * (stride as usize);
    let step = (n + PIV_CTA_THREADS - 1) / PIV_CTA_THREADS;
    let np = (n + step - 1) / step;
    let ns = np - 1;
    let piv_tol = F::new(1e-12_f32);

    let mut s_u0 = Shared::<[F]>::new_slice(PIV_CTA_THREADS * PIV_CTA_SLOTS);
    let mut s_u1 = Shared::<[F]>::new_slice(PIV_CTA_THREADS * PIV_CTA_SLOTS);
    let mut s_u2 = Shared::<[F]>::new_slice(PIV_CTA_THREADS * PIV_CTA_SLOTS);
    let mut s_y = Shared::<[F]>::new_slice(PIV_CTA_THREADS * PIV_CTA_SLOTS);
    let mut s_xred = Shared::<[F]>::new_slice(PIV_CTA_THREADS);
    let mut s_fail = Shared::<[u32]>::new_slice(1usize);

    if tid == 0 {
        s_fail[0] = 0u32;
    }
    sync_cube();

    // Step 1: Parallel 2-sided register partial-pivoted elimination -> bounds in s_u0[k*10..].
    let k = tid;
    let l_idx = k * step;
    let mut r_idx = n;
    if k + 1 < np {
        r_idx = (k + 1) * step - 1;
    }
    if k < np {
        let len = r_idx - l_idx;
        let p_out = k * 10;
        if len == 1 {
            let b0 = d[base + l_idx];
            if F::abs(b0) <= piv_tol {
                s_fail[0] = 1u32;
                fail_flag[0] = 1u32;
            } else {
                let inv = F::new(1.0_f32) / b0;
                let y0 = x[base + l_idx] * inv;
                let u0 = if k > 0 {
                    dl[base + l_idx] * inv
                } else {
                    F::new(0.0_f32)
                };
                let v0 = if k + 1 < np {
                    du[base + l_idx] * inv
                } else {
                    F::new(0.0_f32)
                };
                s_u0[p_out] = y0;
                s_u0[p_out + 1] = u0;
                s_u0[p_out + 2] = v0;
                s_u0[p_out + 3] = y0;
                s_u0[p_out + 4] = u0;
                s_u0[p_out + 5] = v0;
                if k + 1 < np {
                    let sep = r_idx;
                    s_u0[p_out + 6] = dl[base + sep];
                    s_u0[p_out + 7] = d[base + sep];
                    s_u0[p_out + 8] = du[base + sep];
                    s_u0[p_out + 9] = x[base + sep];
                }
            }
        } else {
            let mut failed = false;
            let mut b_cur = d[base + l_idx];
            let mut c_cur = du[base + l_idx];
            let mut y_cur = x[base + l_idx];
            let mut u_cur = if k > 0 {
                dl[base + l_idx]
            } else {
                F::new(0.0_f32)
            };
            let mut v_cur = F::new(0.0_f32);

            let mut j = 0usize;
            while j + 1 < len {
                let row_n = base + l_idx + j + 1;
                let a_next = dl[row_n];
                let b_next = d[row_n];
                let c_next = if j + 2 < len {
                    du[row_n]
                } else {
                    F::new(0.0_f32)
                };
                let y_next = x[row_n];
                let v_next = if j + 2 == len && k + 1 < np {
                    du[row_n]
                } else {
                    F::new(0.0_f32)
                };

                if F::abs(b_cur) >= F::abs(a_next) {
                    if F::abs(b_cur) <= piv_tol {
                        s_fail[0] = 1u32;
                        fail_flag[0] = 1u32;
                        failed = true;
                    } else {
                        let mult = a_next / b_cur;
                        b_cur = b_next - mult * c_cur;
                        c_cur = c_next;
                        y_cur = y_next - mult * y_cur;
                        u_cur = -mult * u_cur;
                        v_cur = v_next - mult * v_cur;
                    }
                } else if F::abs(a_next) <= piv_tol {
                    s_fail[0] = 1u32;
                    fail_flag[0] = 1u32;
                    failed = true;
                } else {
                    let mult = b_cur / a_next;
                    let nb = c_cur - mult * b_next;
                    let nc = -mult * c_next;
                    let ny = y_cur - mult * y_next;
                    let nv = v_cur - mult * v_next;
                    b_cur = nb;
                    c_cur = nc;
                    y_cur = ny;
                    v_cur = nv;
                }
                if !failed {
                    j += 1;
                } else {
                    j = len;
                }
            }

            let mut y_r = F::new(0.0_f32);
            let mut u_r = F::new(0.0_f32);
            let mut v_r = F::new(0.0_f32);
            if !failed && F::abs(b_cur) > piv_tol {
                let inv_r = F::new(1.0_f32) / b_cur;
                y_r = y_cur * inv_r;
                u_r = u_cur * inv_r;
                v_r = v_cur * inv_r;
            } else {
                s_fail[0] = 1u32;
                fail_flag[0] = 1u32;
                failed = true;
            }

            let mut y_l = F::new(0.0_f32);
            let mut u_l = F::new(0.0_f32);
            let mut v_l = F::new(0.0_f32);
            if !failed && k > 0 {
                let last = r_idx - 1;
                b_cur = d[base + last];
                c_cur = dl[base + last];
                y_cur = x[base + last];
                u_cur = F::new(0.0_f32);
                v_cur = if k + 1 < np {
                    du[base + last]
                } else {
                    F::new(0.0_f32)
                };

                let mut p = 0usize;
                while p + 1 < len {
                    let row_n = base + last - (p + 1);
                    let a_next = du[row_n];
                    let b_next = d[row_n];
                    let c_next = if p + 2 < len {
                        dl[row_n]
                    } else {
                        F::new(0.0_f32)
                    };
                    let y_next = x[row_n];
                    let u_next = if p + 2 == len {
                        dl[row_n]
                    } else {
                        F::new(0.0_f32)
                    };

                    if F::abs(b_cur) >= F::abs(a_next) {
                        if F::abs(b_cur) <= piv_tol {
                            s_fail[0] = 1u32;
                            fail_flag[0] = 1u32;
                            failed = true;
                        } else {
                            let mult = a_next / b_cur;
                            b_cur = b_next - mult * c_cur;
                            c_cur = c_next;
                            y_cur = y_next - mult * y_cur;
                            u_cur = u_next - mult * u_cur;
                            v_cur = -mult * v_cur;
                        }
                    } else if F::abs(a_next) <= piv_tol {
                        s_fail[0] = 1u32;
                        fail_flag[0] = 1u32;
                        failed = true;
                    } else {
                        let mult = b_cur / a_next;
                        let nb = c_cur - mult * b_next;
                        let nc = -mult * c_next;
                        let ny = y_cur - mult * y_next;
                        let nu = u_cur - mult * u_next;
                        b_cur = nb;
                        c_cur = nc;
                        y_cur = ny;
                        u_cur = nu;
                    }
                    if !failed {
                        p += 1;
                    } else {
                        p = len;
                    }
                }
                if !failed && F::abs(b_cur) > piv_tol {
                    let inv_l = F::new(1.0_f32) / b_cur;
                    y_l = y_cur * inv_l;
                    u_l = u_cur * inv_l;
                    v_l = v_cur * inv_l;
                } else {
                    s_fail[0] = 1u32;
                    fail_flag[0] = 1u32;
                    failed = true;
                }
            }

            if !failed {
                s_u0[p_out] = y_l;
                s_u0[p_out + 1] = u_l;
                s_u0[p_out + 2] = v_l;
                s_u0[p_out + 3] = y_r;
                s_u0[p_out + 4] = u_r;
                s_u0[p_out + 5] = v_r;
                if k + 1 < np {
                    let sep = r_idx;
                    s_u0[p_out + 6] = dl[base + sep];
                    s_u0[p_out + 7] = d[base + sep];
                    s_u0[p_out + 8] = du[base + sep];
                    s_u0[p_out + 9] = x[base + sep];
                }
            }
        }
    }
    sync_cube();
    if s_fail[0] != 0u32 {
        terminate!();
    }

    // Step 2: Parallel separator assembly into s_u1[0..128] (dl, d, du, rhs).
    if k < ns {
        let pl = k * 10;
        let pr = (k + 1) * 10;
        let y_r = s_u0[pl + 3];
        let u_r = s_u0[pl + 4];
        let v_r = s_u0[pl + 5];
        let dl_s = s_u0[pl + 6];
        let d_s = s_u0[pl + 7];
        let du_s = s_u0[pl + 8];
        let rhs_s = s_u0[pl + 9];
        let y_l = s_u0[pr];
        let u_l = s_u0[pr + 1];
        let v_l = s_u0[pr + 2];

        s_u1[k] = if k > 0 { -dl_s * u_r } else { F::new(0.0_f32) };
        s_u1[32 + k] = d_s - dl_s * v_r - du_s * u_l;
        s_u1[64 + k] = if k + 1 < ns {
            -du_s * v_l
        } else {
            F::new(0.0_f32)
        };
        s_u1[96 + k] = rhs_s - dl_s * y_r - du_s * y_l;
    }
    sync_cube();

    // Step 3: Thread 0 solves the <= 31-row separator system in SMEM with partial pivoting.
    if tid == 0 {
        if ns == 1 {
            let d0 = s_u1[32];
            if F::abs(d0) <= piv_tol {
                s_fail[0] = 1u32;
                fail_flag[0] = 1u32;
            } else {
                s_xred[0] = s_u1[96] / d0;
            }
        } else {
            let mut failed = false;
            let mut b_cur = s_u1[32];
            let mut c_cur = s_u1[64];
            let mut e_cur = F::new(0.0_f32);
            let mut rhs_cur = s_u1[96];

            let mut i = 0usize;
            while i + 1 < ns {
                let a_next = s_u1[i + 1];
                let b_next = s_u1[32 + i + 1];
                let c_next = if i + 2 < ns {
                    s_u1[64 + i + 1]
                } else {
                    F::new(0.0_f32)
                };
                let rhs_next = s_u1[96 + i + 1];

                if F::abs(b_cur) >= F::abs(a_next) {
                    if F::abs(b_cur) <= piv_tol {
                        s_fail[0] = 1u32;
                        fail_flag[0] = 1u32;
                        failed = true;
                    } else {
                        let inv_p = F::new(1.0_f32) / b_cur;
                        let mult = a_next * inv_p;
                        s_u2[i] = inv_p;
                        s_u2[32 + i] = c_cur;
                        s_u2[64 + i] = e_cur;
                        s_u2[96 + i] = rhs_cur;

                        b_cur = b_next - mult * c_cur;
                        c_cur = c_next - mult * e_cur;
                        e_cur = F::new(0.0_f32);
                        rhs_cur = rhs_next - mult * rhs_cur;
                    }
                } else if F::abs(a_next) <= piv_tol {
                    s_fail[0] = 1u32;
                    fail_flag[0] = 1u32;
                    failed = true;
                } else {
                    let inv_p = F::new(1.0_f32) / a_next;
                    let mult = b_cur * inv_p;
                    s_u2[i] = inv_p;
                    s_u2[32 + i] = b_next;
                    s_u2[64 + i] = c_next;
                    s_u2[96 + i] = rhs_next;

                    let nb = c_cur - mult * b_next;
                    let nc = e_cur - mult * c_next;
                    let ny = rhs_cur - mult * rhs_next;
                    b_cur = nb;
                    c_cur = nc;
                    e_cur = F::new(0.0_f32);
                    rhs_cur = ny;
                }
                if !failed {
                    i += 1;
                } else {
                    i = ns;
                }
            }
            if !failed && F::abs(b_cur) > piv_tol {
                let mut xp1 = rhs_cur / b_cur;
                let mut xp2 = F::new(0.0_f32);
                s_xred[ns - 1] = xp1;

                let mut back = ns - 1;
                while back > 0 {
                    let idx = back - 1;
                    let xv =
                        (s_u2[96 + idx] - s_u2[32 + idx] * xp1 - s_u2[64 + idx] * xp2) * s_u2[idx];
                    s_xred[idx] = xv;
                    xp2 = xp1;
                    xp1 = xv;
                    back -= 1;
                }
            } else {
                s_fail[0] = 1u32;
                fail_flag[0] = 1u32;
            }
        }
    }
    sync_cube();
    if s_fail[0] != 0u32 {
        terminate!();
    }

    // Step 4: Parallel SMEM-resident interior pivoted back-substitution across all np threads.
    if k < np {
        let len = r_idx - l_idx;
        let x_left = if k > 0 {
            s_xred[k - 1]
        } else {
            F::new(0.0_f32)
        };
        let x_right = if k < ns { s_xred[k] } else { F::new(0.0_f32) };
        if k < ns {
            x[base + r_idx] = x_right;
        }

        let mut rhs0 = x[base + l_idx];
        if k > 0 {
            rhs0 -= dl[base + l_idx] * x_left;
        }
        if len == 1 {
            if k < ns {
                rhs0 -= du[base + l_idx] * x_right;
            }
            x[base + l_idx] = rhs0 / d[base + l_idx];
        } else {
            let sbase = tid * PIV_CTA_SLOTS;
            let mut b_cur = d[base + l_idx];
            let mut c_cur = du[base + l_idx];
            let mut y_cur = rhs0;

            let mut j = 0usize;
            while j + 1 < len {
                let row_n = base + l_idx + j + 1;
                let a_next = dl[row_n];
                let b_next = d[row_n];
                let c_next = if j + 2 < len {
                    du[row_n]
                } else {
                    F::new(0.0_f32)
                };
                let mut y_next = x[row_n];
                if j + 2 == len && k < ns {
                    y_next -= du[row_n] * x_right;
                }

                let si = sbase + j;
                if F::abs(b_cur) >= F::abs(a_next) {
                    let inv_p = F::new(1.0_f32) / b_cur;
                    let mult = a_next * inv_p;
                    s_u0[si] = inv_p;
                    s_u1[si] = c_cur;
                    s_u2[si] = F::new(0.0_f32);
                    s_y[si] = y_cur;

                    b_cur = b_next - mult * c_cur;
                    c_cur = c_next;
                    y_cur = y_next - mult * y_cur;
                } else {
                    let inv_p = F::new(1.0_f32) / a_next;
                    let mult = b_cur * inv_p;
                    s_u0[si] = inv_p;
                    s_u1[si] = b_next;
                    s_u2[si] = c_next;
                    s_y[si] = y_next;

                    let nb = c_cur - mult * b_next;
                    let nc = -mult * c_next;
                    let ny = y_cur - mult * y_next;
                    b_cur = nb;
                    c_cur = nc;
                    y_cur = ny;
                }
                j += 1;
            }

            let mut xp1 = y_cur / b_cur;
            let mut xp2 = F::new(0.0_f32);
            x[base + r_idx - 1] = xp1;

            let mut back = len - 1;
            while back > 0 {
                let idx = back - 1;
                let si = sbase + idx;
                let xv = (s_y[si] - s_u1[si] * xp1 - s_u2[si] * xp2) * s_u0[si];
                x[base + l_idx + idx] = xv;
                xp2 = xp1;
                xp1 = xv;
                back -= 1;
            }
        }
    }
}

/// Stage 2 (shared by no-pivot & pivoted): assemble reduced separator system `(dl_red, d_red,
/// du_red, x_red)` directly from the contiguous 10-float `bounds` array (zero `red_packed`, zero
/// `unpack` launch).
/// Storage buffers: 5 (`bounds`, `dl_red`, `d_red`, `du_red`, `x_red`).
#[cube(launch_unchecked)]
fn gtsv2_sep_assemble_bounds_kernel<F: Float + CubeElement>(
    bounds: &[F],
    dl_red: &mut [F],
    d_red: &mut [F],
    du_red: &mut [F],
    x_red: &mut [F],
    batch_count: u32,
    num_sep: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let ns = num_sep as usize;
    if tid >= (batch_count as usize) * ns {
        terminate!();
    }
    let bidx = tid / ns;
    let k = tid % ns;
    let np = ns + 1;
    let pl = (bidx * np + k) * 10;
    let pr = (bidx * np + k + 1) * 10;

    let y_r = bounds[pl + 3];
    let u_r = bounds[pl + 4];
    let v_r = bounds[pl + 5];
    let dl_s = bounds[pl + 6];
    let d_s = bounds[pl + 7];
    let du_s = bounds[pl + 8];
    let rhs_s = bounds[pl + 9];

    let y_l = bounds[pr];
    let u_l = bounds[pr + 1];
    let v_l = bounds[pr + 2];

    dl_red[tid] = if k > 0 { -dl_s * u_r } else { F::new(0.0_f32) };
    d_red[tid] = d_s - dl_s * v_r - du_s * u_l;
    du_red[tid] = if k + 1 < ns {
        -du_s * v_l
    } else {
        F::new(0.0_f32)
    };
    x_red[tid] = rhs_s - dl_s * y_r - du_s * y_l;
}

/// Coalesced `16 × 16` SMEM-tiled GPU batched Thomas solver (no pivoting) for `batch_count >= 64`.
///
/// Each CTA of 64 threads stages 16 consecutive systems × 16 consecutive rows via 100%-coalesced
/// global loads/stores into padded shared memory (`8.7 KB` f64 / `4.4 KB` f32, WGSL-safe), runs
/// Thomas sweeps in SMEM, and writes `c_prime` in coalesced interleaved `(i * batch_count + b)`
/// layout. Storage buffers: 5 (`dl`, `d`, `du`, `c_prime`, `x`).
#[allow(clippy::manual_div_ceil)]
#[cube(launch_unchecked)]
fn gtsv2_thomas_tiled_kernel<F: Float + CubeElement>(
    dl: &[F],
    d: &[F],
    du: &[F],
    c_prime: &mut [F],
    x: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
) {
    let tile_b = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let bc = batch_count as usize;
    let b0 = tile_b * BAND_B_TILE;
    if b0 >= bc {
        terminate!();
    }
    let tid = UNIT_POS_X as usize; // 0..63
    let tx = tid % BAND_T_TILE; // 0..15 along row i
    let ty = tid / BAND_T_TILE; // 0..3 along system b
    let n = m as usize;
    let st = stride as usize;
    let mut active_b = bc - b0;
    if active_b > BAND_B_TILE {
        active_b = BAND_B_TILE;
    }

    let mut s_dl = Shared::<[F]>::new_slice(BAND_B_TILE * BAND_T_STRIDE);
    let mut s_d = Shared::<[F]>::new_slice(BAND_B_TILE * BAND_T_STRIDE);
    let mut s_du = Shared::<[F]>::new_slice(BAND_B_TILE * BAND_T_STRIDE);
    let mut s_x = Shared::<[F]>::new_slice(BAND_B_TILE * BAND_T_STRIDE);

    let mut cp_prev = F::new(0.0_f32);
    let mut x_prev = F::new(0.0_f32);

    // Forward sweep in tiles of 16 rows.
    let mut i0 = 0usize;
    while i0 < n {
        let mut t_len = n - i0;
        if t_len > BAND_T_TILE {
            t_len = BAND_T_TILE;
        }
        let mut lb = ty;
        while lb < active_b {
            if tx < t_len {
                let gi = (b0 + lb) * st + i0 + tx;
                let si = lb * BAND_T_STRIDE + tx;
                s_dl[si] = dl[gi];
                s_d[si] = d[gi];
                s_du[si] = du[gi];
                s_x[si] = x[gi];
            }
            lb += 4usize;
        }
        sync_cube();

        if tid < active_b {
            let b = b0 + tid;
            let row_base = tid * BAND_T_STRIDE;
            let mut t = 0usize;
            while t < t_len {
                let row = i0 + t;
                let si = row_base + t;
                let inv = if row == 0 {
                    F::new(1.0_f32) / s_d[si]
                } else {
                    F::new(1.0_f32) / (s_d[si] - s_dl[si] * cp_prev)
                };
                let cp = if row + 1 < n {
                    s_du[si] * inv
                } else {
                    F::new(0.0_f32)
                };
                let xv = if row == 0 {
                    s_x[si] * inv
                } else {
                    (s_x[si] - s_dl[si] * x_prev) * inv
                };
                c_prime[row * bc + b] = cp;
                s_x[si] = xv;
                cp_prev = cp;
                x_prev = xv;
                t += 1;
            }
        }
        sync_cube();

        lb = ty;
        while lb < active_b {
            if tx < t_len {
                let gi = (b0 + lb) * st + i0 + tx;
                x[gi] = s_x[lb * BAND_T_STRIDE + tx];
            }
            lb += 4usize;
        }
        sync_cube();
        i0 += BAND_T_TILE;
    }

    // Backward sweep in tiles of 16 rows from last tile down to 0.
    if n >= 2 {
        let num_tiles = (n + BAND_T_TILE - 1) / BAND_T_TILE;
        let mut ti = num_tiles;
        while ti > 0 {
            let tile_idx = ti - 1;
            let bi0 = tile_idx * BAND_T_TILE;
            let mut t_len = n - bi0;
            if t_len > BAND_T_TILE {
                t_len = BAND_T_TILE;
            }

            let mut lb = ty;
            while lb < active_b {
                if tx < t_len {
                    let gi = (b0 + lb) * st + bi0 + tx;
                    s_x[lb * BAND_T_STRIDE + tx] = x[gi];
                }
                lb += 4usize;
            }
            sync_cube();

            if tid < active_b {
                let b = b0 + tid;
                let row_base = tid * BAND_T_STRIDE;
                let mut t = t_len;
                while t > 0 {
                    let lt = t - 1;
                    let row = bi0 + lt;
                    if row + 1 < n {
                        let xv = s_x[row_base + lt] - c_prime[row * bc + b] * x_prev;
                        s_x[row_base + lt] = xv;
                        x_prev = xv;
                    } else {
                        x_prev = s_x[row_base + lt];
                    }
                    t -= 1;
                }
            }
            sync_cube();

            lb = ty;
            while lb < active_b {
                if tx < t_len {
                    let gi = (b0 + lb) * st + bi0 + tx;
                    x[gi] = s_x[lb * BAND_T_STRIDE + tx];
                }
                lb += 4usize;
            }
            sync_cube();
            ti -= 1;
        }
    }
}

/// 1-thread-per-system GPU partial-pivoted tridiagonal solver (handles zero diagonals cleanly).
/// Uses 1 packed scratch buffer `work` (`3 * batch_count * m`) for upper factor `(u0, u1, u2)`.
/// Storage buffers: 5 (`dl`, `d`, `du`, `work`, `x`).
#[cube(launch_unchecked)]
fn gtsv2_pivoted_batched_kernel<F: Float + CubeElement>(
    dl: &[F],
    d: &[F],
    du: &[F],
    work: &mut [F],
    x: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
) {
    let bidx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if bidx >= batch_count as usize {
        terminate!();
    }
    let n = m as usize;
    let base = bidx * (stride as usize);
    let wbase = bidx * n * 3;

    if n == 1 {
        x[base] /= d[base];
        terminate!();
    }

    // Active current row `i` coefficients `(b_cur, c_cur, e_cur, rhs_cur)`.
    let mut b_cur = d[base];
    let mut c_cur = du[base];
    let mut e_cur = F::new(0.0_f32);
    let mut rhs_cur = x[base];

    let mut i = 0usize;
    while i + 1 < n {
        let a_next = dl[base + i + 1];
        let b_next = d[base + i + 1];
        let c_next = if i + 2 < n {
            du[base + i + 1]
        } else {
            F::new(0.0_f32)
        };
        let rhs_next = x[base + i + 1];

        let wi = wbase + i * 3;
        if F::abs(b_cur) >= F::abs(a_next) {
            let inv_p = F::new(1.0_f32) / b_cur;
            let mult = a_next * inv_p;
            work[wi] = inv_p;
            work[wi + 1] = c_cur;
            work[wi + 2] = e_cur;
            x[base + i] = rhs_cur;

            b_cur = b_next - mult * c_cur;
            c_cur = c_next - mult * e_cur;
            e_cur = F::new(0.0_f32);
            rhs_cur = rhs_next - mult * rhs_cur;
        } else {
            // Pivot: swap row `i` and row `i + 1`.
            let inv_p = F::new(1.0_f32) / a_next;
            let mult = b_cur * inv_p;
            work[wi] = inv_p;
            work[wi + 1] = b_next;
            work[wi + 2] = c_next;
            x[base + i] = rhs_next;

            let new_b = c_cur - mult * b_next;
            let new_c = e_cur - mult * c_next;
            let new_rhs = rhs_cur - mult * rhs_next;
            b_cur = new_b;
            c_cur = new_c;
            e_cur = F::new(0.0_f32);
            rhs_cur = new_rhs;
        }
        i += 1;
    }

    // Last row `n - 1`
    let mut x_p1 = rhs_cur / b_cur;
    let mut x_p2 = F::new(0.0_f32);
    x[base + n - 1] = x_p1;

    let mut back = n - 1;
    while back > 0 {
        let idx = back - 1;
        let wi = wbase + idx * 3;
        let inv_u0 = work[wi];
        let u1 = work[wi + 1];
        let u2 = work[wi + 2];
        let val = (x[base + idx] - u1 * x_p1 - u2 * x_p2) * inv_u0;
        x[base + idx] = val;
        x_p2 = x_p1;
        x_p1 = val;
        back -= 1;
    }
}

/// Solves `batch_count` independent real `m × m` tridiagonal linear systems `T⁽ᵏ⁾ x⁽ᵏ⁾ = b⁽ᵏ⁾`
/// in place on the GPU without pivoting (`cusparseDgtsv2_nopivot` /
/// `cusparseDgtsv2StridedBatch` no-pivot equivalent).
///
/// Automatically dispatches across four GPU algorithmic tiers based on `(m, batch_count)`:
/// 1. `m <= 256`: zero-allocation single-CTA-per-system shared-memory Parallel Cyclic Reduction
///    (PCR) in `O(m log₂ m)` work and `O(log₂ m)` depth.
/// 2. `257 <= m <= 1024`: zero-allocation single-CTA-per-system Wang-style two-sided register
///    Thomas elimination combined with a shared-memory PCR solve on the reduced `(p - 1)`
///    separator system (`128` or `256` threads per CTA).
/// 3. `m > 1024` and `batch_count >= 64`: coalesced `16 × 16` shared-memory tiled batched Thomas
///    algorithm in `O(m)` work per system using an interleaved `c'` workspace.
/// 4. `m > 1024` and `batch_count < 64`: recursive boundary-only separator partitioning
///    (stride `33`), reducing interior partitions via two-sided register Thomas, recursively
///    solving the reduced separator tridiagonal system, and recovering interiors via
///    shared-memory back-substitution.
///
/// Because no pivoting is performed, this routine is intended for diagonally dominant or
/// symmetric positive-definite tridiagonal systems (e.g., 1D/ADI finite-difference sweeps and
/// cubic splines). For indefinite or zero-diagonal systems, use [`gtsv2_strided_batch`].
///
/// # Parameters
///
/// - `client`: Compute client used to allocate temporary workspaces (for `m > 1024`) and launch
///   GPU kernels.
/// - `m`: Dimension of each `m × m` tridiagonal system. If `m == 0`, returns `Ok(())` immediately.
/// - `dl`: Subdiagonal device vector; for system `k`, entries `k * batch_stride + 1 .. k * batch_stride + m`
///   hold the lower diagonal `T[i, i - 1]`. Entry `dl[k * batch_stride]` is ignored. Not modified.
/// - `d`: Main diagonal device vector; for system `k`, entries `k * batch_stride .. k * batch_stride + m`
///   hold `T[i, i]`. Not modified.
/// - `du`: Superdiagonal device vector; for system `k`, entries `k * batch_stride .. k * batch_stride + m - 1`
///   hold `T[i, i + 1]`. Entry `du[k * batch_stride + m - 1]` is ignored. Not modified.
/// - `x`: In-place right-hand side and solution device vector; on entry, holds `b⁽ᵏ⁾` at offset
///   `k * batch_stride`, and on return is overwritten in place with `x⁽ᵏ⁾`.
/// - `batch_count`: Number of independent tridiagonal systems to solve. If `batch_count == 0`,
///   returns `Ok(())` immediately.
/// - `batch_stride`: Element stride between consecutive systems in `dl`, `d`, `du`, and `x`
///   (must satisfy `batch_stride >= m` when `m > 0 && batch_count > 0`).
///
/// # Returns
///
/// `Ok(())` after launching the solver kernels; solutions are written in place into `x`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `batch_stride < m` or if any of `dl`, `d`, `du`,
///   or `x` has length smaller than `(batch_count - 1) * batch_stride + m`.
///
/// # References
///
/// - R. W. Hockney & C. R. Jesshope (1981), *Parallel Computers: Architecture, Programming and
///   Algorithms*, Adam Hilger (Parallel Cyclic Reduction).
/// - H. H. Wang (1981), *A Parallel Method for Tridiagonal Equations*, ACM Trans. Math. Softw.
///   7(2), 170–183.
/// - Y. Zhang, J. Cohen & J. D. Owens (2010), *Fast Tridiagonal Solvers on the GPU*, PPoPP '10,
///   127–136.
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations*, 4th ed., §4.3.1.
#[allow(clippy::too_many_arguments)]
pub fn gtsv2_nopivot_strided_batch<F: Float + CubeElement>(
    client: &Client,
    m: usize,
    dl: &DeviceVec<F>,
    d: &DeviceVec<F>,
    du: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    batch_count: usize,
    batch_stride: usize,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "gtsv2_nopivot_strided_batch")?;
    validate_tridiag_dims(
        "gtsv2_nopivot_strided_batch",
        m,
        batch_count,
        batch_stride,
        dl.len(),
        d.len(),
        du.len(),
        x.len(),
    )?;
    if m == 0 || batch_count == 0 {
        return Ok(());
    }

    // Small systems (m <= 256, any batch count): zero-alloc 1-CTA-per-system SMEM PCR.
    if m <= PCR_SMEM_MAX_N {
        unsafe {
            gtsv2_pcr_smem_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(batch_count),
                CubeDim::new_1d(PCR_SMEM_MAX_N as u32),
                dl.as_arg(),
                d.as_arg(),
                du.as_arg(),
                x.as_arg(),
                m as u32,
                batch_stride as u32,
                batch_count as u32,
            );
        }
        return Ok(());
    }

    // Medium systems (257 <= m <= 1024, any batch count): zero-alloc 1-CTA-per-system
    // 2-sided register-Thomas + SMEM-PCR Wang solver (full GPU occupancy on batched 1024×1024).
    if m <= WANG_CTA_MAX_N {
        let (p_parts, work_cap) = if m >= 512 {
            (256u32, 772u32)
        } else {
            (128u32, 388u32)
        };
        unsafe {
            gtsv2_nopivot_cta_wang_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(batch_count),
                CubeDim::new_1d(p_parts),
                dl.as_arg(),
                d.as_arg(),
                du.as_arg(),
                x.as_arg(),
                m as u32,
                batch_stride as u32,
                batch_count as u32,
                p_parts,
                work_cap,
            );
        }
        return Ok(());
    }

    // Large batched systems (m > 1024, batch_count >= 64): coalesced 16×16 SMEM-tiled Thomas.
    if batch_count >= 64 {
        let c_prime = DeviceVec::<F>::uninit(client, batch_count * m);
        let num_tiles = batch_count.div_ceil(BAND_B_TILE);
        unsafe {
            gtsv2_thomas_tiled_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(num_tiles),
                CubeDim::new_1d(64),
                dl.as_arg(),
                d.as_arg(),
                du.as_arg(),
                c_prime.as_arg(),
                x.as_arg(),
                m as u32,
                batch_stride as u32,
                batch_count as u32,
            );
        }
        return Ok(());
    }

    // Large single/small-batch tridiagonal system (m > 1024): exact boundary-only separator
    // partitioning (2-sided register Thomas -> direct bounds assembly -> recursive solve ->
    // SMEM-resident interior back-substitution). Zero `yuv`, zero `work_cp`, zero `red_packed`.
    let num_parts = m.div_ceil(NOPIV_SEP_STEP);
    let num_sep = num_parts - 1;
    let total_parts = batch_count * num_parts;
    let total_sep = batch_count * num_sep;

    let bounds = DeviceVec::<F>::uninit(client, total_parts * 10);
    let dl_red = DeviceVec::<F>::uninit(client, total_sep);
    let d_red = DeviceVec::<F>::uninit(client, total_sep);
    let du_red = DeviceVec::<F>::uninit(client, total_sep);
    let mut x_red = DeviceVec::<F>::uninit(client, total_sep);

    let (c1, d1) = grid_2d_for_threads(total_parts, WORKGROUP_SIZE);
    let (c2, d2) = grid_2d_for_threads(total_sep, WORKGROUP_SIZE);
    let (c3, d3) = grid_2d_for_threads(total_parts, SEP_CTA_SIZE as u32);
    unsafe {
        gtsv2_sep_elim_nopivot_bounds_kernel::launch_unchecked::<F>(
            client,
            c1,
            d1,
            dl.as_arg(),
            d.as_arg(),
            du.as_arg(),
            x.as_arg(),
            bounds.as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
            NOPIV_SEP_STEP as u32,
            num_parts as u32,
        );
        gtsv2_sep_assemble_bounds_kernel::launch_unchecked::<F>(
            client,
            c2,
            d2,
            bounds.as_arg(),
            dl_red.as_arg(),
            d_red.as_arg(),
            du_red.as_arg(),
            x_red.as_arg(),
            batch_count as u32,
            num_sep as u32,
        );
    }

    gtsv2_nopivot_strided_batch(
        client,
        num_sep,
        &dl_red,
        &d_red,
        &du_red,
        &mut x_red,
        batch_count,
        num_sep,
    )?;

    unsafe {
        gtsv2_sep_backsub_nopivot_smem_kernel::launch_unchecked::<F>(
            client,
            c3,
            d3,
            dl.as_arg(),
            d.as_arg(),
            du.as_arg(),
            x_red.as_arg(),
            x.as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
            NOPIV_SEP_STEP as u32,
            num_parts as u32,
        );
    }
    Ok(())
}

/// Solves a single real `m × m` tridiagonal linear system `T x = b` in place on the GPU without
/// pivoting (`cusparseDgtsv2_nopivot`).
///
/// Convenience wrapper around [`gtsv2_nopivot_strided_batch`] with `batch_count = 1` and
/// `batch_stride = m`, selecting shared-memory PCR (`m <= 256`), single-CTA Wang two-sided
/// Thomas + PCR (`257 <= m <= 1024`), or recursive boundary-only separator partitioning
/// (`m > 1024`).
///
/// Intended for diagonally dominant or symmetric positive-definite tridiagonal matrices; for
/// indefinite or zero-diagonal systems, use [`gtsv2`].
///
/// # Parameters
///
/// - `client`: Compute client used to allocate temporary workspaces (for `m > 1024`) and launch
///   GPU kernels.
/// - `m`: System dimension. If `m == 0`, returns `Ok(())` immediately.
/// - `dl`: Subdiagonal [`DeviceVec`] of length at least `m`; entries `1..m` hold `T[i, i - 1]`
///   and `dl[0]` is ignored. Not modified.
/// - `d`: Main diagonal [`DeviceVec`] of length at least `m` holding `T[i, i]`. Not modified.
/// - `du`: Superdiagonal [`DeviceVec`] of length at least `m`; entries `0..m - 1` hold
///   `T[i, i + 1]` and `du[m - 1]` is ignored. Not modified.
/// - `x`: In-place right-hand side and solution [`DeviceVec`] of length at least `m`; holds `b`
///   on entry and is overwritten in place with `x`.
///
/// # Returns
///
/// `Ok(())` after launching the solver kernels; the solution overwrites `x` in place.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `m > 0` and any of `dl`, `d`, `du`, or `x` has
///   length smaller than `m`.
///
/// # References
///
/// - R. W. Hockney & C. R. Jesshope (1981), *Parallel Computers: Architecture, Programming and
///   Algorithms*, Adam Hilger.
/// - H. H. Wang (1981), *A Parallel Method for Tridiagonal Equations*, ACM Trans. Math. Softw.
///   7(2), 170–183.
/// - Y. Zhang, J. Cohen & J. D. Owens (2010), *Fast Tridiagonal Solvers on the GPU*, PPoPP '10,
///   127–136.
pub fn gtsv2_nopivot<F: Float + CubeElement>(
    client: &Client,
    m: usize,
    dl: &DeviceVec<F>,
    d: &DeviceVec<F>,
    du: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "gtsv2_nopivot")?;
    gtsv2_nopivot_strided_batch(client, m, dl, d, du, x, 1, m)
}

/// Asynchronous multi-level SMEM-resident pivoted separator recursion sharing a single device
/// `fail_flag` (zero mid-pipeline host syncs; leaves `x` untouched if any level triggers fallback).
#[allow(clippy::too_many_arguments)]
fn gtsv2_pivoted_sep_recursive<F: Float + CubeElement>(
    client: &Client,
    m: usize,
    dl: &DeviceVec<F>,
    d: &DeviceVec<F>,
    du: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    batch_count: usize,
    batch_stride: usize,
    fail_flag: &DeviceVec<u32>,
) -> Result<()> {
    if m <= PIV_SMEM_MAX_N {
        unsafe {
            gtsv2_pivoted_smem_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(batch_count),
                CubeDim::new_1d(1),
                dl.as_arg(),
                d.as_arg(),
                du.as_arg(),
                fail_flag.as_arg(),
                x.as_arg(),
                m as u32,
                batch_stride as u32,
                batch_count as u32,
            );
        }
        return Ok(());
    }
    if m <= PIV_CTA_MAX_N {
        unsafe {
            gtsv2_piv_wang_cta_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(batch_count),
                CubeDim::new_1d(PIV_CTA_THREADS as u32),
                dl.as_arg(),
                d.as_arg(),
                du.as_arg(),
                fail_flag.as_arg(),
                x.as_arg(),
                m as u32,
                batch_stride as u32,
                batch_count as u32,
            );
        }
        return Ok(());
    }

    // Adaptive stride & SMEM-safe CTA sizing (always <= 16 KB SMEM for WebGPU/WGSL portability):
    // - f64 large (m > 8192): step = 9, CTA = 64 (16 KB SMEM) halves serial FP64 divisions and
    //   doubles Level-0 parallelism while Level 1 (step = 16) still reaches the <= 512 base case
    //   in 2 recursion levels (e.g. 65536 -> 7281 -> 455).
    // - f64 medium (m <= 8192): step = 16, CTA = 32 (15.36 KB SMEM).
    // - f32 (all m > 512): step = 16, CTA = 64 (15.36 KB SMEM, 2 warps/CTA).
    let (part_step, slots, backsub_cta) = if core::mem::size_of::<F>() > 4 {
        if m > 8192 {
            (PIV_SEP_STEP_FINE, PIV_SEP_SLOTS_FINE, SEP_CTA_SIZE_WIDE)
        } else {
            (PIV_SEP_STEP_COARSE, PIV_SEP_SLOTS_COARSE, SEP_CTA_SIZE)
        }
    } else {
        (PIV_SEP_STEP_COARSE, PIV_SEP_SLOTS_COARSE, SEP_CTA_SIZE_WIDE)
    };

    let num_parts = m.div_ceil(part_step);
    let num_sep = num_parts - 1;
    let total_parts = batch_count * num_parts;
    let total_sep = batch_count * num_sep;

    let bounds = DeviceVec::<F>::uninit(client, total_parts * 10);
    let dl_red = DeviceVec::<F>::uninit(client, total_sep);
    let d_red = DeviceVec::<F>::uninit(client, total_sep);
    let du_red = DeviceVec::<F>::uninit(client, total_sep);
    let mut x_red = DeviceVec::<F>::uninit(client, total_sep);

    let (c_elim, d_elim) = grid_2d_for_threads(total_parts, WORKGROUP_SIZE);
    let (c_parts, d_parts) = grid_2d_for_threads(total_parts, backsub_cta as u32);
    let (c_sep, d_sep) = grid_2d_for_threads(total_sep, WORKGROUP_SIZE);
    unsafe {
        gtsv2_piv_sep_elim_reg_kernel::launch_unchecked::<F>(
            client,
            c_elim,
            d_elim,
            dl.as_arg(),
            d.as_arg(),
            du.as_arg(),
            x.as_arg(),
            bounds.as_arg(),
            fail_flag.as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
            num_parts as u32,
            part_step,
        );
        gtsv2_sep_assemble_bounds_kernel::launch_unchecked::<F>(
            client,
            c_sep,
            d_sep,
            bounds.as_arg(),
            dl_red.as_arg(),
            d_red.as_arg(),
            du_red.as_arg(),
            x_red.as_arg(),
            batch_count as u32,
            num_sep as u32,
        );
    }

    gtsv2_pivoted_sep_recursive(
        client,
        num_sep,
        &dl_red,
        &d_red,
        &du_red,
        &mut x_red,
        batch_count,
        num_sep,
        fail_flag,
    )?;

    unsafe {
        gtsv2_piv_sep_backsub_smem_kernel::launch_unchecked::<F>(
            client,
            c_parts,
            d_parts,
            dl.as_arg(),
            d.as_arg(),
            du.as_arg(),
            x_red.as_arg(),
            fail_flag.as_arg(),
            x.as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
            num_parts as u32,
            part_step,
            slots,
            backsub_cta,
        );
    }
    Ok(())
}

/// Solves `batch_count` independent real `m × m` tridiagonal linear systems `T⁽ᵏ⁾ x⁽ᵏ⁾ = b⁽ᵏ⁾`
/// in place on the GPU with partial pivoting (`cusparseDgtsv2StridedBatch`).
///
/// Numerically stable even for non-diagonally-dominant, indefinite, or zero-diagonal tridiagonal
/// systems. Automatically selects between two GPU strategies based on `(m, batch_count)`:
/// 1. `m > 32` and `batch_count < 64`: asynchronous multi-level separator-partitioned partial
///    pivoting (stride `9`, base case `m <= 32` in shared memory) guarded by a single device
///    failure flag (pivot tolerance `1e-12`). If any interior sub-block is nearly singular, `x`
///    is left untouched and execution transparently falls back to strategy 2.
/// 2. Otherwise (or on fallback): one thread per system performing partial-pivoted Gaussian
///    elimination `P T = L U`, storing the 3 upper-factor diagonals `(u₀, u₁, u₂)` (accounting
///    for 2nd-superdiagonal fill-in induced by row interchanges) before back-substitution.
///
/// # Parameters
///
/// - `client`: Compute client used to allocate temporary factor/separator workspaces, launch GPU
///   kernels, and read the trailing fallback flag (when `m > 32 && batch_count < 64`).
/// - `m`: Dimension of each `m × m` tridiagonal system. If `m == 0`, returns `Ok(())` immediately.
/// - `dl`: Subdiagonal [`DeviceVec`]; for system `k`, entries `k * batch_stride + 1 .. k * batch_stride + m`
///   hold `T[i, i - 1]`. Entry `dl[k * batch_stride]` is ignored. Not modified.
/// - `d`: Main diagonal [`DeviceVec`]; for system `k`, entries `k * batch_stride .. k * batch_stride + m`
///   hold `T[i, i]`. Not modified.
/// - `du`: Superdiagonal [`DeviceVec`]; for system `k`, entries `k * batch_stride .. k * batch_stride + m - 1`
///   hold `T[i, i + 1]`. Entry `du[k * batch_stride + m - 1]` is ignored. Not modified.
/// - `x`: In-place right-hand side and solution [`DeviceVec`]; on entry, holds `b⁽ᵏ⁾` at offset
///   `k * batch_stride`, and on return is overwritten in place with `x⁽ᵏ⁾`.
/// - `batch_count`: Number of independent tridiagonal systems to solve. If `batch_count == 0`,
///   returns `Ok(())` immediately.
/// - `batch_stride`: Element stride between consecutive systems in `dl`, `d`, `du`, and `x`
///   (must satisfy `batch_stride >= m` when `m > 0 && batch_count > 0`).
///
/// # Returns
///
/// `Ok(())` once the pivoted solve completes; solutions overwrite `x` in place.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `batch_stride < m` or if any of `dl`, `d`, `du`,
///   or `x` has length smaller than `(batch_count - 1) * batch_stride + m`.
/// - [`LibreSparseError::DeviceError`] if reading back the separator-path fallback flag fails on
///   the device (only possible when `m > 32 && batch_count < 64`).
///
/// # References
///
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations*, 4th ed., §4.3.2 (Gaussian
///   Elimination with Partial Pivoting for Banded Systems).
/// - H. H. Wang (1981), *A Parallel Method for Tridiagonal Equations*, ACM Trans. Math. Softw.
///   7(2), 170–183.
/// - Y. Zhang, J. Cohen & J. D. Owens (2010), *Fast Tridiagonal Solvers on the GPU*, PPoPP '10,
///   127–136.
#[allow(clippy::too_many_arguments)]
pub fn gtsv2_strided_batch<F: Float + CubeElement>(
    client: &Client,
    m: usize,
    dl: &DeviceVec<F>,
    d: &DeviceVec<F>,
    du: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    batch_count: usize,
    batch_stride: usize,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "gtsv2_strided_batch")?;
    validate_tridiag_dims(
        "gtsv2_strided_batch",
        m,
        batch_count,
        batch_stride,
        dl.len(),
        d.len(),
        du.len(),
        x.len(),
    )?;
    if m == 0 || batch_count == 0 {
        return Ok(());
    }

    // Parallel SMEM-resident separator-partitioned pivoted solver for large single / small-batch
    // systems. Runs asynchronously across all recursion levels with a single trailing device flag
    // check, leaving `x` untouched on rare singular sub-block fallback.
    if m > PIV_SMEM_MAX_N && batch_count < 64 {
        let fail_flag = DeviceVec::<u32>::zeros(client, 1);
        gtsv2_pivoted_sep_recursive(
            client,
            m,
            dl,
            d,
            du,
            x,
            batch_count,
            batch_stride,
            &fail_flag,
        )?;
        if fail_flag.to_vec(client)?[0] == 0 {
            return Ok(());
        }
    }

    let work = DeviceVec::<F>::uninit(client, batch_count * m * 3);
    let (cnt, dim) = grid_2d_for_threads(batch_count, WORKGROUP_SIZE);
    unsafe {
        gtsv2_pivoted_batched_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            dl.as_arg(),
            d.as_arg(),
            du.as_arg(),
            work.as_arg(),
            x.as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
        );
    }
    Ok(())
}

/// Solves a single real `m × m` tridiagonal linear system `T x = b` in place on the GPU with
/// partial pivoting (`cusparseDgtsv2`).
///
/// Convenience wrapper around [`gtsv2_strided_batch`] with `batch_count = 1` and
/// `batch_stride = m`. Numerically stable even for indefinite or zero-diagonal tridiagonal
/// matrices, using multi-level separator-partitioned partial pivoting for `m > 32` with
/// automatic fallback to full partial-pivoted elimination storing `(u₀, u₁, u₂)`.
///
/// # Parameters
///
/// - `client`: Compute client used to allocate temporary workspaces and launch GPU kernels.
/// - `m`: System dimension. If `m == 0`, returns `Ok(())` immediately.
/// - `dl`: Subdiagonal [`DeviceVec`] of length at least `m`; entries `1..m` hold `T[i, i - 1]`
///   and `dl[0]` is ignored. Not modified.
/// - `d`: Main diagonal [`DeviceVec`] of length at least `m` holding `T[i, i]`. Not modified.
/// - `du`: Superdiagonal [`DeviceVec`] of length at least `m`; entries `0..m - 1` hold
///   `T[i, i + 1]` and `du[m - 1]` is ignored. Not modified.
/// - `x`: In-place right-hand side and solution [`DeviceVec`] of length at least `m`; holds `b`
///   on entry and is overwritten in place with `x`.
///
/// # Returns
///
/// `Ok(())` once the pivoted solve completes; the solution overwrites `x` in place.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `m > 0` and any of `dl`, `d`, `du`, or `x` has
///   length smaller than `m`.
/// - [`LibreSparseError::DeviceError`] if reading back the separator-path fallback flag fails on
///   the device (for `m > 32`).
///
/// # References
///
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations*, 4th ed., §4.3.2.
/// - H. H. Wang (1981), *A Parallel Method for Tridiagonal Equations*, ACM Trans. Math. Softw.
///   7(2), 170–183.
pub fn gtsv2<F: Float + CubeElement>(
    client: &Client,
    m: usize,
    dl: &DeviceVec<F>,
    d: &DeviceVec<F>,
    du: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "gtsv2")?;
    gtsv2_strided_batch(client, m, dl, d, du, x, 1, m)
}

// ============================================================================
// 2. Complex Tridiagonal Solvers (zgtsv2_nopivot*, zgtsv2*)
// ============================================================================

/// Pack complex `(dl, d, du)` into one interleaved buffer `[a_r, a_i, b_r, b_i, c_r, c_i]` per
/// entry (`6 * m * batch_count`) so complex solvers stay <= 4 storage buffers on WebGPU/WGSL.
#[cube(launch_unchecked)]
fn ztridiag_pack_diags_kernel<F: Float + CubeElement>(
    src_re: &[F],
    src_im: &[F],
    packed: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
    slot: u32,
    #[comptime] zero_first: bool,
    #[comptime] zero_last: bool,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let n = m as usize;
    let total = n * (batch_count as usize);
    if tid < total {
        let bidx = tid / n;
        let i = tid % n;
        let src = bidx * (stride as usize) + i;
        let dst = tid * 6 + (slot as usize) * 2;
        if (zero_first && i == 0) || (zero_last && i + 1 == n) {
            packed[dst] = F::new(0.0_f32);
            packed[dst + 1] = F::new(0.0_f32);
        } else {
            packed[dst] = src_re[src];
            packed[dst + 1] = src_im[src];
        }
    }
}

/// Complex batched Thomas (no pivoting). Storage buffers: 4 (`packed_diag`, `work`, `x_re`, `x_im`).
#[cube(launch_unchecked)]
fn zgtsv2_thomas_batched_kernel<F: Float + CubeElement>(
    packed_diag: &[F],
    work: &mut [F],
    x_re: &mut [F],
    x_im: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
) {
    let bidx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if bidx >= batch_count as usize {
        terminate!();
    }
    let n = m as usize;
    let base = bidx * (stride as usize);
    let pbase = bidx * n * 6;
    let wbase = bidx * n * 2;

    let d0r = packed_diag[pbase + 2];
    let d0i = packed_diag[pbase + 3];
    let denom0 = d0r * d0r + d0i * d0i;
    let inv0 = F::new(1.0_f32) / denom0;
    let u0r = packed_diag[pbase + 4];
    let u0i = packed_diag[pbase + 5];
    let mut cpr = (u0r * d0r + u0i * d0i) * inv0;
    let mut cpi = (u0i * d0r - u0r * d0i) * inv0;
    let b0r = x_re[base];
    let b0i = x_im[base];
    let mut xpr = (b0r * d0r + b0i * d0i) * inv0;
    let mut xpi = (b0i * d0r - b0r * d0i) * inv0;
    work[wbase] = cpr;
    work[wbase + 1] = cpi;
    x_re[base] = xpr;
    x_im[base] = xpi;

    let mut i = 1usize;
    while i < n {
        let pi = pbase + i * 6;
        let ar = packed_diag[pi];
        let ai = packed_diag[pi + 1];
        let dr = packed_diag[pi + 2] - (ar * cpr - ai * cpi);
        let di = packed_diag[pi + 3] - (ar * cpi + ai * cpr);
        let inv = F::new(1.0_f32) / (dr * dr + di * di);

        let ur = packed_diag[pi + 4];
        let ui = packed_diag[pi + 5];
        let ncpr = (ur * dr + ui * di) * inv;
        let ncpi = (ui * dr - ur * di) * inv;

        let rr = x_re[base + i] - (ar * xpr - ai * xpi);
        let ri = x_im[base + i] - (ar * xpi + ai * xpr);
        let nxpr = (rr * dr + ri * di) * inv;
        let nxpi = (ri * dr - rr * di) * inv;

        work[wbase + i * 2] = ncpr;
        work[wbase + i * 2 + 1] = ncpi;
        x_re[base + i] = nxpr;
        x_im[base + i] = nxpi;
        cpr = ncpr;
        cpi = ncpi;
        xpr = nxpr;
        xpi = nxpi;
        i += 1;
    }

    if n >= 2 {
        let mut back = n - 1;
        while back > 0 {
            let idx = back - 1;
            let cr = work[wbase + idx * 2];
            let ci = work[wbase + idx * 2 + 1];
            let nr = x_re[base + idx] - (cr * xpr - ci * xpi);
            let ni = x_im[base + idx] - (cr * xpi + ci * xpr);
            x_re[base + idx] = nr;
            x_im[base + idx] = ni;
            xpr = nr;
            xpi = ni;
            back -= 1;
        }
    }
}

/// Complex batched partial-pivoted tridiagonal solver. Storage buffers: 4 (`packed_diag`, `work`, `x_re`, `x_im`).
#[cube(launch_unchecked)]
fn zgtsv2_pivoted_batched_kernel<F: Float + CubeElement>(
    packed_diag: &[F],
    work: &mut [F],
    x_re: &mut [F],
    x_im: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
) {
    let bidx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if bidx >= batch_count as usize {
        terminate!();
    }
    let n = m as usize;
    let base = bidx * (stride as usize);
    let pbase = bidx * n * 6;
    let wbase = bidx * n * 6;

    if n == 1 {
        let dr = packed_diag[pbase + 2];
        let di = packed_diag[pbase + 3];
        let inv = F::new(1.0_f32) / (dr * dr + di * di);
        let br = x_re[base];
        let bi = x_im[base];
        x_re[base] = (br * dr + bi * di) * inv;
        x_im[base] = (bi * dr - br * di) * inv;
        terminate!();
    }

    let mut bcr = packed_diag[pbase + 2];
    let mut bci = packed_diag[pbase + 3];
    let mut ccr = packed_diag[pbase + 4];
    let mut cci = packed_diag[pbase + 5];
    let mut ecr = F::new(0.0_f32);
    let mut eci = F::new(0.0_f32);
    let mut rcr = x_re[base];
    let mut rci = x_im[base];

    let mut i = 0usize;
    while i + 1 < n {
        let pn = pbase + (i + 1) * 6;
        let anr = packed_diag[pn];
        let ani = packed_diag[pn + 1];
        let bnr = packed_diag[pn + 2];
        let bni = packed_diag[pn + 3];
        let cnr = packed_diag[pn + 4];
        let cni = packed_diag[pn + 5];
        let rnr = x_re[base + i + 1];
        let rni = x_im[base + i + 1];

        let wi = wbase + i * 6;
        let norm_b = bcr * bcr + bci * bci;
        let norm_a = anr * anr + ani * ani;
        if norm_b >= norm_a {
            let inv = F::new(1.0_f32) / norm_b;
            let mr = (anr * bcr + ani * bci) * inv;
            let mi = (ani * bcr - anr * bci) * inv;
            work[wi] = bcr;
            work[wi + 1] = bci;
            work[wi + 2] = ccr;
            work[wi + 3] = cci;
            work[wi + 4] = ecr;
            work[wi + 5] = eci;
            x_re[base + i] = rcr;
            x_im[base + i] = rci;

            let nb_r = bnr - (mr * ccr - mi * cci);
            let nb_i = bni - (mr * cci + mi * ccr);
            let nc_r = cnr - (mr * ecr - mi * eci);
            let nc_i = cni - (mr * eci + mi * ecr);
            let nr_r = rnr - (mr * rcr - mi * rci);
            let nr_i = rni - (mr * rci + mi * rcr);
            bcr = nb_r;
            bci = nb_i;
            ccr = nc_r;
            cci = nc_i;
            ecr = F::new(0.0_f32);
            eci = F::new(0.0_f32);
            rcr = nr_r;
            rci = nr_i;
        } else {
            let inv = F::new(1.0_f32) / norm_a;
            let mr = (bcr * anr + bci * ani) * inv;
            let mi = (bci * anr - bcr * ani) * inv;
            work[wi] = anr;
            work[wi + 1] = ani;
            work[wi + 2] = bnr;
            work[wi + 3] = bni;
            work[wi + 4] = cnr;
            work[wi + 5] = cni;
            x_re[base + i] = rnr;
            x_im[base + i] = rni;

            let nb_r = ccr - (mr * bnr - mi * bni);
            let nb_i = cci - (mr * bni + mi * bnr);
            let nc_r = ecr - (mr * cnr - mi * cni);
            let nc_i = eci - (mr * cni + mi * cnr);
            let nr_r = rcr - (mr * rnr - mi * rni);
            let nr_i = rci - (mr * rni + mi * rnr);
            bcr = nb_r;
            bci = nb_i;
            ccr = nc_r;
            cci = nc_i;
            ecr = F::new(0.0_f32);
            eci = F::new(0.0_f32);
            rcr = nr_r;
            rci = nr_i;
        }
        i += 1;
    }

    let inv_last = F::new(1.0_f32) / (bcr * bcr + bci * bci);
    let mut x1r = (rcr * bcr + rci * bci) * inv_last;
    let mut x1i = (rci * bcr - rcr * bci) * inv_last;
    let mut x2r = F::new(0.0_f32);
    let mut x2i = F::new(0.0_f32);
    x_re[base + n - 1] = x1r;
    x_im[base + n - 1] = x1i;

    let mut back = n - 1;
    while back > 0 {
        let idx = back - 1;
        let wi = wbase + idx * 6;
        let u0r = work[wi];
        let u0i = work[wi + 1];
        let u1r = work[wi + 2];
        let u1i = work[wi + 3];
        let u2r = work[wi + 4];
        let u2i = work[wi + 5];
        let rr = x_re[base + idx] - (u1r * x1r - u1i * x1i) - (u2r * x2r - u2i * x2i);
        let ri = x_im[base + idx] - (u1r * x1i + u1i * x1r) - (u2r * x2i + u2i * x2r);
        let inv = F::new(1.0_f32) / (u0r * u0r + u0i * u0i);
        let vr = (rr * u0r + ri * u0i) * inv;
        let vi = (ri * u0r - rr * u0i) * inv;
        x_re[base + idx] = vr;
        x_im[base + idx] = vi;
        x2r = x1r;
        x2i = x1i;
        x1r = vr;
        x1i = vi;
        back -= 1;
    }
}

fn pack_complex_tridiag<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    dl: &ComplexDeviceVec<F>,
    d: &ComplexDeviceVec<F>,
    du: &ComplexDeviceVec<F>,
    batch_count: usize,
    batch_stride: usize,
) -> Result<DeviceVec<F>> {
    let total = batch_count * m;
    let packed = DeviceVec::<F>::uninit(client, total * 6);
    let (cnt, dim) = grid_2d_for_threads(total, WORKGROUP_SIZE);
    unsafe {
        ztridiag_pack_diags_kernel::launch_unchecked::<F>(
            client,
            cnt.clone(),
            dim,
            dl.re().as_arg(),
            dl.im().as_arg(),
            packed.as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
            0u32,
            true,
            false,
        );
        ztridiag_pack_diags_kernel::launch_unchecked::<F>(
            client,
            cnt.clone(),
            dim,
            d.re().as_arg(),
            d.im().as_arg(),
            packed.as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
            1u32,
            false,
            false,
        );
        ztridiag_pack_diags_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            du.re().as_arg(),
            du.im().as_arg(),
            packed.as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
            2u32,
            false,
            true,
        );
    }
    Ok(packed)
}

/// Solves `batch_count` independent complex `m × m` tridiagonal linear systems
/// `T⁽ᵏ⁾ x⁽ᵏ⁾ = b⁽ᵏ⁾` in place on the GPU without pivoting (`cusparseZgtsv2_nopivot` /
/// strided-batch equivalent).
///
/// Operates on split-SoA [`ComplexDeviceVec`] inputs. To remain within WebGPU/WGSL storage-buffer
/// binding limits (`<= 4` storage buffers per kernel), packs `(dl, d, du)` into a single
/// interleaved real/imaginary buffer (`6 * batch_count * m` scalars, zeroing out-of-band boundary
/// entries `dl[0]` and `du[m - 1]` per system) and runs one-thread-per-system complex Thomas
/// elimination (forward sweep storing complex `c'` in a `2 * batch_count * m` workspace followed
/// by back-substitution) in `O(m)` work per system.
///
/// Intended for diagonally dominant or non-singular well-pivoted complex tridiagonal systems
/// (e.g., Helmholtz / Schrödinger Crank–Nicolson ADI sweeps). For indefinite or zero-diagonal
/// systems, use [`zgtsv2_strided_batch`].
///
/// # Parameters
///
/// - `client`: Compute client used to allocate the packed diagonal and `c'` workspaces and launch
///   GPU kernels.
/// - `m`: Dimension of each `m × m` complex tridiagonal system. If `m == 0`, returns `Ok(())`
///   immediately.
/// - `dl`: Complex subdiagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride + 1 .. k * batch_stride + m` hold `T[i, i - 1]`. Entry
///   `dl[k * batch_stride]` is ignored. Not modified.
/// - `d`: Complex main diagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride .. k * batch_stride + m` hold `T[i, i]`. Not modified.
/// - `du`: Complex superdiagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride .. k * batch_stride + m - 1` hold `T[i, i + 1]`. Entry
///   `du[k * batch_stride + m - 1]` is ignored. Not modified.
/// - `x`: In-place complex right-hand side and solution [`ComplexDeviceVec`]; on entry, holds
///   `b⁽ᵏ⁾` at offset `k * batch_stride`, and on return is overwritten in place with `x⁽ᵏ⁾`.
/// - `batch_count`: Number of independent systems to solve. If `batch_count == 0`, returns
///   `Ok(())` immediately.
/// - `batch_stride`: Element stride between consecutive systems in `dl`, `d`, `du`, and `x`
///   (must satisfy `batch_stride >= m` when `m > 0 && batch_count > 0`).
///
/// # Returns
///
/// `Ok(())` after launching the complex Thomas kernels; solutions overwrite `x` in place.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `batch_stride < m` or if any of `dl`, `d`, `du`,
///   or `x` has length smaller than `(batch_count - 1) * batch_stride + m`.
///
/// # References
///
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations*, 4th ed., §4.3.1 (Tridiagonal
///   LU Factorization / Thomas Algorithm).
/// - Y. Zhang, J. Cohen & J. D. Owens (2010), *Fast Tridiagonal Solvers on the GPU*, PPoPP '10,
///   127–136.
#[allow(clippy::too_many_arguments)]
pub fn zgtsv2_nopivot_strided_batch<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    dl: &ComplexDeviceVec<F>,
    d: &ComplexDeviceVec<F>,
    du: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
    batch_count: usize,
    batch_stride: usize,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zgtsv2_nopivot_strided_batch")?;
    validate_tridiag_dims(
        "zgtsv2_nopivot_strided_batch",
        m,
        batch_count,
        batch_stride,
        dl.len(),
        d.len(),
        du.len(),
        x.len(),
    )?;
    if m == 0 || batch_count == 0 {
        return Ok(());
    }
    let packed = pack_complex_tridiag(client, m, dl, d, du, batch_count, batch_stride)?;
    let work = DeviceVec::<F>::uninit(client, batch_count * m * 2);
    let (cnt, dim) = grid_2d_for_threads(batch_count, WORKGROUP_SIZE);
    unsafe {
        zgtsv2_thomas_batched_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            packed.as_arg(),
            work.as_arg(),
            x.re().as_arg(),
            x.im().as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
        );
    }
    Ok(())
}

/// Solves a single complex `m × m` tridiagonal linear system `T x = b` in place on the GPU
/// without pivoting (`cusparseZgtsv2_nopivot`).
///
/// Convenience wrapper around [`zgtsv2_nopivot_strided_batch`] with `batch_count = 1` and
/// `batch_stride = m`, operating on split-SoA [`ComplexDeviceVec`] buffers via the complex
/// Thomas algorithm in `O(m)` work. For indefinite or zero-diagonal complex systems, use
/// [`zgtsv2`].
///
/// # Parameters
///
/// - `client`: Compute client used to allocate temporary workspaces and launch GPU kernels.
/// - `m`: System dimension. If `m == 0`, returns `Ok(())` immediately.
/// - `dl`: Complex subdiagonal [`ComplexDeviceVec`] of length at least `m`; entries `1..m` hold
///   `T[i, i - 1]` and `dl[0]` is ignored. Not modified.
/// - `d`: Complex main diagonal [`ComplexDeviceVec`] of length at least `m` holding `T[i, i]`.
///   Not modified.
/// - `du`: Complex superdiagonal [`ComplexDeviceVec`] of length at least `m`; entries `0..m - 1`
///   hold `T[i, i + 1]` and `du[m - 1]` is ignored. Not modified.
/// - `x`: In-place complex right-hand side and solution [`ComplexDeviceVec`] of length at least
///   `m`; holds `b` on entry and is overwritten in place with `x`.
///
/// # Returns
///
/// `Ok(())` after launching the complex Thomas kernels; the solution overwrites `x` in place.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `m > 0` and any of `dl`, `d`, `du`, or `x` has
///   length smaller than `m`.
///
/// # References
///
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations*, 4th ed., §4.3.1.
pub fn zgtsv2_nopivot<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    dl: &ComplexDeviceVec<F>,
    d: &ComplexDeviceVec<F>,
    du: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zgtsv2_nopivot")?;
    zgtsv2_nopivot_strided_batch(client, m, dl, d, du, x, 1, m)
}

/// Solves `batch_count` independent complex `m × m` tridiagonal linear systems
/// `T⁽ᵏ⁾ x⁽ᵏ⁾ = b⁽ᵏ⁾` in place on the GPU with partial pivoting (`cusparseZgtsv2StridedBatch`).
///
/// Numerically stable even for indefinite or zero-diagonal complex tridiagonal systems. Operates
/// on split-SoA [`ComplexDeviceVec`] inputs: packs `(dl, d, du)` into a single interleaved
/// real/imaginary buffer (`6 * batch_count * m` scalars, zeroing `dl[0]` and `du[m - 1]` per
/// system) to stay within WebGPU/WGSL storage-buffer limits (`<= 4` storage buffers), then
/// executes one-thread-per-system complex partial-pivoted Gaussian elimination `P T = L U`
/// comparing squared magnitudes `|b|² >= |a|²` and storing 3 complex upper-factor diagonals
/// `(u₀, u₁, u₂)` (`6 * batch_count * m` scalars) before back-substitution.
///
/// # Parameters
///
/// - `client`: Compute client used to allocate the packed diagonal and upper-factor workspaces
///   and launch GPU kernels.
/// - `m`: Dimension of each `m × m` complex tridiagonal system. If `m == 0`, returns `Ok(())`
///   immediately.
/// - `dl`: Complex subdiagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride + 1 .. k * batch_stride + m` hold `T[i, i - 1]`. Entry
///   `dl[k * batch_stride]` is ignored. Not modified.
/// - `d`: Complex main diagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride .. k * batch_stride + m` hold `T[i, i]`. Not modified.
/// - `du`: Complex superdiagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride .. k * batch_stride + m - 1` hold `T[i, i + 1]`. Entry
///   `du[k * batch_stride + m - 1]` is ignored. Not modified.
/// - `x`: In-place complex right-hand side and solution [`ComplexDeviceVec`]; on entry, holds
///   `b⁽ᵏ⁾` at offset `k * batch_stride`, and on return is overwritten in place with `x⁽ᵏ⁾`.
/// - `batch_count`: Number of independent systems to solve. If `batch_count == 0`, returns
///   `Ok(())` immediately.
/// - `batch_stride`: Element stride between consecutive systems in `dl`, `d`, `du`, and `x`
///   (must satisfy `batch_stride >= m` when `m > 0 && batch_count > 0`).
///
/// # Returns
///
/// `Ok(())` after launching the complex partial-pivoted solver kernels; solutions overwrite `x`
/// in place.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `batch_stride < m` or if any of `dl`, `d`, `du`,
///   or `x` has length smaller than `(batch_count - 1) * batch_stride + m`.
///
/// # References
///
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations*, 4th ed., §4.3.2 (Gaussian
///   Elimination with Partial Pivoting for Banded Systems).
#[allow(clippy::too_many_arguments)]
pub fn zgtsv2_strided_batch<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    dl: &ComplexDeviceVec<F>,
    d: &ComplexDeviceVec<F>,
    du: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
    batch_count: usize,
    batch_stride: usize,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zgtsv2_strided_batch")?;
    validate_tridiag_dims(
        "zgtsv2_strided_batch",
        m,
        batch_count,
        batch_stride,
        dl.len(),
        d.len(),
        du.len(),
        x.len(),
    )?;
    if m == 0 || batch_count == 0 {
        return Ok(());
    }
    let packed = pack_complex_tridiag(client, m, dl, d, du, batch_count, batch_stride)?;
    let work = DeviceVec::<F>::uninit(client, batch_count * m * 6);
    let (cnt, dim) = grid_2d_for_threads(batch_count, WORKGROUP_SIZE);
    unsafe {
        zgtsv2_pivoted_batched_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            packed.as_arg(),
            work.as_arg(),
            x.re().as_arg(),
            x.im().as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
        );
    }
    Ok(())
}

/// Solves a single complex `m × m` tridiagonal linear system `T x = b` in place on the GPU with
/// partial pivoting (`cusparseZgtsv2`).
///
/// Convenience wrapper around [`zgtsv2_strided_batch`] with `batch_count = 1` and
/// `batch_stride = m`, operating on split-SoA [`ComplexDeviceVec`] buffers via complex
/// partial-pivoted Gaussian elimination `P T = L U` (storing 3 complex upper-factor diagonals
/// `(u₀, u₁, u₂)`). Numerically stable even for indefinite or zero-diagonal complex systems.
///
/// # Parameters
///
/// - `client`: Compute client used to allocate temporary workspaces and launch GPU kernels.
/// - `m`: System dimension. If `m == 0`, returns `Ok(())` immediately.
/// - `dl`: Complex subdiagonal [`ComplexDeviceVec`] of length at least `m`; entries `1..m` hold
///   `T[i, i - 1]` and `dl[0]` is ignored. Not modified.
/// - `d`: Complex main diagonal [`ComplexDeviceVec`] of length at least `m` holding `T[i, i]`.
///   Not modified.
/// - `du`: Complex superdiagonal [`ComplexDeviceVec`] of length at least `m`; entries `0..m - 1`
///   hold `T[i, i + 1]` and `du[m - 1]` is ignored. Not modified.
/// - `x`: In-place complex right-hand side and solution [`ComplexDeviceVec`] of length at least
///   `m`; holds `b` on entry and is overwritten in place with `x`.
///
/// # Returns
///
/// `Ok(())` after launching the complex partial-pivoted solver kernels; the solution overwrites
/// `x` in place.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `m > 0` and any of `dl`, `d`, `du`, or `x` has
///   length smaller than `m`.
///
/// # References
///
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations*, 4th ed., §4.3.2.
pub fn zgtsv2<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    dl: &ComplexDeviceVec<F>,
    d: &ComplexDeviceVec<F>,
    du: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zgtsv2")?;
    zgtsv2_strided_batch(client, m, dl, d, du, x, 1, m)
}

// ============================================================================
// 3. Real & Complex Batched Pentadiagonal Solvers (gpsv_strided_batch)
// ============================================================================

/// Coalesced `16 × 16` SMEM-tiled GPU batched pentadiagonal LU solver (1 launch total, zero
/// packing buffer).
///
/// Each CTA of 64 threads stages 16 systems × 16 rows via 100%-coalesced global loads/stores into
/// padded shared memory (`13.1 KB` f64 / `6.5 KB` f32, WGSL-safe), runs the Doolittle/Crout
/// pentadiagonal recurrence in SMEM, and stores `(alpha, beta)` in coalesced interleaved layout.
/// Storage buffers: 7 (`ds`, `dl`, `d`, `du`, `dw`, `work`, `x`).
#[allow(clippy::manual_div_ceil)]
#[cube(launch_unchecked)]
fn gpsv_tiled_batched_kernel<F: Float + CubeElement>(
    ds: &[F],
    dl: &[F],
    d: &[F],
    du: &[F],
    dw: &[F],
    work: &mut [F],
    x: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
) {
    let tile_b = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let bc = batch_count as usize;
    let b0 = tile_b * BAND_B_TILE;
    if b0 >= bc {
        terminate!();
    }
    let tid = UNIT_POS_X as usize; // 0..63
    let tx = tid % BAND_T_TILE; // 0..15 along row i
    let ty = tid / BAND_T_TILE; // 0..3 along system b
    let n = m as usize;
    let st = stride as usize;
    let mut active_b = bc - b0;
    if active_b > BAND_B_TILE {
        active_b = BAND_B_TILE;
    }

    let mut s_ds = Shared::<[F]>::new_slice(BAND_B_TILE * BAND_T_STRIDE);
    let mut s_dl = Shared::<[F]>::new_slice(BAND_B_TILE * BAND_T_STRIDE);
    let mut s_d = Shared::<[F]>::new_slice(BAND_B_TILE * BAND_T_STRIDE);
    let mut s_du = Shared::<[F]>::new_slice(BAND_B_TILE * BAND_T_STRIDE);
    let mut s_dw = Shared::<[F]>::new_slice(BAND_B_TILE * BAND_T_STRIDE);
    let mut s_x = Shared::<[F]>::new_slice(BAND_B_TILE * BAND_T_STRIDE);

    let mut a_m2 = F::new(0.0_f32);
    let mut b_m2 = F::new(0.0_f32);
    let mut y_m2 = F::new(0.0_f32);
    let mut a_m1 = F::new(0.0_f32);
    let mut b_m1 = F::new(0.0_f32);
    let mut y_m1 = F::new(0.0_f32);

    // Forward sweep in tiles of 16 rows.
    let mut i0 = 0usize;
    while i0 < n {
        let mut t_len = n - i0;
        if t_len > BAND_T_TILE {
            t_len = BAND_T_TILE;
        }
        let row_load = i0 + tx;
        let mut lb = ty;
        while lb < active_b {
            if tx < t_len {
                let gi = (b0 + lb) * st + row_load;
                let si = lb * BAND_T_STRIDE + tx;
                s_ds[si] = if row_load >= 2 {
                    ds[gi]
                } else {
                    F::new(0.0_f32)
                };
                s_dl[si] = if row_load >= 1 {
                    dl[gi]
                } else {
                    F::new(0.0_f32)
                };
                s_d[si] = d[gi];
                s_du[si] = if row_load + 1 < n {
                    du[gi]
                } else {
                    F::new(0.0_f32)
                };
                s_dw[si] = if row_load + 2 < n {
                    dw[gi]
                } else {
                    F::new(0.0_f32)
                };
                s_x[si] = x[gi];
            }
            lb += 4usize;
        }
        sync_cube();

        if tid < active_b {
            let b = b0 + tid;
            let row_base = tid * BAND_T_STRIDE;
            let mut t = 0usize;
            while t < t_len {
                let row = i0 + t;
                let si = row_base + t;
                let ds_i = s_ds[si];
                let dl_i = s_dl[si];
                let d_i = s_d[si];
                let du_i = s_du[si];
                let dw_i = s_dw[si];
                let rhs_i = s_x[si];

                let l1 = dl_i - ds_i * a_m2;
                let mu = d_i - ds_i * b_m2 - l1 * a_m1;
                let inv_mu = F::new(1.0_f32) / mu;

                let alpha_i = (du_i - l1 * b_m1) * inv_mu;
                let beta_i = dw_i * inv_mu;
                let y_i = (rhs_i - ds_i * y_m2 - l1 * y_m1) * inv_mu;

                work[(row * 2) * bc + b] = alpha_i;
                work[(row * 2 + 1) * bc + b] = beta_i;
                s_x[si] = y_i;

                a_m2 = a_m1;
                b_m2 = b_m1;
                y_m2 = y_m1;
                a_m1 = alpha_i;
                b_m1 = beta_i;
                y_m1 = y_i;
                t += 1;
            }
        }
        sync_cube();

        lb = ty;
        while lb < active_b {
            if tx < t_len {
                let gi = (b0 + lb) * st + row_load;
                x[gi] = s_x[lb * BAND_T_STRIDE + tx];
            }
            lb += 4usize;
        }
        sync_cube();
        i0 += BAND_T_TILE;
    }

    // Back-substitution in tiles of 16 rows from last tile down to 0.
    let mut x_p1 = F::new(0.0_f32);
    let mut x_p2 = F::new(0.0_f32);
    let num_tiles = (n + BAND_T_TILE - 1) / BAND_T_TILE;
    let mut ti = num_tiles;
    while ti > 0 {
        let tile_idx = ti - 1;
        let bi0 = tile_idx * BAND_T_TILE;
        let mut t_len = n - bi0;
        if t_len > BAND_T_TILE {
            t_len = BAND_T_TILE;
        }
        let row_load = bi0 + tx;

        let mut lb = ty;
        while lb < active_b {
            if tx < t_len {
                let gi = (b0 + lb) * st + row_load;
                s_x[lb * BAND_T_STRIDE + tx] = x[gi];
            }
            lb += 4usize;
        }
        sync_cube();

        if tid < active_b {
            let b = b0 + tid;
            let row_base = tid * BAND_T_STRIDE;
            let mut t = t_len;
            while t > 0 {
                let lt = t - 1;
                let row = bi0 + lt;
                let xi = s_x[row_base + lt]
                    - work[(row * 2) * bc + b] * x_p1
                    - work[(row * 2 + 1) * bc + b] * x_p2;
                s_x[row_base + lt] = xi;
                x_p2 = x_p1;
                x_p1 = xi;
                t -= 1;
            }
        }
        sync_cube();

        lb = ty;
        while lb < active_b {
            if tx < t_len {
                let gi = (b0 + lb) * st + row_load;
                x[gi] = s_x[lb * BAND_T_STRIDE + tx];
            }
            lb += 4usize;
        }
        sync_cube();
        ti -= 1;
    }
}

/// Solves `batch_count` independent real `m × m` pentadiagonal linear systems `P⁽ᵏ⁾ x⁽ᵏ⁾ = b⁽ᵏ⁾`
/// in place on the GPU without pivoting (`cusparseDgpsvInterleavedBatch` equivalent).
///
/// Targets 4th-order finite-difference discretizations, biharmonic operators, and compact Padé
/// schemes. Executes in a single GPU launch with zero diagonal-packing overhead using a coalesced
/// `16 × 16` shared-memory tiled batched Doolittle/Crout pentadiagonal LU factorization: each
/// 64-thread CTA stages 16 systems × 16 rows into bank-conflict-free shared memory, computes the
/// forward recurrence `(αᵢ, βᵢ, yᵢ)` storing `(α, β)` in a coalesced `2 * batch_count * m`
/// interleaved workspace, and runs tiled back-substitution in `O(m)` work per system.
///
/// Because no pivoting is performed, the pentadiagonal systems must be non-singular without row
/// interchanges (e.g., diagonally dominant or symmetric positive-definite).
///
/// # Parameters
///
/// - `client`: Compute client used to allocate the `2 * batch_count * m` `(α, β)` workspace and
///   launch the tiled pentadiagonal kernel.
/// - `m`: Dimension of each `m × m` pentadiagonal system. If `m == 0`, returns `Ok(())`
///   immediately.
/// - `ds`: Second subdiagonal [`DeviceVec`]; for system `k`, entries
///   `k * batch_stride + 2 .. k * batch_stride + m` hold `P[i, i - 2]`. Entries at local indices
///   `0` and `1` are ignored. Not modified.
/// - `dl`: First subdiagonal [`DeviceVec`]; for system `k`, entries
///   `k * batch_stride + 1 .. k * batch_stride + m` hold `P[i, i - 1]`. Entry at local index `0`
///   is ignored. Not modified.
/// - `d`: Main diagonal [`DeviceVec`]; for system `k`, entries
///   `k * batch_stride .. k * batch_stride + m` hold `P[i, i]`. Not modified.
/// - `du`: First superdiagonal [`DeviceVec`]; for system `k`, entries
///   `k * batch_stride .. k * batch_stride + m - 1` hold `P[i, i + 1]`. Entry at local index
///   `m - 1` is ignored. Not modified.
/// - `dw`: Second superdiagonal [`DeviceVec`]; for system `k`, entries
///   `k * batch_stride .. k * batch_stride + m - 2` hold `P[i, i + 2]`. Entries at local indices
///   `m - 2` and `m - 1` are ignored. Not modified.
/// - `x`: In-place right-hand side and solution [`DeviceVec`]; on entry, holds `b⁽ᵏ⁾` at offset
///   `k * batch_stride`, and on return is overwritten in place with `x⁽ᵏ⁾`.
/// - `batch_count`: Number of independent pentadiagonal systems to solve. If `batch_count == 0`,
///   returns `Ok(())` immediately.
/// - `batch_stride`: Element stride between consecutive systems in `ds`, `dl`, `d`, `du`, `dw`,
///   and `x` (must satisfy `batch_stride >= m` when `m > 0 && batch_count > 0`).
///
/// # Returns
///
/// `Ok(())` after launching the tiled pentadiagonal solver kernel; solutions overwrite `x` in
/// place while all five diagonals remain untouched.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `batch_stride < m` or if any of `ds`, `dl`, `d`,
///   `du`, `dw`, or `x` has length smaller than `(batch_count - 1) * batch_stride + m`.
///
/// # References
///
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations*, 4th ed., §4.3.1 (Banded LU
///   Factorization Without Pivoting).
/// - NVIDIA `cuSPARSE` Documentation, `cusparseDgpsvInterleavedBatch`.
#[allow(clippy::too_many_arguments)]
pub fn gpsv_strided_batch<F: Float + CubeElement>(
    client: &Client,
    m: usize,
    ds: &DeviceVec<F>,
    dl: &DeviceVec<F>,
    d: &DeviceVec<F>,
    du: &DeviceVec<F>,
    dw: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    batch_count: usize,
    batch_stride: usize,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "gpsv_strided_batch")?;
    if m == 0 || batch_count == 0 {
        return Ok(());
    }
    if batch_stride < m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gpsv_strided_batch (stride < m)",
            expected: m,
            actual: batch_stride,
        });
    }
    let required = (batch_count - 1) * batch_stride + m;
    for actual in [ds.len(), dl.len(), d.len(), du.len(), dw.len(), x.len()] {
        if actual < required {
            return Err(LibreSparseError::DimensionMismatch {
                context: "gpsv_strided_batch (buffer length)",
                expected: required,
                actual,
            });
        }
    }

    let total = batch_count * m;
    let work = DeviceVec::<F>::uninit(client, total * 2);
    let num_tiles = batch_count.div_ceil(BAND_B_TILE);
    unsafe {
        gpsv_tiled_batched_kernel::launch_unchecked::<F>(
            client,
            grid_2d_for_blocks(num_tiles),
            CubeDim::new_1d(64),
            ds.as_arg(),
            dl.as_arg(),
            d.as_arg(),
            du.as_arg(),
            dw.as_arg(),
            work.as_arg(),
            x.as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
        );
    }
    Ok(())
}

#[cube(launch_unchecked)]
fn pentadiag_pack_complex_kernel<F: Float + CubeElement>(
    src_re: &[F],
    src_im: &[F],
    packed: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
    slot: u32,
    #[comptime] zero_first_k: u32,
    #[comptime] zero_last_k: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let n = m as usize;
    let total = n * (batch_count as usize);
    if tid < total {
        let bidx = tid / n;
        let i = tid % n;
        let dst = tid * 10 + (slot as usize) * 2;
        if i < (zero_first_k as usize) || i + (zero_last_k as usize) >= n {
            packed[dst] = F::new(0.0_f32);
            packed[dst + 1] = F::new(0.0_f32);
        } else {
            let src = bidx * (stride as usize) + i;
            packed[dst] = src_re[src];
            packed[dst + 1] = src_im[src];
        }
    }
}

/// Complex GPU batched pentadiagonal solver. Storage buffers: 4 (`packed`, `work`, `x_re`, `x_im`).
#[cube(launch_unchecked)]
fn zgpsv_batched_kernel<F: Float + CubeElement>(
    packed: &[F],
    work: &mut [F],
    x_re: &mut [F],
    x_im: &mut [F],
    m: u32,
    stride: u32,
    batch_count: u32,
) {
    let bidx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if bidx >= batch_count as usize {
        terminate!();
    }
    let n = m as usize;
    let base = bidx * (stride as usize);
    let pbase = bidx * n * 10;
    let wbase = bidx * n * 4;

    let mut am2_r = F::new(0.0_f32);
    let mut am2_i = F::new(0.0_f32);
    let mut bm2_r = F::new(0.0_f32);
    let mut bm2_i = F::new(0.0_f32);
    let mut ym2_r = F::new(0.0_f32);
    let mut ym2_i = F::new(0.0_f32);

    let mut am1_r = F::new(0.0_f32);
    let mut am1_i = F::new(0.0_f32);
    let mut bm1_r = F::new(0.0_f32);
    let mut bm1_i = F::new(0.0_f32);
    let mut ym1_r = F::new(0.0_f32);
    let mut ym1_i = F::new(0.0_f32);

    let mut i = 0usize;
    while i < n {
        let pi = pbase + i * 10;
        let dsr = packed[pi];
        let dsi = packed[pi + 1];
        let dlr = packed[pi + 2];
        let dli = packed[pi + 3];
        let dr = packed[pi + 4];
        let di = packed[pi + 5];
        let dur = packed[pi + 6];
        let dui = packed[pi + 7];
        let dwr = packed[pi + 8];
        let dwi = packed[pi + 9];
        let rr = x_re[base + i];
        let ri = x_im[base + i];

        let l1r = dlr - (dsr * am2_r - dsi * am2_i);
        let l1i = dli - (dsr * am2_i + dsi * am2_r);

        let mur = dr - (dsr * bm2_r - dsi * bm2_i) - (l1r * am1_r - l1i * am1_i);
        let mui = di - (dsr * bm2_i + dsi * bm2_r) - (l1r * am1_i + l1i * am1_r);
        let inv = F::new(1.0_f32) / (mur * mur + mui * mui);

        let ar_num = dur - (l1r * bm1_r - l1i * bm1_i);
        let ai_num = dui - (l1r * bm1_i + l1i * bm1_r);
        let al_r = (ar_num * mur + ai_num * mui) * inv;
        let al_i = (ai_num * mur - ar_num * mui) * inv;

        let be_r = (dwr * mur + dwi * mui) * inv;
        let be_i = (dwi * mur - dwr * mui) * inv;

        let yr_num = rr - (dsr * ym2_r - dsi * ym2_i) - (l1r * ym1_r - l1i * ym1_i);
        let yi_num = ri - (dsr * ym2_i + dsi * ym2_r) - (l1r * ym1_i + l1i * ym1_r);
        let y_r = (yr_num * mur + yi_num * mui) * inv;
        let y_i = (yi_num * mur - yr_num * mui) * inv;

        let wi = wbase + i * 4;
        work[wi] = al_r;
        work[wi + 1] = al_i;
        work[wi + 2] = be_r;
        work[wi + 3] = be_i;
        x_re[base + i] = y_r;
        x_im[base + i] = y_i;

        am2_r = am1_r;
        am2_i = am1_i;
        bm2_r = bm1_r;
        bm2_i = bm1_i;
        ym2_r = ym1_r;
        ym2_i = ym1_i;
        am1_r = al_r;
        am1_i = al_i;
        bm1_r = be_r;
        bm1_i = be_i;
        ym1_r = y_r;
        ym1_i = y_i;
        i += 1;
    }

    let mut x1r = F::new(0.0_f32);
    let mut x1i = F::new(0.0_f32);
    let mut x2r = F::new(0.0_f32);
    let mut x2i = F::new(0.0_f32);
    let mut back = n;
    while back > 0 {
        let idx = back - 1;
        let wi = wbase + idx * 4;
        let al_r = work[wi];
        let al_i = work[wi + 1];
        let be_r = work[wi + 2];
        let be_i = work[wi + 3];
        let xr = x_re[base + idx] - (al_r * x1r - al_i * x1i) - (be_r * x2r - be_i * x2i);
        let xi = x_im[base + idx] - (al_r * x1i + al_i * x1r) - (be_r * x2i + be_i * x2r);
        x_re[base + idx] = xr;
        x_im[base + idx] = xi;
        x2r = x1r;
        x2i = x1i;
        x1r = xr;
        x1i = xi;
        back -= 1;
    }
}

/// Solves `batch_count` independent complex `m × m` pentadiagonal linear systems
/// `P⁽ᵏ⁾ x⁽ᵏ⁾ = b⁽ᵏ⁾` in place on the GPU without pivoting (`cusparseZgpsvInterleavedBatch`
/// equivalent).
///
/// Operates on split-SoA [`ComplexDeviceVec`] inputs for 4th-order complex PDE discretizations,
/// biharmonic / Helmholtz operators, and compact Padé schemes. Packs all five complex diagonals
/// `(ds, dl, d, du, dw)` into a single interleaved buffer (`10 * batch_count * m` scalars,
/// zeroing out-of-band boundary slots `ds[0..2]`, `dl[0]`, `du[m - 1]`, and `dw[m - 2..m]` per
/// system) to stay within WebGPU/WGSL storage-buffer limits (`<= 4` storage buffers per kernel),
/// then runs one-thread-per-system complex Doolittle/Crout pentadiagonal elimination storing
/// complex `(α, β)` in a `4 * batch_count * m` workspace followed by back-substitution in `O(m)`
/// work per system.
///
/// Because no pivoting is performed, the pentadiagonal systems must be non-singular without row
/// interchanges.
///
/// # Parameters
///
/// - `client`: Compute client used to allocate the packed diagonal (`10 * batch_count * m`) and
///   `(α, β)` (`4 * batch_count * m`) workspaces and launch GPU kernels.
/// - `m`: Dimension of each `m × m` complex pentadiagonal system. If `m == 0`, returns `Ok(())`
///   immediately.
/// - `ds`: Complex second subdiagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride + 2 .. k * batch_stride + m` hold `P[i, i - 2]`. Entries at local indices
///   `0` and `1` are ignored. Not modified.
/// - `dl`: Complex first subdiagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride + 1 .. k * batch_stride + m` hold `P[i, i - 1]`. Entry at local index `0`
///   is ignored. Not modified.
/// - `d`: Complex main diagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride .. k * batch_stride + m` hold `P[i, i]`. Not modified.
/// - `du`: Complex first superdiagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride .. k * batch_stride + m - 1` hold `P[i, i + 1]`. Entry at local index
///   `m - 1` is ignored. Not modified.
/// - `dw`: Complex second superdiagonal [`ComplexDeviceVec`]; for system `k`, entries
///   `k * batch_stride .. k * batch_stride + m - 2` hold `P[i, i + 2]`. Entries at local indices
///   `m - 2` and `m - 1` are ignored. Not modified.
/// - `x`: In-place complex right-hand side and solution [`ComplexDeviceVec`]; on entry, holds
///   `b⁽ᵏ⁾` at offset `k * batch_stride`, and on return is overwritten in place with `x⁽ᵏ⁾`.
/// - `batch_count`: Number of independent complex pentadiagonal systems to solve. If
///   `batch_count == 0`, returns `Ok(())` immediately.
/// - `batch_stride`: Element stride between consecutive systems in `ds`, `dl`, `d`, `du`, `dw`,
///   and `x` (must satisfy `batch_stride >= m` when `m > 0 && batch_count > 0`).
///
/// # Returns
///
/// `Ok(())` after launching the complex pentadiagonal solver kernels; solutions overwrite `x` in
/// place while all five diagonals remain untouched.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `batch_stride < m` or if any of `ds`, `dl`, `d`,
///   `du`, `dw`, or `x` has length smaller than `(batch_count - 1) * batch_stride + m`.
///
/// # References
///
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations*, 4th ed., §4.3.1 (Banded LU
///   Factorization Without Pivoting).
/// - NVIDIA `cuSPARSE` Documentation, `cusparseZgpsvInterleavedBatch`.
#[allow(clippy::too_many_arguments)]
pub fn zgpsv_strided_batch<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    ds: &ComplexDeviceVec<F>,
    dl: &ComplexDeviceVec<F>,
    d: &ComplexDeviceVec<F>,
    du: &ComplexDeviceVec<F>,
    dw: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
    batch_count: usize,
    batch_stride: usize,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zgpsv_strided_batch")?;
    if m == 0 || batch_count == 0 {
        return Ok(());
    }
    if batch_stride < m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgpsv_strided_batch (stride < m)",
            expected: m,
            actual: batch_stride,
        });
    }
    let required = (batch_count - 1) * batch_stride + m;
    for actual in [ds.len(), dl.len(), d.len(), du.len(), dw.len(), x.len()] {
        if actual < required {
            return Err(LibreSparseError::DimensionMismatch {
                context: "zgpsv_strided_batch (buffer length)",
                expected: required,
                actual,
            });
        }
    }

    let total = batch_count * m;
    let packed = DeviceVec::<F>::uninit(client, total * 10);
    let (pc, pd) = grid_2d_for_threads(total, WORKGROUP_SIZE);
    let specs: [(&ComplexDeviceVec<F>, u32, u32, u32); 5] = [
        (ds, 0, 2, 0),
        (dl, 1, 1, 0),
        (d, 2, 0, 0),
        (du, 3, 0, 1),
        (dw, 4, 0, 2),
    ];
    for (vec, slot, zf, zl) in specs {
        unsafe {
            pentadiag_pack_complex_kernel::launch_unchecked::<F>(
                client,
                pc.clone(),
                pd,
                vec.re().as_arg(),
                vec.im().as_arg(),
                packed.as_arg(),
                m as u32,
                batch_stride as u32,
                batch_count as u32,
                slot,
                zf,
                zl,
            );
        }
    }

    let work = DeviceVec::<F>::uninit(client, total * 4);
    let (cnt, dim) = grid_2d_for_threads(batch_count, WORKGROUP_SIZE);
    unsafe {
        zgpsv_batched_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            packed.as_arg(),
            work.as_arg(),
            x.re().as_arg(),
            x.im().as_arg(),
            m as u32,
            batch_stride as u32,
            batch_count as u32,
        );
    }
    Ok(())
}
