//! Low-rank Cholesky and QR factorization updates & downdates on GPU.
//!
//! Designed for active-set quadratic programming, square-root Kalman filtering,
//! recursive/sequential least squares, and online Gaussian process updates:
//! - [`cholupdate`] / [`cholupdate_rank_k`]: $O(n^2)$ / $O(k n^2)$ Cholesky rank-1 and
//!   rank-$k$ updates ($A' = A + X X^T$) and stabilized hyperbolic downdates
//!   ($A' = A - X X^T$) for both [`Uplo::Lower`] ($L L^T$) and [`Uplo::Upper`] ($U^T U$).
//! - [`qrupdate_rank1`]: $O(m n)$ rank-1 QR update ($Q' R' = Q R + u v^T$) supporting both
//!   full ($m \times m$) and thin ($m \times n$) orthogonal factors $Q$.
//! - [`qr_insert_col`] / [`qr_delete_col`]: $O(m n)$ column insertion and deletion for both
//!   full and thin QR factorizations.
//! - [`qr_append_row`] / [`qr_delete_row`]: $O(m n)$ row append (full and thin QR) and
//!   Golub–Van Loan row deletion (full QR).
//!
//! All operations use blocked pipelined GPU rotation kernels (`B = 64` rotations per launch,
//! zero intermediate host syncs, coalesced memory access, 100% WGSL-uniform barriers).

use cubecl::prelude::*;

use crate::blas1::{axpy, nrm2};
use crate::blas2::gemv;
use crate::dense::DenseMatrix;
use crate::descriptors::{Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceVec, launch_config_1d};

/// Rotation block width for pipelined GPU Cholesky and QR update kernels.
const ROT_BLOCK_SIZE: usize = 64;

/// Sign of a low-rank Cholesky modification: $+ x x^T$ ([`UpdateSign::Update`]) or
/// $- x x^T$ ([`UpdateSign::Downdate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UpdateSign {
    /// Positive rank update: $A' = A + x x^T$ (or $A + X X^T$).
    Update,
    /// Negative rank downdate: $A' = A - x x^T$ (or $A - X X^T$).
    Downdate,
}

// ============================================================================
// GPU Kernels for Blocked Cholesky Rank-1 / Rank-k Updates & Downdates
// ============================================================================

/// Overflow-free `hypot(a, b) = sqrt(a^2 + b^2)` inside CubeCL kernels.
#[cube]
fn gpu_hypot<F: Float>(a: F, b: F) -> F {
    let aa = F::abs(a);
    let bb = F::abs(b);
    let mx = if aa > bb { aa } else { bb };
    let mn = if aa > bb { bb } else { aa };
    if mx == F::new(0.0) {
        F::new(0.0)
    } else {
        let t = mn / mx;
        mx * F::sqrt(F::new(1.0) + t * t)
    }
}

/// Maximum rank-k chunk size fused into a single pass over `L` / `U`.
const CHOL_FUSED_KB: usize = 8;

/// Compute Cholesky update/downdate rotation `(r_new, p0, p1, failed_flag)` for diagonal entry
/// `l_jj` and update element `w_j`. For downdates, `p0 == 0.0` is also the failure sentinel
/// because any valid downdate has `r > 0` and `gamma = r / l_jj != 0.0`.
#[cube]
fn chol_compute_rot<F: Float>(
    l_jj: F,
    w_j: F,
    #[comptime] is_downdate: bool,
) -> (F, F, F, u32) {
    if comptime!(is_downdate) {
        let abs_l = F::abs(l_jj);
        let abs_w = F::abs(w_j);
        let diff = (abs_l - abs_w) * (abs_l + abs_w);
        if abs_l == F::new(0.0) || diff <= F::new(0.0) {
            (l_jj, F::new(0.0), F::new(0.0), 1u32)
        } else {
            let r = F::sqrt(diff);
            (r, r / l_jj, w_j / l_jj, 0u32)
        }
    } else {
        let r = gpu_hypot::<F>(l_jj, w_j);
        if r == F::new(0.0) {
            (F::new(0.0), F::new(1.0), F::new(0.0), 0u32)
        } else {
            (r, l_jj / r, w_j / r, 0u32)
        }
    }
}

/// Apply one Cholesky update (`(c, s)`) or stabilized Chambers/Bojanczyk hyperbolic downdate
/// (`(gamma, sigma)`) rotation to `(l_val, w_val)`.
#[cube]
fn chol_apply_rot<F: Float>(
    l_val: F,
    w_val: F,
    p0: F,
    p1: F,
    #[comptime] is_downdate: bool,
) -> (F, F) {
    if comptime!(is_downdate) {
        let l_new = (l_val - p1 * w_val) / p0;
        let w_new = p0 * w_val - p1 * l_new;
        (l_new, w_new)
    } else {
        (p0 * l_val + p1 * w_val, -p1 * l_val + p0 * w_val)
    }
}

/// Coalesced copy of `kb` contiguous columns `x[:, col0..col0+kb]` into dense scratch `w` (`n x kb`).
#[cube(launch_unchecked)]
fn copy_cols_chunk_kernel<F: Float>(
    x: &Array<F>,
    w: &mut Array<F>,
    n_u32: u32,
    ldx_u32: u32,
    col0_u32: u32,
    kb_u32: u32,
) {
    let n = n_u32 as usize;
    let ldx = ldx_u32 as usize;
    let col0 = col0_u32 as usize;
    let kb = kb_u32 as usize;
    let total = n * kb;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        w[r + c * n] = x[r + (col0 + c) * ldx];
        idx += stride;
    }
}

/// Single-CTA register-resident fused rank-`kb` (`1 <= kb <= 8`) diagonal-block kernel for
/// Cholesky update/downdate (`Uplo::Lower` and `Uplo::Upper`).
///
/// Loops `k = 0..jb` outer and `v = 0..kb` inner (exact 2D DAG equivalence to sequential rank-1
/// updates), keeping both `factor` entries and all `kb` columns of `w[j0..j0+jb, 0..kb]` in
/// hardware registers with only ONE `sync_cube()` per `(k, v)` step and a single global read/write
/// per diagonal-block element.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn cholupdate_diag_rk_kernel<F: Float>(
    factor: &mut Array<F>,
    w: &Array<F>,
    rot_buf: &mut Array<F>,
    status: &mut Array<u32>,
    lda_u32: u32,
    ldw_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_downdate: bool,
    #[comptime] kb: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lda = lda_u32 as usize;
    let ldw = ldw_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_rot = SharedMemory::<F>::new(comptime!(2 * ROT_BLOCK_SIZE * kb));
    let mut failed = status[0] != 0u32;

    let g_idx = j0 + tid;
    let mut w0 = F::new(0.0);
    let mut w1 = F::new(0.0);
    let mut w2 = F::new(0.0);
    let mut w3 = F::new(0.0);
    let mut w4 = F::new(0.0);
    let mut w5 = F::new(0.0);
    let mut w6 = F::new(0.0);
    let mut w7 = F::new(0.0);
    if !failed && tid < jb {
        if comptime!(kb > 0) {
            w0 = w[g_idx];
        }
        if comptime!(kb > 1) {
            w1 = w[g_idx + ldw];
        }
        if comptime!(kb > 2) {
            w2 = w[g_idx + 2 * ldw];
        }
        if comptime!(kb > 3) {
            w3 = w[g_idx + 3 * ldw];
        }
        if comptime!(kb > 4) {
            w4 = w[g_idx + 4 * ldw];
        }
        if comptime!(kb > 5) {
            w5 = w[g_idx + 5 * ldw];
        }
        if comptime!(kb > 6) {
            w6 = w[g_idx + 6 * ldw];
        }
        if comptime!(kb > 7) {
            w7 = w[g_idx + 7 * ldw];
        }
    }

    let mut k = 0usize;
    while k < jb {
        let elem_idx = if comptime!(is_lower) {
            (j0 + tid) + (j0 + k) * lda
        } else {
            (j0 + k) + (j0 + tid) * lda
        };
        let mut l_val = F::new(0.0);
        if !failed && tid >= k && tid < jb {
            l_val = factor[elem_idx];
        }

        let base_slot = 2 * k * comptime!(kb);

        // Unrolled rank-kb steps keeping w0..w7 strictly in registers with 1 barrier per step.
        #[unroll]
        for v in 0..kb {
            let slot = base_slot + 2 * v;
            if tid == k {
                if !failed {
                    let wv = if comptime!(v == 0) {
                        w0
                    } else if comptime!(v == 1) {
                        w1
                    } else if comptime!(v == 2) {
                        w2
                    } else if comptime!(v == 3) {
                        w3
                    } else if comptime!(v == 4) {
                        w4
                    } else if comptime!(v == 5) {
                        w5
                    } else if comptime!(v == 6) {
                        w6
                    } else {
                        w7
                    };
                    let (r_new, p0, p1, fail_flag) =
                        chol_compute_rot::<F>(l_val, wv, is_downdate);
                    if comptime!(is_downdate) && fail_flag != 0u32 {
                        failed = true;
                        status[0] = (j0 + k + 1) as u32;
                        s_rot[slot] = F::new(0.0);
                        s_rot[slot + 1] = F::new(0.0);
                    } else {
                        l_val = r_new;
                        s_rot[slot] = p0;
                        s_rot[slot + 1] = p1;
                    }
                } else {
                    s_rot[slot] = F::new(0.0);
                    s_rot[slot + 1] = F::new(0.0);
                }
            }
            sync_cube();

            let p0 = s_rot[slot];
            let p1 = s_rot[slot + 1];
            if comptime!(is_downdate) && p0 == F::new(0.0) {
                failed = true;
            }
            if !failed && tid > k && tid < jb {
                if comptime!(v == 0) {
                    let (ln, wn) = chol_apply_rot::<F>(l_val, w0, p0, p1, is_downdate);
                    l_val = ln;
                    w0 = wn;
                } else if comptime!(v == 1) {
                    let (ln, wn) = chol_apply_rot::<F>(l_val, w1, p0, p1, is_downdate);
                    l_val = ln;
                    w1 = wn;
                } else if comptime!(v == 2) {
                    let (ln, wn) = chol_apply_rot::<F>(l_val, w2, p0, p1, is_downdate);
                    l_val = ln;
                    w2 = wn;
                } else if comptime!(v == 3) {
                    let (ln, wn) = chol_apply_rot::<F>(l_val, w3, p0, p1, is_downdate);
                    l_val = ln;
                    w3 = wn;
                } else if comptime!(v == 4) {
                    let (ln, wn) = chol_apply_rot::<F>(l_val, w4, p0, p1, is_downdate);
                    l_val = ln;
                    w4 = wn;
                } else if comptime!(v == 5) {
                    let (ln, wn) = chol_apply_rot::<F>(l_val, w5, p0, p1, is_downdate);
                    l_val = ln;
                    w5 = wn;
                } else if comptime!(v == 6) {
                    let (ln, wn) = chol_apply_rot::<F>(l_val, w6, p0, p1, is_downdate);
                    l_val = ln;
                    w6 = wn;
                } else {
                    let (ln, wn) = chol_apply_rot::<F>(l_val, w7, p0, p1, is_downdate);
                    l_val = ln;
                    w7 = wn;
                }
            }
        }

        if !failed && tid >= k && tid < jb {
            factor[elem_idx] = l_val;
        }
        k += 1;
    }

    // Cooperatively flush cached rotations to global `rot_buf` for the trailing kernel.
    let total_rot = 2 * jb * comptime!(kb);
    let mut ridx = tid;
    while ridx < total_rot {
        rot_buf[ridx] = s_rot[ridx];
        ridx += ROT_BLOCK_SIZE;
    }
}

/// Multi-CTA coalesced fused rank-`kb` (`1 <= kb <= 8`) trailing kernel for Cholesky
/// update/downdate (`Uplo::Lower` and `Uplo::Upper`).
///
/// Each thread owns one trailing row (Lower) or column (Upper), keeps `w[idx, 0..kb]` in
/// registers, and loads/stores each element of `L` or `U` ONCE across all `kb` updates.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn cholupdate_trail_rk_kernel<F: Float>(
    factor: &mut Array<F>,
    w: &mut Array<F>,
    rot_buf: &Array<F>,
    status: &Array<u32>,
    n_u32: u32,
    lda_u32: u32,
    ldw_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    #[comptime] block_dim: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_downdate: bool,
    #[comptime] kb: usize,
) {
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let ldw = ldw_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;
    let start = j0 + jb;

    let mut s_rot = SharedMemory::<F>::new(comptime!(2 * ROT_BLOCK_SIZE * kb));
    let mut s_fail = SharedMemory::<u32>::new(2usize);
    if tid == 0 {
        s_fail[0] = status[0];
    }
    let total_rot = 2 * jb * comptime!(kb);
    let mut ridx = tid;
    while ridx < total_rot {
        s_rot[ridx] = rot_buf[ridx];
        ridx += comptime!(block_dim);
    }
    sync_cube();

    if s_fail[0] != 0u32 {
        terminate!();
    }

    let mut pos = start + ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while pos < n {
        let mut w0 = F::new(0.0);
        let mut w1 = F::new(0.0);
        let mut w2 = F::new(0.0);
        let mut w3 = F::new(0.0);
        let mut w4 = F::new(0.0);
        let mut w5 = F::new(0.0);
        let mut w6 = F::new(0.0);
        let mut w7 = F::new(0.0);
        if comptime!(kb > 0) {
            w0 = w[pos];
        }
        if comptime!(kb > 1) {
            w1 = w[pos + ldw];
        }
        if comptime!(kb > 2) {
            w2 = w[pos + 2 * ldw];
        }
        if comptime!(kb > 3) {
            w3 = w[pos + 3 * ldw];
        }
        if comptime!(kb > 4) {
            w4 = w[pos + 4 * ldw];
        }
        if comptime!(kb > 5) {
            w5 = w[pos + 5 * ldw];
        }
        if comptime!(kb > 6) {
            w6 = w[pos + 6 * ldw];
        }
        if comptime!(kb > 7) {
            w7 = w[pos + 7 * ldw];
        }

        let mut k = 0usize;
        while k < jb {
            let f_idx = if comptime!(is_lower) {
                pos + (j0 + k) * lda
            } else {
                (j0 + k) + pos * lda
            };
            let mut f_val = factor[f_idx];
            let base = 2 * k * comptime!(kb);

            if comptime!(kb > 0) {
                let (fn_, wn) =
                    chol_apply_rot::<F>(f_val, w0, s_rot[base], s_rot[base + 1], is_downdate);
                f_val = fn_;
                w0 = wn;
            }
            if comptime!(kb > 1) {
                let (fn_, wn) =
                    chol_apply_rot::<F>(f_val, w1, s_rot[base + 2], s_rot[base + 3], is_downdate);
                f_val = fn_;
                w1 = wn;
            }
            if comptime!(kb > 2) {
                let (fn_, wn) =
                    chol_apply_rot::<F>(f_val, w2, s_rot[base + 4], s_rot[base + 5], is_downdate);
                f_val = fn_;
                w2 = wn;
            }
            if comptime!(kb > 3) {
                let (fn_, wn) =
                    chol_apply_rot::<F>(f_val, w3, s_rot[base + 6], s_rot[base + 7], is_downdate);
                f_val = fn_;
                w3 = wn;
            }
            if comptime!(kb > 4) {
                let (fn_, wn) =
                    chol_apply_rot::<F>(f_val, w4, s_rot[base + 8], s_rot[base + 9], is_downdate);
                f_val = fn_;
                w4 = wn;
            }
            if comptime!(kb > 5) {
                let (fn_, wn) =
                    chol_apply_rot::<F>(f_val, w5, s_rot[base + 10], s_rot[base + 11], is_downdate);
                f_val = fn_;
                w5 = wn;
            }
            if comptime!(kb > 6) {
                let (fn_, wn) =
                    chol_apply_rot::<F>(f_val, w6, s_rot[base + 12], s_rot[base + 13], is_downdate);
                f_val = fn_;
                w6 = wn;
            }
            if comptime!(kb > 7) {
                let (fn_, wn) =
                    chol_apply_rot::<F>(f_val, w7, s_rot[base + 14], s_rot[base + 15], is_downdate);
                f_val = fn_;
                w7 = wn;
            }

            factor[f_idx] = f_val;
            k += 1;
        }

        if comptime!(kb > 0) {
            w[pos] = w0;
        }
        if comptime!(kb > 1) {
            w[pos + ldw] = w1;
        }
        if comptime!(kb > 2) {
            w[pos + 2 * ldw] = w2;
        }
        if comptime!(kb > 3) {
            w[pos + 3 * ldw] = w3;
        }
        if comptime!(kb > 4) {
            w[pos + 4 * ldw] = w4;
        }
        if comptime!(kb > 5) {
            w[pos + 5 * ldw] = w5;
        }
        if comptime!(kb > 6) {
            w[pos + 6 * ldw] = w6;
        }
        if comptime!(kb > 7) {
            w[pos + 7 * ldw] = w7;
        }

        pos += stride;
    }
}

/// Internal driver running one fused rank-`kb` (`1 <= kb <= 8`) Cholesky update/downdate chunk
/// using pre-allocated scratch buffers.
#[allow(clippy::too_many_arguments)]
fn cholupdate_chunk_with_scratch<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    factor: &mut DenseMatrix<R, F>,
    w: &mut DeviceVec<R, F>,
    ldw: usize,
    kb: usize,
    rot_buf: &DeviceVec<R, F>,
    status: &DeviceVec<R, u32>,
    sign: UpdateSign,
) {
    let n = factor.nrows();
    let lda = factor.ld();
    let is_lower = uplo == Uplo::Lower;
    let is_downdate = sign == UpdateSign::Downdate;

    let mut j0 = 0usize;
    while j0 < n {
        let jb = ROT_BLOCK_SIZE.min(n - j0);
        let rem = n - (j0 + jb);
        unsafe {
            cholupdate_diag_rk_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(ROT_BLOCK_SIZE as u32),
                factor.as_array_arg(),
                w.as_array_arg(),
                rot_buf.as_array_arg(),
                status.as_array_arg(),
                lda as u32,
                ldw as u32,
                j0 as u32,
                jb as u32,
                is_lower,
                is_downdate,
                kb,
            );
        }
        if rem > 0 {
            // Use 64 threads/CTA for moderate trailing heights to quadruple SM occupancy.
            let block_dim = if rem <= 4096 { 64usize } else { 256usize };
            let grid_x = rem.div_ceil(block_dim) as u32;
            unsafe {
                cholupdate_trail_rk_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(grid_x, 1, 1),
                    CubeDim::new_1d(block_dim as u32),
                    factor.as_array_arg(),
                    w.as_array_arg(),
                    rot_buf.as_array_arg(),
                    status.as_array_arg(),
                    n as u32,
                    lda as u32,
                    ldw as u32,
                    j0 as u32,
                    jb as u32,
                    block_dim,
                    is_lower,
                    is_downdate,
                    kb,
                );
            }
        }
        j0 += jb;
    }
}

/// Rank-1 Cholesky factorization update ($A' = A + x x^T$) or downdate ($A' = A - x x^T$)
/// in $O(n^2)$ operations on GPU.
///
/// Updates `factor` in-place:
/// - For [`Uplo::Lower`], `factor` stores $L$ with $A = L L^T$ and is updated to $L'$ with $L' L'^T = L L^T \pm x x^T$.
/// - For [`Uplo::Upper`], `factor` stores $U$ with $A = U^T U$ and is updated to $U'$ with $U'^T U' = U^T U \pm x x^T$.
///
/// Returns [`LibreSparseError::NotPositiveDefinite`] if a downdate loses positive definiteness.
pub fn cholupdate<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    factor: &mut DenseMatrix<R, F>,
    x: &DeviceVec<R, F>,
    sign: UpdateSign,
) -> Result<()> {
    let n = factor.nrows();
    if n != factor.ncols() {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "cholupdate requires a square factor, got {}x{}",
            factor.nrows(),
            factor.ncols()
        )));
    }
    if x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "cholupdate (x.len)",
            expected: n,
            actual: x.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }

    let mut w = x.clone_device(client);
    let rot_buf = DeviceVec::<R, F>::uninit(client, 2 * ROT_BLOCK_SIZE);
    let status = DeviceVec::<R, u32>::zeros(client, 1);

    cholupdate_chunk_with_scratch(client, uplo, factor, &mut w, n, 1, &rot_buf, &status, sign);

    if sign == UpdateSign::Downdate {
        let st = status.to_vec(client)?[0];
        if st != 0 {
            return Err(LibreSparseError::NotPositiveDefinite { pivot: st as usize });
        }
    }
    Ok(())
}

/// Rank-$k$ Cholesky factorization update ($A' = A + X X^T$) or downdate ($A' = A - X X^T$)
/// in $O(k n^2)$ operations on GPU (`x` is `n x k`, column-major).
///
/// Fuses up to 8 updates per pass over `L` / `U` (`CHOL_FUSED_KB = 8`) with register-resident
/// trailing updates and zero intermediate host syncs across all `k` columns.
/// Returns [`LibreSparseError::NotPositiveDefinite`] if a downdate loses positive definiteness.
pub fn cholupdate_rank_k<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    factor: &mut DenseMatrix<R, F>,
    x: &DenseMatrix<R, F>,
    sign: UpdateSign,
) -> Result<()> {
    let n = factor.nrows();
    if n != factor.ncols() {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "cholupdate_rank_k requires a square factor, got {}x{}",
            factor.nrows(),
            factor.ncols()
        )));
    }
    if x.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "cholupdate_rank_k (x.nrows)",
            expected: n,
            actual: x.nrows(),
        });
    }
    let k = x.ncols();
    if n == 0 || k == 0 {
        return Ok(());
    }

    let max_kb = k.min(CHOL_FUSED_KB);
    let mut w = DeviceVec::<R, F>::uninit(client, n * max_kb);
    let rot_buf = DeviceVec::<R, F>::uninit(client, 2 * ROT_BLOCK_SIZE * max_kb);
    let status = DeviceVec::<R, u32>::zeros(client, 1);

    let mut col0 = 0usize;
    while col0 < k {
        let kb = (k - col0).min(CHOL_FUSED_KB);
        let (cc, cd) = launch_config_1d(n * kb);
        unsafe {
            copy_cols_chunk_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                x.as_array_arg(),
                w.as_array_arg(),
                n as u32,
                x.ld() as u32,
                col0 as u32,
                kb as u32,
            );
        }
        cholupdate_chunk_with_scratch(client, uplo, factor, &mut w, n, kb, &rot_buf, &status, sign);
        col0 += kb;
    }

    if sign == UpdateSign::Downdate {
        let st = status.to_vec(client)?[0];
        if st != 0 {
            return Err(LibreSparseError::NotPositiveDefinite { pivot: st as usize });
        }
    }
    Ok(())
}

// ============================================================================
// GPU Kernels for Blocked Givens QR Updates (`qrupdate`)
// ============================================================================

/// Compute Givens rotation `(c, s, r)` such that `c*a + s*b = r`, `-s*a + c*b = 0`.
#[cube]
fn gpu_givens<F: Float>(a: F, b: F) -> (F, F, F) {
    if b == F::new(0.0) {
        (F::new(1.0), F::new(0.0), a)
    } else if a == F::new(0.0) {
        let s = if b >= F::new(0.0) {
            F::new(1.0)
        } else {
            F::new(-1.0)
        };
        (F::new(0.0), s, F::abs(b))
    } else {
        let r = gpu_hypot::<F>(a, b);
        (a / r, b / r, r)
    }
}

/// Precompute all bottom-up Givens rotations `(c_k, s_k)` (`k = 0 .. (end_idx - start_idx)`)
/// reducing `vec[start_idx..=end_idx]` from bottom `i = end_idx` down to `start_idx + 1`
/// so that `vec[start_idx]` holds the norm and `vec[start_idx+1..=end_idx] = 0`.
///
/// Rotation `k` (in execution order `0, 1, ..., num_rot - 1`) rotates pair `(row - 1, row)`
/// where `row = end_idx - k`.
#[cube(launch_unchecked)]
fn precompute_bottom_up_givens_kernel<F: Float>(
    vec: &mut Array<F>,
    rot_buf: &mut Array<F>,
    start_idx_u32: u32,
    end_idx_u32: u32,
) {
    if ABSOLUTE_POS != 0 {
        terminate!();
    }
    let start_idx = start_idx_u32 as usize;
    let end_idx = end_idx_u32 as usize;
    let num_rot = end_idx - start_idx;

    let mut cur = vec[end_idx];
    let mut k = 0usize;
    while k < num_rot {
        let row = end_idx - k;
        let top = vec[row - 1];
        let (c, s, r) = gpu_givens::<F>(top, cur);
        rot_buf[2 * k] = c;
        rot_buf[2 * k + 1] = s;
        vec[row] = F::new(0.0);
        cur = r;
        k += 1;
    }
    vec[start_idx] = cur;
}

/// Apply `num_rot = end_idx - start_idx` precomputed bottom-up Givens rotations from the LEFT
/// to `R` (`rows x cols`) on columns `col_start..cols`:
/// each thread owns one column `col`, keeps the sliding element `r_bot` in a register, and
/// sweeps `i` from `end_idx` down to `start_idx + 1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn apply_bottom_up_givens_left_r_kernel<F: Float>(
    r_mat: &mut Array<F>,
    rot_buf: &Array<F>,
    ldr_u32: u32,
    col_start_u32: u32,
    ncols_u32: u32,
    start_idx_u32: u32,
    end_idx_u32: u32,
) {
    let col_start = col_start_u32 as usize;
    let ncols = ncols_u32 as usize;
    let ldr = ldr_u32 as usize;
    let start_idx = start_idx_u32 as usize;
    let end_idx = end_idx_u32 as usize;
    let num_rot = end_idx - start_idx;

    let mut col = col_start + ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while col < ncols {
        let base = col * ldr;
        let mut bot = r_mat[end_idx + base];
        let mut k = 0usize;
        while k < num_rot {
            let row = end_idx - k;
            let top = r_mat[(row - 1) + base];
            let c = rot_buf[2 * k];
            let s = rot_buf[2 * k + 1];
            let new_top = c * top + s * bot;
            let new_bot = -s * top + c * bot;
            r_mat[row + base] = new_bot;
            bot = new_top;
            k += 1;
        }
        r_mat[start_idx + base] = bot;
        col += stride;
    }
}

/// Apply `num_rot = end_idx - start_idx` precomputed bottom-up Givens rotations from the RIGHT
/// (`Q <- Q * G^T`) to `Q` (`nrows x qcols`):
/// each thread owns one row `row in 0..nrows` (100% coalesced across `row`!) and sweeps columns
/// `end_idx` down to `start_idx + 1` keeping the sliding entry in a register.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn apply_bottom_up_givens_right_q_kernel<F: Float>(
    q_mat: &mut Array<F>,
    rot_buf: &Array<F>,
    nrows_u32: u32,
    ldq_u32: u32,
    start_idx_u32: u32,
    end_idx_u32: u32,
) {
    let nrows = nrows_u32 as usize;
    let ldq = ldq_u32 as usize;
    let start_idx = start_idx_u32 as usize;
    let end_idx = end_idx_u32 as usize;
    let num_rot = end_idx - start_idx;

    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while row < nrows {
        let mut bot = q_mat[row + end_idx * ldq];
        let mut k = 0usize;
        while k < num_rot {
            let col = end_idx - k;
            let top = q_mat[row + (col - 1) * ldq];
            let c = rot_buf[2 * k];
            let s = rot_buf[2 * k + 1];
            let new_top = c * top + s * bot;
            let new_bot = -s * top + c * bot;
            q_mat[row + col * ldq] = new_bot;
            bot = new_top;
            k += 1;
        }
        q_mat[row + start_idx * ldq] = bot;
        row += stride;
    }
}

/// Add `alpha_vec[0] * v[col]` to row `0` of `R` (`0..ncols`).
#[cube(launch_unchecked)]
fn add_row0_rank1_kernel<F: Float>(
    r_mat: &mut Array<F>,
    alpha_vec: &Array<F>,
    v: &Array<F>,
    ldr_u32: u32,
    ncols_u32: u32,
) {
    let ncols = ncols_u32 as usize;
    let ldr = ldr_u32 as usize;
    let alpha = alpha_vec[0];
    let mut col = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while col < ncols {
        r_mat[col * ldr] = r_mat[col * ldr] + alpha * v[col];
        col += stride;
    }
}

/// Single-CTA blocked top-down Hessenberg-to-triangular Givens kernel on columns `j0..j0+jb`
/// of upper-Hessenberg `R` (`R[j+1, j]` is the subdiagonal to zero for `j in j0..j0+jb`).
/// Updates `R[j0..j0+jb+1, j0..j0+jb]` and writes the `jb` rotations `(c, s)` into `rot_buf`.
#[cube(launch_unchecked)]
fn top_down_hess_diag_kernel<F: Float>(
    r_mat: &mut Array<F>,
    rot_buf: &mut Array<F>,
    ldr_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ldr = ldr_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_rot = SharedMemory::<F>::new(4usize);
    let mut k = 0usize;
    while k < jb {
        if tid == 0 {
            let j = j0 + k;
            let a = r_mat[j + j * ldr];
            let b = r_mat[(j + 1) + j * ldr];
            let (c, s, r) = gpu_givens::<F>(a, b);
            r_mat[j + j * ldr] = r;
            r_mat[(j + 1) + j * ldr] = F::new(0.0);
            s_rot[0] = c;
            s_rot[1] = s;
            rot_buf[2 * k] = c;
            rot_buf[2 * k + 1] = s;
        }
        sync_cube();

        let c = s_rot[0];
        let s = s_rot[1];
        if tid > k && tid < jb {
            let col = j0 + tid;
            let j = j0 + k;
            let top = r_mat[j + col * ldr];
            let bot = r_mat[(j + 1) + col * ldr];
            r_mat[j + col * ldr] = c * top + s * bot;
            r_mat[(j + 1) + col * ldr] = -s * top + c * bot;
        }
        sync_cube();

        k += 1;
    }
}

/// Apply `jb` top-down Givens rotations from `rot_buf` to trailing columns `(j0+jb)..ncols` of `R`
/// (left application on consecutive row pairs `(j0+k, j0+k+1)`).
#[cube(launch_unchecked)]
fn top_down_hess_trail_r_kernel<F: Float>(
    r_mat: &mut Array<F>,
    rot_buf: &Array<F>,
    ldr_u32: u32,
    ncols_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ldr = ldr_u32 as usize;
    let ncols = ncols_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_rot = SharedMemory::<F>::new(2 * ROT_BLOCK_SIZE);
    if tid < 2 * jb {
        s_rot[tid] = rot_buf[tid];
    }
    sync_cube();

    let mut col = j0 + jb + ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while col < ncols {
        let base = col * ldr;
        let mut top = r_mat[j0 + base];
        let mut k = 0usize;
        while k < jb {
            let c = s_rot[2 * k];
            let s = s_rot[2 * k + 1];
            let bot = r_mat[(j0 + k + 1) + base];
            r_mat[(j0 + k) + base] = c * top + s * bot;
            top = -s * top + c * bot;
            k += 1;
        }
        r_mat[(j0 + jb) + base] = top;
        col += stride;
    }
}

/// Apply `jb` top-down Givens rotations from `rot_buf` to `Q` from the RIGHT (`Q <- Q * G^T`)
/// on consecutive column pairs `(j0+k, j0+k+1)`, coalesced across rows `0..nrows`.
#[cube(launch_unchecked)]
fn top_down_hess_right_q_kernel<F: Float>(
    q_mat: &mut Array<F>,
    rot_buf: &Array<F>,
    nrows_u32: u32,
    ldq_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let nrows = nrows_u32 as usize;
    let ldq = ldq_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_rot = SharedMemory::<F>::new(2 * ROT_BLOCK_SIZE);
    if tid < 2 * jb {
        s_rot[tid] = rot_buf[tid];
    }
    sync_cube();

    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while row < nrows {
        let mut top = q_mat[row + j0 * ldq];
        let mut k = 0usize;
        while k < jb {
            let c = s_rot[2 * k];
            let s = s_rot[2 * k + 1];
            let bot = q_mat[row + (j0 + k + 1) * ldq];
            q_mat[row + (j0 + k) * ldq] = c * top + s * bot;
            top = -s * top + c * bot;
            k += 1;
        }
        q_mat[row + (j0 + jb) * ldq] = top;
        row += stride;
    }
}

/// Blocked top-down Hessenberg-to-triangular restore on columns `j_start..j_end` of `R` and `Q`.
fn restore_hessenberg_top_down<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    q: &mut DenseMatrix<R, F>,
    r: &mut DenseMatrix<R, F>,
    j_start: usize,
    j_end: usize,
) {
    if j_start >= j_end {
        return;
    }
    let rot_buf = DeviceVec::<R, F>::uninit(client, 2 * ROT_BLOCK_SIZE);
    let m = q.nrows();
    let n = r.ncols();
    let ldq = q.ld();
    let ldr = r.ld();
    let (q_cc, q_cd) = launch_config_1d(m);

    let mut j0 = j_start;
    while j0 < j_end {
        let jb = ROT_BLOCK_SIZE.min(j_end - j0);
        unsafe {
            top_down_hess_diag_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(ROT_BLOCK_SIZE as u32),
                r.as_array_arg(),
                rot_buf.as_array_arg(),
                ldr as u32,
                j0 as u32,
                jb as u32,
            );
        }
        if j0 + jb < n {
            let (r_cc, r_cd) = launch_config_1d(n - (j0 + jb));
            unsafe {
                top_down_hess_trail_r_kernel::launch_unchecked::<F, R>(
                    client,
                    r_cc,
                    r_cd,
                    r.as_array_arg(),
                    rot_buf.as_array_arg(),
                    ldr as u32,
                    n as u32,
                    j0 as u32,
                    jb as u32,
                );
            }
        }
        if m > 0 {
            unsafe {
                top_down_hess_right_q_kernel::launch_unchecked::<F, R>(
                    client,
                    q_cc.clone(),
                    q_cd,
                    q.as_array_arg(),
                    rot_buf.as_array_arg(),
                    m as u32,
                    ldq as u32,
                    j0 as u32,
                    jb as u32,
                );
            }
        }
        j0 += jb;
    }
}

/// Copy submatrix `src[0..rows, 0..cols]` into `dst[0..rows, 0..cols]`.
#[cube(launch_unchecked)]
fn copy_rect_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
    rows_u32: u32,
    cols_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let rows = rows_u32 as usize;
    let cols = cols_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let total = rows * cols;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % rows;
        let c = idx / rows;
        dst[r + c * ld_dst] = src[r + c * ld_src];
        idx += stride;
    }
}

/// Insert `col_vec` at column `col_idx` of `src` (`rows x ncols`) into `dst` (`rows x (ncols+1)`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn insert_col_kernel<F: Float>(
    src: &Array<F>,
    col_vec: &Array<F>,
    dst: &mut Array<F>,
    rows_u32: u32,
    ncols_src_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
    col_idx_u32: u32,
) {
    let rows = rows_u32 as usize;
    let ncols_dst = ncols_src_u32 as usize + 1;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let col_idx = col_idx_u32 as usize;
    let total = rows * ncols_dst;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % rows;
        let c = idx / rows;
        let val = if c < col_idx {
            src[r + c * ld_src]
        } else if c == col_idx {
            col_vec[r]
        } else {
            src[r + (c - 1) * ld_src]
        };
        dst[r + c * ld_dst] = val;
        idx += stride;
    }
}

/// Delete column `col_idx` from `src` (`rows x ncols_src`) into `dst` (`rows x (ncols_src-1)`).
#[cube(launch_unchecked)]
fn delete_col_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
    rows_u32: u32,
    ncols_dst_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
    col_idx_u32: u32,
) {
    let rows = rows_u32 as usize;
    let ncols_dst = ncols_dst_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let col_idx = col_idx_u32 as usize;
    let total = rows * ncols_dst;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % rows;
        let c = idx / rows;
        let sc = if c < col_idx { c } else { c + 1 };
        dst[r + c * ld_dst] = src[r + sc * ld_src];
        idx += stride;
    }
}

/// Build extended `Q_ext` (`(m+1) x (p+1)`) = `[[Q, 0], [0, 1]]` for `qr_append_row`.
#[cube(launch_unchecked)]
fn build_q_append_row_kernel<F: Float>(
    q_src: &Array<F>,
    q_dst: &mut Array<F>,
    m_u32: u32,
    p_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let m = m_u32 as usize;
    let p = p_u32 as usize;
    let m1 = m + 1;
    let p1 = p + 1;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let total = m1 * p1;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % m1;
        let c = idx / m1;
        let val = if r < m && c < p {
            q_src[r + c * ld_src]
        } else if r == m && c == p {
            F::new(1.0)
        } else {
            F::new(0.0)
        };
        q_dst[r + c * ld_dst] = val;
        idx += stride;
    }
}

/// Build extended `R_ext` (`(p+1) x n`) = `[R; row^T]` for `qr_append_row`.
#[cube(launch_unchecked)]
fn build_r_append_row_kernel<F: Float>(
    r_src: &Array<F>,
    row_vec: &Array<F>,
    r_dst: &mut Array<F>,
    p_u32: u32,
    n_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let p = p_u32 as usize;
    let n = n_u32 as usize;
    let p1 = p + 1;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let total = p1 * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % p1;
        let c = idx / p1;
        r_dst[r + c * ld_dst] = if r < p {
            r_src[r + c * ld_src]
        } else {
            row_vec[c]
        };
        idx += stride;
    }
}

/// Blocked diagonal Givens kernel for `qr_append_row`: zeros `R_ext[p, j0..j0+jb]` against
/// `R_ext[j0+k, j0+k]`, updating `R_ext` inside columns `j0..j0+jb` and writing `(c, s)` to `rot_buf`.
#[cube(launch_unchecked)]
fn append_row_diag_kernel<F: Float>(
    r_ext: &mut Array<F>,
    rot_buf: &mut Array<F>,
    ldr_u32: u32,
    bot_row_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ldr = ldr_u32 as usize;
    let bot_row = bot_row_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_rot = SharedMemory::<F>::new(4usize);
    let mut k = 0usize;
    while k < jb {
        if tid == 0 {
            let j = j0 + k;
            let a = r_ext[j + j * ldr];
            let b = r_ext[bot_row + j * ldr];
            let (c, s, r) = gpu_givens::<F>(a, b);
            r_ext[j + j * ldr] = r;
            r_ext[bot_row + j * ldr] = F::new(0.0);
            s_rot[0] = c;
            s_rot[1] = s;
            rot_buf[2 * k] = c;
            rot_buf[2 * k + 1] = s;
        }
        sync_cube();

        let c = s_rot[0];
        let s = s_rot[1];
        if tid > k && tid < jb {
            let col = j0 + tid;
            let j = j0 + k;
            let top = r_ext[j + col * ldr];
            let bot = r_ext[bot_row + col * ldr];
            r_ext[j + col * ldr] = c * top + s * bot;
            r_ext[bot_row + col * ldr] = -s * top + c * bot;
        }
        sync_cube();

        k += 1;
    }
}

/// Apply `jb` rotations `(j0+k, bot_row)` to trailing columns `(j0+jb)..n` of `R_ext`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn append_row_trail_r_kernel<F: Float>(
    r_ext: &mut Array<F>,
    rot_buf: &Array<F>,
    ldr_u32: u32,
    n_u32: u32,
    bot_row_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ldr = ldr_u32 as usize;
    let n = n_u32 as usize;
    let bot_row = bot_row_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_rot = SharedMemory::<F>::new(2 * ROT_BLOCK_SIZE);
    if tid < 2 * jb {
        s_rot[tid] = rot_buf[tid];
    }
    sync_cube();

    let mut col = j0 + jb + ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while col < n {
        let base = col * ldr;
        let mut bot = r_ext[bot_row + base];
        let mut k = 0usize;
        while k < jb {
            let c = s_rot[2 * k];
            let s = s_rot[2 * k + 1];
            let top = r_ext[(j0 + k) + base];
            r_ext[(j0 + k) + base] = c * top + s * bot;
            bot = -s * top + c * bot;
            k += 1;
        }
        r_ext[bot_row + base] = bot;
        col += stride;
    }
}

/// Apply `jb` rotations `(j0+k, bot_col)` from the right to `Q_ext` (`nrows x (p+1)`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn append_row_right_q_kernel<F: Float>(
    q_ext: &mut Array<F>,
    rot_buf: &Array<F>,
    nrows_u32: u32,
    ldq_u32: u32,
    bot_col_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let nrows = nrows_u32 as usize;
    let ldq = ldq_u32 as usize;
    let bot_col = bot_col_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_rot = SharedMemory::<F>::new(2 * ROT_BLOCK_SIZE);
    if tid < 2 * jb {
        s_rot[tid] = rot_buf[tid];
    }
    sync_cube();

    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while row < nrows {
        let mut bot = q_ext[row + bot_col * ldq];
        let mut k = 0usize;
        while k < jb {
            let c = s_rot[2 * k];
            let s = s_rot[2 * k + 1];
            let top = q_ext[row + (j0 + k) * ldq];
            q_ext[row + (j0 + k) * ldq] = c * top + s * bot;
            bot = -s * top + c * bot;
            k += 1;
        }
        q_ext[row + bot_col * ldq] = bot;
        row += stride;
    }
}

/// Extract row `row_idx` of `Q` (`m x m`) into vector `out[0..m]`.
#[cube(launch_unchecked)]
fn extract_row_kernel<F: Float>(
    q: &Array<F>,
    out: &mut Array<F>,
    m_u32: u32,
    ldq_u32: u32,
    row_idx_u32: u32,
) {
    let m = m_u32 as usize;
    let ldq = ldq_u32 as usize;
    let row_idx = row_idx_u32 as usize;
    let mut c = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while c < m {
        out[c] = q[row_idx + c * ldq];
        c += stride;
    }
}

/// Drop row `row_idx` and column `0` from `Q` (`m x m`) into `Q_out` (`(m-1) x (m-1)`).
#[cube(launch_unchecked)]
fn drop_row_and_col0_kernel<F: Float>(
    q_src: &Array<F>,
    q_dst: &mut Array<F>,
    m_dst_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
    row_idx_u32: u32,
) {
    let m_dst = m_dst_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let row_idx = row_idx_u32 as usize;
    let total = m_dst * m_dst;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % m_dst;
        let c = idx / m_dst;
        let sr = if r < row_idx { r } else { r + 1 };
        let sc = c + 1;
        q_dst[r + c * ld_dst] = q_src[sr + sc * ld_src];
        idx += stride;
    }
}

/// Drop row `0` from `R` (`m x n`) into `R_out` (`(m-1) x n`).
#[cube(launch_unchecked)]
fn drop_row0_kernel<F: Float>(
    r_src: &Array<F>,
    r_dst: &mut Array<F>,
    m_dst_u32: u32,
    n_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let m_dst = m_dst_u32 as usize;
    let n = n_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let total = m_dst * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % m_dst;
        let c = idx / m_dst;
        r_dst[r + c * ld_dst] = r_src[(r + 1) + c * ld_src];
        idx += stride;
    }
}

/// Build extended `Q_ext` (`m x (p+1)`) = `[Q, q_extra / scale]` and `w_ext` (`p+1`) = `[w; scale]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn build_thin_qr_ext_kernel<F: Float + CubeElement>(
    q_src: &Array<F>,
    u_perp: &Array<F>,
    q_dst: &mut Array<F>,
    m_u32: u32,
    p_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
    inv_norm: F,
) {
    let m = m_u32 as usize;
    let p = p_u32 as usize;
    let p1 = p + 1;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let total = m * p1;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % m;
        let c = idx / m;
        q_dst[r + c * ld_dst] = if c < p {
            q_src[r + c * ld_src]
        } else {
            u_perp[r] * inv_norm
        };
        idx += stride;
    }
}

/// Copy `R` (`p x n`) into top `p` rows of `R_ext` (`(p+1) x n`) and zero row `p`.
#[cube(launch_unchecked)]
fn build_r_pad_zero_row_kernel<F: Float>(
    r_src: &Array<F>,
    r_dst: &mut Array<F>,
    p_u32: u32,
    n_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let p = p_u32 as usize;
    let n = n_u32 as usize;
    let p1 = p + 1;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let total = p1 * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % p1;
        let c = idx / p1;
        r_dst[r + c * ld_dst] = if r < p {
            r_src[r + c * ld_src]
        } else {
            F::new(0.0)
        };
        idx += stride;
    }
}

/// Build `w_ext` (`p + 1`) = `[w[0..p], tail_val]`.
#[cube(launch_unchecked)]
fn build_w_ext_kernel<F: Float + CubeElement>(w_src: &Array<F>, w_dst: &mut Array<F>, p_u32: u32, tail_val: F) {
    let p = p_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i <= p {
        w_dst[i] = if i < p { w_src[i] } else { tail_val };
        i += stride;
    }
}

// ============================================================================
// Public QR Update Entry Points
// ============================================================================

/// Rank-1 QR factorization update ($Q' R' = Q R + u v^T$) in $O(m n)$ operations on GPU.
///
/// Supports both:
/// - **Full QR**: `q` is `m x m` orthogonal, `r` is `m x n` upper triangular.
/// - **Thin QR**: `q` is `m x p` orthonormal (`p = n < m`), `r` is `p x n` upper triangular.
///   The orthogonal component $u_\perp = u - Q (Q^T u)$ is handled via a temporary rank-1
///   subspace extension (`p + 1` columns) and dropped once upper triangularity is restored.
pub fn qrupdate_rank1<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    q: &mut DenseMatrix<R, F>,
    r: &mut DenseMatrix<R, F>,
    u: &DeviceVec<R, F>,
    v: &DeviceVec<R, F>,
) -> Result<()> {
    let m = q.nrows();
    let p = q.ncols();
    let n = r.ncols();
    if r.nrows() != p {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qrupdate_rank1 (r.nrows vs q.ncols)",
            expected: p,
            actual: r.nrows(),
        });
    }
    if u.len() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qrupdate_rank1 (u.len)",
            expected: m,
            actual: u.len(),
        });
    }
    if v.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qrupdate_rank1 (v.len)",
            expected: n,
            actual: v.len(),
        });
    }
    if p > m {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "qrupdate_rank1 requires q.ncols() <= q.nrows(), got {}x{}",
            m, p
        )));
    }
    if m == 0 || n == 0 || p == 0 {
        return Ok(());
    }

    // 1. Compute w = Q^T * u (length p).
    let mut w = DeviceVec::<R, F>::zeros(client, p);
    gemv(client, Transpose::Trans, F::new(1.0), q, u, F::new(0.0), &mut w)?;

    if p == m {
        // Full QR path: u lies entirely in span(Q).
        if m > 1 {
            let rot_buf = DeviceVec::<R, F>::uninit(client, 2 * (m - 1));
            unsafe {
                precompute_bottom_up_givens_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    w.as_array_arg(),
                    rot_buf.as_array_arg(),
                    0u32,
                    (m - 1) as u32,
                );
            }
            let (r_cc, r_cd) = launch_config_1d(n);
            unsafe {
                apply_bottom_up_givens_left_r_kernel::launch_unchecked::<F, R>(
                    client,
                    r_cc,
                    r_cd,
                    r.as_array_arg(),
                    rot_buf.as_array_arg(),
                    r.ld() as u32,
                    0u32,
                    n as u32,
                    0u32,
                    (m - 1) as u32,
                );
            }
            let (q_cc, q_cd) = launch_config_1d(m);
            unsafe {
                apply_bottom_up_givens_right_q_kernel::launch_unchecked::<F, R>(
                    client,
                    q_cc,
                    q_cd,
                    q.as_array_arg(),
                    rot_buf.as_array_arg(),
                    m as u32,
                    q.ld() as u32,
                    0u32,
                    (m - 1) as u32,
                );
            }
        }
        let (r0_cc, r0_cd) = launch_config_1d(n);
        unsafe {
            add_row0_rank1_kernel::launch_unchecked::<F, R>(
                client,
                r0_cc,
                r0_cd,
                r.as_array_arg(),
                w.as_array_arg(),
                v.as_array_arg(),
                r.ld() as u32,
                n as u32,
            );
        }
        let j_end = (m - 1).min(n);
        restore_hessenberg_top_down(client, q, r, 0, j_end);
        return Ok(());
    }

    // Thin QR path (`p < m`, typically `p == n`):
    // Compute orthogonal residual u_perp = u - Q * w with CGS2 reorthogonalization for full precision.
    let mut u_perp = u.clone_device(client);
    gemv(
        client,
        Transpose::NoTrans,
        F::new(-1.0),
        q,
        &w,
        F::new(1.0),
        &mut u_perp,
    )?;
    let mut dw = DeviceVec::<R, F>::zeros(client, p);
    gemv(
        client,
        Transpose::Trans,
        F::new(1.0),
        q,
        &u_perp,
        F::new(0.0),
        &mut dw,
    )?;
    axpy(client, F::new(1.0), &dw, &mut w)?;
    gemv(
        client,
        Transpose::NoTrans,
        F::new(-1.0),
        q,
        &dw,
        F::new(1.0),
        &mut u_perp,
    )?;
    let norm_perp = nrm2(client, &u_perp)?;
    let norm_perp_f64 = norm_perp.to_f64().unwrap_or(0.0);

    if norm_perp_f64 == 0.0 {
        // u already lies in span(Q): update directly inside `p x n` without extending!
        if p > 1 {
            let rot_buf = DeviceVec::<R, F>::uninit(client, 2 * (p - 1));
            unsafe {
                precompute_bottom_up_givens_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    w.as_array_arg(),
                    rot_buf.as_array_arg(),
                    0u32,
                    (p - 1) as u32,
                );
            }
            let (r_cc, r_cd) = launch_config_1d(n);
            unsafe {
                apply_bottom_up_givens_left_r_kernel::launch_unchecked::<F, R>(
                    client,
                    r_cc,
                    r_cd,
                    r.as_array_arg(),
                    rot_buf.as_array_arg(),
                    r.ld() as u32,
                    0u32,
                    n as u32,
                    0u32,
                    (p - 1) as u32,
                );
            }
            let (q_cc, q_cd) = launch_config_1d(m);
            unsafe {
                apply_bottom_up_givens_right_q_kernel::launch_unchecked::<F, R>(
                    client,
                    q_cc,
                    q_cd,
                    q.as_array_arg(),
                    rot_buf.as_array_arg(),
                    m as u32,
                    q.ld() as u32,
                    0u32,
                    (p - 1) as u32,
                );
            }
        }
        let (r0_cc, r0_cd) = launch_config_1d(n);
        unsafe {
            add_row0_rank1_kernel::launch_unchecked::<F, R>(
                client,
                r0_cc,
                r0_cd,
                r.as_array_arg(),
                w.as_array_arg(),
                v.as_array_arg(),
                r.ld() as u32,
                n as u32,
            );
        }
        restore_hessenberg_top_down(client, q, r, 0, (p - 1).min(n));
        return Ok(());
    }

    // Build `(p + 1)`-column extended Q_ext and `(p + 1)`-row extended R_ext, apply Givens, then drop row/col `p`.
    let p1 = p + 1;
    let mut q_ext = DenseMatrix::<R, F>::uninit(client, m, p1);
    let mut r_ext = DenseMatrix::<R, F>::uninit(client, p1, n);
    let w_ext = DeviceVec::<R, F>::uninit(client, p1);
    let inv_norm = F::from(1.0 / norm_perp_f64).unwrap_or_else(|| F::new((1.0 / norm_perp_f64) as f32));

    let (qe_cc, qe_cd) = launch_config_1d(m * p1);
    unsafe {
        build_thin_qr_ext_kernel::launch_unchecked::<F, R>(
            client,
            qe_cc,
            qe_cd,
            q.as_array_arg(),
            u_perp.as_array_arg(),
            q_ext.as_array_arg(),
            m as u32,
            p as u32,
            q.ld() as u32,
            q_ext.ld() as u32,
            inv_norm,
        );
    }
    let (re_cc, re_cd) = launch_config_1d(p1 * n);
    unsafe {
        build_r_pad_zero_row_kernel::launch_unchecked::<F, R>(
            client,
            re_cc,
            re_cd,
            r.as_array_arg(),
            r_ext.as_array_arg(),
            p as u32,
            n as u32,
            r.ld() as u32,
            r_ext.ld() as u32,
        );
    }
    let (we_cc, we_cd) = launch_config_1d(p1);
    unsafe {
        build_w_ext_kernel::launch_unchecked::<F, R>(
            client,
            we_cc,
            we_cd,
            w.as_array_arg(),
            w_ext.as_array_arg(),
            p as u32,
            norm_perp,
        );
    }

    let rot_buf = DeviceVec::<R, F>::uninit(client, 2 * p);
    unsafe {
        precompute_bottom_up_givens_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            w_ext.as_array_arg(),
            rot_buf.as_array_arg(),
            0u32,
            p as u32,
        );
    }
    let (r_cc, r_cd) = launch_config_1d(n);
    unsafe {
        apply_bottom_up_givens_left_r_kernel::launch_unchecked::<F, R>(
            client,
            r_cc.clone(),
            r_cd,
            r_ext.as_array_arg(),
            rot_buf.as_array_arg(),
            r_ext.ld() as u32,
            0u32,
            n as u32,
            0u32,
            p as u32,
        );
    }
    let (q_cc, q_cd) = launch_config_1d(m);
    unsafe {
        apply_bottom_up_givens_right_q_kernel::launch_unchecked::<F, R>(
            client,
            q_cc,
            q_cd,
            q_ext.as_array_arg(),
            rot_buf.as_array_arg(),
            m as u32,
            q_ext.ld() as u32,
            0u32,
            p as u32,
        );
    }
    unsafe {
        add_row0_rank1_kernel::launch_unchecked::<F, R>(
            client,
            r_cc,
            r_cd,
            r_ext.as_array_arg(),
            w_ext.as_array_arg(),
            v.as_array_arg(),
            r_ext.ld() as u32,
            n as u32,
        );
    }

    restore_hessenberg_top_down(client, &mut q_ext, &mut r_ext, 0, p.min(n));

    // Copy leading `m x p` of `q_ext` back to `q` and top `p x n` of `r_ext` back to `r`.
    let (qc_cc, qc_cd) = launch_config_1d(m * p);
    unsafe {
        copy_rect_kernel::launch_unchecked::<F, R>(
            client,
            qc_cc,
            qc_cd,
            q_ext.as_array_arg(),
            q.as_array_arg(),
            m as u32,
            p as u32,
            q_ext.ld() as u32,
            q.ld() as u32,
        );
    }
    let (rc_cc, rc_cd) = launch_config_1d(p * n);
    unsafe {
        copy_rect_kernel::launch_unchecked::<F, R>(
            client,
            rc_cc,
            rc_cd,
            r_ext.as_array_arg(),
            r.as_array_arg(),
            p as u32,
            n as u32,
            r_ext.ld() as u32,
            r.ld() as u32,
        );
    }

    Ok(())
}

/// Insert a new column `col` (`len = m`) at position `col_idx` (`0..=n`) into a QR factorization
/// $A = Q R$, updating `q` in-place and returning the new upper-triangular factor $R'$.
///
/// Supports both:
/// - **Full QR** (`q` is `m x m`, `r` is `m x n`): keeps `q` `m x m` and returns `R'` (`m x (n+1)`).
/// - **Thin QR** (`q` is `m x p` with `p < m`, `r` is `p x n`): grows `q` to `m x (p+1)` and
///   returns `R'` (`(p+1) x (n+1)`).
pub fn qr_insert_col<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    q: &mut DenseMatrix<R, F>,
    r: &DenseMatrix<R, F>,
    col_idx: usize,
    col: &DeviceVec<R, F>,
) -> Result<DenseMatrix<R, F>> {
    let m = q.nrows();
    let p = q.ncols();
    let n = r.ncols();
    if r.nrows() != p {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_insert_col (r.nrows vs q.ncols)",
            expected: p,
            actual: r.nrows(),
        });
    }
    if col.len() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_insert_col (col.len)",
            expected: m,
            actual: col.len(),
        });
    }
    if col_idx > n {
        return Err(LibreSparseError::InvalidConfig(format!(
            "qr_insert_col col_idx ({col_idx}) out of bounds for ncols={n}"
        )));
    }
    if m == 0 {
        return Ok(DenseMatrix::zeros(client, 0, n + 1));
    }

    let mut c_vec = DeviceVec::<R, F>::zeros(client, p);
    if p > 0 {
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            q,
            col,
            F::new(0.0),
            &mut c_vec,
        )?;
    }

    let (p_new, r_new, c_full) = if p < m {
        // Thin QR: extend Q with normalized orthogonal residual of `col` (CGS2).
        let mut u_perp = col.clone_device(client);
        if p > 0 {
            gemv(
                client,
                Transpose::NoTrans,
                F::new(-1.0),
                q,
                &c_vec,
                F::new(1.0),
                &mut u_perp,
            )?;
            let mut dc = DeviceVec::<R, F>::zeros(client, p);
            gemv(
                client,
                Transpose::Trans,
                F::new(1.0),
                q,
                &u_perp,
                F::new(0.0),
                &mut dc,
            )?;
            axpy(client, F::new(1.0), &dc, &mut c_vec)?;
            gemv(
                client,
                Transpose::NoTrans,
                F::new(-1.0),
                q,
                &dc,
                F::new(1.0),
                &mut u_perp,
            )?;
        }
        let norm_perp = nrm2(client, &u_perp)?;
        let norm_f64 = norm_perp.to_f64().unwrap_or(0.0);
        let p1 = p + 1;
        let q_ext = DenseMatrix::<R, F>::uninit(client, m, p1);
        let inv_n = if norm_f64 > 0.0 {
            F::from(1.0 / norm_f64).unwrap_or_else(|| F::new((1.0 / norm_f64) as f32))
        } else {
            F::new(0.0)
        };
        let (qe_cc, qe_cd) = launch_config_1d(m * p1);
        unsafe {
            build_thin_qr_ext_kernel::launch_unchecked::<F, R>(
                client,
                qe_cc,
                qe_cd,
                q.as_array_arg(),
                u_perp.as_array_arg(),
                q_ext.as_array_arg(),
                m as u32,
                p as u32,
                q.ld() as u32,
                q_ext.ld() as u32,
                inv_n,
            );
        }
        *q = q_ext;

        let r_pad = DenseMatrix::<R, F>::uninit(client, p1, n);
        if n > 0 {
            let (rp_cc, rp_cd) = launch_config_1d(p1 * n);
            unsafe {
                build_r_pad_zero_row_kernel::launch_unchecked::<F, R>(
                    client,
                    rp_cc,
                    rp_cd,
                    r.as_array_arg(),
                    r_pad.as_array_arg(),
                    p as u32,
                    n as u32,
                    r.ld() as u32,
                    r_pad.ld() as u32,
                );
            }
        }
        let c_ext = DeviceVec::<R, F>::uninit(client, p1);
        let (ce_cc, ce_cd) = launch_config_1d(p1);
        unsafe {
            build_w_ext_kernel::launch_unchecked::<F, R>(
                client,
                ce_cc,
                ce_cd,
                c_vec.as_array_arg(),
                c_ext.as_array_arg(),
                p as u32,
                norm_perp,
            );
        }
        let r_ins = DenseMatrix::<R, F>::uninit(client, p1, n + 1);
        let (ri_cc, ri_cd) = launch_config_1d(p1 * (n + 1));
        unsafe {
            insert_col_kernel::launch_unchecked::<F, R>(
                client,
                ri_cc,
                ri_cd,
                r_pad.as_array_arg(),
                c_ext.as_array_arg(),
                r_ins.as_array_arg(),
                p1 as u32,
                n as u32,
                r_pad.ld() as u32,
                r_ins.ld() as u32,
                col_idx as u32,
            );
        }
        (p1, r_ins, c_ext)
    } else {
        // Full QR (`p == m`): insert `c_vec` directly into `m x (n+1)`.
        let r_ins = DenseMatrix::<R, F>::uninit(client, m, n + 1);
        let (ri_cc, ri_cd) = launch_config_1d(m * (n + 1));
        unsafe {
            insert_col_kernel::launch_unchecked::<F, R>(
                client,
                ri_cc,
                ri_cd,
                r.as_array_arg(),
                c_vec.as_array_arg(),
                r_ins.as_array_arg(),
                m as u32,
                n as u32,
                r.ld() as u32,
                r_ins.ld() as u32,
                col_idx as u32,
            );
        }
        (m, r_ins, c_vec)
    };

    // Zero entries `col_idx + 1 .. p_new` in column `col_idx` via bottom-up Givens rotations.
    if col_idx + 1 < p_new {
        let num_rot = p_new - 1 - col_idx;
        let rot_buf = DeviceVec::<R, F>::uninit(client, 2 * num_rot);
        unsafe {
            precompute_bottom_up_givens_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                c_full.as_array_arg(),
                rot_buf.as_array_arg(),
                col_idx as u32,
                (p_new - 1) as u32,
            );
        }
        let n_out = n + 1;
        let (r_cc, r_cd) = launch_config_1d(n_out - col_idx);
        unsafe {
            apply_bottom_up_givens_left_r_kernel::launch_unchecked::<F, R>(
                client,
                r_cc,
                r_cd,
                r_new.as_array_arg(),
                rot_buf.as_array_arg(),
                r_new.ld() as u32,
                col_idx as u32,
                n_out as u32,
                col_idx as u32,
                (p_new - 1) as u32,
            );
        }
        let (q_cc, q_cd) = launch_config_1d(m);
        unsafe {
            apply_bottom_up_givens_right_q_kernel::launch_unchecked::<F, R>(
                client,
                q_cc,
                q_cd,
                q.as_array_arg(),
                rot_buf.as_array_arg(),
                m as u32,
                q.ld() as u32,
                col_idx as u32,
                (p_new - 1) as u32,
            );
        }
    }

    Ok(r_new)
}

/// Delete column `col_idx` (`0..n`) from a QR factorization $A = Q R$, updating `q` in-place
/// and returning the updated upper-triangular factor $R'$.
///
/// Supports both full QR (`q` stays `m x m`, `R'` is `m x (n-1)`) and thin QR (`p == n < m`,
/// `q` shrinks to `m x (n-1)`, `R'` is `(n-1) x (n-1)`).
pub fn qr_delete_col<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    q: &mut DenseMatrix<R, F>,
    r: &DenseMatrix<R, F>,
    col_idx: usize,
) -> Result<DenseMatrix<R, F>> {
    let m = q.nrows();
    let p = q.ncols();
    let n = r.ncols();
    if r.nrows() != p {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_delete_col (r.nrows vs q.ncols)",
            expected: p,
            actual: r.nrows(),
        });
    }
    if col_idx >= n {
        return Err(LibreSparseError::InvalidConfig(format!(
            "qr_delete_col col_idx ({col_idx}) out of bounds for ncols={n}"
        )));
    }
    let n_new = n - 1;
    let is_thin = p == n && p < m;

    if n_new == 0 {
        if is_thin {
            *q = DenseMatrix::zeros(client, m, 0);
            return Ok(DenseMatrix::zeros(client, 0, 0));
        }
        return Ok(DenseMatrix::zeros(client, p, 0));
    }

    let mut r_del = DenseMatrix::<R, F>::uninit(client, p, n_new);
    let (dc_cc, dc_cd) = launch_config_1d(p * n_new);
    unsafe {
        delete_col_kernel::launch_unchecked::<F, R>(
            client,
            dc_cc,
            dc_cd,
            r.as_array_arg(),
            r_del.as_array_arg(),
            p as u32,
            n_new as u32,
            r.ld() as u32,
            r_del.ld() as u32,
            col_idx as u32,
        );
    }

    // Columns `col_idx .. min(p - 1, n_new)` now have one nonzero subdiagonal entry `R[j+1, j]`.
    let j_end = (p - 1).min(n_new);
    restore_hessenberg_top_down(client, q, &mut r_del, col_idx, j_end);

    if is_thin {
        // Drop the now-zeroed last row `p - 1` of `r_del` and last column `p - 1` of `q`.
        let q_shrunk = DenseMatrix::<R, F>::uninit(client, m, n_new);
        let (qs_cc, qs_cd) = launch_config_1d(m * n_new);
        unsafe {
            copy_rect_kernel::launch_unchecked::<F, R>(
                client,
                qs_cc,
                qs_cd,
                q.as_array_arg(),
                q_shrunk.as_array_arg(),
                m as u32,
                n_new as u32,
                q.ld() as u32,
                q_shrunk.ld() as u32,
            );
        }
        *q = q_shrunk;

        let r_shrunk = DenseMatrix::<R, F>::uninit(client, n_new, n_new);
        let (rs_cc, rs_cd) = launch_config_1d(n_new * n_new);
        unsafe {
            copy_rect_kernel::launch_unchecked::<F, R>(
                client,
                rs_cc,
                rs_cd,
                r_del.as_array_arg(),
                r_shrunk.as_array_arg(),
                n_new as u32,
                n_new as u32,
                r_del.ld() as u32,
                r_shrunk.ld() as u32,
            );
        }
        return Ok(r_shrunk);
    }

    Ok(r_del)
}

/// Append a new row `row` (`len = n`) to the bottom of $A = Q R$ (`m x n` $\to$ `(m+1) x n`),
/// returning the updated `(Q', R')` in $O(m n)$ operations on GPU.
///
/// Supports both:
/// - **Full QR** (`q` is `m x m`, `r` is `m x n`): returns `Q'` (`(m+1) x (m+1)`) and `R'` (`(m+1) x n`).
/// - **Thin QR** (`q` is `m x n` with `n < m`, `r` is `n x n`): returns `Q'` (`(m+1) x n`) and `R'` (`n x n`).
pub fn qr_append_row<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    q: &DenseMatrix<R, F>,
    r: &DenseMatrix<R, F>,
    row: &DeviceVec<R, F>,
) -> Result<(DenseMatrix<R, F>, DenseMatrix<R, F>)> {
    let m = q.nrows();
    let p = q.ncols();
    let n = r.ncols();
    if r.nrows() != p {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_append_row (r.nrows vs q.ncols)",
            expected: p,
            actual: r.nrows(),
        });
    }
    if row.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_append_row (row.len)",
            expected: n,
            actual: row.len(),
        });
    }

    let m1 = m + 1;
    let p1 = p + 1;
    let q_ext = DenseMatrix::<R, F>::uninit(client, m1, p1);
    let r_ext = DenseMatrix::<R, F>::uninit(client, p1, n);

    let (qe_cc, qe_cd) = launch_config_1d(m1 * p1);
    unsafe {
        build_q_append_row_kernel::launch_unchecked::<F, R>(
            client,
            qe_cc,
            qe_cd,
            q.as_array_arg(),
            q_ext.as_array_arg(),
            m as u32,
            p as u32,
            q.ld() as u32,
            q_ext.ld() as u32,
        );
    }
    if n > 0 {
        let (re_cc, re_cd) = launch_config_1d(p1 * n);
        unsafe {
            build_r_append_row_kernel::launch_unchecked::<F, R>(
                client,
                re_cc,
                re_cd,
                r.as_array_arg(),
                row.as_array_arg(),
                r_ext.as_array_arg(),
                p as u32,
                n as u32,
                r.ld() as u32,
                r_ext.ld() as u32,
            );
        }
    }

    // Zero row `p` of `r_ext` across columns `0 .. min(p, n)` via blocked Givens rotations `(j, p)`.
    let n_rot = p.min(n);
    if n_rot > 0 {
        let rot_buf = DeviceVec::<R, F>::uninit(client, 2 * ROT_BLOCK_SIZE);
        let (q_cc, q_cd) = launch_config_1d(m1);
        let mut j0 = 0usize;
        while j0 < n_rot {
            let jb = ROT_BLOCK_SIZE.min(n_rot - j0);
            unsafe {
                append_row_diag_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(ROT_BLOCK_SIZE as u32),
                    r_ext.as_array_arg(),
                    rot_buf.as_array_arg(),
                    r_ext.ld() as u32,
                    p as u32,
                    j0 as u32,
                    jb as u32,
                );
            }
            if j0 + jb < n {
                let (r_cc, r_cd) = launch_config_1d(n - (j0 + jb));
                unsafe {
                    append_row_trail_r_kernel::launch_unchecked::<F, R>(
                        client,
                        r_cc,
                        r_cd,
                        r_ext.as_array_arg(),
                        rot_buf.as_array_arg(),
                        r_ext.ld() as u32,
                        n as u32,
                        p as u32,
                        j0 as u32,
                        jb as u32,
                    );
                }
            }
            unsafe {
                append_row_right_q_kernel::launch_unchecked::<F, R>(
                    client,
                    q_cc.clone(),
                    q_cd,
                    q_ext.as_array_arg(),
                    rot_buf.as_array_arg(),
                    m1 as u32,
                    q_ext.ld() as u32,
                    p as u32,
                    j0 as u32,
                    jb as u32,
                );
            }
            j0 += jb;
        }
    }

    // If thin QR (`p == n && p < m`), drop the now-zeroed row `p` of `r_ext` and column `p` of `q_ext`.
    if p == n && p < m {
        let q_thin = DenseMatrix::<R, F>::uninit(client, m1, p);
        let r_thin = DenseMatrix::<R, F>::uninit(client, p, n);
        let (qt_cc, qt_cd) = launch_config_1d(m1 * p);
        unsafe {
            copy_rect_kernel::launch_unchecked::<F, R>(
                client,
                qt_cc,
                qt_cd,
                q_ext.as_array_arg(),
                q_thin.as_array_arg(),
                m1 as u32,
                p as u32,
                q_ext.ld() as u32,
                q_thin.ld() as u32,
            );
        }
        let (rt_cc, rt_cd) = launch_config_1d(p * n);
        unsafe {
            copy_rect_kernel::launch_unchecked::<F, R>(
                client,
                rt_cc,
                rt_cd,
                r_ext.as_array_arg(),
                r_thin.as_array_arg(),
                p as u32,
                n as u32,
                r_ext.ld() as u32,
                r_thin.ld() as u32,
            );
        }
        return Ok((q_thin, r_thin));
    }

    Ok((q_ext, r_ext))
}

/// Delete row `row_idx` (`0..m`) from a full QR factorization $A = Q R$ (`Q` is `m x m`,
/// `R` is `m x n`), returning `(Q', R')` of shapes `(m-1) x (m-1)` and `(m-1) x n` in $O(m n)$
/// operations on GPU (Golub–Van Loan row-deletion algorithm).
pub fn qr_delete_row<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    q: &DenseMatrix<R, F>,
    r: &DenseMatrix<R, F>,
    row_idx: usize,
) -> Result<(DenseMatrix<R, F>, DenseMatrix<R, F>)> {
    let m = q.nrows();
    let n = r.ncols();
    if q.ncols() != m {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "qr_delete_row requires full square Q (m x m), got {}x{}",
            m,
            q.ncols()
        )));
    }
    if r.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_delete_row (r.nrows)",
            expected: m,
            actual: r.nrows(),
        });
    }
    if row_idx >= m {
        return Err(LibreSparseError::InvalidConfig(format!(
            "qr_delete_row row_idx ({row_idx}) out of bounds for nrows={m}"
        )));
    }
    let m_new = m - 1;
    if m_new == 0 {
        return Ok((
            DenseMatrix::zeros(client, 0, 0),
            DenseMatrix::zeros(client, 0, n),
        ));
    }

    let q_work = q.clone_device(client);
    let r_work = r.clone_device(client);
    let u_row = DeviceVec::<R, F>::uninit(client, m);
    let (er_cc, er_cd) = launch_config_1d(m);
    unsafe {
        extract_row_kernel::launch_unchecked::<F, R>(
            client,
            er_cc,
            er_cd,
            q_work.as_array_arg(),
            u_row.as_array_arg(),
            m as u32,
            q_work.ld() as u32,
            row_idx as u32,
        );
    }

    let rot_buf = DeviceVec::<R, F>::uninit(client, 2 * m_new);
    unsafe {
        precompute_bottom_up_givens_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            u_row.as_array_arg(),
            rot_buf.as_array_arg(),
            0u32,
            (m - 1) as u32,
        );
    }
    if n > 0 {
        let (r_cc, r_cd) = launch_config_1d(n);
        unsafe {
            apply_bottom_up_givens_left_r_kernel::launch_unchecked::<F, R>(
                client,
                r_cc,
                r_cd,
                r_work.as_array_arg(),
                rot_buf.as_array_arg(),
                r_work.ld() as u32,
                0u32,
                n as u32,
                0u32,
                (m - 1) as u32,
            );
        }
    }
    let (q_cc, q_cd) = launch_config_1d(m);
    unsafe {
        apply_bottom_up_givens_right_q_kernel::launch_unchecked::<F, R>(
            client,
            q_cc,
            q_cd,
            q_work.as_array_arg(),
            rot_buf.as_array_arg(),
            m as u32,
            q_work.ld() as u32,
            0u32,
            (m - 1) as u32,
        );
    }

    // Row `row_idx` of `q_work` is now `[+/-1, 0, ..., 0]` and `r_work[1..m, :]` is already upper triangular!
    let q_out = DenseMatrix::<R, F>::uninit(client, m_new, m_new);
    let (qo_cc, qo_cd) = launch_config_1d(m_new * m_new);
    unsafe {
        drop_row_and_col0_kernel::launch_unchecked::<F, R>(
            client,
            qo_cc,
            qo_cd,
            q_work.as_array_arg(),
            q_out.as_array_arg(),
            m_new as u32,
            q_work.ld() as u32,
            q_out.ld() as u32,
            row_idx as u32,
        );
    }

    let r_out = DenseMatrix::<R, F>::uninit(client, m_new, n);
    if n > 0 {
        let (ro_cc, ro_cd) = launch_config_1d(m_new * n);
        unsafe {
            drop_row0_kernel::launch_unchecked::<F, R>(
                client,
                ro_cc,
                ro_cd,
                r_work.as_array_arg(),
                r_out.as_array_arg(),
                m_new as u32,
                n as u32,
                r_work.ld() as u32,
                r_out.ld() as u32,
            );
        }
    }

    Ok((q_out, r_out))
}
