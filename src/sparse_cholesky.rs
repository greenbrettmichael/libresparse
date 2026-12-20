//! GPU supernodal / multifrontal sparse direct SPD Cholesky solver (`SparseCholesky`).
//!
//! Computes $P A P^T = L L^T$ and solves $A x = b$ (or $A X = B$) entirely on the GPU using the
//! precomputed CPU symbolic plan ([`SymbolicCholesky`]):
//! - **Zero GPU workspace allocations** and **zero host synchronization** during
//!   [`SparseCholesky::factorize_device_status`] and [`SparseCholesky::solve`].
//! - **Zero float atomics** anywhere in factorization or solve:
//!   - Extend-add executes in conflict-free child-rank batches (`ExtendAddBatch`).
//!   - Forward-solve off-diagonal accumulation uses deterministic CSR gather tables
//!     (`LevelForwardGather`).
//!   - Backward-solve off-diagonal gathers read strictly from already-solved ancestor levels.
//! - **Hybrid batched + BLAS-3 execution**:
//!   - Small supernodes (`ncols <= 32`) are factored and solved in parallel batched shared-memory
//!     kernels (1 workgroup per supernode).
//!   - Large supernodes (`ncols > 32` or large fronts) dispatch directly to Tier 2 blocked
//!     [`potrf_submatrix`](crate::cholesky::potrf_submatrix),
//!     [`trsm_submatrix`](crate::blas3::trsm_submatrix),
//!     [`syrk_submatrix`](crate::blas3::syrk_submatrix), and
//!     [`gemm_submatrix`](crate::blas3::gemm_submatrix).
//! - **Portable across CUDA, Vulkan SPIR-V, and WGPU/WGSL**: all shared memory buffers are
//!   `< 16 KB`, all `sync_cube()` calls are workgroup-uniform, every kernel uses `<= 5` storage
//!   buffers, and all grids stay safely below WebGPU's 65,535 workgroup-per-axis limit.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas3::{gemm_submatrix, syrk_submatrix, trsm_submatrix};
use crate::cholesky::{CholeskyStatus, potrf_submatrix};
use crate::dense::{DenseMatrix, Diag, RawBuf, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::symbolic::{Ordering, SupernodeConfig, SymbolicCholesky};
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d};

/// Maximum supernode width handled by the fused shared-memory panel kernel (`32 * 33 * 8 = 8.4 KB`).
const SMALL_SNODE_COLS: usize = 32;
const SMALL_SMEM_STRIDE: usize = SMALL_SNODE_COLS + 1;

/// Maximum `m_off` for keeping `L_21` TRSM fused inside the small-supernode panel kernel.
const FUSED_TRSM_MAX_MOFF: usize = 256;

/// Maximum `m_off` handled by the batched 32x32 shared-memory SYRK kernel.
const SMALL_SYRK_MOFF: usize = 32;

/// Maximum `m_off` handled by single-CTA batched CB zeroing / extend-add kernels.
const SMALL_CB_MOFF: usize = 64;

/// Cap X grid dimension below WebGPU's 65,535 limit; overflow wraps into Y.
const MAX_GRID_X: usize = 32_768;

#[inline]
fn grid_2d_for_blocks(num_blocks: usize, z: usize) -> CubeCount {
    let gx = num_blocks.clamp(1, MAX_GRID_X);
    let gy = num_blocks.div_ceil(gx).max(1);
    CubeCount::Static(gx as u32, gy as u32, z.max(1) as u32)
}

#[inline]
fn upload_u32_slice<R: Runtime>(client: &ComputeClient<R>, data: &[u32]) -> Handle {
    if data.is_empty() {
        client.create_from_slice(u32::as_bytes(&[0u32]))
    } else {
        client.create_from_slice(u32::as_bytes(data))
    }
}

// ============================================================================
// GPU Kernels
// ============================================================================

#[cube(launch_unchecked)]
fn zero_i32_scalar_kernel(buf: &mut Array<i32>) {
    if ABSOLUTE_POS == 0 {
        buf[0] = 0i32;
    }
}

#[cube(launch_unchecked)]
fn zero_f_range_kernel<F: Float>(buf: &mut Array<F>, offset: u32, len: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let base = offset as usize;
    let limit = len as usize;
    while i < limit {
        buf[base + i] = F::new(0.0);
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn scatter_a_to_l_kernel<F: Float>(
    a_values: &Array<F>,
    src_idx: &Array<u32>,
    dst_idx: &Array<u32>,
    l_values: &mut Array<F>,
    count: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = count as usize;
    while i < limit {
        let s = src_idx[i] as usize;
        let d = dst_idx[i] as usize;
        l_values[d] = a_values[s];
        i += stride;
    }
}

/// Zero small contribution blocks (`m_off <= SMALL_CB_MOFF`) in one batched launch.
#[cube(launch_unchecked)]
fn zero_cb_batch_kernel<F: Float>(
    cb: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    count: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= count as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let base = s * 8;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let cb_off = snode_meta[base + 4] as usize;
    let m_off = nrows - ncols;
    let total = m_off * m_off;

    let mut i = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while i < total {
        cb[cb_off + i] = F::new(0.0);
        i += stride;
    }
}

/// Batched conflict-free extend-add for small child contribution blocks (`m_off_c <= SMALL_CB_MOFF`).
///
/// Every `(child, parent)` pair in `pairs` (`[c0, p0, c1, p1, ...]`) targets a distinct parent,
/// so all workgroups execute in parallel with zero atomics.
#[cube(launch_unchecked)]
fn batched_extend_add_kernel<F: Float>(
    l_values: &mut Array<F>,
    cb: &mut Array<F>,
    snode_meta: &Array<u32>,
    rel_maps: &Array<u32>,
    pairs: &Array<u32>,
    num_pairs: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_pairs as usize {
        terminate!();
    }
    let c = pairs[bidx * 2] as usize;
    let p = pairs[bidx * 2 + 1] as usize;

    let c_base = c * 8;
    let c_ncols = snode_meta[c_base + 1] as usize;
    let c_nrows = snode_meta[c_base + 2] as usize;
    let c_cb_off = snode_meta[c_base + 4] as usize;
    let c_rel_off = snode_meta[c_base + 6] as usize;
    let m_off_c = c_nrows - c_ncols;

    let p_base = p * 8;
    let p_ncols = snode_meta[p_base + 1] as usize;
    let p_nrows = snode_meta[p_base + 2] as usize;
    let p_val_off = snode_meta[p_base + 3] as usize;
    let p_cb_off = snode_meta[p_base + 4] as usize;
    let m_off_p = p_nrows - p_ncols;

    let total = m_off_c * m_off_c;
    let mut idx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while idx < total {
        let i = idx % m_off_c;
        let j = idx / m_off_c;
        if i >= j {
            let val = cb[c_cb_off + i + j * m_off_c];
            let pi = rel_maps[c_rel_off + i] as usize;
            let pj = rel_maps[c_rel_off + j] as usize;
            if pj < p_ncols {
                l_values[p_val_off + pi + pj * p_nrows] += val;
            } else {
                let ci = pi - p_ncols;
                let cj = pj - p_ncols;
                cb[p_cb_off + ci + cj * m_off_p] += val;
            }
        }
        idx += stride;
    }
}

/// Multi-CTA extend-add kernel for a single large child contribution block (`m_off_c > SMALL_CB_MOFF`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn large_extend_add_kernel<F: Float>(
    l_values: &mut Array<F>,
    cb: &mut Array<F>,
    rel_maps: &Array<u32>,
    c_cb_off_u32: u32,
    c_rel_off_u32: u32,
    m_off_c_u32: u32,
    p_ncols_u32: u32,
    p_nrows_u32: u32,
    p_val_off_u32: u32,
    p_cb_off_u32: u32,
) {
    let i = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let j = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let m_off_c = m_off_c_u32 as usize;
    if i >= m_off_c || j >= m_off_c || i < j {
        terminate!();
    }

    let c_cb_off = c_cb_off_u32 as usize;
    let c_rel_off = c_rel_off_u32 as usize;
    let p_ncols = p_ncols_u32 as usize;
    let p_nrows = p_nrows_u32 as usize;
    let p_val_off = p_val_off_u32 as usize;
    let p_cb_off = p_cb_off_u32 as usize;
    let m_off_p = p_nrows - p_ncols;

    let val = cb[c_cb_off + i + j * m_off_c];
    let pi = rel_maps[c_rel_off + i] as usize;
    let pj = rel_maps[c_rel_off + j] as usize;
    if pj < p_ncols {
        l_values[p_val_off + pi + pj * p_nrows] += val;
    } else {
        let ci = pi - p_ncols;
        let cj = pj - p_ncols;
        cb[p_cb_off + ci + cj * m_off_p] += val;
    }
}

/// Fused batched panel factorization (`L_11 = chol(L_11)`) + off-diagonal triangular solve
/// (`L_21 <- L_21 * L_11^{-T}`) for small supernodes (`ncols <= 32`, `m_off <= 256`).
///
/// One 32-thread workgroup handles one supernode while keeping `L_11` resident in shared memory
/// (`32 * 33 * sizeof(F) <= 8.4 KB`).
#[cube(launch_unchecked)]
fn batched_snode_potrf_trsm_kernel<F: Float>(
    l_values: &mut Array<F>,
    status: &mut Array<i32>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let mut s_flag = SharedMemory::<i32>::new(1usize);
    if tid == 0 {
        s_flag[0] = status[0];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let s = snode_ids[bidx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;

    let mut smem = SharedMemory::<F>::new(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_inv = SharedMemory::<F>::new(1usize);

    // Load lower triangle of L_11 into smem[col * SMALL_SMEM_STRIDE + row].
    if tid < ncols {
        let mut c = 0usize;
        while c <= tid {
            smem[c * SMALL_SMEM_STRIDE + tid] = l_values[val_off + tid + c * nrows];
            c += 1;
        }
    }
    sync_cube();

    // Unblocked shared-memory Cholesky factorization of L_11.
    let mut k = 0usize;
    while k < ncols {
        if tid == 0 {
            let diag = smem[k * SMALL_SMEM_STRIDE + k];
            if diag > F::new(0.0) {
                let r = F::sqrt(diag);
                smem[k * SMALL_SMEM_STRIDE + k] = r;
                s_inv[0] = F::new(1.0) / r;
            } else {
                status[0] = (col_start + k + 1) as i32;
                s_flag[0] = 1;
            }
        }
        sync_cube();

        if s_flag[0] != 0 {
            break;
        }

        let inv = s_inv[0];
        if tid > k && tid < ncols {
            smem[k * SMALL_SMEM_STRIDE + tid] *= inv;
        }
        sync_cube();

        if tid > k && tid < ncols {
            let l_rk = smem[k * SMALL_SMEM_STRIDE + tid];
            let mut c = k + 1;
            while c <= tid {
                let l_ck = smem[k * SMALL_SMEM_STRIDE + c];
                let idx = c * SMALL_SMEM_STRIDE + tid;
                let cur = smem[idx];
                smem[idx] = cur - l_rk * l_ck;
                c += 1;
            }
        }
        sync_cube();

        k += 1;
    }

    if s_flag[0] != 0 {
        terminate!();
    }

    // Write factored L_11 back to global memory.
    if tid < ncols {
        let mut c = 0usize;
        while c <= tid {
            l_values[val_off + tid + c * nrows] = smem[c * SMALL_SMEM_STRIDE + tid];
            c += 1;
        }
    }

    // Solve L_21 * L_11^T = A_21 in-place while L_11 remains in shared memory.
    // Rows of L_21 are independent and accessed with unit stride across the 32 threads.
    let m_off = nrows - ncols;
    let mut i = tid;
    while i < m_off {
        let row_pos = val_off + ncols + i;
        let mut col = 0usize;
        while col < ncols {
            let mut sum = l_values[row_pos + col * nrows];
            let mut j = 0usize;
            while j < col {
                sum -= l_values[row_pos + j * nrows] * smem[j * SMALL_SMEM_STRIDE + col];
                j += 1;
            }
            l_values[row_pos + col * nrows] = sum / smem[col * SMALL_SMEM_STRIDE + col];
            col += 1;
        }
        i += 32;
    }
}

/// Batched lower-triangular SYRK (`C_s <- C_s - L_21 * L_21^T`) for small contribution blocks
/// (`0 < m_off <= 32`) with any `ncols`.
///
/// Uses a `16x16` (256-thread) workgroup per supernode where each thread computes a `2x2` subset
/// of the `32x32` tile while staging `32x16` strips of `L_21` through 4.2 KB of padded SMEM.
#[cube(launch_unchecked)]
fn batched_snode_syrk_kernel<F: Float>(
    l_values: &Array<F>,
    cb: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }

    let s = snode_ids[bidx] as usize;
    let base = s * 8;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let cb_off = snode_meta[base + 4] as usize;
    let m_off = nrows - ncols;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    // 33-strided 32x16 shared memory tile for L_21 (528 elements <= 4.2 KB in f64).
    let mut s_l = SharedMemory::<F>::new(SMALL_SMEM_STRIDE * 16);

    let mut c00 = F::new(0.0);
    let mut c10 = F::new(0.0);
    let mut c01 = F::new(0.0);
    let mut c11 = F::new(0.0);

    let load_r = tid & 31;
    let load_k0 = tid >> 5usize; // 0..8
    let load_k1 = load_k0 + 8; // 8..16

    let mut k0 = 0usize;
    while k0 < ncols {
        let g_k0 = k0 + load_k0;
        s_l[load_r + load_k0 * SMALL_SMEM_STRIDE] = if load_r < m_off && g_k0 < ncols {
            l_values[val_off + (ncols + load_r) + g_k0 * nrows]
        } else {
            F::new(0.0)
        };
        let g_k1 = k0 + load_k1;
        s_l[load_r + load_k1 * SMALL_SMEM_STRIDE] = if load_r < m_off && g_k1 < ncols {
            l_values[val_off + (ncols + load_r) + g_k1 * nrows]
        } else {
            F::new(0.0)
        };
        sync_cube();

        let rem = ncols - k0;
        let mut k_len = 16usize;
        if rem < 16 {
            k_len = rem;
        }
        let mut kk = 0usize;
        while kk < k_len {
            let col_base = kk * SMALL_SMEM_STRIDE;
            let a0 = s_l[col_base + tx];
            let a1 = s_l[col_base + tx + 16];
            let b0 = s_l[col_base + ty];
            let b1 = s_l[col_base + ty + 16];
            c00 += a0 * b0;
            c10 += a1 * b0;
            c01 += a0 * b1;
            c11 += a1 * b1;
            kk += 1;
        }
        sync_cube();

        k0 += 16;
    }

    if tx < m_off && ty <= tx {
        cb[cb_off + tx + ty * m_off] -= c00;
    }
    if tx + 16 < m_off && ty <= tx + 16 {
        cb[cb_off + (tx + 16) + ty * m_off] -= c10;
    }
    if tx < m_off && ty + 16 <= tx {
        cb[cb_off + tx + (ty + 16) * m_off] -= c01;
    }
    if tx + 16 < m_off && ty + 16 <= tx + 16 {
        cb[cb_off + (tx + 16) + (ty + 16) * m_off] -= c11;
    }
}

/// Permute a column-major matrix (or single vector when `nrhs == 1`):
/// `dst[i + col * ld_dst] = src[perm[i] + col * ld_src]`.
#[cube(launch_unchecked)]
fn permute_mat_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
    perm: &Array<u32>,
    n: u32,
    ld_src: u32,
    ld_dst: u32,
) {
    let i = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if i >= n as usize {
        terminate!();
    }
    let col = CUBE_POS_Z as usize;
    let p = perm[i] as usize;
    dst[i + col * (ld_dst as usize)] = src[p + col * (ld_src as usize)];
}

/// Gather off-diagonal rows `U_s` of `z` into contiguous `tmp[i + col * m_off]` for large-supernode
/// backward-solve GEMM.
#[cube(launch_unchecked)]
fn gather_u_rows_mat_kernel<F: Float>(
    z: &Array<F>,
    tmp: &mut Array<F>,
    snode_rows: &Array<u32>,
    row_off_u: u32,
    m_off: u32,
    ld_z: u32,
) {
    let i = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let m = m_off as usize;
    if i >= m {
        terminate!();
    }
    let col = CUBE_POS_Z as usize;
    let r = snode_rows[(row_off_u as usize) + i] as usize;
    tmp[i + col * m] = z[r + col * (ld_z as usize)];
}

/// Batched forward solve for small supernodes (`ncols <= 32`):
/// 1. Solves `L_11 * y_1 = y_1` in-place.
/// 2. Computes off-diagonal update `fwd_work[fwd_off..fwd_off+m_off] = L_21 * y_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_fwd_snode_kernel<F: Float>(
    l_values: &Array<F>,
    y: &mut Array<F>,
    fwd_work: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
    ld_y: u32,
    ld_work: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_base = rhs * (ld_y as usize);
    let w_base = rhs * (ld_work as usize);

    let s = snode_ids[bidx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let fwd_off = snode_meta[base + 7] as usize;
    let m_off = nrows - ncols;

    let tid = UNIT_POS_X as usize;
    let mut s_y = SharedMemory::<F>::new(SMALL_SNODE_COLS);

    if tid < ncols {
        s_y[tid] = y[y_base + col_start + tid];
    }
    sync_cube();

    let mut k = 0usize;
    while k < ncols {
        if tid == 0 {
            s_y[k] = s_y[k] / l_values[val_off + k + k * nrows];
        }
        sync_cube();
        let yk = s_y[k];
        if tid > k && tid < ncols {
            s_y[tid] -= l_values[val_off + tid + k * nrows] * yk;
        }
        sync_cube();
        k += 1;
    }

    if tid < ncols {
        y[y_base + col_start + tid] = s_y[tid];
    }

    let mut i = tid;
    while i < m_off {
        let mut sum = F::new(0.0);
        let mut col = 0usize;
        while col < ncols {
            sum += l_values[val_off + (ncols + i) + col * nrows] * s_y[col];
            col += 1;
        }
        fwd_work[w_base + fwd_off + i] = sum;
        i += 32;
    }
}

/// Deterministic zero-atomic CSR gather-subtract for forward solve at one tree level.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn level_fwd_gather_sub_kernel<F: Float>(
    y: &mut Array<F>,
    fwd_work: &Array<F>,
    target_rows: &Array<u32>,
    row_ptr: &Array<u32>,
    src_indices: &Array<u32>,
    num_targets: u32,
    ld_y: u32,
    ld_work: u32,
) {
    let t = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if t >= num_targets as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_base = rhs * (ld_y as usize);
    let w_base = rhs * (ld_work as usize);

    let row = target_rows[t] as usize;
    let start = row_ptr[t] as usize;
    let end = row_ptr[t + 1] as usize;

    let mut acc = F::new(0.0);
    let mut p = start;
    while p < end {
        acc += fwd_work[w_base + (src_indices[p] as usize)];
        p += 1;
    }
    y[y_base + row] -= acc;
}

/// Batched backward solve for small supernodes (`ncols <= 32`):
/// 1. Subtracts `L_21^T * z[U_s]` from `z_1`.
/// 2. Solves `L_11^T * z_1 = z_1` in-place.
#[cube(launch_unchecked)]
fn batched_bwd_snode_kernel<F: Float>(
    l_values: &Array<F>,
    z: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_rows: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
    ld_z: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let z_base = rhs * (ld_z as usize);

    let s = snode_ids[bidx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let row_off = snode_meta[base + 5] as usize;
    let m_off = nrows - ncols;

    let tid = UNIT_POS_X as usize;
    let mut s_z = SharedMemory::<F>::new(SMALL_SNODE_COLS);
    let mut s_red = SharedMemory::<F>::new(SMALL_SNODE_COLS);

    if tid < ncols {
        s_z[tid] = z[z_base + col_start + tid];
    }
    sync_cube();

    // 1. z_1 -= L_21^T * z[U_s] (coalesced over rows i of L_21).
    if m_off > 0 {
        let mut col = 0usize;
        while col < ncols {
            let mut partial = F::new(0.0);
            let mut i = tid;
            while i < m_off {
                let r = snode_rows[row_off + ncols + i] as usize;
                partial += l_values[val_off + (ncols + i) + col * nrows] * z[z_base + r];
                i += 32;
            }
            s_red[tid] = partial;
            sync_cube();

            if tid < 16 {
                let a = s_red[tid];
                let b = s_red[tid + 16];
                s_red[tid] = a + b;
            }
            sync_cube();
            if tid < 8 {
                let a = s_red[tid];
                let b = s_red[tid + 8];
                s_red[tid] = a + b;
            }
            sync_cube();
            if tid < 4 {
                let a = s_red[tid];
                let b = s_red[tid + 4];
                s_red[tid] = a + b;
            }
            sync_cube();
            if tid < 2 {
                let a = s_red[tid];
                let b = s_red[tid + 2];
                s_red[tid] = a + b;
            }
            sync_cube();
            if tid == 0 {
                let cur = s_z[col];
                s_z[col] = cur - (s_red[0] + s_red[1]);
            }
            sync_cube();

            col += 1;
        }
    }

    // 2. Solve L_11^T * z_1 = s_z (backward sweep k = ncols - 1 down to 0).
    let mut step = 0usize;
    while step < ncols {
        let k = ncols - 1 - step;
        s_red[tid] = if tid > k && tid < ncols {
            l_values[val_off + tid + k * nrows] * s_z[tid]
        } else {
            F::new(0.0)
        };
        sync_cube();

        if tid < 16 {
            let a = s_red[tid];
            let b = s_red[tid + 16];
            s_red[tid] = a + b;
        }
        sync_cube();
        if tid < 8 {
            let a = s_red[tid];
            let b = s_red[tid + 8];
            s_red[tid] = a + b;
        }
        sync_cube();
        if tid < 4 {
            let a = s_red[tid];
            let b = s_red[tid + 4];
            s_red[tid] = a + b;
        }
        sync_cube();
        if tid < 2 {
            let a = s_red[tid];
            let b = s_red[tid + 2];
            s_red[tid] = a + b;
        }
        sync_cube();
        if tid == 0 {
            let dot = s_red[0] + s_red[1];
            let cur = s_z[k];
            s_z[k] = (cur - dot) / l_values[val_off + k + k * nrows];
        }
        sync_cube();

        step += 1;
    }

    if tid < ncols {
        z[z_base + col_start + tid] = s_z[tid];
    }
}

// ============================================================================
// Device-Side Level Execution Schedule
// ============================================================================

struct DeviceExtendBatch {
    small_pairs: Option<(Handle, usize)>,
    large_pairs: Vec<(usize, usize)>,
}

struct DeviceFwdGather {
    target_rows: Handle,
    row_ptr: Handle,
    src_indices: Handle,
    num_targets: usize,
    src_indices_len: usize,
}

struct DeviceLevelSchedule {
    zero_cb_small: Option<(Handle, usize)>,
    zero_cb_large: Vec<(usize, usize)>, // (cb_offset, m_off * m_off)
    extend_batches: Vec<DeviceExtendBatch>,
    panel_small: Option<(Handle, usize)>,
    panel_large: Vec<usize>,
    syrk_small: Option<(Handle, usize)>,
    syrk_large: Vec<usize>,
    solve_small: Option<(Handle, usize)>,
    solve_large: Vec<usize>,
    fwd_gather: Option<DeviceFwdGather>,
}

// ============================================================================
// Public SparseCholesky Solver
// ============================================================================

/// GPU supernodal / multifrontal sparse direct Cholesky solver ($P A P^T = L L^T$).
///
/// Separates symbolic analysis (once per sparsity pattern) from numeric factorization (repeatable
/// with zero workspace allocations or host synchronization) and triangular solves.
pub struct SparseCholesky<R: Runtime, F: Float + CubeElement> {
    symbolic: SymbolicCholesky,
    // Static device metadata
    snode_meta: Handle,
    snode_rows: Handle,
    child_rel_maps: Handle,
    a_to_l_src: Handle,
    a_to_l_dst: Handle,
    a_to_l_count: usize,
    perm_dev: Handle,
    inv_perm_dev: Handle,
    levels: Vec<DeviceLevelSchedule>,
    // Pre-allocated mutable factor & workspace buffers (reused across factorizations & solves)
    l_values: Handle,
    cb_workspace: Handle,
    perm_vec: Handle,
    fwd_work: Handle,
    status: CholeskyStatus<R>,
    factorized: bool,
    _marker: PhantomData<F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> SparseCholesky<R, F> {
    /// Run CPU symbolic analysis on `(n, row_ptr, col_ind)` and pre-allocate all GPU buffers.
    pub fn analyze(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        let symbolic = SymbolicCholesky::analyze(n, row_ptr, col_ind, ordering)?;
        Ok(Self::from_symbolic(client, symbolic))
    }

    /// Run CPU symbolic analysis with custom [`SupernodeConfig`] and pre-allocate all GPU buffers.
    pub fn analyze_with_config(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        let symbolic = SymbolicCholesky::analyze_with_config(n, row_ptr, col_ind, ordering, config)?;
        Ok(Self::from_symbolic(client, symbolic))
    }

    /// Construct a GPU solver from a precomputed [`SymbolicCholesky`] plan.
    pub fn from_symbolic(client: &ComputeClient<R>, symbolic: SymbolicCholesky) -> Self {
        let ns = symbolic.snodes.len();
        let mut meta_flat = Vec::with_capacity(ns * 8);
        for s in &symbolic.snodes {
            meta_flat.push(s.col_start as u32);
            meta_flat.push(s.ncols as u32);
            meta_flat.push(s.nrows as u32);
            meta_flat.push(s.val_offset as u32);
            meta_flat.push(s.cb_offset as u32);
            meta_flat.push(s.row_offset as u32);
            meta_flat.push(s.rel_map_offset as u32);
            meta_flat.push(s.fwd_work_offset as u32);
        }

        let snode_meta = upload_u32_slice(client, &meta_flat);
        let snode_rows = upload_u32_slice(client, &symbolic.snode_rows_flat);
        let child_rel_maps = upload_u32_slice(client, &symbolic.child_rel_maps_flat);
        let a_to_l_src = upload_u32_slice(client, &symbolic.a_to_l_src);
        let a_to_l_dst = upload_u32_slice(client, &symbolic.a_to_l_dst);
        let a_to_l_count = symbolic.a_to_l_src.len();

        let perm_u32: Vec<u32> = symbolic.perm.iter().map(|&x| x as u32).collect();
        let inv_perm_u32: Vec<u32> = symbolic.inv_perm.iter().map(|&x| x as u32).collect();
        let perm_dev = upload_u32_slice(client, &perm_u32);
        let inv_perm_dev = upload_u32_slice(client, &inv_perm_u32);

        let num_levels = symbolic.level_snodes.len();
        let mut levels = Vec::with_capacity(num_levels);

        for lvl in 0..num_levels {
            let mut zero_small = Vec::<u32>::new();
            let mut zero_large = Vec::<(usize, usize)>::new();
            let mut panel_small = Vec::<u32>::new();
            let mut panel_large = Vec::<usize>::new();
            let mut syrk_small = Vec::<u32>::new();
            let mut syrk_large = Vec::<usize>::new();
            let mut solve_small = Vec::<u32>::new();
            let mut solve_large = Vec::<usize>::new();

            for &s in &symbolic.level_snodes[lvl] {
                let sm = &symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;

                if m_off > 0 {
                    if m_off <= SMALL_CB_MOFF {
                        zero_small.push(s as u32);
                    } else {
                        zero_large.push((sm.cb_offset, m_off * m_off));
                    }

                    if m_off <= SMALL_SYRK_MOFF {
                        syrk_small.push(s as u32);
                    } else {
                        syrk_large.push(s);
                    }
                }

                if sm.ncols <= SMALL_SNODE_COLS && m_off <= FUSED_TRSM_MAX_MOFF {
                    panel_small.push(s as u32);
                } else {
                    panel_large.push(s);
                }

                if sm.ncols <= SMALL_SNODE_COLS {
                    solve_small.push(s as u32);
                } else {
                    solve_large.push(s);
                }
            }

            let mut extend_batches = Vec::with_capacity(symbolic.level_extend_batches[lvl].len());
            for batch in &symbolic.level_extend_batches[lvl] {
                let mut small_pairs_flat = Vec::<u32>::new();
                let mut large_pairs = Vec::<(usize, usize)>::new();
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c = c_u32 as usize;
                    let p = p_u32 as usize;
                    let m_off_c = symbolic.snodes[c].nrows - symbolic.snodes[c].ncols;
                    if m_off_c <= SMALL_CB_MOFF {
                        small_pairs_flat.push(c_u32);
                        small_pairs_flat.push(p_u32);
                    } else {
                        large_pairs.push((c, p));
                    }
                }
                let small_pairs = if small_pairs_flat.is_empty() {
                    None
                } else {
                    let count = small_pairs_flat.len() / 2;
                    Some((upload_u32_slice(client, &small_pairs_flat), count))
                };
                extend_batches.push(DeviceExtendBatch {
                    small_pairs,
                    large_pairs,
                });
            }

            let fg = &symbolic.level_fwd_gathers[lvl];
            let fwd_gather = if fg.target_rows.is_empty() {
                None
            } else {
                Some(DeviceFwdGather {
                    target_rows: upload_u32_slice(client, &fg.target_rows),
                    row_ptr: upload_u32_slice(client, &fg.row_ptr),
                    src_indices: upload_u32_slice(client, &fg.src_indices),
                    num_targets: fg.target_rows.len(),
                    src_indices_len: fg.src_indices.len(),
                })
            };

            let opt_u32 = |v: Vec<u32>| {
                if v.is_empty() {
                    None
                } else {
                    let len = v.len();
                    Some((upload_u32_slice(client, &v), len))
                }
            };

            levels.push(DeviceLevelSchedule {
                zero_cb_small: opt_u32(zero_small),
                zero_cb_large: zero_large,
                extend_batches,
                panel_small: opt_u32(panel_small),
                panel_large,
                syrk_small: opt_u32(syrk_small),
                syrk_large,
                solve_small: opt_u32(solve_small),
                solve_large,
                fwd_gather,
            });
        }

        let elem_bytes = size_of::<F>();
        let l_values = client.empty(symbolic.l_total_elems.max(1) * elem_bytes);
        let cb_workspace = client.empty(symbolic.cb_workspace_elems.max(1) * elem_bytes);
        let perm_vec = client.empty(symbolic.n.max(1) * elem_bytes);
        let fwd_work = client.empty(symbolic.max_fwd_work_len.max(1) * elem_bytes);
        let status = CholeskyStatus::zero(client);

        Self {
            symbolic,
            snode_meta,
            snode_rows,
            child_rel_maps,
            a_to_l_src,
            a_to_l_dst,
            a_to_l_count,
            perm_dev,
            inv_perm_dev,
            levels,
            l_values,
            cb_workspace,
            perm_vec,
            fwd_work,
            status,
            factorized: false,
            _marker: PhantomData,
        }
    }

    /// Underlying symbolic factorization plan.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicCholesky {
        &self.symbolic
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    /// Numeric sparse Cholesky factorization ($P A P^T = L L^T$) with **zero host synchronization**
    /// and **zero workspace allocations**.
    ///
    /// Returns a reference to the device-resident [`CholeskyStatus`]; call
    /// [`CholeskyStatus::check`] (or use [`SparseCholesky::factorize`]) to verify positive
    /// definiteness on the host.
    pub fn factorize_device_status(
        &mut self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
    ) -> Result<&CholeskyStatus<R>> {
        let n = self.symbolic.dim();
        if a.nrows() != n || a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseCholesky::factorize (matrix A dimensions)",
                expected: n,
                actual: a.nrows().max(a.ncols()),
            });
        }
        if a.nnz() != self.symbolic.nnz_a() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseCholesky::factorize (matrix A nnz vs analyzed pattern)",
                expected: self.symbolic.nnz_a(),
                actual: a.nnz(),
            });
        }

        // Reset device status to 0.
        unsafe {
            zero_i32_scalar_kernel::launch_unchecked::<R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                ArrayArg::from_raw_parts(self.status.handle().clone(), 1),
            );
        }

        if n == 0 {
            self.factorized = true;
            return Ok(&self.status);
        }

        let l_len = self.symbolic.l_total_elems.max(1);
        let cb_len = self.symbolic.cb_workspace_elems.max(1);
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let rel_len = self.symbolic.child_rel_maps_flat.len().max(1);

        let l_buf = RawBuf::new(&self.l_values, l_len);
        let cb_buf = RawBuf::new(&self.cb_workspace, cb_len);
        let status_buf = RawBuf::new(self.status.handle(), 1);

        // 1. Zero L panel storage and scatter A values into supernodal lower triangle.
        let (zero_cnt, zero_dim) = launch_config_1d(self.symbolic.l_total_elems);
        unsafe {
            zero_f_range_kernel::launch_unchecked::<F, R>(
                client,
                zero_cnt,
                zero_dim,
                l_buf.as_arg(),
                0u32,
                self.symbolic.l_total_elems as u32,
            );
        }

        if self.a_to_l_count > 0 {
            let (sc_cnt, sc_dim) = launch_config_1d(self.a_to_l_count);
            unsafe {
                scatter_a_to_l_kernel::launch_unchecked::<F, R>(
                    client,
                    sc_cnt,
                    sc_dim,
                    ArrayArg::from_raw_parts(a.values_handle().clone(), a.nnz().max(1)),
                    ArrayArg::from_raw_parts(self.a_to_l_src.clone(), self.a_to_l_count),
                    ArrayArg::from_raw_parts(self.a_to_l_dst.clone(), self.a_to_l_count),
                    l_buf.as_arg(),
                    self.a_to_l_count as u32,
                );
            }
        }

        // 2. Bottom-up level-scheduled multifrontal factorization.
        for lvl in &self.levels {
            // 2a. Zero contribution blocks C_p for supernodes at this level with m_off > 0.
            if let Some((ref ids, count)) = lvl.zero_cb_small {
                unsafe {
                    zero_cb_batch_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(count, 1),
                        CubeDim::new_1d(128),
                        cb_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                    );
                }
            }
            for &(cb_off, total_elems) in &lvl.zero_cb_large {
                let (zc, zd) = launch_config_1d(total_elems);
                unsafe {
                    zero_f_range_kernel::launch_unchecked::<F, R>(
                        client,
                        zc,
                        zd,
                        cb_buf.as_arg(),
                        cb_off as u32,
                        total_elems as u32,
                    );
                }
            }

            // 2b. Conflict-free child-rank extend-add batches: C_c -> (L_p, C_p).
            for batch in &lvl.extend_batches {
                if let Some((ref pairs, num_pairs)) = batch.small_pairs {
                    unsafe {
                        batched_extend_add_kernel::launch_unchecked::<F, R>(
                            client,
                            grid_2d_for_blocks(num_pairs, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            l_buf.as_arg(),
                            cb_buf.as_arg(),
                            ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            ArrayArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                            ArrayArg::from_raw_parts(pairs.clone(), num_pairs * 2),
                            num_pairs as u32,
                        );
                    }
                }
                for &(c, p) in &batch.large_pairs {
                    let cm = &self.symbolic.snodes[c];
                    let pm = &self.symbolic.snodes[p];
                    let m_off_c = cm.nrows - cm.ncols;
                    let blocks = m_off_c.div_ceil(16) as u32;
                    unsafe {
                        large_extend_add_kernel::launch_unchecked::<F, R>(
                            client,
                            CubeCount::Static(blocks, blocks, 1),
                            CubeDim::new_2d(16, 16),
                            l_buf.as_arg(),
                            cb_buf.as_arg(),
                            ArrayArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                            cm.cb_offset as u32,
                            cm.rel_map_offset as u32,
                            m_off_c as u32,
                            pm.ncols as u32,
                            pm.nrows as u32,
                            pm.val_offset as u32,
                            pm.cb_offset as u32,
                        );
                    }
                }
            }

            // 2c. Factor L_11 and solve L_21 <- L_21 * L_11^{-T}.
            if let Some((ref ids, count)) = lvl.panel_small {
                unsafe {
                    batched_snode_potrf_trsm_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(count, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        status_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                    );
                }
            }
            for &s in &lvl.panel_large {
                let sm = &self.symbolic.snodes[s];
                potrf_submatrix::<R, F>(
                    client,
                    sm.ncols,
                    l_buf,
                    sm.val_offset,
                    sm.nrows,
                    sm.col_start,
                    status_buf,
                );
                let m_off = sm.nrows - sm.ncols;
                if m_off > 0 {
                    trsm_submatrix(
                        client,
                        Side::Right,
                        Uplo::Lower,
                        Transpose::Trans,
                        Diag::NonUnit,
                        m_off,
                        sm.ncols,
                        F::new(1.0),
                        l_buf,
                        sm.val_offset,
                        sm.nrows,
                        l_buf,
                        sm.val_offset + sm.ncols,
                        sm.nrows,
                    );
                }
            }

            // 2d. Schur complement update: C_s <- C_s - L_21 * L_21^T (lower triangle).
            if let Some((ref ids, count)) = lvl.syrk_small {
                unsafe {
                    batched_snode_syrk_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(count, 1),
                        CubeDim::new_2d(16, 16),
                        l_buf.as_arg(),
                        cb_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                    );
                }
            }
            for &s in &lvl.syrk_large {
                let sm = &self.symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                syrk_submatrix(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    m_off,
                    sm.ncols,
                    F::new(-1.0),
                    l_buf,
                    sm.val_offset + sm.ncols,
                    sm.nrows,
                    F::new(1.0),
                    cb_buf,
                    sm.cb_offset,
                    m_off,
                );
            }
        }

        self.factorized = true;
        Ok(&self.status)
    }

    /// Numeric sparse Cholesky factorization ($P A P^T = L L^T$) with host-side SPD check.
    ///
    /// Returns [`LibreSparseError::NotPositiveDefinite`] if a non-positive pivot is encountered.
    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
    ) -> Result<()> {
        self.factorize_device_status(client, a)?;
        self.status.check(client)
    }

    /// Internal unified triangular solve on `nrhs` column-major right-hand sides.
    ///
    /// Expects `y_buf` (`n * nrhs`, `ld = n`) to already contain $P B$, and uses `work_buf`
    /// (`max_fwd_work_len * nrhs`, `ld = max_fwd_work_len`) as scratch. Overwrites `y_buf` with
    /// $y = (L L^T)^{-1} P B$.
    fn solve_permuted_in_place(
        &self,
        client: &ComputeClient<R>,
        y_buf: RawBuf<'_>,
        work_buf: RawBuf<'_>,
        nrhs: usize,
    ) {
        let n = self.symbolic.dim();
        let l_buf = RawBuf::new(&self.l_values, self.symbolic.l_total_elems.max(1));
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let rows_len = self.symbolic.snode_rows_flat.len().max(1);
        let ld_work = self.symbolic.max_fwd_work_len.max(1);

        // 1. Forward solve L * w = P b (bottom-up: levels 0 .. num_levels).
        for lvl in &self.levels {
            if let Some((ref ids, count)) = lvl.solve_small {
                unsafe {
                    batched_fwd_snode_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(count, nrhs),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        y_buf.as_arg(),
                        work_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                        n as u32,
                        ld_work as u32,
                    );
                }
            }
            for &s in &lvl.solve_large {
                let sm = &self.symbolic.snodes[s];
                trsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    Diag::NonUnit,
                    sm.ncols,
                    nrhs,
                    F::new(1.0),
                    l_buf,
                    sm.val_offset,
                    sm.nrows,
                    y_buf,
                    sm.col_start,
                    n,
                );
                let m_off = sm.nrows - sm.ncols;
                if m_off > 0 {
                    gemm_submatrix(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        m_off,
                        nrhs,
                        sm.ncols,
                        F::new(1.0),
                        l_buf,
                        sm.val_offset + sm.ncols,
                        sm.nrows,
                        y_buf,
                        sm.col_start,
                        n,
                        F::new(0.0),
                        work_buf,
                        sm.fwd_work_offset,
                        ld_work,
                    );
                }
            }

            if let Some(ref fg) = lvl.fwd_gather {
                let blocks = fg.num_targets.div_ceil(WORKGROUP_SIZE as usize);
                let src_len = fg.num_targets.max(1);
                let rp_len = fg.num_targets + 1;
                let idx_len = fg.src_indices_len.max(1);
                unsafe {
                    level_fwd_gather_sub_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(blocks, nrhs),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        y_buf.as_arg(),
                        work_buf.as_arg(),
                        ArrayArg::from_raw_parts(fg.target_rows.clone(), src_len),
                        ArrayArg::from_raw_parts(fg.row_ptr.clone(), rp_len),
                        ArrayArg::from_raw_parts(fg.src_indices.clone(), idx_len),
                        fg.num_targets as u32,
                        n as u32,
                        ld_work as u32,
                    );
                }
            }
        }

        // 2. Backward solve L^T * y = w (top-down: levels num_levels - 1 down to 0).
        for lvl in self.levels.iter().rev() {
            if let Some((ref ids, count)) = lvl.solve_small {
                unsafe {
                    batched_bwd_snode_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(count, nrhs),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        y_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                        ArrayArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                        n as u32,
                    );
                }
            }
            for &s in &lvl.solve_large {
                let sm = &self.symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                if m_off > 0 {
                    let blocks = m_off.div_ceil(WORKGROUP_SIZE as usize);
                    unsafe {
                        gather_u_rows_mat_kernel::launch_unchecked::<F, R>(
                            client,
                            grid_2d_for_blocks(blocks, nrhs),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            y_buf.as_arg(),
                            work_buf.as_arg(),
                            ArrayArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                            (sm.row_offset + sm.ncols) as u32,
                            m_off as u32,
                            n as u32,
                        );
                    }
                    gemm_submatrix(
                        client,
                        Transpose::Trans,
                        Transpose::NoTrans,
                        sm.ncols,
                        nrhs,
                        m_off,
                        F::new(-1.0),
                        l_buf,
                        sm.val_offset + sm.ncols,
                        sm.nrows,
                        work_buf,
                        0,
                        m_off,
                        F::new(1.0),
                        y_buf,
                        sm.col_start,
                        n,
                    );
                }
                trsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    Transpose::Trans,
                    Diag::NonUnit,
                    sm.ncols,
                    nrhs,
                    F::new(1.0),
                    l_buf,
                    sm.val_offset,
                    sm.nrows,
                    y_buf,
                    sm.col_start,
                    n,
                );
            }
        }
    }

    /// Solve $A x = b$ using the previously computed sparse Cholesky factor ($P A P^T = L L^T$).
    ///
    /// Performs **zero GPU allocations** and **zero host synchronization**.
    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::InvalidConfig(
                "SparseCholesky::solve called before factorize".to_string(),
            ));
        }
        let n = self.symbolic.dim();
        if b.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseCholesky::solve (vector b)",
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseCholesky::solve (vector x)",
                expected: n,
                actual: x.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }

        let y_buf = RawBuf::new(&self.perm_vec, n);
        let work_buf = RawBuf::new(&self.fwd_work, self.symbolic.max_fwd_work_len.max(1));
        let blocks = n.div_ceil(WORKGROUP_SIZE as usize);

        // y = P * b
        unsafe {
            permute_mat_kernel::launch_unchecked::<F, R>(
                client,
                grid_2d_for_blocks(blocks, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                ArrayArg::from_raw_parts(b.handle().clone(), n),
                y_buf.as_arg(),
                ArrayArg::from_raw_parts(self.perm_dev.clone(), n),
                n as u32,
                n as u32,
                n as u32,
            );
        }

        self.solve_permuted_in_place(client, y_buf, work_buf, 1);

        // x = P^T * y
        unsafe {
            permute_mat_kernel::launch_unchecked::<F, R>(
                client,
                grid_2d_for_blocks(blocks, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                y_buf.as_arg(),
                ArrayArg::from_raw_parts(x.handle().clone(), n),
                ArrayArg::from_raw_parts(self.inv_perm_dev.clone(), n),
                n as u32,
                n as u32,
                n as u32,
            );
        }

        Ok(())
    }

    /// Solve $A X = B$ for multiple right-hand sides stored in column-major [`DenseMatrix`]es.
    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::InvalidConfig(
                "SparseCholesky::solve_mat called before factorize".to_string(),
            ));
        }
        let n = self.symbolic.dim();
        if b.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseCholesky::solve_mat (B rows)",
                expected: n,
                actual: b.nrows(),
            });
        }
        if x.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseCholesky::solve_mat (X rows)",
                expected: n,
                actual: x.nrows(),
            });
        }
        if b.ncols() != x.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseCholesky::solve_mat (RHS count)",
                expected: b.ncols(),
                actual: x.ncols(),
            });
        }
        let nrhs = b.ncols();
        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let elem_bytes = size_of::<F>();
        let y_len = n * nrhs;
        let ld_work = self.symbolic.max_fwd_work_len.max(1);
        let work_len = ld_work * nrhs;

        let y_handle = client.empty(y_len * elem_bytes);
        let work_handle = client.empty(work_len * elem_bytes);
        let y_buf = RawBuf::new(&y_handle, y_len);
        let work_buf = RawBuf::new(&work_handle, work_len);

        let blocks = n.div_ceil(WORKGROUP_SIZE as usize);

        // Y = P * B
        unsafe {
            permute_mat_kernel::launch_unchecked::<F, R>(
                client,
                grid_2d_for_blocks(blocks, nrhs),
                CubeDim::new_1d(WORKGROUP_SIZE),
                b.raw_buf().as_arg(),
                y_buf.as_arg(),
                ArrayArg::from_raw_parts(self.perm_dev.clone(), n),
                n as u32,
                b.ld() as u32,
                n as u32,
            );
        }

        self.solve_permuted_in_place(client, y_buf, work_buf, nrhs);

        // X = P^T * Y
        unsafe {
            permute_mat_kernel::launch_unchecked::<F, R>(
                client,
                grid_2d_for_blocks(blocks, nrhs),
                CubeDim::new_1d(WORKGROUP_SIZE),
                y_buf.as_arg(),
                x.raw_buf().as_arg(),
                ArrayArg::from_raw_parts(self.inv_perm_dev.clone(), n),
                n as u32,
                n as u32,
                x.ld() as u32,
            );
        }

        Ok(())
    }
}
