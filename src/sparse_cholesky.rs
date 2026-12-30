//! GPU supernodal / multifrontal sparse direct SPD Cholesky solver ([`SparseCholesky`]).
//!
//! Computes `P A Pᵀ = L Lᵀ` and solves `A x = b` (or multi-RHS `A X = B`) entirely on the GPU
//! using a precomputed CPU symbolic plan ([`SymbolicCholesky`]). Designed for **symmetric positive
//! definite (SPD)** systems such as elliptic PDE discretizations, elasticity stiffness matrices,
//! normal equations, and Levenberg–Marquardt Gauss–Newton steps — separating one-time symbolic
//! analysis from repeatable numeric factorizations:
//!
//! - **Analyze-once, refactorize-many**: symbolic analysis computes fill-reducing ordering,
//!   elimination tree, supernodal panels, and static workspace packing once per sparsity pattern.
//!   Subsequent calls to [`SparseCholesky::factorize_device_status`] and [`SparseCholesky::solve`]
//!   perform **zero GPU workspace allocations** and **zero host synchronization**.
//! - **Zero floating-point atomics** anywhere in factorization or triangular solves:
//!   - Child-to-parent extend-add executes in conflict-free child-rank batches.
//!   - Forward-solve off-diagonal accumulation uses deterministic CSR gather tables.
//!   - Backward-solve off-diagonal gathers read strictly from already-solved ancestor levels.
//! - **Hybrid batched + BLAS-3 execution**:
//!   - Small supernodes (`ncols ≤ 32`) are factored and solved in parallel batched shared-memory
//!     kernels (one workgroup per supernode).
//!   - Medium/large supernodes dispatch to blocked dense panel Cholesky (`potrf`), triangular
//!     solve (`trsm`), symmetric rank-k update (`syrk`, optionally Tensor Core accelerated in
//!     `f32`), and `gemm` kernels.
//! - **Cross-backend portable** (CUDA, Vulkan SPIR-V, and WebGPU/WGSL): shared memory stays within
//!   hardware limits, all workgroup barriers are uniform, storage buffer bindings stay compact,
//!   and launch grids stay below WebGPU's 65,535 workgroup-per-axis cap.
//!
//! For symmetric **indefinite** systems (saddle-point / KKT, Helmholtz, shift-invert eigenvalue
//! shifts), use [`crate::SparseLdlt`] instead. For nonsymmetric systems, use [`crate::SparseLu`];
//! for rectangular least-squares systems, use [`crate::SparseQr`].

use core::marker::PhantomData;
use core::mem::size_of;
use std::collections::BTreeMap;

use cubecl::client::Graph;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_environment::stream::StreamId;

use crate::blas1::plane_reduce_params;
use crate::blas2::trsv_submatrix;
use crate::blas3::{gemm_submatrix, syrk_submatrix, trsm_submatrix};
use crate::cholesky::{
    CholeskyStatus, POTRF_BLOCK_SIZE, potrf_64_smem_impl, potrf_128_smem_noinv_impl,
    potrf_cta_impl, potrf_submatrix_with_lowp,
};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::ordering::Ordering;
use crate::stream::StreamPool;
use crate::symbolic::{SupernodeConfig, SymbolicCholesky};
use crate::tensor_core::{LowPrecision, syrk_submatrix_lowp};
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d};

/// Maximum supernode width handled by the fused shared-memory panel kernel (`32 * 33 * 8 = 8.4 KB`).
const SMALL_SNODE_COLS: usize = 32;
const SMALL_SMEM_STRIDE: usize = SMALL_SNODE_COLS + 1;
const SYRK_HALF_SMEM: usize = 16 * SMALL_SMEM_STRIDE; // 528 elements (32 x 16 padded)

/// `64 x 64` batched SYRK tile (`4 x 4` register tile / thread, `2080` SMEM elems = `8.3 KB` f32 / `16.6 KB` f64).
const SYRK64_TILE: usize = 64;
const SYRK64_STRIDE: usize = SYRK64_TILE + 1;
const SYRK64_HALF_SMEM: usize = 16 * SYRK64_STRIDE; // 1040 elements (64 x 16 padded)

/// Maximum `m_off` for keeping `L_21` TRSM fused inside the small-supernode panel kernel.
const FUSED_TRSM_MAX_MOFF: usize = 256;

/// Maximum `m_off` handled by the batched tiled SYRK kernels before delegating to multi-SM
/// `syrk_submatrix` (`128x128` vec4 double-buffered).
const BATCHED_SYRK_MAX_MOFF: usize = 256;

/// Maximum `m_off` handled by parent-centric single-CTA small extend-add (`m_off_c <= 64`).
const SMALL_CB_MOFF: usize = 64;

/// Maximum `ncols` handled by `batched_snode_trsm_right_kernel` before falling back to `trsm_submatrix`.
const BATCHED_TRSM_MAX_NCOLS: usize = 256;

/// Maximum `m_off` handled by single-warp `batched_fwd_snode_kernel` / `batched_bwd_snode_kernel`;
/// taller small-width supernodes route to multi-CTA `batched_snode_{fwd,bwd}_gemv_kernel`.
const SOLVE_SMALL_MAX_MOFF: usize = 128;
/// Maximum `ncols` handled by `batched_snode_trsv_kernel` (`512` cols fits in 12.5 KB SMEM in `f64`).
const SOLVE_TRSV_MAX_COLS: usize = 512;
const SOLVE_TRSV_PANEL: usize = 32;
const SOLVE_TRSV_SMEM_STRIDE: usize = SOLVE_TRSV_PANEL + 1;
/// Rows per CTA in `batched_snode_fwd_gemv_kernel` (`32` coalesced rows × `8` K-slices = 256 threads).
const SOLVE_FWD_GEMV_ROWS: usize = 32;
const SOLVE_FWD_GEMV_KSLICES: usize = 8;
const SOLVE_FWD_GEMV_STRIDE: usize = SOLVE_FWD_GEMV_ROWS + 1;
/// Columns per CTA in `batched_snode_bwd_gemv_kernel` (`8` warps × `2` cols/warp = `16` cols).
const SOLVE_BWD_GEMV_COLS: usize = 16;
/// Maximum `nrhs` handled by batched vector-solve kernels before switching to BLAS-3 `trsm`/`gemm`.
const SOLVE_BATCHED_MAX_NRHS: usize = 4;

/// Cap X grid dimension below WebGPU's 65,535 limit; overflow wraps into Y.
const MAX_GRID_X: usize = 32_768;

#[inline]
fn grid_2d_for_blocks(num_blocks: usize, z: usize) -> CubeCount {
    let gx = num_blocks.clamp(1, MAX_GRID_X);
    let gy = num_blocks.div_ceil(gx).max(1);
    CubeCount::Static(gx as u32, gy as u32, z.max(1) as u32)
}

#[inline]
fn upload_u32_slice(client: &Client, data: &[u32]) -> Handle {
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
fn zero_i32_scalar_kernel(buf: &mut [i32]) {
    if ABSOLUTE_POS == 0 {
        buf[0] = 0i32;
    }
}

#[cube(launch_unchecked)]
fn zero_f_range_kernel<F: Float>(buf: &mut [F], offset: u32, len: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let base = offset as usize;
    let limit = len as usize;
    while i < limit {
        buf[base + i] = F::new(0.0_f32);
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn scatter_a_to_l_kernel<F: Float>(
    a_values: &[F],
    src_idx: &[u32],
    dst_idx: &[u32],
    l_values: &mut [F],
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

/// Copies and symmetrizes the lower triangle of an uneliminated Schur root supernode
/// (`l_values[val_offset .. + n2 * n2]`, column-major `ld = n2`) into a full dense `n2 × n2`
/// column-major matrix `dst` (`ld = ld_dst`).
#[cube(launch_unchecked)]
pub(crate) fn symmetrize_lower_snode_to_dense_kernel<F: Float>(
    l_values: &[F],
    val_offset: u32,
    n2: u32,
    dst: &mut [F],
    ld_dst: u32,
) {
    let row = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let col = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let m = n2 as usize;
    if row < m && col < m {
        let r_lo = if row >= col { row } else { col };
        let c_lo = if row >= col { col } else { row };
        let val = l_values[val_offset as usize + r_lo + c_lo * m];
        dst[row + col * (ld_dst as usize)] = val;
    }
}

/// Copies `len` contiguous elements from `src[src_off..src_off+len]` to `dst[dst_off..dst_off+len]`.
#[cube(launch_unchecked)]
pub(crate) fn copy_subslice_kernel<F: Float>(
    src: &[F],
    src_off: u32,
    dst: &mut [F],
    dst_off: u32,
    len: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let s_base = src_off as usize;
    let d_base = dst_off as usize;
    let limit = len as usize;
    while i < limit {
        dst[d_base + i] = src[s_base + i];
        i += stride;
    }
}

/// Zero strictly lower-triangular `64x64` contribution-block tiles (`[cb_off, m_off, bi, bj]`
/// with `bj <= bi`) in one batched launch per level (`CubeDim::new_2d(32, 8)` = 256 threads).
/// Halves global memory write traffic relative to zeroing the full `m_off * m_off` square.
#[cube(launch_unchecked)]
fn batched_zero_chunks_kernel<F: Float>(cb: &mut [F], tiles: &[u32], num_tiles: u32) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let cb_off = tiles[bidx * 4] as usize;
    let m_off = tiles[bidx * 4 + 1] as usize;
    let bi = tiles[bidx * 4 + 2] as usize;
    let bj = tiles[bidx * 4 + 3] as usize;

    let tx = UNIT_POS_X as usize; // 0..32 (coalesced warp along row i)
    let ty = UNIT_POS_Y as usize; // 0..8  (col stride 8 across 64 cols)
    let zero = F::new(0.0_f32);

    let r0 = bi * 64 + tx;
    let r1 = r0 + 32;
    let col_base = bj * 64;

    if bi > bj {
        #[unroll]
        for s in 0..8usize {
            let j = col_base + ty + s * 8;
            if j < m_off {
                let col_off = cb_off + j * m_off;
                if r0 < m_off {
                    cb[col_off + r0] = zero;
                }
                if r1 < m_off {
                    cb[col_off + r1] = zero;
                }
            }
        }
    } else {
        #[unroll]
        for s in 0..8usize {
            let j = col_base + ty + s * 8;
            if j < m_off {
                let col_off = cb_off + j * m_off;
                if r0 < m_off && r0 >= j {
                    cb[col_off + r0] = zero;
                }
                if r1 < m_off && r1 >= j {
                    cb[col_off + r1] = zero;
                }
            }
        }
    }
}

/// Parent-centric batched extend-add for all small/medium child contribution blocks
/// (`m_off_c <= SMALL_CB_MOFF`) at a level in a single launch, with optional fused lower-triangle
/// contribution-block zeroing (encoded in bit 31 of `c_start`).
///
/// One 256-thread CTA owns one parent `p`, zeroes `p`'s lower-triangle contribution block if
/// requested, and accumulates all of `p`'s small/medium children sequentially with
/// workgroup-uniform `sync_storage()` barriers between children — zero cross-CTA races and
/// zero float atomics.
#[cube(launch_unchecked)]
#[allow(clippy::collapsible_if)]
fn batched_parent_extend_add_kernel<F: Float>(
    l_values: &mut [F],
    cb: &mut [F],
    snode_meta: &[u32],
    rel_maps: &[u32],
    parent_meta: &[u32],
    child_ids: &[u32],
    num_parents: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_parents as usize {
        terminate!();
    }
    let p = parent_meta[bidx * 3] as usize;
    let c_start_raw = parent_meta[bidx * 3 + 1];
    let zero_cb = (c_start_raw & 0x8000_0000u32) != 0u32;
    let c_start = (c_start_raw & 0x7fff_ffffu32) as usize;
    let c_end = parent_meta[bidx * 3 + 2] as usize;

    let p_base = p * 8;
    let p_ncols = snode_meta[p_base + 1] as usize;
    let p_nrows = snode_meta[p_base + 2] as usize;
    let p_val_off = snode_meta[p_base + 3] as usize;
    let p_cb_off = snode_meta[p_base + 4] as usize;
    let m_off_p = p_nrows - p_ncols;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let warp = tid >> 5usize;
    let lane = tid & 31usize;
    let mut s_rel = Shared::<[u32]>::new_slice(SMALL_CB_MOFF);

    if zero_cb {
        let zero = F::new(0.0_f32);
        let mut j = warp;
        while j < m_off_p {
            let col_off = p_cb_off + j * m_off_p;
            let mut i = j + lane;
            while i < m_off_p {
                cb[col_off + i] = zero;
                i += 32;
            }
            j += 8;
        }
        if c_start < c_end {
            sync_storage();
            sync_cube();
        }
    }

    let mut k = c_start;
    while k < c_end {
        let k_safe = if k < child_ids.len() { k } else { 0usize };
        let c = child_ids[k_safe] as usize;
        let c_base_raw = c * 8;
        let c_base = if c_base_raw + 7 < snode_meta.len() {
            c_base_raw
        } else {
            0usize
        };
        let c_ncols = snode_meta[c_base + 1] as usize;
        let c_nrows = snode_meta[c_base + 2] as usize;
        let c_cb_off = snode_meta[c_base + 4] as usize;
        let c_rel_off = snode_meta[c_base + 6] as usize;
        let m_off_c = c_nrows - c_ncols;

        let mut r_idx = tid;
        while r_idx < m_off_c {
            s_rel[r_idx] = rel_maps[c_rel_off + r_idx];
            r_idx += stride;
        }
        sync_cube();

        let mut j = warp;
        while j < m_off_c {
            let pj = s_rel[j] as usize;
            let src_col = c_cb_off + j * m_off_c;
            if pj < p_ncols {
                let dst_col = p_val_off + pj * p_nrows;
                let mut i = j + lane;
                while i < m_off_c {
                    let val = cb[src_col + i];
                    let pi = s_rel[i] as usize;
                    l_values[dst_col + pi] += val;
                    i += 32;
                }
            } else {
                let cj = pj - p_ncols;
                let dst_col = p_cb_off + cj * m_off_p;
                let mut i = j + lane;
                while i < m_off_c {
                    let val = cb[src_col + i];
                    let ci = (s_rel[i] as usize) - p_ncols;
                    cb[dst_col + ci] += val;
                    i += 32;
                }
            }
            j += 8;
        }
        if k + 1 < c_end {
            sync_storage();
        }
        sync_cube();

        k += 1;
    }
}

/// Batched lower-triangular `32x32` tiled extend-add for a conflict-free rank batch of large
/// child contribution blocks (`m_off_c > SMALL_CB_MOFF`, `CubeDim::new_2d(32, 8)` = 256 threads).
///
/// Each entry in `tiles` is `[c, p, bi, bj]` with `bj <= bi`. `tx = 0..32` reads contiguous
/// column entries (full 32-thread warp coalescing) while `ty = 0..8` loops over 4 columns with
/// warp-uniform `pj < p_ncols` dispatch and reused `pi` register.
#[cube(launch_unchecked)]
#[allow(clippy::collapsible_if)]
fn batched_large_extend_add_kernel<F: Float>(
    l_values: &mut [F],
    cb: &mut [F],
    snode_meta: &[u32],
    rel_maps: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let c = tiles[bidx * 4] as usize;
    let p = tiles[bidx * 4 + 1] as usize;
    let bi = tiles[bidx * 4 + 2] as usize;
    let bj = tiles[bidx * 4 + 3] as usize;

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

    let tx = UNIT_POS_X as usize; // 0..32 (row within 32x32 tile)
    let ty = UNIT_POS_Y as usize; // 0..8  (col stride 8 across 32 cols)
    let i = bi * 32 + tx;
    let j_base = bj * 32;

    let mut s_rel_i = Shared::<[u32]>::new_slice(32usize);
    let mut s_rel_j = Shared::<[u32]>::new_slice(32usize);
    if ty == 0 && i < m_off_c {
        s_rel_i[tx] = rel_maps[c_rel_off + i];
    }
    if ty == 1 && j_base + tx < m_off_c {
        s_rel_j[tx] = rel_maps[c_rel_off + j_base + tx];
    }
    sync_cube();

    let row_ok = i < m_off_c;
    let pi = if row_ok { s_rel_i[tx] as usize } else { 0usize };

    if bi > bj {
        #[unroll]
        for s in 0..4usize {
            let jc = ty + s * 8;
            let j = j_base + jc;
            if j < m_off_c {
                let pj = s_rel_j[jc] as usize;
                let src_col = c_cb_off + j * m_off_c;
                if pj < p_ncols {
                    let dst_col = p_val_off + pj * p_nrows;
                    if row_ok {
                        l_values[dst_col + pi] += cb[src_col + i];
                    }
                } else {
                    let dst_col = p_cb_off + (pj - p_ncols) * m_off_p;
                    if row_ok {
                        cb[dst_col + (pi - p_ncols)] += cb[src_col + i];
                    }
                }
            }
        }
    } else {
        #[unroll]
        for s in 0..4usize {
            let jc = ty + s * 8;
            let j = j_base + jc;
            if j < m_off_c {
                let pj = s_rel_j[jc] as usize;
                let src_col = c_cb_off + j * m_off_c;
                if pj < p_ncols {
                    let dst_col = p_val_off + pj * p_nrows;
                    if row_ok && i >= j {
                        l_values[dst_col + pi] += cb[src_col + i];
                    }
                } else {
                    let dst_col = p_cb_off + (pj - p_ncols) * m_off_p;
                    if row_ok && i >= j {
                        cb[dst_col + (pi - p_ncols)] += cb[src_col + i];
                    }
                }
            }
        }
    }
}

/// Fused batched panel factorization (`L_11 = chol(L_11)`) + off-diagonal triangular solve
/// (`L_21 <- L_21 * L_11^{-T}`) for small supernodes (`ncols <= 32`, `m_off <= 256`).
///
/// One 32-thread workgroup handles one supernode while keeping `L_11` (with pre-inverted diagonal)
/// resident in shared memory (`32 * 33 * sizeof(F) <= 8.4 KB`).
#[cube(launch_unchecked)]
#[allow(clippy::collapsible_if)]
fn batched_snode_potrf_trsm_kernel<F: Float>(
    l_values: &mut [F],
    status: &mut [i32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let mut s_flag = Shared::<[i32]>::new_slice(1usize);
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

    let mut smem = Shared::<[F]>::new_slice(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);

    // Load lower triangle of L_11 into smem[col * SMALL_SMEM_STRIDE + row].
    // Lane `tid` owns row `tid` exclusively throughout `potrf` in the `use_plane` path.
    if tid < ncols {
        let mut c = 0usize;
        while c <= tid {
            smem[c * SMALL_SMEM_STRIDE + tid] = l_values[val_off + tid + c * nrows];
            c += 1;
        }
    }

    if comptime!(use_plane) {
        let zero = F::new(0.0_f32);
        let one = F::new(1.0_f32);

        // Zero-barrier single-warp SMEM Cholesky: each lane `tid` exclusively reads/writes row
        // `tid` (`smem[c * 33 + tid]`) and exchanges pivot column entries via `plane_shuffle`.
        let mut broken = false;
        let mut inv_self = zero;
        let mut k = 0usize;
        while k < ncols && !broken {
            let mut ok_local = 0u32;
            let mut inv_local = zero;
            if tid == k {
                let diag = smem[k * SMALL_SMEM_STRIDE + k];
                if diag > zero {
                    let r = F::sqrt(diag);
                    let inv_k = one / r;
                    smem[k * SMALL_SMEM_STRIDE + k] = r;
                    inv_local = inv_k;
                    inv_self = inv_k;
                    ok_local = 1u32;
                } else {
                    status[0] = (col_start + k + 1) as i32;
                }
            }
            let k_u32 = k as u32;
            let ok = plane_shuffle(ok_local, k_u32);
            let inv = plane_shuffle(inv_local, k_u32);
            if ok == 0u32 {
                broken = true;
            } else {
                let l_rk = if tid > k && tid < ncols {
                    let v = smem[k * SMALL_SMEM_STRIDE + tid] * inv;
                    smem[k * SMALL_SMEM_STRIDE + tid] = v;
                    v
                } else {
                    zero
                };
                let mut c = k + 1;
                while c < ncols {
                    let l_ck = plane_shuffle(l_rk, c as u32);
                    if tid >= c && tid < ncols {
                        let idx = c * SMALL_SMEM_STRIDE + tid;
                        smem[idx] = fma(-l_rk, l_ck, smem[idx]);
                    }
                    c += 1;
                }
                k += 1;
            }
        }
        if broken {
            terminate!();
        }

        // Write factored L_11 back to global memory; for f64 store 1/L[c,c] on SMEM diagonal.
        if tid < ncols {
            let mut c = 0usize;
            while c <= tid {
                l_values[val_off + tid + c * nrows] = smem[c * SMALL_SMEM_STRIDE + tid];
                c += 1;
            }
            if comptime!(!is_f32) {
                smem[tid * SMALL_SMEM_STRIDE + tid] = inv_self;
            }
        }
        sync_cube();

        let m_off = nrows - ncols;
        if comptime!(is_f32) {
            // Coalesced 8-row strip-staged warp-shuffle TRSM: L_21 <- L_21 * L_11^{-T}.
            let mut s_x = Shared::<[F]>::new_slice(8 * SMALL_SMEM_STRIDE);
            let r_l = tid & 7;
            let c_l = tid >> 3usize;
            let mut r0 = 0usize;
            while r0 < m_off {
                let rem_r = m_off - r0;
                let mut nr = rem_r;
                if nr > 8 {
                    nr = 8;
                }

                if r_l < nr {
                    let mut c = c_l;
                    while c < ncols {
                        s_x[r_l * SMALL_SMEM_STRIDE + c] =
                            l_values[val_off + ncols + r0 + r_l + c * nrows];
                        c += 4;
                    }
                }
                sync_cube();

                // Rows 0..min(4, nr) in registers.
                let mut x0 = if tid < ncols { s_x[tid] } else { zero };
                let mut x1 = if 1 < nr && tid < ncols {
                    s_x[SMALL_SMEM_STRIDE + tid]
                } else {
                    zero
                };
                let mut x2 = if 2 < nr && tid < ncols {
                    s_x[2 * SMALL_SMEM_STRIDE + tid]
                } else {
                    zero
                };
                let mut x3 = if 3 < nr && tid < ncols {
                    s_x[3 * SMALL_SMEM_STRIDE + tid]
                } else {
                    zero
                };
                let mut kk = 0usize;
                while kk < ncols {
                    if tid == kk {
                        x0 *= inv_self;
                        x1 *= inv_self;
                        x2 *= inv_self;
                        x3 *= inv_self;
                    }
                    let kk_u32 = kk as u32;
                    let xk0 = plane_shuffle(x0, kk_u32);
                    let xk1 = plane_shuffle(x1, kk_u32);
                    let xk2 = plane_shuffle(x2, kk_u32);
                    let xk3 = plane_shuffle(x3, kk_u32);
                    if tid > kk && tid < ncols {
                        let l_ck = smem[kk * SMALL_SMEM_STRIDE + tid];
                        x0 = fma(-l_ck, xk0, x0);
                        x1 = fma(-l_ck, xk1, x1);
                        x2 = fma(-l_ck, xk2, x2);
                        x3 = fma(-l_ck, xk3, x3);
                    }
                    kk += 1;
                }
                if tid < ncols {
                    s_x[tid] = x0;
                    if 1 < nr {
                        s_x[SMALL_SMEM_STRIDE + tid] = x1;
                    }
                    if 2 < nr {
                        s_x[2 * SMALL_SMEM_STRIDE + tid] = x2;
                    }
                    if 3 < nr {
                        s_x[3 * SMALL_SMEM_STRIDE + tid] = x3;
                    }
                }

                // Rows 4..nr (uniform across warp).
                if nr > 4 {
                    let mut y0 = if tid < ncols {
                        s_x[4 * SMALL_SMEM_STRIDE + tid]
                    } else {
                        zero
                    };
                    let mut y1 = if 5 < nr && tid < ncols {
                        s_x[5 * SMALL_SMEM_STRIDE + tid]
                    } else {
                        zero
                    };
                    let mut y2 = if 6 < nr && tid < ncols {
                        s_x[6 * SMALL_SMEM_STRIDE + tid]
                    } else {
                        zero
                    };
                    let mut y3 = if 7 < nr && tid < ncols {
                        s_x[7 * SMALL_SMEM_STRIDE + tid]
                    } else {
                        zero
                    };
                    let mut kk2 = 0usize;
                    while kk2 < ncols {
                        if tid == kk2 {
                            y0 *= inv_self;
                            y1 *= inv_self;
                            y2 *= inv_self;
                            y3 *= inv_self;
                        }
                        let kk_u32 = kk2 as u32;
                        let yk0 = plane_shuffle(y0, kk_u32);
                        let yk1 = plane_shuffle(y1, kk_u32);
                        let yk2 = plane_shuffle(y2, kk_u32);
                        let yk3 = plane_shuffle(y3, kk_u32);
                        if tid > kk2 && tid < ncols {
                            let l_ck = smem[kk2 * SMALL_SMEM_STRIDE + tid];
                            y0 = fma(-l_ck, yk0, y0);
                            y1 = fma(-l_ck, yk1, y1);
                            y2 = fma(-l_ck, yk2, y2);
                            y3 = fma(-l_ck, yk3, y3);
                        }
                        kk2 += 1;
                    }
                    if tid < ncols {
                        s_x[4 * SMALL_SMEM_STRIDE + tid] = y0;
                        if 5 < nr {
                            s_x[5 * SMALL_SMEM_STRIDE + tid] = y1;
                        }
                        if 6 < nr {
                            s_x[6 * SMALL_SMEM_STRIDE + tid] = y2;
                        }
                        if 7 < nr {
                            s_x[7 * SMALL_SMEM_STRIDE + tid] = y3;
                        }
                    }
                }
                sync_cube();

                if r_l < nr {
                    let mut c = c_l;
                    while c < ncols {
                        l_values[val_off + ncols + r0 + r_l + c * nrows] =
                            s_x[r_l * SMALL_SMEM_STRIDE + c];
                        c += 4;
                    }
                }
                if r0 + 8 < m_off {
                    sync_cube();
                }
                r0 += 8;
            }
        } else {
            // f64 TRSM: solve 32 independent rows in parallel (100% active FP64 lanes, 0 extra SMEM).
            let mut i = tid;
            while i < m_off {
                let row_pos = val_off + ncols + i;
                let mut col = 0usize;
                while col < ncols {
                    let mut sum = l_values[row_pos + col * nrows];
                    let mut j = 0usize;
                    while j < col {
                        sum = fma(
                            -l_values[row_pos + j * nrows],
                            smem[j * SMALL_SMEM_STRIDE + col],
                            sum,
                        );
                        j += 1;
                    }
                    l_values[row_pos + col * nrows] = sum * smem[col * SMALL_SMEM_STRIDE + col];
                    col += 1;
                }
                i += 32;
            }
        }
    } else {
        let mut s_inv = Shared::<[F]>::new_slice(1usize);
        sync_cube();

        // Unblocked shared-memory Cholesky factorization of L_11 (portable WGSL path).
        let mut k = 0usize;
        while k < ncols {
            if tid == 0 {
                let diag = smem[k * SMALL_SMEM_STRIDE + k];
                if diag > F::new(0.0_f32) {
                    let r = F::sqrt(diag);
                    smem[k * SMALL_SMEM_STRIDE + k] = r;
                    s_inv[0] = F::new(1.0_f32) / r;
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

        // Write factored L_11 back to global memory and pre-invert diagonal in SMEM for TRSM.
        if tid < ncols {
            let mut c = 0usize;
            while c <= tid {
                let val = smem[c * SMALL_SMEM_STRIDE + tid];
                l_values[val_off + tid + c * nrows] = val;
                if c == tid {
                    smem[c * SMALL_SMEM_STRIDE + c] = F::new(1.0_f32) / val;
                }
                c += 1;
            }
        }
        sync_cube();

        // Solve L_21 * L_11^T = A_21 in-place while L_11 remains in shared memory.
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
                l_values[row_pos + col * nrows] = sum * smem[col * SMALL_SMEM_STRIDE + col];
                col += 1;
            }
            i += 32;
        }
    }
}

/// Batched single-CTA (`32x8 = 256` threads) Cholesky factorization (`L_11 = chol(L_11)`) across
/// multiple medium/large supernodes at the same tree level in one launch.
#[cube(launch_unchecked)]
fn batched_snode_potrf_kernel<F: Float>(
    l_values: &mut [F],
    status: &mut [i32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
    #[comptime] use_tile64: bool,
    #[comptime] need_storage_sync: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;

    potrf_cta_impl::<F>(
        l_values,
        status,
        0usize,
        val_off,
        col_start,
        ncols,
        nrows,
        use_plane,
        is_f32,
        use_tile64,
        need_storage_sync,
    );
}

/// Batched all-in-SMEM Cholesky factorization for supernodes with `32 < ncols <= 64`
/// (`12.7 KB` SMEM in `f32`, `25.3 KB` in `f64`).
#[cube(launch_unchecked)]
fn batched_snode_potrf_64_smem_kernel<F: Float>(
    l_values: &mut [F],
    status: &mut [i32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;

    potrf_64_smem_impl::<F>(
        l_values, status, val_off, col_start, ncols, nrows, use_plane, is_f32,
    );
}

/// Batched all-in-SMEM `f32` Cholesky factorization for supernodes with `64 < ncols <= 128`
/// (`42.24 KB` SMEM, runtime-gated on `max_shared_memory_size >= 44 KB`).
#[cube(launch_unchecked)]
fn batched_snode_potrf_128_smem_kernel<F: Float>(
    l_values: &mut [F],
    status: &mut [i32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;

    potrf_128_smem_noinv_impl::<F>(l_values, status, val_off, col_start, ncols, nrows);
}

/// Batched all-in-SMEM `64x64` diagonal panel Cholesky step (`L_s[j0..j1, j0..j1]`) used inside
/// multi-CTA level-batched blocked `POTRF` (`j0 = 0, 64, 128, ...`).
#[cube(launch_unchecked)]
fn batched_snode_potrf_step_64_kernel<F: Float>(
    l_values: &mut [F],
    status: &mut [i32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    j0_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let j0 = j0_u32 as usize;
    let mut panel_n = ncols - j0;
    if panel_n > 64 {
        panel_n = 64;
    }
    let panel_off = val_off + j0 + j0 * nrows;

    potrf_64_smem_impl::<F>(
        l_values,
        status,
        panel_off,
        col_start + j0,
        panel_n,
        nrows,
        use_plane,
        is_f32,
    );
}

/// Batched 16-row right-looking `64`-column panel TRSM inside `L_11` for multi-CTA blocked `POTRF`:
/// solves `L_s[j1 + r0 .. j1 + r0 + nr, j0 .. j0 + 64] <- X * L_s[j0..j0+64, j0..j0+64]^{-T}`.
///
/// Keeps solved `X[:, 0..32]` resident in shared memory (`12.7 KB` in `f64`, `6.3 KB` in `f32`)
/// across the `32x32` trailing GEMM into `X[:, 32..64]`, eliminating global re-reads and
/// `sync_storage()` barriers entirely.
#[cube(launch_unchecked)]
#[allow(clippy::collapsible_if)]
fn batched_snode_potrf_trsm_step_64_kernel<F: Float>(
    l_values: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    j0_u32: u32,
    #[comptime] use_plane: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[bidx * 2] as usize;
    let r0 = tiles[bidx * 2 + 1] as usize;

    let base = s * 8;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let j0 = j0_u32 as usize;
    let j1 = j0 + 64;
    let rem = ncols - j1;
    let mut nr = rem - r0;
    if nr > 16 {
        nr = 16;
    }
    let row_base = val_off + j1 + r0;

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * SMALL_SNODE_COLS + lane;
    let tx = tid & 15;
    let ty = tid >> 4;

    let mut s_l = Shared::<[F]>::new_slice(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_x = Shared::<[F]>::new_slice(16 * SMALL_SMEM_STRIDE);

    // Phase A: Solve X[:, 0..32] <- X[:, 0..32] * L_00^{-T}.
    if tx < nr {
        s_x[tx * SMALL_SMEM_STRIDE + ty] = l_values[row_base + tx + (j0 + ty) * nrows];
        s_x[tx * SMALL_SMEM_STRIDE + ty + 16] = l_values[row_base + tx + (j0 + ty + 16) * nrows];
    }
    let mut c0 = warp;
    while c0 < SMALL_SNODE_COLS {
        if lane >= c0 {
            let val = l_values[val_off + (j0 + lane) + (j0 + c0) * nrows];
            if lane == c0 {
                s_l[c0 * SMALL_SMEM_STRIDE + c0] = F::new(1.0_f32) / val;
            } else {
                s_l[c0 * SMALL_SMEM_STRIDE + lane] = val;
            }
        }
        c0 += 8;
    }
    sync_cube();

    if comptime!(use_plane) {
        let ra = warp;
        let rb = warp + 8;
        let mut xa = if ra < nr {
            s_x[ra * SMALL_SMEM_STRIDE + lane]
        } else {
            F::new(0.0_f32)
        };
        let mut xb = if rb < nr {
            s_x[rb * SMALL_SMEM_STRIDE + lane]
        } else {
            F::new(0.0_f32)
        };

        let mut kk = 0usize;
        while kk < SMALL_SNODE_COLS {
            if lane == kk {
                let inv_d = s_l[kk * SMALL_SMEM_STRIDE + kk];
                xa *= inv_d;
                xb *= inv_d;
            }
            let xka = plane_shuffle(xa, kk as u32);
            let xkb = plane_shuffle(xb, kk as u32);
            if lane > kk {
                let neg_l = -s_l[kk * SMALL_SMEM_STRIDE + lane];
                xa = fma(neg_l, xka, xa);
                xb = fma(neg_l, xkb, xb);
            }
            kk += 1;
        }
        if ra < nr {
            s_x[ra * SMALL_SMEM_STRIDE + lane] = xa;
        }
        if rb < nr {
            s_x[rb * SMALL_SMEM_STRIDE + lane] = xb;
        }
    } else if tid < nr {
        let rb_s = tid * SMALL_SMEM_STRIDE;
        let mut col = 0usize;
        while col < SMALL_SNODE_COLS {
            let mut sum = s_x[rb_s + col];
            let mut jj = 0usize;
            while jj < col {
                sum = fma(-s_x[rb_s + jj], s_l[jj * SMALL_SMEM_STRIDE + col], sum);
                jj += 1;
            }
            s_x[rb_s + col] = sum * s_l[col * SMALL_SMEM_STRIDE + col];
            col += 1;
        }
    }
    sync_cube();

    // Write solved X[:, 0..32] to global memory while keeping s_x resident for Phase B.
    if tx < nr {
        l_values[row_base + tx + (j0 + ty) * nrows] = s_x[tx * SMALL_SMEM_STRIDE + ty];
        l_values[row_base + tx + (j0 + ty + 16) * nrows] = s_x[tx * SMALL_SMEM_STRIDE + ty + 16];
    }

    // Phase B: Trailing GEMM X[:, 32..64] -= X[:, 0..32] * L_10^T (using s_x already in SMEM).
    let mut acc0 = if tx < nr {
        l_values[row_base + tx + (j0 + 32 + ty) * nrows]
    } else {
        F::new(0.0_f32)
    };
    let mut acc1 = if tx < nr {
        l_values[row_base + tx + (j0 + 48 + ty) * nrows]
    } else {
        F::new(0.0_f32)
    };
    let mut c10 = warp;
    while c10 < SMALL_SNODE_COLS {
        s_l[c10 * SMALL_SMEM_STRIDE + lane] =
            l_values[val_off + (j0 + 32 + lane) + (j0 + c10) * nrows];
        c10 += 8;
    }
    sync_cube();

    let x_row = tx * SMALL_SMEM_STRIDE;
    #[unroll]
    for kk in 0..32usize {
        let neg_x = -s_x[x_row + kk];
        let l0 = s_l[kk * SMALL_SMEM_STRIDE + ty];
        let l1 = s_l[kk * SMALL_SMEM_STRIDE + ty + 16];
        acc0 = fma(neg_x, l0, acc0);
        acc1 = fma(neg_x, l1, acc1);
    }
    sync_cube();

    // Phase C: Solve X[:, 32..64] <- X[:, 32..64] * L_11^{-T}.
    if tx < nr {
        s_x[x_row + ty] = acc0;
        s_x[x_row + ty + 16] = acc1;
    }
    let mut c1 = warp;
    while c1 < SMALL_SNODE_COLS {
        if lane >= c1 {
            let val = l_values[val_off + (j0 + 32 + lane) + (j0 + 32 + c1) * nrows];
            if lane == c1 {
                s_l[c1 * SMALL_SMEM_STRIDE + c1] = F::new(1.0_f32) / val;
            } else {
                s_l[c1 * SMALL_SMEM_STRIDE + lane] = val;
            }
        }
        c1 += 8;
    }
    sync_cube();

    if comptime!(use_plane) {
        let ra = warp;
        let rb = warp + 8;
        let mut xa = if ra < nr {
            s_x[ra * SMALL_SMEM_STRIDE + lane]
        } else {
            F::new(0.0_f32)
        };
        let mut xb = if rb < nr {
            s_x[rb * SMALL_SMEM_STRIDE + lane]
        } else {
            F::new(0.0_f32)
        };

        let mut kk = 0usize;
        while kk < SMALL_SNODE_COLS {
            if lane == kk {
                let inv_d = s_l[kk * SMALL_SMEM_STRIDE + kk];
                xa *= inv_d;
                xb *= inv_d;
            }
            let xka = plane_shuffle(xa, kk as u32);
            let xkb = plane_shuffle(xb, kk as u32);
            if lane > kk {
                let neg_l = -s_l[kk * SMALL_SMEM_STRIDE + lane];
                xa = fma(neg_l, xka, xa);
                xb = fma(neg_l, xkb, xb);
            }
            kk += 1;
        }
        if ra < nr {
            s_x[ra * SMALL_SMEM_STRIDE + lane] = xa;
        }
        if rb < nr {
            s_x[rb * SMALL_SMEM_STRIDE + lane] = xb;
        }
    } else if tid < nr {
        let rb_s = tid * SMALL_SMEM_STRIDE;
        let mut col = 0usize;
        while col < SMALL_SNODE_COLS {
            let mut sum = s_x[rb_s + col];
            let mut jj = 0usize;
            while jj < col {
                sum = fma(-s_x[rb_s + jj], s_l[jj * SMALL_SMEM_STRIDE + col], sum);
                jj += 1;
            }
            s_x[rb_s + col] = sum * s_l[col * SMALL_SMEM_STRIDE + col];
            col += 1;
        }
    }
    sync_cube();

    if tx < nr {
        l_values[row_base + tx + (j0 + 32 + ty) * nrows] = s_x[x_row + ty];
        l_values[row_base + tx + (j0 + 48 + ty) * nrows] = s_x[x_row + ty + 16];
    }
}

/// Batched in-place lower-triangular `32x32` rank-64 SYRK inside `L_11` for multi-CTA blocked
/// `POTRF`: updates `L_s[j1..ncols, j1..ncols] -= L_s[j1..ncols, j0..j1] * L_s[j1..ncols, j0..j1]^T`.
#[cube(launch_unchecked)]
fn batched_snode_potrf_syrk_step_64_kernel<F: Float>(
    l_values: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    j0_u32: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }

    let s = tiles[bidx * 3] as usize;
    let bi = tiles[bidx * 3 + 1] as usize;
    let bj = tiles[bidx * 3 + 2] as usize;

    let base = s * 8;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let j0 = j0_u32 as usize;
    let j1 = j0 + 64;
    let rem = ncols - j1;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let row_base = bi * SMALL_SNODE_COLS;
    let col_base = bj * SMALL_SNODE_COLS;

    let mut s_l = Shared::<[F]>::new_slice(2 * SYRK_HALF_SMEM);
    let mut b_smem_off = 0usize;
    if bi != bj {
        b_smem_off = SYRK_HALF_SMEM;
    }

    let zero = F::new(0.0_f32);
    let mut c00 = zero;
    let mut c10 = zero;
    let mut c01 = zero;
    let mut c11 = zero;

    let load_r = tid & 31;
    let load_k0 = tid >> 5usize; // 0..8
    let load_k1 = load_k0 + 8; // 8..16

    let mut k_step = 0usize;
    while k_step < 64 {
        let g_r = row_base + load_r;
        let g_k0 = j0 + k_step + load_k0;
        let g_k1 = j0 + k_step + load_k1;
        s_l[load_k0 * SMALL_SMEM_STRIDE + load_r] = if g_r < rem {
            l_values[val_off + (j1 + g_r) + g_k0 * nrows]
        } else {
            zero
        };
        s_l[load_k1 * SMALL_SMEM_STRIDE + load_r] = if g_r < rem {
            l_values[val_off + (j1 + g_r) + g_k1 * nrows]
        } else {
            zero
        };

        if bi != bj {
            let g_c = col_base + load_r;
            s_l[SYRK_HALF_SMEM + load_k0 * SMALL_SMEM_STRIDE + load_r] = if g_c < rem {
                l_values[val_off + (j1 + g_c) + g_k0 * nrows]
            } else {
                zero
            };
            s_l[SYRK_HALF_SMEM + load_k1 * SMALL_SMEM_STRIDE + load_r] = if g_c < rem {
                l_values[val_off + (j1 + g_c) + g_k1 * nrows]
            } else {
                zero
            };
        }
        sync_cube();

        #[unroll]
        for kk in 0..16usize {
            let a_col = kk * SMALL_SMEM_STRIDE;
            let b_col = b_smem_off + kk * SMALL_SMEM_STRIDE;
            let a0 = s_l[a_col + tx];
            let a1 = s_l[a_col + tx + 16];
            let b0 = s_l[b_col + ty];
            let b1 = s_l[b_col + ty + 16];
            c00 = fma(a0, b0, c00);
            c10 = fma(a1, b0, c10);
            c01 = fma(a0, b1, c01);
            c11 = fma(a1, b1, c11);
        }
        if k_step < 48 {
            sync_cube();
        }
        k_step += 16;
    }

    let r_a = row_base + tx;
    let r_b = r_a + 16;
    let c_a = col_base + ty;
    let c_b = c_a + 16;
    if r_a < rem && c_a <= r_a {
        l_values[val_off + (j1 + r_a) + (j1 + c_a) * nrows] -= c00;
    }
    if r_b < rem && c_a <= r_b {
        l_values[val_off + (j1 + r_b) + (j1 + c_a) * nrows] -= c10;
    }
    if r_a < rem && c_b <= r_a {
        l_values[val_off + (j1 + r_a) + (j1 + c_b) * nrows] -= c01;
    }
    if r_b < rem && c_b <= r_b {
        l_values[val_off + (j1 + r_b) + (j1 + c_b) * nrows] -= c11;
    }
}

/// Batched 16-row tiled right-looking triangular solve (`L_21 <- L_21 * L_11^{-T}`) across all
/// medium/large supernodes at a tree level in one launch.
///
/// Each CTA (`32x8 = 256` threads, `<= 12.7 KB` SMEM in `f64`) solves one 16-row strip `[r0..r0+nr)`
/// of `L_21` across all `ncols` columns in 32-column panels, performing register-accumulated
/// trailing GEMM updates (`16x32x16`) followed by fused plane-shuffle diagonal TRSM.
#[cube(launch_unchecked)]
#[allow(clippy::collapsible_if)]
fn batched_snode_trsm_right_kernel<F: Float>(
    l_values: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[bidx * 2] as usize;
    let r0 = tiles[bidx * 2 + 1] as usize;

    let base = s * 8;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let m_off = nrows - ncols;
    let rem_r = m_off - r0;
    let mut nr = rem_r;
    if nr > 16 {
        nr = 16;
    }
    let row_base = val_off + ncols + r0;

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * SMALL_SNODE_COLS + lane;
    let tx = tid & 15;
    let ty = tid >> 4;
    let load_r = tid & 31;
    let load_k0 = tid >> 5; // 0..8
    let load_k1 = load_k0 + 8; // 8..16

    // s_l: 32x33 (reused as two 32x16 strips during trailing GEMM and 32x32 L_diag during TRSM).
    // s_x: 16x33 active 16-row strip of L_21[:, j0..j0+jb].
    let mut s_l = Shared::<[F]>::new_slice(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_x = Shared::<[F]>::new_slice(16 * SMALL_SMEM_STRIDE);

    let mut j0 = 0usize;
    while j0 < ncols {
        let rem_c = ncols - j0;
        let mut jb = rem_c;
        if jb > SMALL_SNODE_COLS {
            jb = SMALL_SNODE_COLS;
        }

        let mut acc0 = if tx < nr && ty < jb {
            l_values[row_base + tx + (j0 + ty) * nrows]
        } else {
            F::new(0.0_f32)
        };
        let mut acc1 = if tx < nr && ty + 16 < jb {
            l_values[row_base + tx + (j0 + ty + 16) * nrows]
        } else {
            F::new(0.0_f32)
        };

        // 1. Trailing update: X[:, j0..j0+jb] -= X[:, 0..j0] * L[j0..j0+jb, 0..j0]^T.
        let mut k0 = 0usize;
        while k0 < j0 {
            let g_j = j0 + load_r;
            s_l[load_k0 * SMALL_SMEM_STRIDE + load_r] = if load_r < jb {
                l_values[val_off + g_j + (k0 + load_k0) * nrows]
            } else {
                F::new(0.0_f32)
            };
            s_l[load_k1 * SMALL_SMEM_STRIDE + load_r] = if load_r < jb {
                l_values[val_off + g_j + (k0 + load_k1) * nrows]
            } else {
                F::new(0.0_f32)
            };
            s_l[SYRK_HALF_SMEM + ty * SMALL_SMEM_STRIDE + tx] = if tx < nr {
                l_values[row_base + tx + (k0 + ty) * nrows]
            } else {
                F::new(0.0_f32)
            };
            sync_cube();

            #[unroll]
            for kk in 0..16usize {
                let neg_x = -s_l[SYRK_HALF_SMEM + kk * SMALL_SMEM_STRIDE + tx];
                let l0 = s_l[kk * SMALL_SMEM_STRIDE + ty];
                let l1 = s_l[kk * SMALL_SMEM_STRIDE + ty + 16];
                acc0 = fma(neg_x, l0, acc0);
                acc1 = fma(neg_x, l1, acc1);
            }
            sync_cube();

            k0 += 16;
        }

        if tx < nr {
            if ty < jb {
                s_x[tx * SMALL_SMEM_STRIDE + ty] = acc0;
            }
            if ty + 16 < jb {
                s_x[tx * SMALL_SMEM_STRIDE + ty + 16] = acc1;
            }
        }

        // 2. Load diagonal block L[j0..j0+jb, j0..j0+jb] into s_l with pre-inverted diagonal.
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane >= c {
                    let val = l_values[val_off + (j0 + lane) + (j0 + c) * nrows];
                    if lane == c {
                        s_l[c * SMALL_SMEM_STRIDE + c] = F::new(1.0_f32) / val;
                    } else {
                        s_l[c * SMALL_SMEM_STRIDE + lane] = val;
                    }
                }
                c += 8;
            }
        }
        sync_cube();

        // 3. Solve s_x <- s_x * L_diag^{-T} in shared memory / warp registers.
        if comptime!(use_plane) {
            let ra = warp;
            let rb = warp + 8;
            let mut xa = if ra < nr && lane < jb {
                s_x[ra * SMALL_SMEM_STRIDE + lane]
            } else {
                F::new(0.0_f32)
            };
            let mut xb = if rb < nr && lane < jb {
                s_x[rb * SMALL_SMEM_STRIDE + lane]
            } else {
                F::new(0.0_f32)
            };

            let mut kk = 0usize;
            while kk < jb {
                if lane == kk {
                    let inv_d = s_l[kk * SMALL_SMEM_STRIDE + kk];
                    xa *= inv_d;
                    xb *= inv_d;
                }
                let xka = plane_shuffle(xa, kk as u32);
                let xkb = plane_shuffle(xb, kk as u32);
                if lane > kk && lane < jb {
                    let neg_l = -s_l[kk * SMALL_SMEM_STRIDE + lane];
                    xa = fma(neg_l, xka, xa);
                    xb = fma(neg_l, xkb, xb);
                }
                kk += 1;
            }

            if lane < jb {
                if ra < nr {
                    s_x[ra * SMALL_SMEM_STRIDE + lane] = xa;
                }
                if rb < nr {
                    s_x[rb * SMALL_SMEM_STRIDE + lane] = xb;
                }
            }
        } else if tid < nr {
            let rb_s = tid * SMALL_SMEM_STRIDE;
            let mut col = 0usize;
            while col < jb {
                let mut sum = s_x[rb_s + col];
                let mut jj = 0usize;
                while jj < col {
                    sum = fma(-s_x[rb_s + jj], s_l[jj * SMALL_SMEM_STRIDE + col], sum);
                    jj += 1;
                }
                s_x[rb_s + col] = sum * s_l[col * SMALL_SMEM_STRIDE + col];
                col += 1;
            }
        }
        sync_cube();

        // 4. Write solved panel strip back to global memory and publish for subsequent panels.
        if tx < nr {
            if ty < jb {
                l_values[row_base + tx + (j0 + ty) * nrows] = s_x[tx * SMALL_SMEM_STRIDE + ty];
            }
            if ty + 16 < jb {
                l_values[row_base + tx + (j0 + ty + 16) * nrows] =
                    s_x[tx * SMALL_SMEM_STRIDE + ty + 16];
            }
        }
        if j0 + SMALL_SNODE_COLS < ncols {
            if comptime!(need_storage_sync) {
                sync_storage();
            }
            sync_cube();
        }

        j0 += SMALL_SNODE_COLS;
    }
}

/// Batched lower-triangular `32x32` tiled SYRK (`C_s <- C_s - L_21 * L_21^T`) covering all
/// supernodes with `0 < m_off <= BATCHED_SYRK_MAX_MOFF` at a tree level in one launch.
///
/// Each entry in `tiles` is `[s, bi, bj]` (`bj <= bi`). Diagonal tiles (`bi == bj`) stage only
/// one `32x16` strip of `L_21`; off-diagonal tiles stage two strips (`<= 8.4 KB` SMEM in `f64`).
#[cube(launch_unchecked)]
fn batched_snode_syrk_tiled_kernel<F: Float>(
    l_values: &[F],
    cb: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }

    let s = tiles[bidx * 3] as usize;
    let bi_raw = tiles[bidx * 3 + 1];
    let overwrite_cb = (bi_raw & 0x8000_0000u32) != 0u32;
    let bi = (bi_raw & 0x7fff_ffffu32) as usize;
    let bj = tiles[bidx * 3 + 2] as usize;

    let base = s * 8;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let cb_off = snode_meta[base + 4] as usize;
    let m_off = nrows - ncols;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let row_base = bi * SMALL_SNODE_COLS;
    let col_base = bj * SMALL_SNODE_COLS;

    // Two 32x16 padded strips (1056 elements <= 8.4 KB in f64, 4.2 KB in f32).
    let mut s_l = Shared::<[F]>::new_slice(2 * SYRK_HALF_SMEM);

    let mut b_smem_off = 0usize;
    if bi != bj {
        b_smem_off = SYRK_HALF_SMEM;
    }

    let mut c00 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);

    let load_r = tid & 31;
    let load_k0 = tid >> 5usize; // 0..8
    let load_k1 = load_k0 + 8; // 8..16

    let mut k0 = 0usize;
    while k0 < ncols {
        let g_r = row_base + load_r;
        let g_k0 = k0 + load_k0;
        s_l[load_k0 * SMALL_SMEM_STRIDE + load_r] = if g_r < m_off && g_k0 < ncols {
            l_values[val_off + (ncols + g_r) + g_k0 * nrows]
        } else {
            F::new(0.0_f32)
        };
        let g_k1 = k0 + load_k1;
        s_l[load_k1 * SMALL_SMEM_STRIDE + load_r] = if g_r < m_off && g_k1 < ncols {
            l_values[val_off + (ncols + g_r) + g_k1 * nrows]
        } else {
            F::new(0.0_f32)
        };

        if bi != bj {
            let g_c = col_base + load_r;
            s_l[SYRK_HALF_SMEM + load_k0 * SMALL_SMEM_STRIDE + load_r] =
                if g_c < m_off && g_k0 < ncols {
                    l_values[val_off + (ncols + g_c) + g_k0 * nrows]
                } else {
                    F::new(0.0_f32)
                };
            s_l[SYRK_HALF_SMEM + load_k1 * SMALL_SMEM_STRIDE + load_r] =
                if g_c < m_off && g_k1 < ncols {
                    l_values[val_off + (ncols + g_c) + g_k1 * nrows]
                } else {
                    F::new(0.0_f32)
                };
        }
        sync_cube();

        let rem = ncols - k0;
        if rem >= 16 {
            #[unroll]
            for kk in 0..16usize {
                let a_col = kk * SMALL_SMEM_STRIDE;
                let b_col = b_smem_off + kk * SMALL_SMEM_STRIDE;
                let a0 = s_l[a_col + tx];
                let a1 = s_l[a_col + tx + 16];
                let b0 = s_l[b_col + ty];
                let b1 = s_l[b_col + ty + 16];
                c00 = fma(a0, b0, c00);
                c10 = fma(a1, b0, c10);
                c01 = fma(a0, b1, c01);
                c11 = fma(a1, b1, c11);
            }
        } else {
            let mut kk = 0usize;
            while kk < rem {
                let a_col = kk * SMALL_SMEM_STRIDE;
                let b_col = b_smem_off + kk * SMALL_SMEM_STRIDE;
                let a0 = s_l[a_col + tx];
                let a1 = s_l[a_col + tx + 16];
                let b0 = s_l[b_col + ty];
                let b1 = s_l[b_col + ty + 16];
                c00 = fma(a0, b0, c00);
                c10 = fma(a1, b0, c10);
                c01 = fma(a0, b1, c01);
                c11 = fma(a1, b1, c11);
                kk += 1;
            }
        }
        if k0 + 16 < ncols {
            sync_cube();
        }

        k0 += 16;
    }

    let r_a = row_base + tx;
    let r_b = r_a + 16;
    let c_a = col_base + ty;
    let c_b = c_a + 16;
    if overwrite_cb {
        if r_a < m_off && c_a <= r_a {
            cb[cb_off + r_a + c_a * m_off] = -c00;
        }
        if r_b < m_off && c_a <= r_b {
            cb[cb_off + r_b + c_a * m_off] = -c10;
        }
        if r_a < m_off && c_b <= r_a {
            cb[cb_off + r_a + c_b * m_off] = -c01;
        }
        if r_b < m_off && c_b <= r_b {
            cb[cb_off + r_b + c_b * m_off] = -c11;
        }
    } else {
        if r_a < m_off && c_a <= r_a {
            cb[cb_off + r_a + c_a * m_off] -= c00;
        }
        if r_b < m_off && c_a <= r_b {
            cb[cb_off + r_b + c_a * m_off] -= c10;
        }
        if r_a < m_off && c_b <= r_a {
            cb[cb_off + r_a + c_b * m_off] -= c01;
        }
        if r_b < m_off && c_b <= r_b {
            cb[cb_off + r_b + c_b * m_off] -= c11;
        }
    }
}

/// Batched 32-row tiled right-looking triangular solve (`L_21 <- L_21 * L_11^{-T}`) for supernodes
/// with `m_off >= 64`. Doubles global `L_11` reuse and GEMM arithmetic intensity (`2x2` per thread)
/// over the 16-row kernel (`8.4 KB` SMEM in `f32`, `16.9 KB` in `f64`, runtime-gated for `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::collapsible_if)]
fn batched_snode_trsm_right_32_kernel<F: Float>(
    l_values: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[bidx * 2] as usize;
    let r0 = tiles[bidx * 2 + 1] as usize;

    let base = s * 8;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let m_off = nrows - ncols;
    let rem_r = m_off - r0;
    let mut nr = rem_r;
    if nr > SMALL_SNODE_COLS {
        nr = SMALL_SNODE_COLS;
    }
    let row_base = val_off + ncols + r0;

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * SMALL_SNODE_COLS + lane;
    let tx = tid & 15;
    let ty = tid >> 4;
    let zero = F::new(0.0_f32);

    // s_l: 32x33 (L[j0..j0+jb, k0..k0+32] during trailing GEMM, L_diag during TRSM).
    // s_x: 32x33 (X[r0..r0+nr, k0..k0+32] during trailing GEMM, active strip during TRSM).
    let mut s_l = Shared::<[F]>::new_slice(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_x = Shared::<[F]>::new_slice(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);

    let mut j0 = 0usize;
    while j0 < ncols {
        let rem_c = ncols - j0;
        let mut jb = rem_c;
        if jb > SMALL_SNODE_COLS {
            jb = SMALL_SNODE_COLS;
        }

        let mut acc00 = if tx < nr && ty < jb {
            l_values[row_base + tx + (j0 + ty) * nrows]
        } else {
            zero
        };
        let mut acc10 = if tx + 16 < nr && ty < jb {
            l_values[row_base + (tx + 16) + (j0 + ty) * nrows]
        } else {
            zero
        };
        let mut acc01 = if tx < nr && ty + 16 < jb {
            l_values[row_base + tx + (j0 + ty + 16) * nrows]
        } else {
            zero
        };
        let mut acc11 = if tx + 16 < nr && ty + 16 < jb {
            l_values[row_base + (tx + 16) + (j0 + ty + 16) * nrows]
        } else {
            zero
        };

        // 1. Trailing update: X[:, j0..j0+jb] -= X[:, 0..j0] * L[j0..j0+jb, 0..j0]^T with bk=32
        // across s_l and s_x (halves barriers relative to bk=16 with zero extra SMEM).
        let mut k0 = 0usize;
        while k0 < j0 {
            let g_j = j0 + lane;
            let mut kc = warp;
            while kc < SMALL_SNODE_COLS {
                let g_k = k0 + kc;
                s_l[kc * SMALL_SMEM_STRIDE + lane] = if lane < jb {
                    l_values[val_off + g_j + g_k * nrows]
                } else {
                    zero
                };
                s_x[kc * SMALL_SMEM_STRIDE + lane] = if lane < nr {
                    l_values[row_base + lane + g_k * nrows]
                } else {
                    zero
                };
                kc += 8;
            }
            sync_cube();

            #[unroll]
            for kk in 0..32usize {
                let off = kk * SMALL_SMEM_STRIDE;
                let neg_x0 = -s_x[off + tx];
                let neg_x1 = -s_x[off + tx + 16];
                let l0 = s_l[off + ty];
                let l1 = s_l[off + ty + 16];
                acc00 = fma(neg_x0, l0, acc00);
                acc10 = fma(neg_x1, l0, acc10);
                acc01 = fma(neg_x0, l1, acc01);
                acc11 = fma(neg_x1, l1, acc11);
            }
            sync_cube();

            k0 += SMALL_SNODE_COLS;
        }

        if tx < nr {
            if ty < jb {
                s_x[tx * SMALL_SMEM_STRIDE + ty] = acc00;
            }
            if ty + 16 < jb {
                s_x[tx * SMALL_SMEM_STRIDE + ty + 16] = acc01;
            }
        }
        if tx + 16 < nr {
            if ty < jb {
                s_x[(tx + 16) * SMALL_SMEM_STRIDE + ty] = acc10;
            }
            if ty + 16 < jb {
                s_x[(tx + 16) * SMALL_SMEM_STRIDE + ty + 16] = acc11;
            }
        }

        // 2. Load diagonal block L[j0..j0+jb, j0..j0+jb] into s_l with pre-inverted diagonal.
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane >= c {
                    let val = l_values[val_off + (j0 + lane) + (j0 + c) * nrows];
                    if lane == c {
                        s_l[c * SMALL_SMEM_STRIDE + c] = F::new(1.0_f32) / val;
                    } else {
                        s_l[c * SMALL_SMEM_STRIDE + lane] = val;
                    }
                }
                c += 8;
            }
        }
        sync_cube();

        // 3. Solve s_x <- s_x * L_diag^{-T} in shared memory / warp registers (4 rows/warp).
        if comptime!(use_plane) {
            let inv_self = if lane < jb {
                s_l[lane * SMALL_SMEM_STRIDE + lane]
            } else {
                zero
            };
            let rw0 = warp;
            let rw1 = warp + 8;
            let rw2 = warp + 16;
            let rw3 = warp + 24;
            let mut x0 = if rw0 < nr && lane < jb {
                s_x[rw0 * SMALL_SMEM_STRIDE + lane]
            } else {
                zero
            };
            let mut x1 = if rw1 < nr && lane < jb {
                s_x[rw1 * SMALL_SMEM_STRIDE + lane]
            } else {
                zero
            };
            let mut x2 = if rw2 < nr && lane < jb {
                s_x[rw2 * SMALL_SMEM_STRIDE + lane]
            } else {
                zero
            };
            let mut x3 = if rw3 < nr && lane < jb {
                s_x[rw3 * SMALL_SMEM_STRIDE + lane]
            } else {
                zero
            };

            let mut kk = 0usize;
            while kk < jb {
                if lane == kk {
                    x0 *= inv_self;
                    x1 *= inv_self;
                    x2 *= inv_self;
                    x3 *= inv_self;
                }
                let k_u32 = kk as u32;
                let xk0 = plane_shuffle(x0, k_u32);
                let xk1 = plane_shuffle(x1, k_u32);
                let xk2 = plane_shuffle(x2, k_u32);
                let xk3 = plane_shuffle(x3, k_u32);
                if lane > kk && lane < jb {
                    let neg_l = -s_l[kk * SMALL_SMEM_STRIDE + lane];
                    x0 = fma(neg_l, xk0, x0);
                    x1 = fma(neg_l, xk1, x1);
                    x2 = fma(neg_l, xk2, x2);
                    x3 = fma(neg_l, xk3, x3);
                }
                kk += 1;
            }

            if lane < jb {
                if rw0 < nr {
                    s_x[rw0 * SMALL_SMEM_STRIDE + lane] = x0;
                }
                if rw1 < nr {
                    s_x[rw1 * SMALL_SMEM_STRIDE + lane] = x1;
                }
                if rw2 < nr {
                    s_x[rw2 * SMALL_SMEM_STRIDE + lane] = x2;
                }
                if rw3 < nr {
                    s_x[rw3 * SMALL_SMEM_STRIDE + lane] = x3;
                }
            }
        } else if tid < nr {
            let rb_s = tid * SMALL_SMEM_STRIDE;
            let mut col = 0usize;
            while col < jb {
                let mut sum = s_x[rb_s + col];
                let mut jj = 0usize;
                while jj < col {
                    sum = fma(-s_x[rb_s + jj], s_l[jj * SMALL_SMEM_STRIDE + col], sum);
                    jj += 1;
                }
                s_x[rb_s + col] = sum * s_l[col * SMALL_SMEM_STRIDE + col];
                col += 1;
            }
        }
        sync_cube();

        // 4. Coalesced 32-lane writeback of solved 32-row panel strip and publish.
        if lane < nr {
            let mut c = warp;
            while c < jb {
                l_values[row_base + lane + (j0 + c) * nrows] = s_x[lane * SMALL_SMEM_STRIDE + c];
                c += 8;
            }
        }
        if j0 + SMALL_SNODE_COLS < ncols {
            if comptime!(need_storage_sync) {
                sync_storage();
            }
            sync_cube();
        }

        j0 += SMALL_SNODE_COLS;
    }
}

/// Batched lower-triangular `64x64` tiled SYRK (`C_s <- C_s - L_21 * L_21^T`) with a `4x4`
/// register tile per thread (`2.0` FMAs per SMEM load, `8.3 KB` SMEM in `f32` / `16.6 KB` in
/// `f64`, runtime-gated on `max_shared_memory_size >= 20 KB` for `f64`).
#[cube(launch_unchecked)]
fn batched_snode_syrk_64_kernel<F: Float>(
    l_values: &[F],
    cb: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }

    let s = tiles[bidx * 3] as usize;
    let bi_raw = tiles[bidx * 3 + 1];
    let overwrite_cb = (bi_raw & 0x8000_0000u32) != 0u32;
    let bi = (bi_raw & 0x7fff_ffffu32) as usize;
    let bj = tiles[bidx * 3 + 2] as usize;

    let base = s * 8;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let cb_off = snode_meta[base + 4] as usize;
    let m_off = nrows - ncols;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let row_base = bi * SYRK64_TILE;
    let col_base = bj * SYRK64_TILE;

    let mut s_l = Shared::<[F]>::new_slice(2 * SYRK64_HALF_SMEM);

    let mut b_smem_off = 0usize;
    if bi != bj {
        b_smem_off = SYRK64_HALF_SMEM;
    }

    let zero = F::new(0.0_f32);
    let mut c00 = zero;
    let mut c10 = zero;
    let mut c20 = zero;
    let mut c30 = zero;
    let mut c01 = zero;
    let mut c11 = zero;
    let mut c21 = zero;
    let mut c31 = zero;
    let mut c02 = zero;
    let mut c12 = zero;
    let mut c22 = zero;
    let mut c32 = zero;
    let mut c03 = zero;
    let mut c13 = zero;
    let mut c23 = zero;
    let mut c33 = zero;

    let load_r0 = tid & 31;
    let load_r1 = load_r0 + 32;
    let load_k0 = tid >> 5usize; // 0..8
    let load_k1 = load_k0 + 8; // 8..16

    let mut k0 = 0usize;
    while k0 < ncols {
        let g_r0 = row_base + load_r0;
        let g_r1 = row_base + load_r1;
        let g_k0 = k0 + load_k0;
        let g_k1 = k0 + load_k1;
        s_l[load_k0 * SYRK64_STRIDE + load_r0] = if g_r0 < m_off && g_k0 < ncols {
            l_values[val_off + (ncols + g_r0) + g_k0 * nrows]
        } else {
            zero
        };
        s_l[load_k0 * SYRK64_STRIDE + load_r1] = if g_r1 < m_off && g_k0 < ncols {
            l_values[val_off + (ncols + g_r1) + g_k0 * nrows]
        } else {
            zero
        };
        s_l[load_k1 * SYRK64_STRIDE + load_r0] = if g_r0 < m_off && g_k1 < ncols {
            l_values[val_off + (ncols + g_r0) + g_k1 * nrows]
        } else {
            zero
        };
        s_l[load_k1 * SYRK64_STRIDE + load_r1] = if g_r1 < m_off && g_k1 < ncols {
            l_values[val_off + (ncols + g_r1) + g_k1 * nrows]
        } else {
            zero
        };

        if bi != bj {
            let g_c0 = col_base + load_r0;
            let g_c1 = col_base + load_r1;
            s_l[SYRK64_HALF_SMEM + load_k0 * SYRK64_STRIDE + load_r0] =
                if g_c0 < m_off && g_k0 < ncols {
                    l_values[val_off + (ncols + g_c0) + g_k0 * nrows]
                } else {
                    zero
                };
            s_l[SYRK64_HALF_SMEM + load_k0 * SYRK64_STRIDE + load_r1] =
                if g_c1 < m_off && g_k0 < ncols {
                    l_values[val_off + (ncols + g_c1) + g_k0 * nrows]
                } else {
                    zero
                };
            s_l[SYRK64_HALF_SMEM + load_k1 * SYRK64_STRIDE + load_r0] =
                if g_c0 < m_off && g_k1 < ncols {
                    l_values[val_off + (ncols + g_c0) + g_k1 * nrows]
                } else {
                    zero
                };
            s_l[SYRK64_HALF_SMEM + load_k1 * SYRK64_STRIDE + load_r1] =
                if g_c1 < m_off && g_k1 < ncols {
                    l_values[val_off + (ncols + g_c1) + g_k1 * nrows]
                } else {
                    zero
                };
        }
        sync_cube();

        let rem = ncols - k0;
        if rem >= 16 {
            #[unroll]
            for kk in 0..16usize {
                let a_col = kk * SYRK64_STRIDE;
                let b_col = b_smem_off + kk * SYRK64_STRIDE;
                let a0 = s_l[a_col + tx];
                let a1 = s_l[a_col + tx + 16];
                let a2 = s_l[a_col + tx + 32];
                let a3 = s_l[a_col + tx + 48];
                let b0 = s_l[b_col + ty];
                let b1 = s_l[b_col + ty + 16];
                let b2 = s_l[b_col + ty + 32];
                let b3 = s_l[b_col + ty + 48];
                c00 = fma(a0, b0, c00);
                c10 = fma(a1, b0, c10);
                c20 = fma(a2, b0, c20);
                c30 = fma(a3, b0, c30);
                c01 = fma(a0, b1, c01);
                c11 = fma(a1, b1, c11);
                c21 = fma(a2, b1, c21);
                c31 = fma(a3, b1, c31);
                c02 = fma(a0, b2, c02);
                c12 = fma(a1, b2, c12);
                c22 = fma(a2, b2, c22);
                c32 = fma(a3, b2, c32);
                c03 = fma(a0, b3, c03);
                c13 = fma(a1, b3, c13);
                c23 = fma(a2, b3, c23);
                c33 = fma(a3, b3, c33);
            }
        } else {
            let mut kk = 0usize;
            while kk < rem {
                let a_col = kk * SYRK64_STRIDE;
                let b_col = b_smem_off + kk * SYRK64_STRIDE;
                let a0 = s_l[a_col + tx];
                let a1 = s_l[a_col + tx + 16];
                let a2 = s_l[a_col + tx + 32];
                let a3 = s_l[a_col + tx + 48];
                let b0 = s_l[b_col + ty];
                let b1 = s_l[b_col + ty + 16];
                let b2 = s_l[b_col + ty + 32];
                let b3 = s_l[b_col + ty + 48];
                c00 = fma(a0, b0, c00);
                c10 = fma(a1, b0, c10);
                c20 = fma(a2, b0, c20);
                c30 = fma(a3, b0, c30);
                c01 = fma(a0, b1, c01);
                c11 = fma(a1, b1, c11);
                c21 = fma(a2, b1, c21);
                c31 = fma(a3, b1, c31);
                c02 = fma(a0, b2, c02);
                c12 = fma(a1, b2, c12);
                c22 = fma(a2, b2, c22);
                c32 = fma(a3, b2, c32);
                c03 = fma(a0, b3, c03);
                c13 = fma(a1, b3, c13);
                c23 = fma(a2, b3, c23);
                c33 = fma(a3, b3, c33);
                kk += 1;
            }
        }
        if k0 + 16 < ncols {
            sync_cube();
        }

        k0 += 16;
    }

    let r0 = row_base + tx;
    let r1 = r0 + 16;
    let r2 = r0 + 32;
    let r3 = r0 + 48;
    let c0 = col_base + ty;
    let c1 = c0 + 16;
    let c2 = c0 + 32;
    let c3 = c0 + 48;

    if overwrite_cb {
        if r0 < m_off {
            if c0 <= r0 {
                cb[cb_off + r0 + c0 * m_off] = -c00;
            }
            if c1 <= r0 {
                cb[cb_off + r0 + c1 * m_off] = -c01;
            }
            if c2 <= r0 {
                cb[cb_off + r0 + c2 * m_off] = -c02;
            }
            if c3 <= r0 {
                cb[cb_off + r0 + c3 * m_off] = -c03;
            }
        }
        if r1 < m_off {
            if c0 <= r1 {
                cb[cb_off + r1 + c0 * m_off] = -c10;
            }
            if c1 <= r1 {
                cb[cb_off + r1 + c1 * m_off] = -c11;
            }
            if c2 <= r1 {
                cb[cb_off + r1 + c2 * m_off] = -c12;
            }
            if c3 <= r1 {
                cb[cb_off + r1 + c3 * m_off] = -c13;
            }
        }
        if r2 < m_off {
            if c0 <= r2 {
                cb[cb_off + r2 + c0 * m_off] = -c20;
            }
            if c1 <= r2 {
                cb[cb_off + r2 + c1 * m_off] = -c21;
            }
            if c2 <= r2 {
                cb[cb_off + r2 + c2 * m_off] = -c22;
            }
            if c3 <= r2 {
                cb[cb_off + r2 + c3 * m_off] = -c23;
            }
        }
        if r3 < m_off {
            if c0 <= r3 {
                cb[cb_off + r3 + c0 * m_off] = -c30;
            }
            if c1 <= r3 {
                cb[cb_off + r3 + c1 * m_off] = -c31;
            }
            if c2 <= r3 {
                cb[cb_off + r3 + c2 * m_off] = -c32;
            }
            if c3 <= r3 {
                cb[cb_off + r3 + c3 * m_off] = -c33;
            }
        }
    } else {
        if r0 < m_off {
            if c0 <= r0 {
                cb[cb_off + r0 + c0 * m_off] -= c00;
            }
            if c1 <= r0 {
                cb[cb_off + r0 + c1 * m_off] -= c01;
            }
            if c2 <= r0 {
                cb[cb_off + r0 + c2 * m_off] -= c02;
            }
            if c3 <= r0 {
                cb[cb_off + r0 + c3 * m_off] -= c03;
            }
        }
        if r1 < m_off {
            if c0 <= r1 {
                cb[cb_off + r1 + c0 * m_off] -= c10;
            }
            if c1 <= r1 {
                cb[cb_off + r1 + c1 * m_off] -= c11;
            }
            if c2 <= r1 {
                cb[cb_off + r1 + c2 * m_off] -= c12;
            }
            if c3 <= r1 {
                cb[cb_off + r1 + c3 * m_off] -= c13;
            }
        }
        if r2 < m_off {
            if c0 <= r2 {
                cb[cb_off + r2 + c0 * m_off] -= c20;
            }
            if c1 <= r2 {
                cb[cb_off + r2 + c1 * m_off] -= c21;
            }
            if c2 <= r2 {
                cb[cb_off + r2 + c2 * m_off] -= c22;
            }
            if c3 <= r2 {
                cb[cb_off + r2 + c3 * m_off] -= c23;
            }
        }
        if r3 < m_off {
            if c0 <= r3 {
                cb[cb_off + r3 + c0 * m_off] -= c30;
            }
            if c1 <= r3 {
                cb[cb_off + r3 + c1 * m_off] -= c31;
            }
            if c2 <= r3 {
                cb[cb_off + r3 + c2 * m_off] -= c32;
            }
            if c3 <= r3 {
                cb[cb_off + r3 + c3 * m_off] -= c33;
            }
        }
    }
}

/// Permute a column-major matrix (or single vector when `nrhs == 1`):
/// `dst[i + col * ld_dst] = src[perm[i] + col * ld_src]`.
#[cube(launch_unchecked)]
fn permute_mat_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    perm: &[u32],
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
    z: &[F],
    tmp: &mut [F],
    snode_rows: &[u32],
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
    l_values: &[F],
    y: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    ld_y: u32,
    ld_work: u32,
    #[comptime] use_plane: bool,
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
    let mut s_y = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);

    if comptime!(use_plane) {
        let mut yi = if tid < ncols {
            y[y_base + col_start + tid]
        } else {
            F::new(0.0_f32)
        };
        let inv_d = if tid < ncols {
            F::new(1.0_f32) / l_values[val_off + tid + tid * nrows]
        } else {
            F::new(0.0_f32)
        };
        let mut k = 0usize;
        while k < ncols {
            if tid == k {
                yi *= inv_d;
            }
            let yk = plane_shuffle(yi, k as u32);
            if tid > k && tid < ncols {
                yi -= l_values[val_off + tid + k * nrows] * yk;
            }
            k += 1;
        }
        if tid < ncols {
            s_y[tid] = yi;
            y[y_base + col_start + tid] = yi;
        }
        sync_cube();
    } else {
        if tid < ncols {
            s_y[tid] = y[y_base + col_start + tid];
        }
        sync_cube();

        let mut k = 0usize;
        while k < ncols {
            if tid == 0 {
                let d_raw = val_off + k + k * nrows;
                let d_idx = if d_raw < l_values.len() {
                    d_raw
                } else {
                    0usize
                };
                s_y[k] = s_y[k] / l_values[d_idx];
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
    }

    let mut i = tid;
    while i < m_off {
        let mut sum = F::new(0.0_f32);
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
    y: &mut [F],
    fwd_work: &[F],
    target_rows: &[u32],
    row_ptr: &[u32],
    src_indices: &[u32],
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

    let mut acc = F::new(0.0_f32);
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
#[allow(clippy::too_many_arguments)]
fn batched_bwd_snode_kernel<F: Float>(
    l_values: &[F],
    z: &mut [F],
    snode_meta: &[u32],
    snode_rows: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    ld_z: u32,
    #[comptime] use_plane: bool,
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

    if comptime!(use_plane) {
        let mut zi = if tid < ncols {
            z[z_base + col_start + tid]
        } else {
            F::new(0.0_f32)
        };
        let col_base = val_off + tid * nrows;

        // 1. z_1 -= L_21^T * z[U_s].
        // - For m_off <= 32 (95%+ of small supernodes: L0..L2): zero-SMEM, zero-plane_sum
        //   column-owner plane_shuffle sweep (<= 32 iterations, tiny register footprint).
        // - For m_off > 32: gather 128-row tiles into s_zu once and stream 4 columns at a time
        //   with 100% coalesced L_21 loads and a single plane_sum per column per tile.
        let mut s_zu_p = Shared::<[F]>::new_slice(SOLVE_SMALL_MAX_MOFF);
        if m_off > 0 {
            let zero = F::new(0.0_f32);
            if m_off <= 32 {
                let col_off = col_base + ncols;
                let mut acc0 = zero;
                let mut acc1 = zero;
                let zr = if tid < m_off {
                    z[z_base + (snode_rows[row_off + ncols + tid] as usize)]
                } else {
                    zero
                };
                if m_off == 32 {
                    let mut j = 0usize;
                    while j < 32 {
                        let z0 = plane_shuffle(zr, j as u32);
                        let z1 = plane_shuffle(zr, (j + 1) as u32);
                        let z2 = plane_shuffle(zr, (j + 2) as u32);
                        let z3 = plane_shuffle(zr, (j + 3) as u32);
                        if tid < ncols {
                            let p = col_off + j;
                            acc0 += l_values[p] * z0;
                            acc1 += l_values[p + 1] * z1;
                            acc0 += l_values[p + 2] * z2;
                            acc1 += l_values[p + 3] * z3;
                        }
                        j += 4;
                    }
                } else {
                    let mut j = 0usize;
                    while j + 1 < m_off {
                        let z0 = plane_shuffle(zr, j as u32);
                        let z1 = plane_shuffle(zr, (j + 1) as u32);
                        if tid < ncols {
                            let p = col_off + j;
                            acc0 += l_values[p] * z0;
                            acc1 += l_values[p + 1] * z1;
                        }
                        j += 2;
                    }
                    if j < m_off {
                        let z0 = plane_shuffle(zr, j as u32);
                        if tid < ncols {
                            acc0 += l_values[col_off + j] * z0;
                        }
                    }
                }
                if tid < ncols {
                    zi -= acc0 + acc1;
                }
            } else {
                let mut i0 = 0usize;
                while i0 < m_off {
                    let rem = m_off - i0;
                    let mut chunk = rem;
                    if chunk > SOLVE_SMALL_MAX_MOFF {
                        chunk = SOLVE_SMALL_MAX_MOFF;
                    }
                    let mut g = tid;
                    while g < chunk {
                        s_zu_p[g] = z[z_base + (snode_rows[row_off + ncols + i0 + g] as usize)];
                        g += 32;
                    }
                    sync_cube();

                    let mut col = 0usize;
                    while col + 4 <= ncols {
                        let b0 = val_off + ncols + i0 + col * nrows;
                        let b1 = b0 + nrows;
                        let b2 = b1 + nrows;
                        let b3 = b2 + nrows;
                        let mut p0 = zero;
                        let mut p1 = zero;
                        let mut p2 = zero;
                        let mut p3 = zero;
                        let mut i = tid;
                        while i < chunk {
                            let zv = s_zu_p[i];
                            p0 += l_values[b0 + i] * zv;
                            p1 += l_values[b1 + i] * zv;
                            p2 += l_values[b2 + i] * zv;
                            p3 += l_values[b3 + i] * zv;
                            i += 32;
                        }
                        let d0 = plane_sum(p0);
                        let d1 = plane_sum(p1);
                        let d2 = plane_sum(p2);
                        let d3 = plane_sum(p3);
                        if tid == col {
                            zi -= d0;
                        }
                        if tid == col + 1 {
                            zi -= d1;
                        }
                        if tid == col + 2 {
                            zi -= d2;
                        }
                        if tid == col + 3 {
                            zi -= d3;
                        }
                        col += 4;
                    }
                    while col < ncols {
                        let b0 = val_off + ncols + i0 + col * nrows;
                        let mut p0 = zero;
                        let mut i = tid;
                        while i < chunk {
                            p0 += l_values[b0 + i] * s_zu_p[i];
                            i += 32;
                        }
                        let d0 = plane_sum(p0);
                        if tid == col {
                            zi -= d0;
                        }
                        col += 1;
                    }
                    sync_cube();
                    i0 += SOLVE_SMALL_MAX_MOFF;
                }
            }
        }

        // 2. Solve L_11^T * z_1 = z_1 in registers via single plane_shuffle broadcast per step
        // (exact dual of batched_fwd_snode_kernel, zero plane_sum reductions).
        let inv_d = if tid < ncols {
            F::new(1.0_f32) / l_values[col_base + tid]
        } else {
            F::new(0.0_f32)
        };
        let mut step = 0usize;
        while step < ncols {
            let k = if step < ncols {
                ncols - 1 - step
            } else {
                0usize
            };
            if tid == k {
                zi *= inv_d;
            }
            let zk = plane_shuffle(zi, k as u32);
            if tid < k {
                zi -= l_values[col_base + k] * zk;
            }
            step += 1;
        }

        if tid < ncols {
            z[z_base + col_start + tid] = zi;
        }
    } else {
        let mut s_z = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);
        let mut s_zu = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);

        let mut zi = if tid < ncols {
            z[z_base + col_start + tid]
        } else {
            F::new(0.0_f32)
        };
        let col_base = val_off + tid * nrows;

        // 1. z_1 -= L_21^T * z[U_s]: gather 32-row tiles into s_zu, each lane tid < ncols
        // accumulates its own column (2 barriers per 32 rows instead of 6 barriers per column).
        if m_off > 0 {
            let col_off = col_base + ncols;
            let mut acc = F::new(0.0_f32);
            let mut i0 = 0usize;
            while i0 < m_off {
                let rem = m_off - i0;
                let mut tile = rem;
                if tile > 32 {
                    tile = 32;
                }
                let gi = i0 + tid;
                if gi < m_off {
                    let r = snode_rows[row_off + ncols + gi] as usize;
                    s_zu[tid] = z[z_base + r];
                }
                sync_cube();
                if tid < ncols {
                    let mut j = 0usize;
                    while j < tile {
                        acc += l_values[col_off + i0 + j] * s_zu[j];
                        j += 1;
                    }
                }
                sync_cube();
                i0 += 32;
            }
            if tid < ncols {
                zi -= acc;
            }
        }

        if tid < ncols {
            s_z[tid] = zi;
        }
        sync_cube();

        // 2. Solve L_11^T * z_1 = s_z (2 barriers per step instead of 6).
        let mut step = 0usize;
        while step < ncols {
            let k_raw = ncols - 1 - step;
            let k = if step < ncols && k_raw < SMALL_SNODE_COLS {
                k_raw
            } else {
                0usize
            };
            if tid == k {
                s_z[k] = s_z[k] / l_values[col_base + k];
            }
            sync_cube();
            let zk = s_z[k];
            if tid < k {
                s_z[tid] -= l_values[col_base + k] * zk;
            }
            sync_cube();
            step += 1;
        }

        if tid < ncols {
            z[z_base + col_start + tid] = s_z[tid];
        }
    }
}

/// Level-batched diagonal triangular solve for medium/large supernodes (`32 < ncols <= 512`):
/// solves `L_11 * y_1 = y_1` (`!is_trans`) or `L_11^T * y_1 = y_1` (`is_trans`) in 1 CTA of 256
/// threads per supernode per RHS (`CUBE_POS_Z`).
///
/// Uses 32×32 mini-panels in padded shared memory (`sa[32 * 33]` + `sx[512]`, `<= 12.5 KB` in
/// `f64`), warp-0 `plane_shuffle` solves on plane backends (zero barriers inside each 32-col
/// panel), and a workgroup-uniform SMEM fallback on WebGPU/WGSL.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn batched_snode_trsv_kernel<F: Float>(
    l_values: &[F],
    y: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    ld_y: u32,
    #[comptime] is_trans: bool,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_base = rhs * (ld_y as usize);

    let s = snode_ids[bidx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;

    let mut sx = Shared::<[F]>::new_slice(SOLVE_TRSV_MAX_COLS);
    let mut sa = Shared::<[F]>::new_slice(SOLVE_TRSV_PANEL * SOLVE_TRSV_SMEM_STRIDE);
    let mut sred = Shared::<[F]>::new_slice(sred_len);

    let mut idx = tid;
    while idx < ncols {
        sx[idx] = y[y_base + col_start + idx];
        idx += 256;
    }
    sync_cube();

    if comptime!(!is_trans) {
        // Forward sweep: L_11 * x = b in 32-column panels (2 barriers per panel).
        let mut c0 = 0usize;
        while c0 < ncols {
            let rem = ncols - c0;
            let mut jb = rem;
            if jb > SOLVE_TRSV_PANEL {
                jb = SOLVE_TRSV_PANEL;
            }

            // Load only the lower triangle of the jb x jb diagonal block (c <= lane).
            if lane < jb {
                let mut c = warp;
                while c <= lane {
                    sa[c * SOLVE_TRSV_SMEM_STRIDE + lane] =
                        l_values[val_off + (c0 + lane) + (c0 + c) * nrows];
                    c += 8;
                }
            }
            sync_cube();

            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xi = if lane < jb {
                        sx[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let inv_d = if lane < jb {
                        F::new(1.0_f32) / sa[lane * SOLVE_TRSV_SMEM_STRIDE + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut k = 0usize;
                    while k < jb {
                        if lane == k {
                            xi *= inv_d;
                        }
                        let xk = plane_shuffle(xi, k as u32);
                        if lane > k && lane < jb {
                            xi -= sa[k * SOLVE_TRSV_SMEM_STRIDE + lane] * xk;
                        }
                        k += 1;
                    }
                    if lane < jb {
                        sx[c0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut k = 0usize;
                while k < jb {
                    if tid == k {
                        sx[c0 + k] = sx[c0 + k] / sa[k * SOLVE_TRSV_SMEM_STRIDE + k];
                    }
                    sync_cube();
                    let xk = sx[c0 + k];
                    if tid > k && tid < jb {
                        sx[c0 + tid] -= sa[k * SOLVE_TRSV_SMEM_STRIDE + tid] * xk;
                    }
                    sync_cube();
                    k += 1;
                }
            }

            // Update remaining rows sx[c0+jb..ncols] with 4 independent accumulators.
            // Next panel's `sa` load is disjoint from `sx`, so the next panel's post-load
            // `sync_cube()` synchronizes both `sx` and `sa` (no extra barrier here).
            let mut r = c0 + jb + tid;
            while r < ncols {
                let col_base = val_off + r + c0 * nrows;
                if jb == SOLVE_TRSV_PANEL {
                    let mut a0 = F::new(0.0_f32);
                    let mut a1 = F::new(0.0_f32);
                    let mut a2 = F::new(0.0_f32);
                    let mut a3 = F::new(0.0_f32);
                    #[unroll]
                    for j in 0..8usize {
                        let k = j * 4;
                        a0 += l_values[col_base + k * nrows] * sx[c0 + k];
                        a1 += l_values[col_base + (k + 1) * nrows] * sx[c0 + k + 1];
                        a2 += l_values[col_base + (k + 2) * nrows] * sx[c0 + k + 2];
                        a3 += l_values[col_base + (k + 3) * nrows] * sx[c0 + k + 3];
                    }
                    sx[r] -= (a0 + a1) + (a2 + a3);
                } else {
                    let mut acc = sx[r];
                    let mut k = 0usize;
                    while k < jb {
                        acc -= l_values[col_base + k * nrows] * sx[c0 + k];
                        k += 1;
                    }
                    sx[r] = acc;
                }
                r += 256;
            }

            c0 += jb;
        }
    } else {
        // Backward sweep: L_11^T * x = b in 32-column panels from bottom to top (2 barriers/panel).
        let num_panels = (ncols + SOLVE_TRSV_PANEL - 1) / SOLVE_TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = if p_step < num_panels {
                num_panels - 1 - p_step
            } else {
                0usize
            };
            let c0 = p * SOLVE_TRSV_PANEL;
            let rem = ncols - c0;
            let mut jb = rem;
            if jb > SOLVE_TRSV_PANEL {
                jb = SOLVE_TRSV_PANEL;
            }

            // 1. Subtract already-solved sx[c0+jb..ncols] into sx[c0..c0+jb].
            // Whenever tail_start < ncols, this panel is strictly above the bottom panel, so
            // jb == SOLVE_TRSV_PANEL == 32; each of the 8 warps processes 4 columns in 1 pass.
            let tail_start = c0 + jb;
            if tail_start < ncols {
                if comptime!(use_plane) {
                    let k0 = warp * 4;
                    let b0 = val_off + (c0 + k0) * nrows;
                    let b1 = b0 + nrows;
                    let b2 = b1 + nrows;
                    let b3 = b2 + nrows;
                    let mut acc0 = F::new(0.0_f32);
                    let mut acc1 = F::new(0.0_f32);
                    let mut acc2 = F::new(0.0_f32);
                    let mut acc3 = F::new(0.0_f32);
                    let mut r = tail_start + lane;
                    while r < ncols {
                        let xr = sx[r];
                        acc0 += l_values[b0 + r] * xr;
                        acc1 += l_values[b1 + r] * xr;
                        acc2 += l_values[b2 + r] * xr;
                        acc3 += l_values[b3 + r] * xr;
                        r += 32;
                    }
                    let d0 = plane_sum(acc0);
                    let d1 = plane_sum(acc1);
                    let d2 = plane_sum(acc2);
                    let d3 = plane_sum(acc3);
                    if lane == 0 {
                        sx[c0 + k0] -= d0;
                        sx[c0 + k0 + 1] -= d1;
                        sx[c0 + k0 + 2] -= d2;
                        sx[c0 + k0 + 3] -= d3;
                    }
                } else {
                    let mut step = 0usize;
                    while step < 4 {
                        let k = warp + step * 8;
                        let mut acc = F::new(0.0_f32);
                        if k < jb {
                            let col_base = val_off + (c0 + k) * nrows;
                            let mut r = tail_start + lane;
                            while r + 32 < ncols {
                                acc += l_values[col_base + r] * sx[r];
                                acc += l_values[col_base + r + 32] * sx[r + 32];
                                r += 64;
                            }
                            while r < ncols {
                                acc += l_values[col_base + r] * sx[r];
                                r += 32;
                            }
                        }
                        let wbase = warp * 32;
                        sred[wbase + lane] = acc;
                        sync_cube();
                        if lane < 16 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 16];
                        }
                        sync_cube();
                        if lane < 8 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 8];
                        }
                        sync_cube();
                        if lane < 4 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 4];
                        }
                        sync_cube();
                        if lane < 2 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 2];
                        }
                        sync_cube();
                        if k < jb && lane == 0 {
                            sx[c0 + k] -= sred[wbase] + sred[wbase + 1];
                        }
                        sync_cube();
                        step += 1;
                    }
                }
            }

            // 2. Load lower triangle L_11[c0+lane, c0+r] (r <= lane) into sa[lane * 33 + r].
            // Disjoint from Step 1's `sx` updates, so one `sync_cube()` syncs both `sx` and `sa`.
            if lane < jb {
                let mut r = warp;
                while r <= lane {
                    sa[lane * SOLVE_TRSV_SMEM_STRIDE + r] =
                        l_values[val_off + (c0 + lane) + (c0 + r) * nrows];
                    r += 8;
                }
            }
            sync_cube();

            // 3. Solve jb x jb upper-triangular L_11^T panel.
            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xi = if lane < jb {
                        sx[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let inv_d = if lane < jb {
                        F::new(1.0_f32) / sa[lane * SOLVE_TRSV_SMEM_STRIDE + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut step = 0usize;
                    while step < jb {
                        let k = if step < jb { jb - 1 - step } else { 0usize };
                        if lane == k {
                            xi *= inv_d;
                        }
                        let xk = plane_shuffle(xi, k as u32);
                        if lane < k {
                            xi -= sa[k * SOLVE_TRSV_SMEM_STRIDE + lane] * xk;
                        }
                        step += 1;
                    }
                    if lane < jb {
                        sx[c0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut step = 0usize;
                while step < jb {
                    let k_raw = jb - 1 - step;
                    let k = if step < jb && k_raw < SOLVE_TRSV_PANEL {
                        k_raw
                    } else {
                        0usize
                    };
                    let sx_idx = if c0 + k < SOLVE_TRSV_MAX_COLS {
                        c0 + k
                    } else {
                        0usize
                    };
                    if tid == k {
                        sx[sx_idx] = sx[sx_idx] / sa[k * SOLVE_TRSV_SMEM_STRIDE + k];
                    }
                    sync_cube();
                    let xk = sx[sx_idx];
                    if tid < k {
                        sx[c0 + tid] -= sa[k * SOLVE_TRSV_SMEM_STRIDE + tid] * xk;
                    }
                    sync_cube();
                    step += 1;
                }
            }

            p_step += 1;
        }
    }

    let mut out = tid;
    while out < ncols {
        y[y_base + col_start + out] = sx[out];
        out += 256;
    }
}

/// Level-batched forward off-diagonal GEMV (`fwd_work = L_21 * y_1`) across all large supernodes
/// in a tree level. Each 2D workgroup of `32 × 8 = 256` threads computes `32` coalesced rows
/// across `8` parallel K-slices with 2× accumulator unrolling and a single shared-memory reduction
/// barrier (`2.1 KB` SMEM in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_fwd_gemv_kernel<F: Float>(
    l_values: &[F],
    y: &[F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
    ld_work: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_base = rhs * (ld_y as usize);
    let w_base = rhs * (ld_work as usize);

    let s = tiles[bidx * 2] as usize;
    let r0 = tiles[bidx * 2 + 1] as usize;

    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let fwd_off = snode_meta[base + 7] as usize;
    let m_off = nrows - ncols;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let row = r0 + tx;
    let valid_row = row < m_off;

    let mut partials = Shared::<[F]>::new_slice(SOLVE_FWD_GEMV_KSLICES * SOLVE_FWD_GEMV_STRIDE);
    let mut acc0 = F::new(0.0_f32);
    let mut acc1 = F::new(0.0_f32);

    if valid_row {
        let mut col = ty;
        let mut a_idx = val_off + (ncols + row) + ty * nrows;
        let col_step = SOLVE_FWD_GEMV_KSLICES * nrows;
        let col_step2 = 2 * col_step;
        let y_off = y_base + col_start;
        while col + SOLVE_FWD_GEMV_KSLICES < ncols {
            acc0 += l_values[a_idx] * y[y_off + col];
            acc1 += l_values[a_idx + col_step] * y[y_off + col + SOLVE_FWD_GEMV_KSLICES];
            a_idx += col_step2;
            col += 2 * SOLVE_FWD_GEMV_KSLICES;
        }
        while col < ncols {
            acc0 += l_values[a_idx] * y[y_off + col];
            a_idx += col_step;
            col += SOLVE_FWD_GEMV_KSLICES;
        }
    }

    partials[ty * SOLVE_FWD_GEMV_STRIDE + tx] = acc0 + acc1;
    sync_cube();

    if ty == 0 && valid_row {
        let sum = partials[tx]
            + partials[SOLVE_FWD_GEMV_STRIDE + tx]
            + partials[2 * SOLVE_FWD_GEMV_STRIDE + tx]
            + partials[3 * SOLVE_FWD_GEMV_STRIDE + tx]
            + partials[4 * SOLVE_FWD_GEMV_STRIDE + tx]
            + partials[5 * SOLVE_FWD_GEMV_STRIDE + tx]
            + partials[6 * SOLVE_FWD_GEMV_STRIDE + tx]
            + partials[7 * SOLVE_FWD_GEMV_STRIDE + tx];
        fwd_work[w_base + fwd_off + row] = sum;
    }
}

/// Level-batched fused gather + backward off-diagonal GEMV^T (`z_1 -= L_21^T * z[U_s]`) across
/// all large supernodes in a tree level. Each CTA of 256 threads (`8` warps × `2` cols/warp =
/// `16` cols) cooperatively gathers `256`-element tiles of `z[U_s]` into shared memory (`16×`
/// reuse, zero intermediate buffer) and streams `L_21` with 100% coalesced reads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_bwd_gemv_kernel<F: Float>(
    l_values: &[F],
    z: &mut [F],
    snode_meta: &[u32],
    snode_rows: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_z: u32,
    #[comptime] use_plane: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let z_base = rhs * (ld_z as usize);

    let s = tiles[bidx * 2] as usize;
    let c0 = tiles[bidx * 2 + 1] as usize;

    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let row_off = snode_meta[base + 5] as usize;
    let m_off = nrows - ncols;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;

    let col0 = c0 + warp * 2;
    let col1 = col0 + 1;
    let col0_base = val_off + ncols + col0 * nrows;
    let col1_base = val_off + ncols + col1 * nrows;

    let mut s_zu = Shared::<[F]>::new_slice(256usize);
    let mut acc0 = F::new(0.0_f32);
    let mut acc1 = F::new(0.0_f32);

    let mut i0 = 0usize;
    while i0 < m_off {
        let gi = i0 + tid;
        if gi < m_off {
            let r = snode_rows[row_off + ncols + gi] as usize;
            s_zu[tid] = z[z_base + r];
        }
        sync_cube();

        let rem = m_off - i0;
        let mut chunk = rem;
        if chunk > 256 {
            chunk = 256;
        }

        if col1 < ncols {
            let mut r = lane;
            while r < chunk {
                let zv = s_zu[r];
                acc0 += l_values[col0_base + i0 + r] * zv;
                acc1 += l_values[col1_base + i0 + r] * zv;
                r += 32;
            }
        } else if col0 < ncols {
            let mut r = lane;
            while r < chunk {
                acc0 += l_values[col0_base + i0 + r] * s_zu[r];
                r += 32;
            }
        }
        sync_cube();

        i0 += 256;
    }

    if comptime!(use_plane) {
        let sum0 = plane_sum(acc0);
        let sum1 = plane_sum(acc1);
        if lane == 0 && col0 < ncols {
            z[z_base + col_start + col0] -= sum0;
        }
        if lane == 0 && col1 < ncols {
            z[z_base + col_start + col1] -= sum1;
        }
    } else {
        // Reuse s_zu[256] for WGSL-uniform warp reduction of acc0 then acc1.
        let wbase = warp * 32;
        s_zu[wbase + lane] = acc0;
        sync_cube();
        if lane < 16 {
            s_zu[wbase + lane] = s_zu[wbase + lane] + s_zu[wbase + lane + 16];
        }
        sync_cube();
        if lane < 8 {
            s_zu[wbase + lane] = s_zu[wbase + lane] + s_zu[wbase + lane + 8];
        }
        sync_cube();
        if lane < 4 {
            s_zu[wbase + lane] = s_zu[wbase + lane] + s_zu[wbase + lane + 4];
        }
        sync_cube();
        if lane < 2 {
            s_zu[wbase + lane] = s_zu[wbase + lane] + s_zu[wbase + lane + 2];
        }
        sync_cube();
        if lane == 0 && col0 < ncols {
            z[z_base + col_start + col0] -= s_zu[wbase] + s_zu[wbase + 1];
        }
        sync_cube();

        s_zu[wbase + lane] = acc1;
        sync_cube();
        if lane < 16 {
            s_zu[wbase + lane] = s_zu[wbase + lane] + s_zu[wbase + lane + 16];
        }
        sync_cube();
        if lane < 8 {
            s_zu[wbase + lane] = s_zu[wbase + lane] + s_zu[wbase + lane + 8];
        }
        sync_cube();
        if lane < 4 {
            s_zu[wbase + lane] = s_zu[wbase + lane] + s_zu[wbase + lane + 4];
        }
        sync_cube();
        if lane < 2 {
            s_zu[wbase + lane] = s_zu[wbase + lane] + s_zu[wbase + lane + 2];
        }
        sync_cube();
        if lane == 0 && col1 < ncols {
            z[z_base + col_start + col1] -= s_zu[wbase] + s_zu[wbase + 1];
        }
    }
}

/// Fused bottom-subtree multifrontal Cholesky factorization: processes an entire bottom subtree
/// (levels `0..K`) per warp (`32` threads) in a single GPU launch.
///
/// Each CTA sweeps its subtree in post-order:
/// 1. Zeroes the lower triangle of `CB_p` only when `cb_touched` is set.
/// 2. Extend-adds all internal children's contribution blocks from the CTA-private, L1-hot
///    `cb_scratch` buffer into `L_p` and `CB_p` (zero cross-CTA races, zero atomics).
/// 3. Factors `L_11` (`ncols <= 32`) in shared memory and solves `L_21 <- L_21 * L_11^{-T}`.
/// 4. Computes the lower-triangular Schur complement `CB_p` via 4-column register-blocked SYRK
///    (reusing `smem`, zero extra SMEM), writing internal nodes to `cb_scratch` and the subtree
///    root to its pairwise-disjoint slot in global `cb_workspace`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_subtree_factorize_kernel<F: Float>(
    l_values: &mut [F],
    cb_workspace: &mut [F],
    cb_scratch: &mut [F],
    status: &mut [i32],
    snode_meta: &[u32],
    child_rel_maps: &[u32],
    subtree_ranges: &[u32],
    subtree_nodes: &[u32],
    subtree_children: &[u32],
    num_subtrees: u32,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_subtrees as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut smem = Shared::<[F]>::new_slice(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_rel = Shared::<[u32]>::new_slice(SMALL_CB_MOFF);
    let mut s_flag = Shared::<[i32]>::new_slice(1usize);
    if tid == 0 {
        s_flag[0] = 0i32;
    }
    sync_cube();

    let node_start = subtree_ranges[bidx * 2] as usize;
    let node_end = subtree_ranges[bidx * 2 + 1] as usize;

    let mut node_idx = node_start;
    while node_idx < node_end {
        let nb_raw = node_idx * 4;
        let nb = if nb_raw + 3 < subtree_nodes.len() {
            nb_raw
        } else {
            0usize
        };
        let p = subtree_nodes[nb] as usize;
        let w1 = subtree_nodes[nb + 1];
        let w2 = subtree_nodes[nb + 2];
        let local_cb_off = subtree_nodes[nb + 3] as usize;
        let cb_touched = (w1 & 0x8000_0000u32) != 0u32;
        let c_start = (w1 & 0x7fff_ffffu32) as usize;
        let is_root = (w2 & 0x8000_0000u32) != 0u32;
        let c_end = (w2 & 0x7fff_ffffu32) as usize;

        let pbase_raw = p * 8;
        let pbase = if pbase_raw + 7 < snode_meta.len() {
            pbase_raw
        } else {
            0usize
        };
        let col_start = snode_meta[pbase] as usize;
        let ncols = snode_meta[pbase + 1] as usize;
        let nrows = snode_meta[pbase + 2] as usize;
        let val_off = snode_meta[pbase + 3] as usize;
        let cb_off_global = snode_meta[pbase + 4] as usize;
        let m_off = nrows - ncols;

        // 1. Zero CB_p when at least one child contributes to CB_p.
        if cb_touched && m_off > 0usize {
            let total = m_off * m_off;
            let mut idx = tid;
            if is_root {
                while idx < total {
                    cb_workspace[cb_off_global + idx] = zero;
                    idx += 32usize;
                }
            } else {
                while idx < total {
                    cb_scratch[local_cb_off + idx] = zero;
                    idx += 32usize;
                }
            }
            sync_storage();
        }

        // 2. Extend-add all children of `p` from private L1-hot `cb_scratch` into L_p and CB_p.
        if c_start < c_end {
            let mut e = c_start;
            while e < c_end {
                let e_raw = e * 2;
                let e_off = if e_raw + 1 < subtree_children.len() {
                    e_raw
                } else {
                    0usize
                };
                let c = subtree_children[e_off] as usize;
                let c_cb_off = subtree_children[e_off + 1] as usize;
                let cbase_raw = c * 8;
                let cbase = if cbase_raw + 7 < snode_meta.len() {
                    cbase_raw
                } else {
                    0usize
                };
                let c_ncols = snode_meta[cbase + 1] as usize;
                let c_nrows = snode_meta[cbase + 2] as usize;
                let c_rel_off = snode_meta[cbase + 6] as usize;
                let m_off_c = c_nrows - c_ncols;

                let mut ii = tid;
                while ii < m_off_c {
                    s_rel[ii] = child_rel_maps[c_rel_off + ii];
                    ii += 32usize;
                }
                sync_cube();

                if m_off_c <= 8usize {
                    let r = tid & 7usize;
                    let c_lane = tid >> 3usize;
                    let mut j0 = 0usize;
                    while j0 < m_off_c {
                        let j = j0 + c_lane;
                        if j < m_off_c && r < m_off_c && r >= j {
                            let pj = s_rel[j] as usize;
                            let pr = s_rel[r] as usize;
                            let v = cb_scratch[c_cb_off + j * m_off_c + r];
                            if pj < ncols {
                                l_values[val_off + pj * nrows + pr] += v;
                            } else {
                                let idx = (pj - ncols) * m_off + (pr - ncols);
                                if is_root {
                                    cb_workspace[cb_off_global + idx] += v;
                                } else {
                                    cb_scratch[local_cb_off + idx] += v;
                                }
                            }
                        }
                        j0 += 4usize;
                    }
                } else if m_off_c <= 16usize {
                    let r = tid & 15usize;
                    let c_lane = tid >> 4usize;
                    let mut j0 = 0usize;
                    while j0 < m_off_c {
                        let j = j0 + c_lane;
                        if j < m_off_c && r < m_off_c && r >= j {
                            let pj = s_rel[j] as usize;
                            let pr = s_rel[r] as usize;
                            let v = cb_scratch[c_cb_off + j * m_off_c + r];
                            if pj < ncols {
                                l_values[val_off + pj * nrows + pr] += v;
                            } else {
                                let idx = (pj - ncols) * m_off + (pr - ncols);
                                if is_root {
                                    cb_workspace[cb_off_global + idx] += v;
                                } else {
                                    cb_scratch[local_cb_off + idx] += v;
                                }
                            }
                        }
                        j0 += 2usize;
                    }
                } else {
                    let mut j = 0usize;
                    while j < m_off_c {
                        let j_safe = if j < SMALL_CB_MOFF { j } else { 0usize };
                        let pj = s_rel[j_safe] as usize;
                        let src_col = c_cb_off + j * m_off_c;
                        if pj < ncols {
                            let dst_col = val_off + pj * nrows;
                            let mut r = j + tid;
                            while r < m_off_c {
                                let pr = s_rel[r] as usize;
                                l_values[dst_col + pr] += cb_scratch[src_col + r];
                                r += 32usize;
                            }
                        } else {
                            let cb_j = pj - ncols;
                            let dst_col = if is_root {
                                cb_off_global + cb_j * m_off
                            } else {
                                local_cb_off + cb_j * m_off
                            };
                            let mut r = j + tid;
                            while r < m_off_c {
                                let cb_r = (s_rel[r] as usize) - ncols;
                                if is_root {
                                    cb_workspace[dst_col + cb_r] += cb_scratch[src_col + r];
                                } else {
                                    cb_scratch[dst_col + cb_r] += cb_scratch[src_col + r];
                                }
                                r += 32usize;
                            }
                        }
                        j += 1usize;
                    }
                }
                if e + 1usize < c_end {
                    sync_storage();
                    sync_cube();
                }
                e += 1usize;
            }
            sync_storage();
        }

        // 3. Load lower triangle of L_11 into smem[col * 33 + row] and factor L_11 + solve L_21.
        if tid < ncols {
            let mut c = 0usize;
            while c <= tid {
                smem[c * SMALL_SMEM_STRIDE + tid] = l_values[val_off + tid + c * nrows];
                c += 1usize;
            }
        }

        let mut broken = false;
        if comptime!(use_plane) {
            let mut inv_self = zero;
            let mut k = 0usize;
            while k < ncols && !broken {
                let mut ok_local = 0u32;
                let mut inv_local = zero;
                if tid == k {
                    let diag = smem[k * SMALL_SMEM_STRIDE + k];
                    if diag > zero {
                        let r = F::sqrt(diag);
                        let inv_k = one / r;
                        smem[k * SMALL_SMEM_STRIDE + k] = r;
                        inv_local = inv_k;
                        inv_self = inv_k;
                        ok_local = 1u32;
                    } else {
                        status[0] = (col_start + k + 1usize) as i32;
                    }
                }
                let k_u32 = k as u32;
                let ok = plane_shuffle(ok_local, k_u32);
                let inv = plane_shuffle(inv_local, k_u32);
                if ok == 0u32 {
                    broken = true;
                } else {
                    let l_rk = if tid > k && tid < ncols {
                        let v = smem[k * SMALL_SMEM_STRIDE + tid] * inv;
                        smem[k * SMALL_SMEM_STRIDE + tid] = v;
                        v
                    } else {
                        zero
                    };
                    let mut c = k + 1usize;
                    while c < ncols {
                        let l_ck = plane_shuffle(l_rk, c as u32);
                        if tid >= c && tid < ncols {
                            let idx = c * SMALL_SMEM_STRIDE + tid;
                            smem[idx] = fma(-l_rk, l_ck, smem[idx]);
                        }
                        c += 1usize;
                    }
                    k += 1usize;
                }
            }
            if broken {
                break;
            }

            if tid < ncols {
                let mut c = 0usize;
                while c <= tid {
                    l_values[val_off + tid + c * nrows] = smem[c * SMALL_SMEM_STRIDE + tid];
                    c += 1usize;
                }
                if comptime!(!is_f32) {
                    smem[tid * SMALL_SMEM_STRIDE + tid] = inv_self;
                }
            }
            sync_cube();

            if m_off > 0usize {
                if comptime!(is_f32) {
                    let mut s_x = Shared::<[F]>::new_slice(8 * SMALL_SMEM_STRIDE);
                    let r_l = tid & 7usize;
                    let c_l = tid >> 3usize;
                    let mut r0 = 0usize;
                    while r0 < m_off {
                        let rem_r = m_off - r0;
                        let mut nr = rem_r;
                        if nr > 8usize {
                            nr = 8usize;
                        }
                        if r_l < nr {
                            let mut c = c_l;
                            while c < ncols {
                                s_x[r_l * SMALL_SMEM_STRIDE + c] =
                                    l_values[val_off + ncols + r0 + r_l + c * nrows];
                                c += 4usize;
                            }
                        }
                        sync_cube();

                        let mut x0 = if tid < ncols { s_x[tid] } else { zero };
                        let mut x1 = if 1usize < nr && tid < ncols {
                            s_x[SMALL_SMEM_STRIDE + tid]
                        } else {
                            zero
                        };
                        let mut x2 = if 2usize < nr && tid < ncols {
                            s_x[2usize * SMALL_SMEM_STRIDE + tid]
                        } else {
                            zero
                        };
                        let mut x3 = if 3usize < nr && tid < ncols {
                            s_x[3usize * SMALL_SMEM_STRIDE + tid]
                        } else {
                            zero
                        };
                        let mut kk = 0usize;
                        while kk < ncols {
                            if tid == kk {
                                x0 *= inv_self;
                                x1 *= inv_self;
                                x2 *= inv_self;
                                x3 *= inv_self;
                            }
                            let kk_u32 = kk as u32;
                            let xk0 = plane_shuffle(x0, kk_u32);
                            let xk1 = plane_shuffle(x1, kk_u32);
                            let xk2 = plane_shuffle(x2, kk_u32);
                            let xk3 = plane_shuffle(x3, kk_u32);
                            if tid > kk && tid < ncols {
                                let l_ck = smem[kk * SMALL_SMEM_STRIDE + tid];
                                x0 = fma(-l_ck, xk0, x0);
                                x1 = fma(-l_ck, xk1, x1);
                                x2 = fma(-l_ck, xk2, x2);
                                x3 = fma(-l_ck, xk3, x3);
                            }
                            kk += 1usize;
                        }
                        if tid < ncols {
                            s_x[tid] = x0;
                            if 1usize < nr {
                                s_x[SMALL_SMEM_STRIDE + tid] = x1;
                            }
                            if 2usize < nr {
                                s_x[2usize * SMALL_SMEM_STRIDE + tid] = x2;
                            }
                            if 3usize < nr {
                                s_x[3usize * SMALL_SMEM_STRIDE + tid] = x3;
                            }
                        }

                        if nr > 4usize {
                            let mut y0 = if tid < ncols {
                                s_x[4usize * SMALL_SMEM_STRIDE + tid]
                            } else {
                                zero
                            };
                            let mut y1 = if 5usize < nr && tid < ncols {
                                s_x[5usize * SMALL_SMEM_STRIDE + tid]
                            } else {
                                zero
                            };
                            let mut y2 = if 6usize < nr && tid < ncols {
                                s_x[6usize * SMALL_SMEM_STRIDE + tid]
                            } else {
                                zero
                            };
                            let mut y3 = if 7usize < nr && tid < ncols {
                                s_x[7usize * SMALL_SMEM_STRIDE + tid]
                            } else {
                                zero
                            };
                            let mut kk2 = 0usize;
                            while kk2 < ncols {
                                if tid == kk2 {
                                    y0 *= inv_self;
                                    y1 *= inv_self;
                                    y2 *= inv_self;
                                    y3 *= inv_self;
                                }
                                let kk_u32 = kk2 as u32;
                                let yk0 = plane_shuffle(y0, kk_u32);
                                let yk1 = plane_shuffle(y1, kk_u32);
                                let yk2 = plane_shuffle(y2, kk_u32);
                                let yk3 = plane_shuffle(y3, kk_u32);
                                if tid > kk2 && tid < ncols {
                                    let l_ck = smem[kk2 * SMALL_SMEM_STRIDE + tid];
                                    y0 = fma(-l_ck, yk0, y0);
                                    y1 = fma(-l_ck, yk1, y1);
                                    y2 = fma(-l_ck, yk2, y2);
                                    y3 = fma(-l_ck, yk3, y3);
                                }
                                kk2 += 1usize;
                            }
                            if tid < ncols {
                                s_x[4usize * SMALL_SMEM_STRIDE + tid] = y0;
                                if 5usize < nr {
                                    s_x[5usize * SMALL_SMEM_STRIDE + tid] = y1;
                                }
                                if 6usize < nr {
                                    s_x[6usize * SMALL_SMEM_STRIDE + tid] = y2;
                                }
                                if 7usize < nr {
                                    s_x[7usize * SMALL_SMEM_STRIDE + tid] = y3;
                                }
                            }
                        }
                        sync_cube();

                        if r_l < nr {
                            let mut c = c_l;
                            while c < ncols {
                                l_values[val_off + ncols + r0 + r_l + c * nrows] =
                                    s_x[r_l * SMALL_SMEM_STRIDE + c];
                                c += 4usize;
                            }
                        }
                        sync_cube();
                        r0 += 8usize;
                    }
                } else {
                    let mut i = tid;
                    while i < m_off {
                        let row_pos = val_off + ncols + i;
                        let mut col = 0usize;
                        while col < ncols {
                            let mut sum = l_values[row_pos + col * nrows];
                            let mut j = 0usize;
                            while j < col {
                                sum = fma(
                                    -l_values[row_pos + j * nrows],
                                    smem[j * SMALL_SMEM_STRIDE + col],
                                    sum,
                                );
                                j += 1usize;
                            }
                            l_values[row_pos + col * nrows] =
                                sum * smem[col * SMALL_SMEM_STRIDE + col];
                            col += 1usize;
                        }
                        i += 32usize;
                    }
                }
            }
        } else {
            let mut s_inv = Shared::<[F]>::new_slice(1usize);
            sync_cube();

            let mut k = 0usize;
            while k < ncols {
                if tid == 0usize {
                    let k_safe = if k < SMALL_SNODE_COLS { k } else { 0usize };
                    let diag = smem[k_safe * SMALL_SMEM_STRIDE + k_safe];
                    if diag > zero {
                        let r = F::sqrt(diag);
                        smem[k_safe * SMALL_SMEM_STRIDE + k_safe] = r;
                        s_inv[0] = one / r;
                    } else {
                        status[0] = (col_start + k + 1usize) as i32;
                        s_flag[0] = 1i32;
                    }
                }
                sync_cube();
                if s_flag[0] != 0i32 {
                    broken = true;
                    break;
                }
                let inv = s_inv[0];
                if tid > k && tid < ncols {
                    smem[k * SMALL_SMEM_STRIDE + tid] *= inv;
                }
                sync_cube();
                if tid > k && tid < ncols {
                    let l_rk = smem[k * SMALL_SMEM_STRIDE + tid];
                    let mut c = k + 1usize;
                    while c <= tid {
                        let l_ck = smem[k * SMALL_SMEM_STRIDE + c];
                        let idx = c * SMALL_SMEM_STRIDE + tid;
                        smem[idx] = fma(-l_rk, l_ck, smem[idx]);
                        c += 1usize;
                    }
                }
                sync_cube();
                k += 1usize;
            }
            if broken {
                break;
            }

            if tid < ncols {
                let mut c = 0usize;
                while c <= tid {
                    let val = smem[c * SMALL_SMEM_STRIDE + tid];
                    l_values[val_off + tid + c * nrows] = val;
                    if c == tid {
                        smem[c * SMALL_SMEM_STRIDE + c] = one / val;
                    }
                    c += 1usize;
                }
            }
            sync_cube();

            let mut i = tid;
            while i < m_off {
                let row_pos = val_off + ncols + i;
                let mut col = 0usize;
                while col < ncols {
                    let mut sum = l_values[row_pos + col * nrows];
                    let mut j = 0usize;
                    while j < col {
                        sum = fma(
                            -l_values[row_pos + j * nrows],
                            smem[j * SMALL_SMEM_STRIDE + col],
                            sum,
                        );
                        j += 1usize;
                    }
                    l_values[row_pos + col * nrows] = sum * smem[col * SMALL_SMEM_STRIDE + col];
                    col += 1usize;
                }
                i += 32usize;
            }
        }

        // 4. Lower-triangular Schur complement CB_p <- [CB_p] - L_21 * L_21^T (4-col blocked,
        //    reusing `smem[0..4*33]` with zero extra SMEM).
        if m_off > 0usize {
            sync_storage();
            if comptime!(!use_plane) {
                sync_cube();
            }
            let l21_base = val_off + ncols;
            let mut col0 = 0usize;
            while col0 < m_off {
                let has1 = col0 + 1usize < m_off;
                let has2 = col0 + 2usize < m_off;
                let has3 = col0 + 3usize < m_off;
                if tid < ncols {
                    smem[tid] = l_values[l21_base + col0 + tid * nrows];
                    if has1 {
                        smem[SMALL_SMEM_STRIDE + tid] =
                            l_values[l21_base + (col0 + 1usize) + tid * nrows];
                    }
                    if has2 {
                        smem[2usize * SMALL_SMEM_STRIDE + tid] =
                            l_values[l21_base + (col0 + 2usize) + tid * nrows];
                    }
                    if has3 {
                        smem[3usize * SMALL_SMEM_STRIDE + tid] =
                            l_values[l21_base + (col0 + 3usize) + tid * nrows];
                    }
                }
                sync_cube();

                let mut row = col0 + tid;
                while row < m_off {
                    let mut acc0 = zero;
                    let mut acc1 = zero;
                    let mut acc2 = zero;
                    let mut acc3 = zero;
                    let mut k = 0usize;
                    while k < ncols {
                        let l_rk = l_values[l21_base + row + k * nrows];
                        acc0 = fma(l_rk, smem[k], acc0);
                        if has1 {
                            acc1 = fma(l_rk, smem[SMALL_SMEM_STRIDE + k], acc1);
                        }
                        if has2 {
                            acc2 = fma(l_rk, smem[2usize * SMALL_SMEM_STRIDE + k], acc2);
                        }
                        if has3 {
                            acc3 = fma(l_rk, smem[3usize * SMALL_SMEM_STRIDE + k], acc3);
                        }
                        k += 1usize;
                    }
                    let dst_base = if is_root { cb_off_global } else { local_cb_off };
                    let idx0 = dst_base + row + col0 * m_off;
                    if is_root {
                        if cb_touched {
                            cb_workspace[idx0] -= acc0;
                        } else {
                            cb_workspace[idx0] = -acc0;
                        }
                    } else if cb_touched {
                        cb_scratch[idx0] -= acc0;
                    } else {
                        cb_scratch[idx0] = -acc0;
                    }
                    if has1 && row > col0 {
                        let idx1 = dst_base + row + (col0 + 1usize) * m_off;
                        if is_root {
                            if cb_touched {
                                cb_workspace[idx1] -= acc1;
                            } else {
                                cb_workspace[idx1] = -acc1;
                            }
                        } else if cb_touched {
                            cb_scratch[idx1] -= acc1;
                        } else {
                            cb_scratch[idx1] = -acc1;
                        }
                    }
                    if has2 && row >= col0 + 2usize {
                        let idx2 = dst_base + row + (col0 + 2usize) * m_off;
                        if is_root {
                            if cb_touched {
                                cb_workspace[idx2] -= acc2;
                            } else {
                                cb_workspace[idx2] = -acc2;
                            }
                        } else if cb_touched {
                            cb_scratch[idx2] -= acc2;
                        } else {
                            cb_scratch[idx2] = -acc2;
                        }
                    }
                    if has3 && row >= col0 + 3usize {
                        let idx3 = dst_base + row + (col0 + 3usize) * m_off;
                        if is_root {
                            if cb_touched {
                                cb_workspace[idx3] -= acc3;
                            } else {
                                cb_workspace[idx3] = -acc3;
                            }
                        } else if cb_touched {
                            cb_scratch[idx3] -= acc3;
                        } else {
                            cb_scratch[idx3] = -acc3;
                        }
                    }
                    row += 32usize;
                }
                sync_cube();
                col0 += 4usize;
            }
            sync_storage();
        }

        node_idx += 1usize;
    }
}

// ============================================================================
// Device-Side Level Execution Schedule
// ============================================================================

struct DeviceSubtreeSchedule {
    cutoff_level: usize,
    num_subtrees: usize,
    num_nodes: usize,
    num_children: usize,
    scratch_elems: usize,
    subtree_ranges: Handle,
    subtree_nodes: Handle,
    subtree_children: Handle,
    cb_scratch: Handle,
}

struct DeviceSmallExtend {
    parent_meta: Handle,
    child_ids: Handle,
    num_parents: usize,
    num_children: usize,
}

struct DeviceFwdGather {
    target_rows: Handle,
    row_ptr: Handle,
    src_indices: Handle,
    num_targets: usize,
    src_indices_len: usize,
}

struct DevicePotrfBlockedStep {
    j0: u32,
    diag_ids: (Handle, usize),
    trsm_tiles: Option<(Handle, usize)>,
    syrk_tiles: Option<(Handle, usize)>,
}

struct DeviceLevelSchedule {
    zero_chunks: Option<(Handle, usize)>,
    extend_small: Option<DeviceSmallExtend>,
    extend_large_batches: Vec<(Handle, usize)>,
    panel_small: Option<(Handle, usize)>,
    potrf_batched_64: Option<(Handle, usize)>,
    potrf_batched_128: Option<(Handle, usize)>,
    potrf_blocked_steps: Vec<DevicePotrfBlockedStep>,
    potrf_batched: Option<(Handle, usize)>,
    potrf_fallback: Vec<usize>,
    trsm_batched_tiles: Option<(Handle, usize)>,
    trsm32_batched_tiles: Option<(Handle, usize)>,
    trsm_fallback: Vec<usize>,
    syrk_batched_tiles: Option<(Handle, usize)>,
    syrk64_batched_tiles: Option<(Handle, usize)>,
    syrk_fallback: Vec<usize>,
    full_fallback: Vec<usize>,
    solve_small: Option<(Handle, usize)>,
    solve_med_trsv: Option<(Handle, usize)>,
    solve_huge_trsv: Vec<usize>,
    solve_fwd_gemv_tiles: Option<(Handle, usize)>,
    solve_bwd_gemv_tiles: Option<(Handle, usize)>,
    solve_large: Vec<usize>,
    fwd_gather: Option<DeviceFwdGather>,
}

fn graphs_disabled_by_env() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("LIBRESPARSE_DISABLE_GRAPHS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

fn cuda_hip_graphs_enabled_by_env() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LIBRESPARSE_CUDA_GRAPHS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// CubeCL 0.11.4 captures CUDA and HIP graphs in `GLOBAL` mode (`CU_STREAM_CAPTURE_MODE_GLOBAL` /
/// `hipStreamCaptureModeGlobal`), which aborts concurrent driver calls on other host threads in
/// the same process with `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)`. Software graphs on WGPU
/// are strictly per-stream and safe to enable by default; CUDA/HIP require opt-in via
/// [`SparseCholesky::set_graph_capture`] (or `LIBRESPARSE_CUDA_GRAPHS=1`).
pub(crate) fn default_graph_capture(client: &Client) -> bool {
    if graphs_disabled_by_env() {
        return false;
    }
    if crate::context::is_cuda_or_hip(client) {
        return cuda_hip_graphs_enabled_by_env();
    }
    true
}

/// Backend server, device, and thread-stream identity guarding portable CubeCL [`Graph`] replay.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct GraphKey {
    service: core::any::TypeId,
    device_type: u16,
    device_index: u16,
    stream: StreamId,
}

impl GraphKey {
    #[inline]
    fn current(client: &Client) -> Self {
        let sid = client.service_id();
        Self {
            service: sid.service,
            device_type: sid.device.type_id,
            device_index: sid.device.index_id,
            stream: StreamId::current(),
        }
    }
}

/// Lazily captured portable CubeCL command graph (`CUDA Graph`, `HIP Graph`, or `WGPU` prebuilt
/// command-list replay) with automatic fallback on unsupported backends or stream changes.
#[derive(Default)]
pub(crate) enum CachedGraph {
    /// First invocation runs directly so one-shot callers pay zero capture overhead.
    #[default]
    Cold,
    /// Pipelines are warmed; next eligible invocation prepares, warms up, and captures a graph.
    Warmed,
    /// Captured graph ready to replay on `key`.
    Ready { graph: Graph, key: GraphKey },
    /// Graph capture unsupported on this backend or failed; always launch directly.
    Disabled,
}

impl CachedGraph {
    #[inline]
    pub(crate) fn invalidate(&mut self) {
        if !matches!(self, Self::Disabled) {
            *self = Self::Cold;
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        *self = Self::Cold;
    }

    /// Execute `interior` directly, capture lazily on the 2nd invocation, or replay the cached
    /// graph on subsequent invocations on the same backend stream.
    ///
    /// Returns `true` if `stop_capture` failed after recording launches (tainting recorded write
    /// targets in CubeCL), instructing the caller to re-stage inputs and re-run `interior` once.
    pub(crate) fn execute_or_replay<G: Fn()>(
        &mut self,
        client: &Client,
        enabled: bool,
        interior: G,
    ) -> bool {
        if !enabled || graphs_disabled_by_env() || client.is_capturing() {
            interior();
            return false;
        }

        match self {
            Self::Disabled => {
                interior();
                false
            }
            Self::Cold => {
                interior();
                *self = Self::Warmed;
                false
            }
            Self::Ready { graph, key } => {
                if *key == GraphKey::current(client) {
                    // SAFETY: Every device Handle read/written inside `interior` is owned by
                    // `SparseCholesky` and declared *after* this `CachedGraph` field, so `Graph`
                    // drops (and destroys/syncs) before any buffer returns to the pool. Exclusive
                    // `&mut self` prevents concurrent access, and `key` matches capture stream.
                    if unsafe { graph.replay() }.is_ok() {
                        return false;
                    }
                    *self = Self::Disabled;
                }
                interior();
                false
            }
            Self::Warmed => {
                if client.graph_prepare().is_err() {
                    *self = Self::Disabled;
                    interior();
                    return false;
                }
                // Warmup run: executes on GPU (producing this invocation's real result) and primes
                // CubeCL pools/info caches for capture.
                interior();

                if client.start_capture().is_err() {
                    // Backend does not support graphs (e.g. Metal/CPU) or stream refused capture;
                    // warmup already computed valid output with no taint.
                    *self = Self::Disabled;
                    return false;
                }

                // Recording run: records launches into the graph without executing them, leaving
                // the warmup output untouched in device buffers.
                interior();

                match client.stop_capture() {
                    Ok(graph) => {
                        *self = Self::Ready {
                            graph,
                            key: GraphKey::current(client),
                        };
                        false
                    }
                    Err(_) => {
                        // A failed capture taints recorded write targets in CubeCL; signal caller
                        // to re-stage inputs and execute directly once to clear the taint.
                        *self = Self::Disabled;
                        true
                    }
                }
            }
        }
    }
}

// ============================================================================
// Public SparseCholesky Solver
// ============================================================================

/// GPU supernodal / multifrontal sparse direct Cholesky solver for symmetric positive definite
/// (SPD) systems (`P A Pᵀ = L Lᵀ`).
///
/// Built around an **analyze-once, refactorize-many** lifecycle ideal for nonlinear PDEs,
/// Levenberg–Marquardt optimization, interior-point normal equations, and implicit time-stepping:
/// 1. **Symbolic analysis** ([`Self::analyze`], [`Self::analyze_csr`], or [`Self::from_symbolic`]):
///    runs once on the CPU to compute the fill-reducing permutation `P`, elimination tree,
///    amalgamated supernodes, and static GPU workspace packing, then pre-allocates all device
///    factor and workspace buffers.
/// 2. **Numeric factorization** ([`Self::factorize`] or [`Self::factorize_device_status`]):
///    scatters the CSR values of `A` into supernodal panels and executes a bottom-up multifrontal
///    sweep over elimination-tree levels with zero workspace allocations and zero floating-point
///    atomics.
/// 3. **Triangular solve** ([`Self::solve`] or [`Self::solve_mat`]): computes
///    `x = Pᵀ L⁻ᵀ L⁻¹ P b` on the GPU with zero host synchronization.
///
/// For symmetric **indefinite** matrices, use [`crate::SparseLdlt`]. For nonsymmetric matrices,
/// use [`crate::SparseLu`]. For rectangular least-squares systems, use [`crate::SparseQr`].
pub struct SparseCholesky<F: Float + CubeElement> {
    // IMPORTANT: Keep captured graphs declared *before* all GPU `Handle` fields so Rust's
    // declaration-order drop destroys graphs (syncing/unpinning) before any captured buffer drops.
    factorize_graph: CachedGraph,
    solve_graph: CachedGraph,
    pub(crate) symbolic: SymbolicCholesky,
    pub(crate) expected_pattern_id: Option<u64>,
    // Static device metadata
    snode_meta: Handle,
    snode_rows: Handle,
    child_rel_maps: Handle,
    a_to_l_src: Handle,
    a_to_l_dst: Handle,
    a_to_l_count: usize,
    perm_dev: Handle,
    inv_perm_dev: Handle,
    snode_cb_overwrite: Vec<bool>,
    subtree: Option<DeviceSubtreeSchedule>,
    levels: Vec<DeviceLevelSchedule>,
    // Pre-allocated mutable factor & workspace buffers (reused across factorizations & solves)
    pub(crate) l_values: Handle,
    cb_workspace: Handle,
    perm_vec: Handle,
    fwd_work: Handle,
    status: CholeskyStatus,
    pub(crate) factorized: bool,
    lowp: Option<LowPrecision>,
    graph_capture: bool,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> SparseCholesky<F> {
    /// Run CPU symbolic Cholesky analysis on a square 0-based CSR pattern with default
    /// [`SupernodeConfig`] settings and pre-allocate all GPU factor and workspace buffers.
    ///
    /// Accepts full symmetric, lower-triangular, or upper-triangular CSR sparsity patterns.
    /// Call [`Self::factorize`] (or [`Self::factorize_device_status`]) afterwards with a
    /// matching device [`CsrMatrix`] before calling [`Self::solve`].
    ///
    /// # References
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution*, SIAM Review
    ///   34(1), pp. 82–109.
    /// - Y. Chen, T. A. Davis, W. W. Hager & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD,
    ///   Supernodal Sparse Cholesky Factorization and Update/Downdate*, ACM Trans. Math. Softw.
    ///   35(3), Article 22.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to upload symbolic tables and pre-allocate GPU
    ///   factor and workspace buffers.
    /// - `n`: Matrix dimension (`A` is `n × n`).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]` with entries in `0..n`.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]).
    ///
    /// # Returns
    /// An unfactorized [`SparseCholesky`] solver ready for repeated [`Self::factorize`] calls on
    /// matrices sharing `(n, row_ptr, col_ind)`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr` or `col_ind` is malformed or out of bounds.
    /// - [`LibreSparseError::DimensionMismatch`] or [`LibreSparseError::InvalidConfig`] if
    ///   `ordering` is an invalid [`Ordering::Custom`] permutation.
    pub fn analyze(
        client: &Client,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        let symbolic = SymbolicCholesky::analyze(n, row_ptr, col_ind, ordering)?;
        Ok(Self::from_symbolic(client, symbolic))
    }

    /// Run CPU symbolic Cholesky analysis with custom [`SupernodeConfig`] amalgamation settings
    /// and pre-allocate all GPU factor and workspace buffers.
    ///
    /// Identical to [`Self::analyze`], exposing supernode amalgamation controls
    /// ([`SupernodeConfig`]) to tune GPU BLAS-3 panel widths vs explicit-zero overhead.
    ///
    /// # References
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution*, SIAM Review
    ///   34(1), pp. 82–109.
    /// - Y. Chen, T. A. Davis, W. W. Hager & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD*,
    ///   ACM Trans. Math. Softw. 35(3), Article 22.
    /// - C. Ashcraft & R. Grimes (1989), *The Influence of Relaxed Supernode Partitions on the
    ///   Multifrontal Method*, ACM Trans. Math. Softw. 15(4), pp. 291–309.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to allocate GPU buffers.
    /// - `n`: Matrix dimension (`A` is `n × n`).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]` with entries in `0..n`.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]).
    /// - `config`: Relaxed supernode amalgamation configuration ([`SupernodeConfig`]).
    ///
    /// # Returns
    /// An unfactorized [`SparseCholesky`] solver with pre-allocated GPU buffers.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr` or `col_ind` is malformed or out of bounds.
    /// - [`LibreSparseError::DimensionMismatch`] or [`LibreSparseError::InvalidConfig`] if
    ///   `ordering` is an invalid [`Ordering::Custom`] permutation.
    pub fn analyze_with_config(
        client: &Client,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_with_config")?;
        let symbolic =
            SymbolicCholesky::analyze_with_config(n, row_ptr, col_ind, ordering, config)?;
        Ok(Self::from_symbolic(client, symbolic))
    }

    /// Run symbolic Cholesky analysis directly from a device-resident square [`CsrMatrix`] and
    /// bind this solver to `a`'s sparsity pattern identity.
    ///
    /// Downloads only the integer sparsity pattern (`row_ptr`, `col_ind`), ignoring numeric values.
    /// Supports mixed-precision analysis where the matrix scalar type `Src` differs from the
    /// solver precision `F` (e.g., analyzing an `f64` matrix to build an `f32` Cholesky factor
    /// for mixed-precision iterative refinement).
    ///
    /// # References
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution*, SIAM Review
    ///   34(1), pp. 82–109.
    /// - Y. Chen, T. A. Davis, W. W. Hager & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD*,
    ///   ACM Trans. Math. Softw. 35(3), Article 22.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client associated with the device owning `a`.
    /// - `a`: Square (`n × n`) device-resident [`CsrMatrix`] whose sparsity pattern is analyzed.
    ///   May store full symmetric, lower-triangular, or upper-triangular structure.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]).
    ///
    /// # Returns
    /// An unfactorized [`SparseCholesky`] solver bound to `a.pattern_id()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is non-square or `ordering` is a
    ///   [`Ordering::Custom`] permutation of wrong length.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if the pattern or
    ///   custom permutation is invalid.
    /// - [`LibreSparseError::DeviceError`] if reading `a`'s pattern to the host fails.
    pub fn analyze_csr<Src: Float + CubeElement>(
        client: &Client,
        a: &CsrMatrix<Src>,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<Src>(client, "analyze_csr")?;
        Self::analyze_csr_with_config(client, a, ordering, SupernodeConfig::default())
    }

    /// Run symbolic Cholesky analysis directly from a device-resident square [`CsrMatrix`] with
    /// explicit [`SupernodeConfig`] amalgamation settings.
    ///
    /// Same as [`Self::analyze_csr`], allowing callers to customize supernode amalgamation
    /// parameters for the target GPU.
    ///
    /// # References
    /// - Y. Chen, T. A. Davis, W. W. Hager & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD*,
    ///   ACM Trans. Math. Softw. 35(3), Article 22.
    /// - C. Ashcraft & R. Grimes (1989), *The Influence of Relaxed Supernode Partitions on the
    ///   Multifrontal Method*, ACM Trans. Math. Softw. 15(4), pp. 291–309.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client associated with the device owning `a`.
    /// - `a`: Square (`n × n`) device-resident [`CsrMatrix`] whose sparsity pattern is analyzed.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]).
    /// - `config`: Relaxed supernode amalgamation configuration ([`SupernodeConfig`]).
    ///
    /// # Returns
    /// An unfactorized [`SparseCholesky`] solver bound to `a.pattern_id()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is non-square or `ordering` is a
    ///   [`Ordering::Custom`] permutation of wrong length.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if the pattern or
    ///   custom permutation is invalid.
    /// - [`LibreSparseError::DeviceError`] if reading `a`'s pattern to the host fails.
    pub fn analyze_csr_with_config<Src: Float + CubeElement>(
        client: &Client,
        a: &CsrMatrix<Src>,
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<Src>(client, "analyze_csr_with_config")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseCholesky::analyze_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;
        let mut solver =
            Self::analyze_with_config(client, a.nrows(), &row_ptr, &col_ind, ordering, config)?;
        solver.expected_pattern_id = Some(a.pattern_id());
        Ok(solver)
    }

    /// Construct a GPU [`SparseCholesky`] solver from a precomputed [`SymbolicCholesky`] plan.
    ///
    /// Uploads static supernode metadata, extend-add tile schedules, and CSR scatter tables to the
    /// device and pre-allocates reusable factor (`l_values`), contribution-block (`cb_workspace`),
    /// and solve scratch buffers. Allows sharing one CPU symbolic analysis across multiple solver
    /// instances or precisions (`f32` / `f64`).
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to allocate and populate GPU buffers.
    /// - `symbolic`: Precomputed [`SymbolicCholesky`] factorization plan.
    ///
    /// # Returns
    /// An unfactorized [`SparseCholesky`] solver ready for [`Self::factorize`] or
    /// [`Self::factorize_device_status`].
    pub fn from_symbolic(client: &Client, symbolic: SymbolicCholesky) -> Self {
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

        let is_f32 = size_of::<F>() == 4;
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let use_smem64 = is_f32 || max_smem >= 28 * 1024;
        let use_smem128 = is_f32 && use_plane && max_smem >= 44 * 1024;
        let use_trsm32 = is_f32 || max_smem >= 20 * 1024;
        let use_syrk64 = is_f32 || max_smem >= 20 * 1024;
        let num_levels = symbolic.level_snodes.len();
        let mut levels = Vec::with_capacity(num_levels);

        let mut cb_touched = vec![false; ns];
        for lvl_batches in &symbolic.level_extend_batches {
            for batch in lvl_batches {
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c = c_u32 as usize;
                    let p = p_u32 as usize;
                    let sc = &symbolic.snodes[c];
                    let sp = &symbolic.snodes[p];
                    let m_off_c = sc.nrows - sc.ncols;
                    let m_off_p = sp.nrows - sp.ncols;
                    if m_off_c > 0 && m_off_p > 0 {
                        let rel_slice = &symbolic.child_rel_maps_flat
                            [sc.rel_map_offset..sc.rel_map_offset + m_off_c];
                        if rel_slice.iter().any(|&r| (r as usize) >= sp.ncols) {
                            cb_touched[p] = true;
                        }
                    }
                }
            }
        }
        let snode_cb_overwrite: Vec<bool> = cb_touched.iter().map(|&t| !t).collect();
        let elem_bytes = size_of::<F>();

        // Reconstruct supernode parent/children links and level indices for bottom-subtree fusion.
        let mut snode_level = vec![0usize; ns];
        for (lvl, nodes) in symbolic.level_snodes.iter().enumerate() {
            for &s in nodes {
                snode_level[s] = lvl;
            }
        }
        let mut snode_parent = vec![usize::MAX; ns];
        let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); ns];
        for lvl_batches in &symbolic.level_extend_batches {
            for batch in lvl_batches {
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c = c_u32 as usize;
                    let p = p_u32 as usize;
                    snode_parent[c] = p;
                    children_of[p].push(c);
                }
            }
        }

        // Choose largest bottom cutoff K >= 2 where every node in 0..K fits the 1-warp subtree
        // factorization kernel (`ncols <= 32`, `m_off <= 64`), subtrees stay small enough to avoid
        // single-warp serial tail latency (`max_sub_nodes <= 12`), and enough independent subtrees
        // (`>= 64`) saturate GPU SMs.
        let mut best_k = 0usize;
        if num_levels >= 3 {
            let mut sub_size = vec![0usize; ns];
            for k_cand in 2..num_levels {
                let lvl_ok = symbolic.level_snodes[k_cand - 1].iter().all(|&s| {
                    let sm = &symbolic.snodes[s];
                    sm.ncols <= SMALL_SNODE_COLS && (sm.nrows - sm.ncols) <= SMALL_CB_MOFF
                });
                if !lvl_ok {
                    break;
                }
                if k_cand == 2 {
                    let lvl0_ok = symbolic.level_snodes[0].iter().all(|&s| {
                        let sm = &symbolic.snodes[s];
                        sm.ncols <= SMALL_SNODE_COLS && (sm.nrows - sm.ncols) <= SMALL_CB_MOFF
                    });
                    if !lvl0_ok {
                        break;
                    }
                }
                let start_l = if k_cand == 2 { 0 } else { k_cand - 1 };
                for l in start_l..k_cand {
                    for &s in &symbolic.level_snodes[l] {
                        let mut sz = 1usize;
                        for &c in &children_of[s] {
                            sz += sub_size[c];
                        }
                        sub_size[s] = sz;
                    }
                }
                let mut num_roots = 0usize;
                let mut max_sub_nodes = 0usize;
                for l in 0..k_cand {
                    for &s in &symbolic.level_snodes[l] {
                        let p = snode_parent[s];
                        if p == usize::MAX || snode_level[p] >= k_cand {
                            num_roots += 1;
                            if sub_size[s] > max_sub_nodes {
                                max_sub_nodes = sub_size[s];
                            }
                        }
                    }
                }
                if num_roots >= 64 && max_sub_nodes <= 12 {
                    best_k = k_cand;
                } else {
                    break;
                }
            }
        }

        let subtree = if best_k >= 2 {
            // Collect roots of fused subtrees and compute DFS post-order + work estimate.
            let mut subtrees_raw: Vec<(usize, usize, Vec<usize>)> = Vec::new();
            for l in 0..best_k {
                for &r in &symbolic.level_snodes[l] {
                    let p = snode_parent[r];
                    if p == usize::MAX || snode_level[p] >= best_k {
                        let mut post = Vec::new();
                        let mut stack: Vec<(usize, bool)> = vec![(r, false)];
                        while let Some((u, expanded)) = stack.pop() {
                            if expanded {
                                post.push(u);
                            } else {
                                stack.push((u, true));
                                for &c in children_of[u].iter().rev() {
                                    stack.push((c, false));
                                }
                            }
                        }
                        let work: usize = post
                            .iter()
                            .map(|&s| {
                                let sm = &symbolic.snodes[s];
                                sm.ncols * sm.nrows * sm.nrows
                            })
                            .sum();
                        subtrees_raw.push((work, r, post));
                    }
                }
            }
            // Longest-Processing-Time-First ordering reduces GPU tail latency on unbalanced trees.
            subtrees_raw.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

            let num_subtrees = subtrees_raw.len();
            let mut subtree_ranges_flat = Vec::<u32>::with_capacity(num_subtrees * 2);
            let mut subtree_nodes_flat = Vec::<u32>::new();
            let mut subtree_children_flat = Vec::<u32>::new();
            let mut scratch_cursor = 0usize;
            let mut local_cb_off = vec![0usize; ns];

            for (_, r, post) in &subtrees_raw {
                let r = *r;

                // Exact liveness free-list packing for internal CBs inside this subtree.
                let mut free_list: Vec<(usize, usize)> = Vec::new();
                let mut peak = 0usize;
                for &p in post {
                    let sp = &symbolic.snodes[p];
                    let m_off_p = sp.nrows - sp.ncols;
                    if p != r && m_off_p > 0 {
                        let size = m_off_p * m_off_p;
                        let off =
                            if let Some(pos) = free_list.iter().position(|&(_, len)| len >= size) {
                                let (start, len) = free_list[pos];
                                if len == size {
                                    free_list.remove(pos);
                                } else {
                                    free_list[pos] = (start + size, len - size);
                                }
                                start
                            } else {
                                let start = peak;
                                peak += size;
                                start
                            };
                        local_cb_off[p] = scratch_cursor + off;
                    }
                    for &c in &children_of[p] {
                        let sc = &symbolic.snodes[c];
                        let m_off_c = sc.nrows - sc.ncols;
                        if m_off_c > 0 {
                            let c_rel_off = local_cb_off[c] - scratch_cursor;
                            let size = m_off_c * m_off_c;
                            let pos = free_list
                                .binary_search_by_key(&c_rel_off, |&(s, _)| s)
                                .unwrap_or_else(|x| x);
                            free_list.insert(pos, (c_rel_off, size));
                            if pos + 1 < free_list.len()
                                && free_list[pos].0 + free_list[pos].1 == free_list[pos + 1].0
                            {
                                free_list[pos].1 += free_list[pos + 1].1;
                                free_list.remove(pos + 1);
                            }
                            if pos > 0
                                && free_list[pos - 1].0 + free_list[pos - 1].1 == free_list[pos].0
                            {
                                free_list[pos - 1].1 += free_list[pos].1;
                                free_list.remove(pos);
                            }
                        }
                    }
                }
                scratch_cursor += peak;

                let node_start = (subtree_nodes_flat.len() / 4) as u32;
                for &p in post {
                    let c_start = (subtree_children_flat.len() / 2) as u32;
                    for &c in &children_of[p] {
                        subtree_children_flat.push(c as u32);
                        subtree_children_flat.push(local_cb_off[c] as u32);
                    }
                    let c_end = (subtree_children_flat.len() / 2) as u32;

                    subtree_nodes_flat.push(p as u32);
                    subtree_nodes_flat
                        .push(c_start | if cb_touched[p] { 0x8000_0000u32 } else { 0u32 });
                    subtree_nodes_flat.push(c_end | if p == r { 0x8000_0000u32 } else { 0u32 });
                    subtree_nodes_flat.push(local_cb_off[p] as u32);
                }
                let node_end = (subtree_nodes_flat.len() / 4) as u32;
                subtree_ranges_flat.push(node_start);
                subtree_ranges_flat.push(node_end);
            }

            let num_nodes = subtree_nodes_flat.len() / 4;
            let num_children = subtree_children_flat.len() / 2;
            let scratch_elems = scratch_cursor.max(1);
            Some(DeviceSubtreeSchedule {
                cutoff_level: best_k,
                num_subtrees,
                num_nodes,
                num_children,
                scratch_elems,
                subtree_ranges: upload_u32_slice(client, &subtree_ranges_flat),
                subtree_nodes: upload_u32_slice(client, &subtree_nodes_flat),
                subtree_children: upload_u32_slice(
                    client,
                    if subtree_children_flat.is_empty() {
                        &[0u32, 0u32]
                    } else {
                        &subtree_children_flat
                    },
                ),
                cb_scratch: client.empty(scratch_elems * elem_bytes),
            })
        } else {
            None
        };

        let start_lvl = subtree.as_ref().map_or(0, |s| s.cutoff_level);
        for lvl in 0..num_levels {
            if lvl < start_lvl {
                // Bottom levels `0..start_lvl` are factorized by `batched_subtree_factorize_kernel`.
                // Only upload their per-level solve schedule (`solve_small` + `fwd_gather`).
                let solve_small_ids: Vec<u32> = symbolic.level_snodes[lvl]
                    .iter()
                    .map(|&s| s as u32)
                    .collect();
                let solve_small = if solve_small_ids.is_empty() {
                    None
                } else {
                    let len = solve_small_ids.len();
                    Some((upload_u32_slice(client, &solve_small_ids), len))
                };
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
                levels.push(DeviceLevelSchedule {
                    zero_chunks: None,
                    extend_small: None,
                    extend_large_batches: Vec::new(),
                    panel_small: None,
                    potrf_batched: None,
                    potrf_batched_64: None,
                    potrf_batched_128: None,
                    potrf_blocked_steps: Vec::new(),
                    potrf_fallback: Vec::new(),
                    trsm_batched_tiles: None,
                    trsm32_batched_tiles: None,
                    trsm_fallback: Vec::new(),
                    syrk_batched_tiles: None,
                    syrk64_batched_tiles: None,
                    syrk_fallback: Vec::new(),
                    full_fallback: Vec::new(),
                    solve_small,
                    solve_med_trsv: None,
                    solve_huge_trsv: Vec::new(),
                    solve_fwd_gemv_tiles: None,
                    solve_bwd_gemv_tiles: None,
                    solve_large: Vec::new(),
                    fwd_gather,
                });
                continue;
            }
            let mut zero_tiles_flat = Vec::<u32>::new();
            let mut panel_small = Vec::<u32>::new();
            let mut panel_large = Vec::<usize>::new();
            let mut syrk_tiles_flat = Vec::<u32>::new();
            let mut syrk64_tiles_flat = Vec::<u32>::new();
            let mut syrk_fallback = Vec::<usize>::new();
            let mut solve_small = Vec::<u32>::new();
            let mut solve_med_trsv = Vec::<u32>::new();
            let mut solve_huge_trsv = Vec::<usize>::new();
            let mut solve_fwd_gemv_flat = Vec::<u32>::new();
            let mut solve_bwd_gemv_flat = Vec::<u32>::new();
            let mut solve_large = Vec::<usize>::new();

            // Re-group extend-add pairs first so CB zeroing for touched parents can be fused into
            // `batched_parent_extend_add_kernel` (eliminating separate zero launches).
            let mut small_by_parent = BTreeMap::<usize, (bool, Vec<u32>)>::new();
            let mut large_by_parent = BTreeMap::<usize, Vec<usize>>::new();
            for batch in &symbolic.level_extend_batches[lvl] {
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c = c_u32 as usize;
                    let p = p_u32 as usize;
                    let m_off_c = symbolic.snodes[c].nrows - symbolic.snodes[c].ncols;
                    if m_off_c <= SMALL_CB_MOFF {
                        small_by_parent
                            .entry(p)
                            .or_insert_with(|| (false, Vec::new()))
                            .1
                            .push(c_u32);
                    } else {
                        large_by_parent.entry(p).or_default().push(c);
                    }
                }
            }
            let has_small_ext = !small_by_parent.is_empty();

            let is_schur_root_lvl = symbolic.schur_dim > 0 && lvl + 1 == num_levels;
            let fused_trsm_max_moff = if symbolic.level_snodes[lvl].len() < 64 {
                64usize
            } else {
                FUSED_TRSM_MAX_MOFF
            };
            if !is_schur_root_lvl {
                for &s in &symbolic.level_snodes[lvl] {
                    let sm = &symbolic.snodes[s];
                    let m_off = sm.nrows - sm.ncols;

                    if m_off > 0 && cb_touched[s] {
                        if let Some((zero_cb, _)) = small_by_parent.get_mut(&s) {
                            if m_off <= 256 {
                                *zero_cb = true;
                            } else {
                                let nt = m_off.div_ceil(SYRK64_TILE);
                                for bi in 0..nt {
                                    for bj in 0..=bi {
                                        zero_tiles_flat.push(sm.cb_offset as u32);
                                        zero_tiles_flat.push(m_off as u32);
                                        zero_tiles_flat.push(bi as u32);
                                        zero_tiles_flat.push(bj as u32);
                                    }
                                }
                            }
                        } else if has_small_ext && m_off <= 128 {
                            small_by_parent.insert(s, (true, Vec::new()));
                        } else {
                            let nt = m_off.div_ceil(SYRK64_TILE);
                            for bi in 0..nt {
                                for bj in 0..=bi {
                                    zero_tiles_flat.push(sm.cb_offset as u32);
                                    zero_tiles_flat.push(m_off as u32);
                                    zero_tiles_flat.push(bi as u32);
                                    zero_tiles_flat.push(bj as u32);
                                }
                            }
                        }
                    }

                    if sm.ncols <= SMALL_SNODE_COLS && m_off <= fused_trsm_max_moff {
                        panel_small.push(s as u32);
                    } else {
                        panel_large.push(s);
                    }

                    if sm.ncols <= SMALL_SNODE_COLS && m_off <= SOLVE_SMALL_MAX_MOFF {
                        solve_small.push(s as u32);
                    } else {
                        solve_large.push(s);
                        if sm.ncols <= SOLVE_TRSV_MAX_COLS {
                            solve_med_trsv.push(s as u32);
                        } else {
                            solve_huge_trsv.push(s);
                        }
                        if m_off > 0 {
                            let mut r0 = 0usize;
                            while r0 < m_off {
                                solve_fwd_gemv_flat.push(s as u32);
                                solve_fwd_gemv_flat.push(r0 as u32);
                                r0 += SOLVE_FWD_GEMV_ROWS;
                            }
                            let mut c0 = 0usize;
                            while c0 < sm.ncols {
                                solve_bwd_gemv_flat.push(s as u32);
                                solve_bwd_gemv_flat.push(c0 as u32);
                                c0 += SOLVE_BWD_GEMV_COLS;
                            }
                        }
                    }
                }
            }

            let zero_chunks = if zero_tiles_flat.is_empty() {
                None
            } else {
                let count = zero_tiles_flat.len() / 4;
                Some((upload_u32_slice(client, &zero_tiles_flat), count))
            };

            // Partition panel_large into multi-CTA level-batched blocked jb=64 POTRF (when 64x64
            // SMEM panel fits), all-in-SMEM 128x128 POTRF (f32), single-CTA fallback (low-SMEM),
            // and multi-SM dense fallback (`potrf_submatrix`).
            let potrf_batch_cap = if is_f32 {
                if panel_large.len() >= 4 {
                    256usize
                } else if use_smem128 {
                    128usize
                } else {
                    64usize
                }
            } else if panel_large.len() >= 2 {
                128usize
            } else {
                64usize
            };
            // Multi-snode `f64` levels with `64x64` SMEM POTRF and `32`-row TRSM extend the
            // batched cap to `512` columns so a single `257..512`-column supernode does not split
            // onto a concurrent `full_fallback` worker stream (avoiding L2/SM contention and
            // preserving single-stream graph capture eligibility). Single-supernode levels and
            // `f32` (`m_off > 1024` already uses dense SYRK) keep the `256`-column cap.
            let potrf_blocked_cap = if use_smem64 {
                if !is_f32 && panel_large.len() >= 2 {
                    512usize
                } else {
                    256usize
                }
            } else {
                0usize
            };
            let batched_trsm_cap = if !is_f32 && use_trsm32 && use_smem64 && panel_large.len() >= 2
            {
                512usize
            } else {
                BATCHED_TRSM_MAX_NCOLS
            };
            let batched_potrf_cap = potrf_blocked_cap.max(potrf_batch_cap).max(256);
            let is_full_fb = |s: usize| -> bool {
                let sm = &symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                sm.ncols > batched_potrf_cap
                    && (m_off == 0
                        || (sm.ncols > batched_trsm_cap && m_off > BATCHED_SYRK_MAX_MOFF))
            };
            let level_trsm32_tiles: usize = if use_trsm32 {
                panel_large
                    .iter()
                    .map(|&s| {
                        let sm = &symbolic.snodes[s];
                        let m_off = sm.nrows - sm.ncols;
                        if !is_full_fb(s) && m_off >= 64 && sm.ncols <= batched_trsm_cap {
                            m_off.div_ceil(32)
                        } else {
                            0
                        }
                    })
                    .sum()
            } else {
                0
            };
            let use_trsm32_lvl = use_trsm32 && level_trsm32_tiles >= 64;

            let mut potrf_batched_64_ids = Vec::<u32>::new();
            let mut potrf_batched_128_ids = Vec::<u32>::new();
            let mut potrf_blocked_snodes = Vec::<usize>::new();
            let mut potrf_batched_ids = Vec::<u32>::new();
            let mut potrf_fallback = Vec::<usize>::new();
            let mut trsm_tiles_flat = Vec::<u32>::new();
            let mut trsm32_tiles_flat = Vec::<u32>::new();
            let mut trsm_fallback = Vec::<usize>::new();
            let mut full_fallback = Vec::<usize>::new();
            for &s in &panel_large {
                let sm = &symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                if is_full_fb(s) {
                    full_fallback.push(s);
                    continue;
                }
                if use_smem128 && sm.ncols <= 128 {
                    if sm.ncols <= 64 {
                        potrf_batched_64_ids.push(s as u32);
                    } else {
                        potrf_batched_128_ids.push(s as u32);
                    }
                } else if use_smem64 && sm.ncols <= potrf_blocked_cap {
                    potrf_blocked_snodes.push(s);
                } else if !use_smem64 && sm.ncols <= potrf_batch_cap {
                    potrf_batched_ids.push(s as u32);
                } else {
                    potrf_fallback.push(s);
                }
                if m_off > 0 {
                    if sm.ncols <= batched_trsm_cap {
                        if use_trsm32_lvl && m_off >= 64 {
                            let mut r0 = 0usize;
                            while r0 < m_off {
                                trsm32_tiles_flat.push(s as u32);
                                trsm32_tiles_flat.push(r0 as u32);
                                r0 += 32;
                            }
                        } else {
                            let mut r0 = 0usize;
                            while r0 < m_off {
                                trsm_tiles_flat.push(s as u32);
                                trsm_tiles_flat.push(r0 as u32);
                                r0 += 16;
                            }
                        }
                    } else {
                        trsm_fallback.push(s);
                    }
                }
            }
            if use_smem128
                && !potrf_batched_128_ids.is_empty()
                && !potrf_batched_64_ids.is_empty()
                && potrf_batched_64_ids.len() <= 16
            {
                potrf_batched_128_ids.append(&mut potrf_batched_64_ids);
            }
            let mut potrf_blocked_steps = Vec::<DevicePotrfBlockedStep>::new();
            if !potrf_blocked_snodes.is_empty() {
                let max_ncols = potrf_blocked_snodes
                    .iter()
                    .map(|&s| symbolic.snodes[s].ncols)
                    .max()
                    .unwrap_or(0);
                let mut j0 = 0usize;
                while j0 < max_ncols {
                    let j1 = j0 + 64;
                    let mut diag_ids = Vec::<u32>::new();
                    let mut trsm_flat = Vec::<u32>::new();
                    let mut syrk_flat = Vec::<u32>::new();
                    for &s in &potrf_blocked_snodes {
                        let ncols = symbolic.snodes[s].ncols;
                        if ncols <= j0 {
                            continue;
                        }
                        diag_ids.push(s as u32);
                        if ncols > j1 {
                            let rem = ncols - j1;
                            let mut r0 = 0usize;
                            while r0 < rem {
                                trsm_flat.push(s as u32);
                                trsm_flat.push(r0 as u32);
                                r0 += 16;
                            }
                            let nb = rem.div_ceil(SMALL_SNODE_COLS);
                            for bi in 0..nb {
                                for bj in 0..=bi {
                                    syrk_flat.push(s as u32);
                                    syrk_flat.push(bi as u32);
                                    syrk_flat.push(bj as u32);
                                }
                            }
                        }
                    }
                    let diag_count = diag_ids.len();
                    let diag_handle = upload_u32_slice(client, &diag_ids);
                    let trsm_tiles = if trsm_flat.is_empty() {
                        None
                    } else {
                        let cnt = trsm_flat.len() / 2;
                        Some((upload_u32_slice(client, &trsm_flat), cnt))
                    };
                    let syrk_tiles = if syrk_flat.is_empty() {
                        None
                    } else {
                        let cnt = syrk_flat.len() / 3;
                        Some((upload_u32_slice(client, &syrk_flat), cnt))
                    };
                    potrf_blocked_steps.push(DevicePotrfBlockedStep {
                        j0: j0 as u32,
                        diag_ids: (diag_handle, diag_count),
                        trsm_tiles,
                        syrk_tiles,
                    });
                    j0 = j1;
                }
            }

            // Assign SYRK tiles after `full_fallback` is finalized so self-contained large fronts
            // are never double-updated. Batching `64x64` SYRK up to `2560` (`f64`) / `1024` (`f32`)
            // eliminates dozens of per-supernode `syrk_submatrix` launches per level.
            let batched_syrk_max_moff = if use_syrk64 {
                if is_f32 { 1024usize } else { 2560usize }
            } else {
                BATCHED_SYRK_MAX_MOFF
            };
            let mut level_syrk64_tiles = 0usize;
            let mut has_large_batched_syrk = false;
            if use_syrk64 {
                for &s in &symbolic.level_snodes[lvl] {
                    if full_fallback.contains(&s) {
                        continue;
                    }
                    let sm = &symbolic.snodes[s];
                    let m_off = sm.nrows - sm.ncols;
                    if m_off > SYRK64_TILE && m_off <= batched_syrk_max_moff {
                        let nt = m_off.div_ceil(SYRK64_TILE);
                        level_syrk64_tiles += nt * (nt + 1) / 2;
                        if m_off > BATCHED_SYRK_MAX_MOFF {
                            has_large_batched_syrk = true;
                        }
                    }
                }
            }
            let use_syrk64_lvl = use_syrk64 && (level_syrk64_tiles >= 16 || has_large_batched_syrk);
            for &s in &symbolic.level_snodes[lvl] {
                if full_fallback.contains(&s) {
                    continue;
                }
                let sm = &symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                if m_off == 0 {
                    continue;
                }
                let ov_bit = if snode_cb_overwrite[s] {
                    0x8000_0000u32
                } else {
                    0u32
                };
                if m_off <= batched_syrk_max_moff {
                    if use_syrk64_lvl && m_off > SYRK64_TILE {
                        let ntiles = m_off.div_ceil(SYRK64_TILE);
                        for bi in 0..ntiles {
                            for bj in 0..=bi {
                                syrk64_tiles_flat.push(s as u32);
                                syrk64_tiles_flat.push((bi as u32) | ov_bit);
                                syrk64_tiles_flat.push(bj as u32);
                            }
                        }
                    } else {
                        let ntiles = m_off.div_ceil(SMALL_SNODE_COLS);
                        for bi in 0..ntiles {
                            for bj in 0..=bi {
                                syrk_tiles_flat.push(s as u32);
                                syrk_tiles_flat.push((bi as u32) | ov_bit);
                                syrk_tiles_flat.push(bj as u32);
                            }
                        }
                    }
                } else {
                    syrk_fallback.push(s);
                }
            }

            let extend_small = if small_by_parent.is_empty() {
                None
            } else {
                let mut parent_meta = Vec::<u32>::with_capacity(small_by_parent.len() * 3);
                let mut child_ids = Vec::<u32>::new();
                for (p, (zero_cb, children)) in small_by_parent {
                    let start =
                        (child_ids.len() as u32) | if zero_cb { 0x8000_0000u32 } else { 0u32 };
                    child_ids.extend_from_slice(&children);
                    let end = child_ids.len() as u32;
                    parent_meta.push(p as u32);
                    parent_meta.push(start);
                    parent_meta.push(end);
                }
                let num_parents = parent_meta.len() / 3;
                let num_children = child_ids.len();
                Some(DeviceSmallExtend {
                    parent_meta: upload_u32_slice(client, &parent_meta),
                    child_ids: upload_u32_slice(client, &child_ids),
                    num_parents,
                    num_children,
                })
            };

            let max_large_deg = large_by_parent.values().map(|v| v.len()).max().unwrap_or(0);
            let mut extend_large_batches = Vec::with_capacity(max_large_deg);
            for rank in 0..max_large_deg {
                let mut tiles_flat = Vec::<u32>::new();
                for (&p, children) in &large_by_parent {
                    if rank < children.len() {
                        let c = children[rank];
                        let m_off_c = symbolic.snodes[c].nrows - symbolic.snodes[c].ncols;
                        let blocks = m_off_c.div_ceil(32);
                        for bi in 0..blocks {
                            for bj in 0..=bi {
                                tiles_flat.push(c as u32);
                                tiles_flat.push(p as u32);
                                tiles_flat.push(bi as u32);
                                tiles_flat.push(bj as u32);
                            }
                        }
                    }
                }
                if !tiles_flat.is_empty() {
                    let num_tiles = tiles_flat.len() / 4;
                    extend_large_batches.push((upload_u32_slice(client, &tiles_flat), num_tiles));
                }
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

            let trsm_batched_tiles = if trsm_tiles_flat.is_empty() {
                None
            } else {
                let count = trsm_tiles_flat.len() / 2;
                Some((upload_u32_slice(client, &trsm_tiles_flat), count))
            };
            let trsm32_batched_tiles = if trsm32_tiles_flat.is_empty() {
                None
            } else {
                let count = trsm32_tiles_flat.len() / 2;
                Some((upload_u32_slice(client, &trsm32_tiles_flat), count))
            };
            let syrk_batched_tiles = if syrk_tiles_flat.is_empty() {
                None
            } else {
                let count = syrk_tiles_flat.len() / 3;
                Some((upload_u32_slice(client, &syrk_tiles_flat), count))
            };
            let syrk64_batched_tiles = if syrk64_tiles_flat.is_empty() {
                None
            } else {
                let count = syrk64_tiles_flat.len() / 3;
                Some((upload_u32_slice(client, &syrk64_tiles_flat), count))
            };
            let solve_fwd_gemv_tiles = if solve_fwd_gemv_flat.is_empty() {
                None
            } else {
                let count = solve_fwd_gemv_flat.len() / 2;
                Some((upload_u32_slice(client, &solve_fwd_gemv_flat), count))
            };
            let solve_bwd_gemv_tiles = if solve_bwd_gemv_flat.is_empty() {
                None
            } else {
                let count = solve_bwd_gemv_flat.len() / 2;
                Some((upload_u32_slice(client, &solve_bwd_gemv_flat), count))
            };

            levels.push(DeviceLevelSchedule {
                zero_chunks,
                extend_small,
                extend_large_batches,
                panel_small: opt_u32(panel_small),
                potrf_batched: opt_u32(potrf_batched_ids),
                potrf_batched_64: opt_u32(potrf_batched_64_ids),
                potrf_batched_128: opt_u32(potrf_batched_128_ids),
                potrf_blocked_steps,
                potrf_fallback,
                trsm_batched_tiles,
                trsm32_batched_tiles,
                trsm_fallback,
                syrk_batched_tiles,
                syrk64_batched_tiles,
                syrk_fallback,
                full_fallback,
                solve_small: opt_u32(solve_small),
                solve_med_trsv: opt_u32(solve_med_trsv),
                solve_huge_trsv,
                solve_fwd_gemv_tiles,
                solve_bwd_gemv_tiles,
                solve_large,
                fwd_gather,
            });
        }

        let l_values = client.empty(symbolic.l_total_elems.max(1) * elem_bytes);
        let cb_workspace = client.empty(symbolic.cb_workspace_elems.max(1) * elem_bytes);
        let perm_vec = client.empty(symbolic.n.max(1) * elem_bytes);
        let fwd_work = client.empty(symbolic.max_fwd_work_len.max(1) * elem_bytes);
        let status = CholeskyStatus::zero(client);

        Self {
            factorize_graph: CachedGraph::Cold,
            solve_graph: CachedGraph::Cold,
            symbolic,
            expected_pattern_id: None,
            snode_meta,
            snode_rows,
            child_rel_maps,
            a_to_l_src,
            a_to_l_dst,
            a_to_l_count,
            perm_dev,
            inv_perm_dev,
            snode_cb_overwrite,
            subtree,
            levels,
            l_values,
            cb_workspace,
            perm_vec,
            fwd_work,
            status,
            factorized: false,
            lowp: None,
            graph_capture: default_graph_capture(client),
            _marker: PhantomData,
        }
    }

    /// Enable or disable lazy portable CubeCL command-graph capture and replay for repeated
    /// [`Self::solve`] and single-stream [`Self::factorize`] / [`Self::factorize_device_status`]
    /// calls.
    ///
    /// When enabled, the first invocation warms pipelines normally and the second invocation
    /// captures the fixed-buffer interior into a CubeCL [`Graph`] (`CUDA Graph`, `HIP Graph`, or
    /// `WGPU` prebuilt command-list replay) reused on subsequent calls from the same stream.
    /// Backends without graph support fall back transparently to direct kernel launches.
    ///
    /// # Defaults & Thread Safety
    /// - **WGPU / Vulkan SPIR-V**: Enabled by default (software graphs are strictly per-stream and
    ///   safe to capture alongside other host threads).
    /// - **CUDA / HIP**: Disabled by default (opt-in via `set_graph_capture(true)` or
    ///   `LIBRESPARSE_CUDA_GRAPHS=1`), because CubeCL 0.11 captures CUDA/HIP streams in global
    ///   capture mode (`CU_STREAM_CAPTURE_MODE_GLOBAL` / `hipStreamCaptureModeGlobal`). Only
    ///   enable on CUDA/HIP when no other host thread issues concurrent CUDA/HIP driver calls
    ///   during the second (capture) invocation.
    ///
    /// Disabling graph capture immediately drops any cached graphs.
    ///
    /// # Parameters
    /// - `&mut self`: Solver instance to configure.
    /// - `enabled`: `true` to allow lazy graph capture/replay, `false` to disable and release any
    ///   cached graphs.
    pub fn set_graph_capture(&mut self, enabled: bool) {
        if self.graph_capture != enabled {
            self.graph_capture = enabled;
            if enabled {
                self.factorize_graph.reset();
                self.solve_graph.reset();
            } else {
                self.factorize_graph.invalidate();
                self.solve_graph.invalidate();
            }
        }
    }

    /// Return whether lazy portable CubeCL command-graph capture is enabled for this solver.
    ///
    /// # Parameters
    /// - `&self`: Solver instance.
    ///
    /// # Returns
    /// `true` if graph capture/replay is enabled, or `false` otherwise.
    #[inline]
    pub fn graph_capture(&self) -> bool {
        self.graph_capture
    }

    /// Enable or disable low-precision Tensor Core acceleration (`f16` / `bf16` / `tf32` inputs
    /// with `f32` accumulation) for large supernode Schur updates during `f32` factorization.
    ///
    /// Has no effect when `F = f64`. Pair with
    /// [`mixed_precision_sparse_cholesky_lowp_solve`](crate::mixed_precision_sparse_cholesky_lowp_solve)
    /// to iteratively refine the resulting approximate factor back to full `f32` or `f64`
    /// accuracy.
    ///
    /// # Parameters
    /// - `&mut self`: Solver instance to configure.
    /// - `lowp`: Desired [`LowPrecision`] mode, or `None` for standard full-precision `syrk`
    ///   updates.
    pub fn set_low_precision(&mut self, lowp: Option<LowPrecision>) {
        if self.lowp != lowp {
            self.lowp = lowp;
            self.factorize_graph.invalidate();
        }
    }

    /// Return the currently configured low-precision Tensor Core mode for `f32` Schur updates, if
    /// any.
    ///
    /// # Parameters
    /// - `&self`: Solver instance.
    ///
    /// # Returns
    /// `Some(mode)` if Tensor Core `syrk` acceleration is enabled, or `None` otherwise.
    #[inline]
    pub fn low_precision(&self) -> Option<LowPrecision> {
        self.lowp
    }

    /// Return a reference to the underlying precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Parameters
    /// - `&self`: Solver instance.
    ///
    /// # Returns
    /// Shared reference to the [`SymbolicCholesky`] symbolic structure and permutation metadata.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicCholesky {
        &self.symbolic
    }

    /// Return the matrix dimension `n` of the analyzed `n × n` SPD matrix.
    ///
    /// # Parameters
    /// - `&self`: Solver instance.
    ///
    /// # Returns
    /// The matrix order `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    /// Return `true` if numeric Cholesky factors are currently populated and valid for
    /// [`Self::solve`] and [`Self::solve_mat`].
    ///
    /// # Parameters
    /// - `&self`: Solver instance.
    ///
    /// # Returns
    /// `true` after a successful factorization; `false` before factorization or after a failed
    /// [`Self::factorize`] call.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Perform GPU numeric supernodal / multifrontal Cholesky factorization (`P A Pᵀ = L Lᵀ`)
    /// with **zero host synchronization** and **zero workspace allocations**.
    ///
    /// Scatters `a`'s values into the pre-allocated supernodal factor buffer and sweeps bottom-up
    /// across elimination-tree levels: for each level, performs conflict-free child-to-parent
    /// extend-add, dense diagonal block Cholesky (`L_11 = chol(F_11)`), off-diagonal triangular
    /// solve (`L_21 ← F_21 L_11⁻ᵀ`), and symmetric rank-k Schur complement update
    /// (`C_s ← C_s - L_21 L_21ᵀ`).
    ///
    /// Returns an owned handle to the device-resident [`CholeskyStatus`] without stalling the GPU
    /// command stream. Call [`CholeskyStatus::check`] (or use [`Self::factorize`]) to verify
    /// positive definiteness on the host.
    ///
    /// # References
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution*, SIAM Review
    ///   34(1), pp. 82–109.
    /// - Y. Chen, T. A. Davis, W. W. Hager & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD*,
    ///   ACM Trans. Math. Softw. 35(3), Article 22.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    ///
    /// # Parameters
    /// - `&mut self`: Solver instance whose pre-allocated factor buffer `L` will be overwritten.
    /// - `client`: CubeCL compute client associated with the device owning `self` and `a`.
    /// - `a`: Square (`n × n`) SPD [`CsrMatrix`] sharing the exact sparsity pattern analyzed when
    ///   creating `self`.
    ///
    /// # Returns
    /// A device-resident [`CholeskyStatus`] recording `0` on success or the 1-based ordered column
    /// index of the first non-positive pivot.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != self.dim()`,
    ///   `a.ncols() != self.dim()`, or `a.nnz() != self.symbolic().nnz_a()`.
    /// - [`LibreSparseError::InvalidCsr`] if `self` was created via [`Self::analyze_csr`] and
    ///   `a.pattern_id()` does not match the analyzed matrix.
    pub fn factorize_device_status(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
    ) -> Result<CholeskyStatus> {
        crate::context::require_float_support::<F>(client, "factorize_device_status")?;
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
        if let Some(expected) = self.expected_pattern_id
            && a.pattern_id() != expected
        {
            return Err(LibreSparseError::InvalidCsr(
                "SparseCholesky::factorize: matrix sparsity pattern does not match the matrix passed to analyze_csr; update values via update_values() or re-run analyze_csr()"
                    .into(),
            ));
        }

        if n == 0 {
            unsafe {
                zero_i32_scalar_kernel::launch_unchecked(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    BufferArg::from_raw_parts(self.status.handle().clone(), 1),
                );
            }
            self.factorized = true;
            return Ok(CholeskyStatus::from_handle(self.status.handle().clone()));
        }

        // 1. Zero L panel storage and scatter caller A values into solver-owned L storage.
        self.stage_a_into_l(client, a);

        // 2. Execute multifrontal elimination over fixed solver-owned buffers.
        //    When hardware multi-stream fallback is active (large matrices with concurrent
        //    elimination-tree fallback branches on CUDA/HIP), StreamPool overlap outperforms a
        //    serialized single-stream graph; otherwise lazily capture/replay a portable Graph.
        let use_multi_stream_fallback =
            self.has_parallel_fallback() && crate::stream::multi_stream_supported(client);
        if use_multi_stream_fallback {
            self.factorize_interior(client);
        } else {
            let mut graph = core::mem::take(&mut self.factorize_graph);
            let needs_clean_fallback = graph.execute_or_replay(client, self.graph_capture, || {
                self.factorize_interior(client);
            });
            self.factorize_graph = graph;
            if needs_clean_fallback {
                self.stage_a_into_l(client, a);
                self.factorize_interior(client);
            }
        }

        self.factorized = true;
        Ok(CholeskyStatus::from_handle(self.status.handle().clone()))
    }

    fn has_parallel_fallback(&self) -> bool {
        self.levels.iter().any(|lvl| {
            let has_potrf = lvl.panel_small.is_some()
                || lvl.potrf_batched.is_some()
                || lvl.potrf_batched_64.is_some()
                || lvl.potrf_batched_128.is_some()
                || !lvl.potrf_blocked_steps.is_empty();
            let has_trsm = lvl.trsm_batched_tiles.is_some() || lvl.trsm32_batched_tiles.is_some();
            let has_syrk = lvl.syrk_batched_tiles.is_some() || lvl.syrk64_batched_tiles.is_some();
            lvl.full_fallback.len() >= 2
                || (!lvl.full_fallback.is_empty()
                    && (has_potrf
                        || !lvl.potrf_fallback.is_empty()
                        || has_trsm
                        || !lvl.trsm_fallback.is_empty()
                        || has_syrk
                        || !lvl.syrk_fallback.is_empty()))
                || lvl.potrf_fallback.len() >= 2
                || (!lvl.potrf_fallback.is_empty() && has_potrf)
                || lvl.trsm_fallback.len() >= 2
                || (!lvl.trsm_fallback.is_empty() && has_trsm)
                || lvl.syrk_fallback.len() >= 2
                || (!lvl.syrk_fallback.is_empty() && has_syrk)
        })
    }

    fn stage_a_into_l(&self, client: &Client, a: &CsrMatrix<F>) {
        let l_len = self.symbolic.l_total_elems.max(1);
        let l_buf = RawBuf::new(&self.l_values, l_len);

        let (zero_cnt, zero_dim) = launch_config_1d(self.symbolic.l_total_elems);
        unsafe {
            zero_f_range_kernel::launch_unchecked::<F>(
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
                scatter_a_to_l_kernel::launch_unchecked::<F>(
                    client,
                    sc_cnt,
                    sc_dim,
                    BufferArg::from_raw_parts(a.values_handle().clone(), a.nnz().max(1)),
                    BufferArg::from_raw_parts(self.a_to_l_src.clone(), self.a_to_l_count),
                    BufferArg::from_raw_parts(self.a_to_l_dst.clone(), self.a_to_l_count),
                    l_buf.as_arg(),
                    self.a_to_l_count as u32,
                );
            }
        }
    }

    /// Fixed-buffer interior of numeric factorization (eligible for portable CubeCL Graph capture).
    fn factorize_interior(&self, client: &Client) {
        // Reset device status to 0.
        unsafe {
            zero_i32_scalar_kernel::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(self.status.handle().clone(), 1),
            );
        }

        let l_len = self.symbolic.l_total_elems.max(1);
        let cb_len = self.symbolic.cb_workspace_elems.max(1);
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let rel_len = self.symbolic.child_rel_maps_flat.len().max(1);

        let l_buf = RawBuf::new(&self.l_values, l_len);
        let cb_buf = RawBuf::new(&self.cb_workspace, cb_len);
        let status_buf = RawBuf::new(self.status.handle(), 1);
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let is_f32 = size_of::<F>() == 4;
        let use_tile64 = is_f32;
        let need_storage_sync = !crate::context::is_cuda_or_hip(client);

        let worker_count = if self.has_parallel_fallback() { 7 } else { 0 };
        let streams = StreamPool::new(client, worker_count);

        let active_lowp = if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
            self.lowp
        } else {
            None
        };

        let run_full_supernode = |c: &Client, s: usize, cb_overwrite: bool| {
            let sm = &self.symbolic.snodes[s];
            potrf_submatrix_with_lowp::<F>(
                c,
                sm.ncols,
                l_buf,
                sm.val_offset,
                sm.nrows,
                sm.col_start,
                status_buf,
                active_lowp,
            );
            let m_off = sm.nrows - sm.ncols;
            if m_off > 0 {
                trsm_submatrix(
                    c,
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
                let syrk_beta_f32 = if cb_overwrite { 0.0f32 } else { 1.0f32 };
                if let Some(prec) = active_lowp {
                    syrk_submatrix_lowp(
                        c,
                        prec,
                        Uplo::Lower,
                        Transpose::NoTrans,
                        m_off,
                        sm.ncols,
                        -1.0f32,
                        l_buf,
                        sm.val_offset + sm.ncols,
                        sm.nrows,
                        syrk_beta_f32,
                        cb_buf,
                        sm.cb_offset,
                        m_off,
                    );
                } else {
                    syrk_submatrix(
                        c,
                        Uplo::Lower,
                        Transpose::NoTrans,
                        m_off,
                        sm.ncols,
                        F::new(-1.0),
                        l_buf,
                        sm.val_offset + sm.ncols,
                        sm.nrows,
                        F::new(syrk_beta_f32),
                        cb_buf,
                        sm.cb_offset,
                        m_off,
                    );
                }
            }
        };

        let launch_batched_potrf = |c: &Client, lvl: &DeviceLevelSchedule| {
            if let Some((ref ids, count)) = lvl.panel_small {
                unsafe {
                    batched_snode_potrf_trsm_kernel::launch_unchecked::<F>(
                        c,
                        grid_2d_for_blocks(count, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        status_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                        use_plane,
                        is_f32,
                    );
                }
            }
            if let Some((ref ids, count)) = lvl.potrf_batched {
                unsafe {
                    batched_snode_potrf_kernel::launch_unchecked::<F>(
                        c,
                        grid_2d_for_blocks(count, 1),
                        CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                        l_buf.as_arg(),
                        status_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                        use_plane,
                        is_f32,
                        use_tile64,
                        need_storage_sync,
                    );
                }
            }
            if let Some((ref ids, count)) = lvl.potrf_batched_64 {
                unsafe {
                    batched_snode_potrf_64_smem_kernel::launch_unchecked::<F>(
                        c,
                        grid_2d_for_blocks(count, 1),
                        CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                        l_buf.as_arg(),
                        status_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                        use_plane,
                        is_f32,
                    );
                }
            }
            if let Some((ref ids, count)) = lvl.potrf_batched_128 {
                unsafe {
                    batched_snode_potrf_128_smem_kernel::launch_unchecked::<F>(
                        c,
                        grid_2d_for_blocks(count, 1),
                        CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                        l_buf.as_arg(),
                        status_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                    );
                }
            }
            for step in &lvl.potrf_blocked_steps {
                let (ref diag_ids, diag_count) = step.diag_ids;
                unsafe {
                    batched_snode_potrf_step_64_kernel::launch_unchecked::<F>(
                        c,
                        grid_2d_for_blocks(diag_count, 1),
                        CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                        l_buf.as_arg(),
                        status_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(diag_ids.clone(), diag_count),
                        diag_count as u32,
                        step.j0,
                        use_plane,
                        is_f32,
                    );
                }
                if let Some((ref tiles, num_tiles)) = step.trsm_tiles {
                    unsafe {
                        batched_snode_potrf_trsm_step_64_kernel::launch_unchecked::<F>(
                            c,
                            grid_2d_for_blocks(num_tiles, 1),
                            CubeDim::new_2d(SMALL_SNODE_COLS as u32, 8),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(tiles.clone(), num_tiles * 2),
                            num_tiles as u32,
                            step.j0,
                            use_plane,
                        );
                    }
                }
                if let Some((ref tiles, num_tiles)) = step.syrk_tiles {
                    unsafe {
                        batched_snode_potrf_syrk_step_64_kernel::launch_unchecked::<F>(
                            c,
                            grid_2d_for_blocks(num_tiles, 1),
                            CubeDim::new_2d(16, 16),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                            num_tiles as u32,
                            step.j0,
                        );
                    }
                }
            }
        };

        let launch_batched_trsm = |c: &Client, lvl: &DeviceLevelSchedule| {
            if let Some((ref tiles, num_tiles)) = lvl.trsm_batched_tiles {
                unsafe {
                    batched_snode_trsm_right_kernel::launch_unchecked::<F>(
                        c,
                        grid_2d_for_blocks(num_tiles, 1),
                        CubeDim::new_2d(SMALL_SNODE_COLS as u32, 8),
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(tiles.clone(), num_tiles * 2),
                        num_tiles as u32,
                        use_plane,
                        need_storage_sync,
                    );
                }
            }
            if let Some((ref tiles, num_tiles)) = lvl.trsm32_batched_tiles {
                unsafe {
                    batched_snode_trsm_right_32_kernel::launch_unchecked::<F>(
                        c,
                        grid_2d_for_blocks(num_tiles, 1),
                        CubeDim::new_2d(SMALL_SNODE_COLS as u32, 8),
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(tiles.clone(), num_tiles * 2),
                        num_tiles as u32,
                        use_plane,
                        need_storage_sync,
                    );
                }
            }
        };

        let launch_batched_syrk = |c: &Client, lvl: &DeviceLevelSchedule| {
            if let Some((ref tiles, num_tiles)) = lvl.syrk_batched_tiles {
                unsafe {
                    batched_snode_syrk_tiled_kernel::launch_unchecked::<F>(
                        c,
                        grid_2d_for_blocks(num_tiles, 1),
                        CubeDim::new_2d(16, 16),
                        l_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                        num_tiles as u32,
                    );
                }
            }
            if let Some((ref tiles, num_tiles)) = lvl.syrk64_batched_tiles {
                unsafe {
                    batched_snode_syrk_64_kernel::launch_unchecked::<F>(
                        c,
                        grid_2d_for_blocks(num_tiles, 1),
                        CubeDim::new_2d(16, 16),
                        l_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                        num_tiles as u32,
                    );
                }
            }
        };

        // 2. Bottom-up multifrontal factorization: fused bottom subtrees (0..K), then levels K..
        let start_lvl = if let Some(ref sub) = self.subtree {
            let scratch_buf = RawBuf::new(&sub.cb_scratch, sub.scratch_elems);
            unsafe {
                batched_subtree_factorize_kernel::launch_unchecked::<F>(
                    client,
                    grid_2d_for_blocks(sub.num_subtrees, 1),
                    CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                    l_buf.as_arg(),
                    cb_buf.as_arg(),
                    scratch_buf.as_arg(),
                    status_buf.as_arg(),
                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                    BufferArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                    BufferArg::from_raw_parts(sub.subtree_ranges.clone(), sub.num_subtrees * 2),
                    BufferArg::from_raw_parts(sub.subtree_nodes.clone(), sub.num_nodes * 4),
                    BufferArg::from_raw_parts(
                        sub.subtree_children.clone(),
                        (sub.num_children * 2).max(2),
                    ),
                    sub.num_subtrees as u32,
                    use_plane,
                    is_f32,
                );
            }
            sub.cutoff_level
        } else {
            0
        };
        for lvl in &self.levels[start_lvl..] {
            // 2a. Zero strictly lower-triangular contribution-block tiles for this level.
            if let Some((ref chunks, num_chunks)) = lvl.zero_chunks {
                unsafe {
                    batched_zero_chunks_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(num_chunks, 1),
                        CubeDim::new_2d(32, 8),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(chunks.clone(), num_chunks * 4),
                        num_chunks as u32,
                    );
                }
            }

            // 2b. Zero-atomic extend-add: parent-centric small children + tiled large rank batches.
            if let Some(ref ext) = lvl.extend_small {
                unsafe {
                    batched_parent_extend_add_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(ext.num_parents, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        l_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                        BufferArg::from_raw_parts(ext.parent_meta.clone(), ext.num_parents * 3),
                        BufferArg::from_raw_parts(ext.child_ids.clone(), ext.num_children.max(1)),
                        ext.num_parents as u32,
                    );
                }
            }
            for &(ref tiles, num_tiles) in &lvl.extend_large_batches {
                unsafe {
                    batched_large_extend_add_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(num_tiles, 1),
                        CubeDim::new_2d(32, 8),
                        l_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                        BufferArg::from_raw_parts(tiles.clone(), num_tiles * 4),
                        num_tiles as u32,
                    );
                }
            }

            let has_batched_potrf = lvl.panel_small.is_some()
                || lvl.potrf_batched.is_some()
                || lvl.potrf_batched_64.is_some()
                || lvl.potrf_batched_128.is_some()
                || !lvl.potrf_blocked_steps.is_empty();
            let has_batched_trsm =
                lvl.trsm_batched_tiles.is_some() || lvl.trsm32_batched_tiles.is_some();
            let has_batched_syrk =
                lvl.syrk_batched_tiles.is_some() || lvl.syrk64_batched_tiles.is_some();

            let has_other_work = has_batched_potrf
                || !lvl.potrf_fallback.is_empty()
                || has_batched_trsm
                || !lvl.trsm_fallback.is_empty()
                || has_batched_syrk
                || !lvl.syrk_fallback.is_empty();

            // 2c-0. Self-contained large supernodes (`potrf -> trsm -> syrk` without inter-phase
            // barriers). When there is no other work on this level, fan out across `primary` +
            // workers directly; otherwise launch on workers concurrently with `primary`.
            if !lvl.full_fallback.is_empty() && !has_other_work {
                streams.fork_join_indexed(lvl.full_fallback.len(), |c, idx| {
                    let s = lvl.full_fallback[idx];
                    run_full_supernode(c, s, self.snode_cb_overwrite[s]);
                });
                continue;
            }
            let active_full_workers = if !lvl.full_fallback.is_empty() && streams.is_multi_stream()
            {
                let nw = lvl.full_fallback.len().min(streams.num_workers());
                for w in 0..nw {
                    streams.wait_worker_on_primary(w);
                }
                for (i, &s) in lvl.full_fallback.iter().enumerate() {
                    run_full_supernode(streams.worker(i % nw), s, self.snode_cb_overwrite[s]);
                }
                nw
            } else {
                for &s in &lvl.full_fallback {
                    run_full_supernode(client, s, self.snode_cb_overwrite[s]);
                }
                0
            };

            // 2c. Factor L_11 and solve L_21 <- L_21 * L_11^{-T}.
            let can_fan_subphases = active_full_workers == 0;
            if can_fan_subphases
                && !lvl.potrf_fallback.is_empty()
                && (lvl.potrf_fallback.len() >= 2 || has_batched_potrf)
            {
                let total_jobs = lvl.potrf_fallback.len() + usize::from(has_batched_potrf);
                streams.fork_join_indexed(total_jobs, |c, idx| {
                    if has_batched_potrf && idx == lvl.potrf_fallback.len() {
                        launch_batched_potrf(c, lvl);
                    } else {
                        let s = lvl.potrf_fallback[idx];
                        let sm = &self.symbolic.snodes[s];
                        potrf_submatrix_with_lowp::<F>(
                            c,
                            sm.ncols,
                            l_buf,
                            sm.val_offset,
                            sm.nrows,
                            sm.col_start,
                            status_buf,
                            active_lowp,
                        );
                    }
                });
            } else {
                launch_batched_potrf(client, lvl);
                for &s in &lvl.potrf_fallback {
                    let sm = &self.symbolic.snodes[s];
                    potrf_submatrix_with_lowp::<F>(
                        client,
                        sm.ncols,
                        l_buf,
                        sm.val_offset,
                        sm.nrows,
                        sm.col_start,
                        status_buf,
                        active_lowp,
                    );
                }
            }

            if can_fan_subphases
                && !lvl.trsm_fallback.is_empty()
                && (lvl.trsm_fallback.len() >= 2 || has_batched_trsm)
            {
                let total_jobs = lvl.trsm_fallback.len() + usize::from(has_batched_trsm);
                streams.fork_join_indexed(total_jobs, |c, idx| {
                    if has_batched_trsm && idx == lvl.trsm_fallback.len() {
                        launch_batched_trsm(c, lvl);
                    } else {
                        let s = lvl.trsm_fallback[idx];
                        let sm = &self.symbolic.snodes[s];
                        let m_off = sm.nrows - sm.ncols;
                        trsm_submatrix(
                            c,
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
                });
            } else {
                launch_batched_trsm(client, lvl);
                for &s in &lvl.trsm_fallback {
                    let sm = &self.symbolic.snodes[s];
                    let m_off = sm.nrows - sm.ncols;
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
            if can_fan_subphases
                && !lvl.syrk_fallback.is_empty()
                && (lvl.syrk_fallback.len() >= 2 || has_batched_syrk)
            {
                let total_jobs = lvl.syrk_fallback.len() + usize::from(has_batched_syrk);
                streams.fork_join_indexed(total_jobs, |c, idx| {
                    if has_batched_syrk && idx == lvl.syrk_fallback.len() {
                        launch_batched_syrk(c, lvl);
                    } else {
                        let s = lvl.syrk_fallback[idx];
                        let sm = &self.symbolic.snodes[s];
                        let m_off = sm.nrows - sm.ncols;
                        let syrk_beta_f32 = if self.snode_cb_overwrite[s] {
                            0.0f32
                        } else {
                            1.0f32
                        };
                        if let Some(prec) = active_lowp {
                            syrk_submatrix_lowp(
                                c,
                                prec,
                                Uplo::Lower,
                                Transpose::NoTrans,
                                m_off,
                                sm.ncols,
                                -1.0f32,
                                l_buf,
                                sm.val_offset + sm.ncols,
                                sm.nrows,
                                syrk_beta_f32,
                                cb_buf,
                                sm.cb_offset,
                                m_off,
                            );
                        } else {
                            syrk_submatrix(
                                c,
                                Uplo::Lower,
                                Transpose::NoTrans,
                                m_off,
                                sm.ncols,
                                F::new(-1.0),
                                l_buf,
                                sm.val_offset + sm.ncols,
                                sm.nrows,
                                F::new(syrk_beta_f32),
                                cb_buf,
                                sm.cb_offset,
                                m_off,
                            );
                        }
                    }
                });
            } else {
                launch_batched_syrk(client, lvl);
                for &s in &lvl.syrk_fallback {
                    let sm = &self.symbolic.snodes[s];
                    let m_off = sm.nrows - sm.ncols;
                    let syrk_beta_f32 = if self.snode_cb_overwrite[s] {
                        0.0f32
                    } else {
                        1.0f32
                    };
                    if let Some(prec) = active_lowp {
                        syrk_submatrix_lowp(
                            client,
                            prec,
                            Uplo::Lower,
                            Transpose::NoTrans,
                            m_off,
                            sm.ncols,
                            -1.0f32,
                            l_buf,
                            sm.val_offset + sm.ncols,
                            sm.nrows,
                            syrk_beta_f32,
                            cb_buf,
                            sm.cb_offset,
                            m_off,
                        );
                    } else {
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
                            F::new(syrk_beta_f32),
                            cb_buf,
                            sm.cb_offset,
                            m_off,
                        );
                    }
                }
            }

            for w in 0..active_full_workers {
                streams.wait_primary_on_worker(w);
            }
        }
    }

    /// Performs numeric sparse Cholesky factorization `P A Pᵀ = L Lᵀ` with a host-side SPD check.
    ///
    /// Executes the full GPU supernodal multifrontal factorization via
    /// [`Self::factorize_device_status`] and then reads back the device status word to verify
    /// that every diagonal pivot was strictly positive. Because all workspace buffers are
    /// pre-allocated during analysis, repeated calls on matrices sharing the same sparsity
    /// pattern (e.g., Newton or interior-point iterations) reuse the symbolic structure and
    /// device memory without reallocation.
    ///
    /// If a non-positive pivot is detected, the solver is marked unfactorized so subsequent
    /// [`Self::solve`] or [`Self::solve_mat`] calls fail cleanly with
    /// [`LibreSparseError::NotFactorized`].
    ///
    /// # References
    ///
    /// - J. W. H. Liu, *"The Multifrontal Method for Sparse Matrix Solution: Theory and Practice"*,
    ///   SIAM Review 34(1):82–109, 1992.
    /// - Y. Chen, T. A. Davis, W. W. Hager, and S. Rajamanickam, *"Algorithm 887: CHOLMOD,
    ///   Supernodal Sparse Cholesky Factorization and Update/Downdate"*, ACM TOMS 35(3), 2008.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this solver; stores the numeric Cholesky factor `L` and
    ///   marks the solver factorized upon success.
    /// - `client`: Active CubeCL compute client used to execute GPU factorization kernels and
    ///   check the device status word.
    /// - `a`: Symmetric positive-definite sparse matrix in device CSR format whose dimensions
    ///   and sparsity pattern match the symbolic analysis. Both full symmetric CSR and
    ///   lower-triangular-only CSR are supported; only lower-triangular entries (`row ≥ col`)
    ///   contribute to the factor.
    ///
    /// # Returns
    ///
    /// `Ok(())` when every pivot is strictly positive and `L` is ready for triangular solves.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or its dimension does not
    ///   match [`Self::dim`].
    /// - [`LibreSparseError::NotPositiveDefinite`] if a zero or negative diagonal pivot is
    ///   encountered during factorization.
    pub fn factorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        self.factorized = false;
        let status = self.factorize_device_status(client, a)?;
        if let Err(err) = status.check(client) {
            self.factorized = false;
            return Err(err);
        }
        self.factorized = true;
        Ok(())
    }

    /// Internal unified triangular solve on `nrhs` column-major right-hand sides.
    ///
    /// Expects `y_buf` (`n * nrhs`, `ld = n`) to already contain $P B$, and uses `work_buf`
    /// (`max_fwd_work_len * nrhs`, `ld = max_fwd_work_len`) as scratch. Overwrites `y_buf` with
    /// $y = (L L^T)^{-1} P B$.
    fn solve_permuted_in_place(
        &self,
        client: &Client,
        y_buf: RawBuf<'_>,
        work_buf: RawBuf<'_>,
        nrhs: usize,
        run_forward: bool,
        run_backward: bool,
    ) {
        let n = self.symbolic.dim();
        let l_buf = RawBuf::new(&self.l_values, self.symbolic.l_total_elems.max(1));
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let rows_len = self.symbolic.snode_rows_flat.len().max(1);
        let ld_work = self.symbolic.max_fwd_work_len.max(1);
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let sred_len = if use_plane { 1usize } else { 256usize };
        let use_batched_vec = nrhs <= SOLVE_BATCHED_MAX_NRHS;

        // 1. Forward solve L * w = P b (bottom-up across levels).
        if run_forward {
            for lvl in &self.levels {
                if let Some((ref ids, count)) = lvl.solve_small {
                    unsafe {
                        batched_fwd_snode_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(count, nrhs),
                            CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                            l_buf.as_arg(),
                            y_buf.as_arg(),
                            work_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(ids.clone(), count),
                            count as u32,
                            n as u32,
                            ld_work as u32,
                            use_plane,
                        );
                    }
                }
                if use_batched_vec {
                    if let Some((ref ids, count)) = lvl.solve_med_trsv {
                        unsafe {
                            batched_snode_trsv_kernel::launch_unchecked::<F>(
                                client,
                                grid_2d_for_blocks(count, nrhs),
                                CubeDim::new_1d(WORKGROUP_SIZE),
                                l_buf.as_arg(),
                                y_buf.as_arg(),
                                BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                BufferArg::from_raw_parts(ids.clone(), count),
                                count as u32,
                                n as u32,
                                false,
                                use_plane,
                                sred_len,
                            );
                        }
                    }
                    for &s in &lvl.solve_huge_trsv {
                        let sm = &self.symbolic.snodes[s];
                        if nrhs == 1 {
                            trsv_submatrix::<F>(
                                client,
                                Uplo::Lower,
                                Transpose::NoTrans,
                                Diag::NonUnit,
                                sm.ncols,
                                l_buf,
                                sm.val_offset,
                                sm.nrows,
                                y_buf,
                                sm.col_start,
                            );
                        } else {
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
                        }
                    }
                    if let Some((ref tiles, num_tiles)) = lvl.solve_fwd_gemv_tiles {
                        unsafe {
                            batched_snode_fwd_gemv_kernel::launch_unchecked::<F>(
                                client,
                                grid_2d_for_blocks(num_tiles, nrhs),
                                CubeDim::new_2d(
                                    SOLVE_FWD_GEMV_ROWS as u32,
                                    SOLVE_FWD_GEMV_KSLICES as u32,
                                ),
                                l_buf.as_arg(),
                                y_buf.as_arg(),
                                work_buf.as_arg(),
                                BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                BufferArg::from_raw_parts(tiles.clone(), num_tiles * 2),
                                num_tiles as u32,
                                n as u32,
                                ld_work as u32,
                            );
                        }
                    }
                } else {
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
                }

                if let Some(ref fg) = lvl.fwd_gather {
                    let blocks = fg.num_targets.div_ceil(WORKGROUP_SIZE as usize);
                    let src_len = fg.num_targets.max(1);
                    let rp_len = fg.num_targets + 1;
                    let idx_len = fg.src_indices_len.max(1);
                    unsafe {
                        level_fwd_gather_sub_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(blocks, nrhs),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            y_buf.as_arg(),
                            work_buf.as_arg(),
                            BufferArg::from_raw_parts(fg.target_rows.clone(), src_len),
                            BufferArg::from_raw_parts(fg.row_ptr.clone(), rp_len),
                            BufferArg::from_raw_parts(fg.src_indices.clone(), idx_len),
                            fg.num_targets as u32,
                            n as u32,
                            ld_work as u32,
                        );
                    }
                }
            }
        }

        if !run_backward {
            return;
        }

        // 2. Backward solve L^T * y = w (top-down across levels).
        for lvl in self.levels.iter().rev() {
            if let Some((ref ids, count)) = lvl.solve_small {
                unsafe {
                    batched_bwd_snode_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(count, nrhs),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        y_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                        BufferArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                        n as u32,
                        use_plane,
                    );
                }
            }
            if use_batched_vec {
                if let Some((ref tiles, num_tiles)) = lvl.solve_bwd_gemv_tiles {
                    unsafe {
                        batched_snode_bwd_gemv_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(num_tiles, nrhs),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            l_buf.as_arg(),
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                            BufferArg::from_raw_parts(tiles.clone(), num_tiles * 2),
                            num_tiles as u32,
                            n as u32,
                            use_plane,
                        );
                    }
                }
                if let Some((ref ids, count)) = lvl.solve_med_trsv {
                    unsafe {
                        batched_snode_trsv_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(count, nrhs),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            l_buf.as_arg(),
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(ids.clone(), count),
                            count as u32,
                            n as u32,
                            true,
                            use_plane,
                            sred_len,
                        );
                    }
                }
                for &s in &lvl.solve_huge_trsv {
                    let sm = &self.symbolic.snodes[s];
                    if nrhs == 1 {
                        trsv_submatrix::<F>(
                            client,
                            Uplo::Lower,
                            Transpose::Trans,
                            Diag::NonUnit,
                            sm.ncols,
                            l_buf,
                            sm.val_offset,
                            sm.nrows,
                            y_buf,
                            sm.col_start,
                        );
                    } else {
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
            } else {
                for &s in &lvl.solve_large {
                    let sm = &self.symbolic.snodes[s];
                    let m_off = sm.nrows - sm.ncols;
                    if m_off > 0 {
                        let blocks = m_off.div_ceil(WORKGROUP_SIZE as usize);
                        unsafe {
                            gather_u_rows_mat_kernel::launch_unchecked::<F>(
                                client,
                                grid_2d_for_blocks(blocks, nrhs),
                                CubeDim::new_1d(WORKGROUP_SIZE),
                                y_buf.as_arg(),
                                work_buf.as_arg(),
                                BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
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
    }

    /// Solves the symmetric positive-definite linear system `A x = b` using the previously
    /// computed sparse Cholesky factor (`P A Pᵀ = L Lᵀ`).
    ///
    /// Executes the complete permutation and supernodal triangular solve sequence on the GPU
    /// with **zero GPU allocations** and **zero host synchronization**:
    ///
    /// 1. Permutes the right-hand side `y = P b`.
    /// 2. Solves `L w = y` bottom-up across the elimination-tree supernode levels.
    /// 3. Solves `Lᵀ y = w` top-down across the supernode levels.
    /// 4. Applies the inverse permutation `x = Pᵀ y`.
    ///
    /// # References
    ///
    /// - J. W. H. Liu, *"The Multifrontal Method for Sparse Matrix Solution: Theory and Practice"*,
    ///   SIAM Review 34(1):82–109, 1992.
    /// - Y. Chen, T. A. Davis, W. W. Hager, and S. Rajamanickam, *"Algorithm 887: CHOLMOD,
    ///   Supernodal Sparse Cholesky Factorization and Update/Downdate"*, ACM TOMS 35(3), 2008.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver (reuses pre-allocated device
    ///   permutation and forward-solve scratch buffers).
    /// - `client`: Active CubeCL compute client.
    /// - `b`: Right-hand side device vector of length [`Self::dim`].
    /// - `x`: Output device vector of length [`Self::dim`] overwritten with the solution.
    ///
    /// # Returns
    ///
    /// `Ok(())` after enqueueing all solve kernels on `client`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] or
    ///   [`Self::factorize_device_status`] has not succeeded yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len()` or `x.len()` does not equal
    ///   [`Self::dim`].
    pub fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseCholesky"));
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
        let permute_in = |perm_dev: &Handle| unsafe {
            permute_mat_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(blocks, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                BufferArg::from_raw_parts(b.handle().clone(), n),
                y_buf.as_arg(),
                BufferArg::from_raw_parts(perm_dev.clone(), n),
                n as u32,
                n as u32,
                n as u32,
            );
        };
        permute_in(&self.perm_dev);

        let mut graph = core::mem::take(&mut self.solve_graph);
        let needs_clean_fallback = graph.execute_or_replay(client, self.graph_capture, || {
            self.solve_permuted_in_place(client, y_buf, work_buf, 1, true, true);
        });
        self.solve_graph = graph;
        if needs_clean_fallback {
            permute_in(&self.perm_dev);
            self.solve_permuted_in_place(client, y_buf, work_buf, 1, true, true);
        }

        // x = P^T * y
        unsafe {
            permute_mat_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(blocks, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                y_buf.as_arg(),
                BufferArg::from_raw_parts(x.handle().clone(), n),
                BufferArg::from_raw_parts(self.inv_perm_dev.clone(), n),
                n as u32,
                n as u32,
                n as u32,
            );
        }

        Ok(())
    }

    /// Solves the multi-right-hand-side system `A X = B` for column-major [`DenseMatrix`]es.
    ///
    /// Applies the supernodal forward (`L W = P B`) and backward (`Lᵀ Y = W`) triangular solves
    /// simultaneously across all `nrhs = b.ncols()` right-hand sides, switching automatically
    /// from batched matrix-vector kernels for small `nrhs` to BLAS-3 TRSM/GEMM kernels on large
    /// supernodes when `nrhs` is large, and finishes with `X = Pᵀ Y`.
    ///
    /// # References
    ///
    /// - Y. Chen, T. A. Davis, W. W. Hager, and S. Rajamanickam, *"Algorithm 887: CHOLMOD,
    ///   Supernodal Sparse Cholesky Factorization and Update/Downdate"*, ACM TOMS 35(3), 2008.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `b`: Column-major right-hand side matrix `B` of dimensions `n × nrhs`, where
    ///   `n == self.dim()`.
    /// - `x`: Column-major output matrix `X` of dimensions `n × nrhs` overwritten with the
    ///   solution.
    ///
    /// # Returns
    ///
    /// `Ok(())` after enqueueing the batched multi-RHS solve on `client`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if the solver has not been factorized yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != self.dim()`,
    ///   `x.nrows() != self.dim()`, or `b.ncols() != x.ncols()`.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseCholesky"));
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
            permute_mat_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(blocks, nrhs),
                CubeDim::new_1d(WORKGROUP_SIZE),
                b.raw_buf().as_arg(),
                y_buf.as_arg(),
                BufferArg::from_raw_parts(self.perm_dev.clone(), n),
                n as u32,
                b.ld() as u32,
                n as u32,
            );
        }

        self.solve_permuted_in_place(client, y_buf, work_buf, nrhs, true, true);

        // X = P^T * Y
        unsafe {
            permute_mat_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(blocks, nrhs),
                CubeDim::new_1d(WORKGROUP_SIZE),
                y_buf.as_arg(),
                x.raw_buf().as_arg(),
                BufferArg::from_raw_parts(self.inv_perm_dev.clone(), n),
                n as u32,
                n as u32,
                x.ld() as u32,
            );
        }

        Ok(())
    }

    /// Compute $Z = L^{-1} P B$ (forward solve in permuted coordinates only, no $L^T$ or $P^T$).
    ///
    /// Used by distributed Nested Dissection Schur complement assembly since
    /// $B^T A^{-1} B = (L^{-1} P B)^T (L^{-1} P B) = Z^T Z$.
    pub(crate) fn forward_solve_permuted_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        z: &mut DenseMatrix<F>,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseCholesky"));
        }
        let n = self.symbolic.dim();
        let nrhs = b.ncols();
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        let elem_bytes = size_of::<F>();
        let ld_work = self.symbolic.max_fwd_work_len.max(1);
        let work_len = ld_work * nrhs;
        let work_handle = client.empty(work_len * elem_bytes);
        let work_buf = RawBuf::new(&work_handle, work_len);

        let blocks = n.div_ceil(WORKGROUP_SIZE as usize);
        unsafe {
            permute_mat_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(blocks, nrhs),
                CubeDim::new_1d(WORKGROUP_SIZE),
                b.raw_buf().as_arg(),
                z.raw_buf().as_arg(),
                BufferArg::from_raw_parts(self.perm_dev.clone(), n),
                n as u32,
                b.ld() as u32,
                z.ld() as u32,
            );
        }

        self.solve_permuted_in_place(client, z.raw_buf(), work_buf, nrhs, true, false);
        Ok(())
    }

    /// Constrained-ordering multifrontal symbolic analysis for [`crate::SparseSchurSolver`]
    /// (`SchurFactorKind::Cholesky`).
    pub(crate) fn analyze_schur_pattern(
        client: &Client,
        a: &CsrMatrix<F>,
        row_ptr: &[i32],
        col_ind: &[i32],
        interior_indices: &[usize],
        schur_indices: &[usize],
        ordering: Ordering,
    ) -> Result<Self> {
        let symbolic = SymbolicCholesky::analyze_schur_with_config(
            a.nrows(),
            row_ptr,
            col_ind,
            interior_indices,
            schur_indices,
            ordering,
            SupernodeConfig::default(),
        )?;
        let mut solver = Self::from_symbolic(client, symbolic);
        solver.expected_pattern_id = Some(a.pattern_id());
        Ok(solver)
    }

    /// Numerically eliminate interior DOFs via multifrontal Cholesky and write the exact
    /// symmetrized Schur complement `S = A₂₂ - A₂₁ A₁₁⁻¹ A₁₂` into `schur_out`.
    pub(crate) fn factorize_schur_to_dense(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        schur_out: &mut DenseMatrix<F>,
    ) -> Result<()> {
        let n2 = self.symbolic.schur_dim;
        debug_assert!(n2 > 0);
        debug_assert_eq!(schur_out.nrows(), n2);
        debug_assert_eq!(schur_out.ncols(), n2);

        self.factorized = false;
        let status = self.factorize_device_status(client, a)?;

        let s_root = self
            .symbolic
            .snodes
            .last()
            .expect("schur symbolic plan must have a root supernode");
        let l_len = self.symbolic.l_total_elems.max(1);
        let l_buf = RawBuf::new(&self.l_values, l_len);
        let gx = n2.div_ceil(16) as u32;
        unsafe {
            symmetrize_lower_snode_to_dense_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(gx, gx, 1),
                CubeDim::new_2d(16, 16),
                l_buf.as_arg(),
                s_root.val_offset as u32,
                n2 as u32,
                schur_out.raw_buf().as_arg(),
                schur_out.ld() as u32,
            );
        }

        if let Err(err) = status.check(client) {
            self.factorized = false;
            return Err(err);
        }
        self.factorized = true;
        Ok(())
    }

    /// Forward Schur elimination: `g_S = b₂ - A₂₁ A₁₁⁻¹ b₁` in a single bottom-up interior sweep.
    pub(crate) fn forward_eliminate_schur(
        &mut self,
        client: &Client,
        b: &DeviceVec<F>,
    ) -> Result<DeviceVec<F>> {
        let n = self.symbolic.dim();
        let n2 = self.symbolic.schur_dim;
        let n1 = n - n2;
        let y_buf = RawBuf::new(&self.perm_vec, n);
        let work_buf = RawBuf::new(&self.fwd_work, self.symbolic.max_fwd_work_len.max(1));
        let blocks = n.div_ceil(WORKGROUP_SIZE as usize);

        unsafe {
            permute_mat_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(blocks, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                BufferArg::from_raw_parts(b.handle().clone(), n),
                y_buf.as_arg(),
                BufferArg::from_raw_parts(self.perm_dev.clone(), n),
                n as u32,
                n as u32,
                n as u32,
            );
        }

        self.solve_permuted_in_place(client, y_buf, work_buf, 1, true, false);

        let g_s = DeviceVec::<F>::uninit(client, n2);
        let (cc2, cd2) = launch_config_1d(n2);
        unsafe {
            copy_subslice_kernel::launch_unchecked::<F>(
                client,
                cc2,
                cd2,
                y_buf.as_arg(),
                n1 as u32,
                g_s.as_array_arg(),
                0u32,
                n2 as u32,
            );
        }
        Ok(g_s)
    }

    /// Back-substitute solved Schur vector `x2` to recover `x_full = [A₁₁⁻¹(b₁ - A₁₂ x₂); x₂]`.
    pub(crate) fn back_substitute_schur(
        &mut self,
        client: &Client,
        b: &DeviceVec<F>,
        x2: &DeviceVec<F>,
        x_full: &mut DeviceVec<F>,
    ) -> Result<()> {
        let n = self.symbolic.dim();
        let n2 = self.symbolic.schur_dim;
        let n1 = n - n2;
        let y_buf = RawBuf::new(&self.perm_vec, n);
        let work_buf = RawBuf::new(&self.fwd_work, self.symbolic.max_fwd_work_len.max(1));
        let blocks = n.div_ceil(WORKGROUP_SIZE as usize);

        // 1. y = P * b, then forward solve L_11 y_1 = P_1 b_1 on interior levels.
        unsafe {
            permute_mat_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(blocks, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                BufferArg::from_raw_parts(b.handle().clone(), n),
                y_buf.as_arg(),
                BufferArg::from_raw_parts(self.perm_dev.clone(), n),
                n as u32,
                n as u32,
                n as u32,
            );
        }
        self.solve_permuted_in_place(client, y_buf, work_buf, 1, true, false);

        // 2. Overwrite y[n1..n] = x2, then backward solve L_11^T x_1 = y_1 - L_21^T x2.
        let (cc2, cd2) = launch_config_1d(n2);
        unsafe {
            copy_subslice_kernel::launch_unchecked::<F>(
                client,
                cc2,
                cd2,
                x2.as_array_arg(),
                0u32,
                y_buf.as_arg(),
                n1 as u32,
                n2 as u32,
            );
        }
        self.solve_permuted_in_place(client, y_buf, work_buf, 1, false, true);

        // 3. Unpermute x_full = P^T * y (writes both interior x1 and Schur x2).
        unsafe {
            permute_mat_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(blocks, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                y_buf.as_arg(),
                BufferArg::from_raw_parts(x_full.handle().clone(), n),
                BufferArg::from_raw_parts(self.inv_perm_dev.clone(), n),
                n as u32,
                n as u32,
                n as u32,
            );
        }
        Ok(())
    }
}

impl<F: Float + CubeElement + num_traits::Float> crate::traits::DirectSolver<F>
    for SparseCholesky<F>
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.is_factorized()
    }

    fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        SparseCholesky::solve(self, client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        SparseCholesky::solve_mat(self, client, b, x)
    }
}
