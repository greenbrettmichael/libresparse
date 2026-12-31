//! GPU supernodal / multifrontal sparse symmetric indefinite `L D Lᵀ` direct solver
//! ([`SparseLdlt`]) with intra-supernode `1×1` / `2×2` Bunch–Kaufman pivoting, optional symmetric
//! equilibration and static regularization, and exact Sylvester inertia reporting.
//!
//! Computes `P A Pᵀ = L D Lᵀ` (or `P (D_s A D_s) Pᵀ = L D Lᵀ` when symmetric equilibration is
//! enabled), where `L` is unit lower-triangular and `D` is block-diagonal with `1×1` and `2×2`
//! symmetric blocks, and solves `A x = b` or `A X = B` entirely on the GPU:
//! - **Designed for symmetric indefinite systems**: KKT / saddle-point matrices with zero diagonal
//!   blocks (quadratic programming, interior-point optimization, Stokes / incompressible fluid
//!   flow), Helmholtz / acoustic operators, and shift-invert symmetric eigensolvers (`A - σ B`).
//! - **Exact inertia reporting ([`Inertia`])**: counts positive, negative, and zero eigenvalues of
//!   `D`, matching the eigenvalue signs of `A` by Sylvester's Law of Inertia (preserved under
//!   symmetric congruence scaling `D_s A D_s`).
//! - **Analyze-once, refactorize-many**: reuses [`SymbolicCholesky`] across arbitrarily many
//!   numeric factorizations by performing intra-supernode symmetric pivot permutations `P_s` that
//!   preserve the static fill pattern, with **zero GPU workspace allocations** and **zero host
//!   synchronization** during [`SparseLdlt::factorize_device_status`] and [`SparseLdlt::solve`].
//! - **Zero floating-point atomics** and portable across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//!
//! For strictly symmetric positive definite (SPD) systems, [`crate::SparseCholesky`] avoids
//! pivoting overhead and is typically faster.

use core::marker::PhantomData;
use core::mem::size_of;
use std::collections::BTreeMap;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::plane_reduce_params;
use crate::blas2::trsv_submatrix;
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Transpose, Uplo};
use crate::equilibration::{
    EquilibrationConfig, EquilibrationMethod, equilibrate_csr, scale_csr_values_into_handle,
    scale_vec_with_device_factors,
};
use crate::error::{LibreSparseError, Result};
use crate::ordering::Ordering;
use crate::sparse_cholesky::{
    CachedGraph, copy_subslice_kernel, default_graph_capture,
    symmetrize_lower_snode_to_dense_kernel,
};
use crate::stream::StreamPool;
use crate::symbolic::{SupernodeConfig, SymbolicCholesky};
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d};

const SMALL_SNODE_COLS: usize = 32;
const SMALL_SMEM_STRIDE: usize = SMALL_SNODE_COLS + 1;
const BK_SMEM_THREADS: usize = 256;
const BK_SMEM_COLS_F32_HI: usize = 128;
const BK_SMEM_COLS_F32_LO: usize = 116;
const BK_SMEM_COLS_F32_MIN: usize = 80;
const BK_SMEM_COLS_F64_HI: usize = 104;
const BK_SMEM_COLS_F64_LO: usize = 84;
const BK_SMEM_COLS_F64_MED: usize = 64;
const BK_SMEM_COLS_F64_MIN: usize = 56;
const BK_PANEL_NB_F64_LO: usize = 16;
const BK_PANEL_NB_F64_HI: usize = 24;
const BK_PANEL_NB_F32: usize = 40;
const BK_TRAIL16_MAX_TRAIL: usize = 192;
const BK_TRAIL16_SMEM: usize = 16 * 17; // 272 elements (16 x 16 padded, <= 4.4 KB total in f64)
const SCHUR16_TILE: usize = 16;
const SCHUR16_STRIDE: usize = SCHUR16_TILE + 1;
const SCHUR16_SMEM: usize = 16 * SCHUR16_STRIDE; // 272 elements (16 x 16 padded, <= 4.4 KB total in f64)
const SCHUR_HALF_SMEM: usize = 16 * SMALL_SMEM_STRIDE; // 528 elements (32 x 16 padded)
const SCHUR64_TILE: usize = 64;
const SCHUR64_STRIDE: usize = SCHUR64_TILE + 1;
const SCHUR64_K: usize = 16;
const SCHUR64_SMEM: usize = SCHUR64_K * SCHUR64_STRIDE; // 1040 elements (64 x 16 padded, 16.6 KB total in f64)
const BATCHED_SCHUR_MAX_MOFF: usize = 384;
const SMALL_CB_MOFF: usize = 64;
const SMALL_CB_MOFF_K16: usize = 80;
const PARENT_EXTEND_MAX_MOFF: usize = 192;
const SUBTREE_MAX_NODES: usize = 24;
const SUBTREE_MIN_ROOTS: usize = 64;
const SOLVE_APEX_SMALL_COLS: usize = 64;
const SOLVE_TRSV_MAX_COLS: usize = 512;
const SOLVE_TRSV_PANEL: usize = 32;
const SOLVE_TRSV_SMEM_STRIDE: usize = SOLVE_TRSV_PANEL + 1;
const SOLVE_MED_FUSE_MAX_MOFF: usize = 256;
const SOLVE_FWD_GEMV_ROWS: usize = 128;
const SOLVE_FWD_GEMV_KSTEP: usize = 128;
const SOLVE_BWD_GEMV_COLS: usize = 16;
const ZERO_CHUNK_ELEMS: usize = 4096;
const MAX_GRID_X: usize = 32_768;

/// Sylvester inertia of a symmetric matrix `A`: counts of strictly positive, strictly negative,
/// and zero eigenvalues.
///
/// Computed directly from the `1×1` and `2×2` block-diagonal pivots of `D` during
/// [`SparseLdlt::factorize`] (`P A Pᵀ = L D Lᵀ`). By Sylvester's Law of Inertia, these counts
/// equal the eigenvalue signs of `A` (and remain invariant under symmetric congruence scaling
/// `D_s A D_s`). Used by interior-point optimization (checking KKT second-order sufficiency
/// `(n_primal, n_dual, 0)`) and shift-invert eigenvalue solvers (counting eigenvalues below a
/// shift `σ`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Inertia {
    /// Number of strictly positive eigenvalues of `D`.
    pub positive: usize,
    /// Number of strictly negative eigenvalues of `D`.
    pub negative: usize,
    /// Number of zero / singular pivots encountered in `D`.
    pub zero: usize,
}

/// Configuration for [`SparseLdlt`] symbolic analysis and numeric Bunch–Kaufman factorization.
///
/// Controls the Bunch–Kaufman pivoting stability threshold, singular-pivot detection and optional
/// Clarabel/OSQP-style static diagonal regularization, supernode amalgamation, and optional
/// symmetric equilibration.
#[derive(Debug, Clone, Copy)]
pub struct LdltConfig {
    /// Bunch–Kaufman pivoting threshold `α ∈ (0, 0.6404]` (default: `0.01`, matching PARDISO and
    /// HSL MA57 sparse indefinite defaults).
    ///
    /// Larger values (up to `(1 + sqrt(17)) / 8 ≈ 0.6404`) enforce stricter element-growth bounds
    /// at the cost of selecting more `2×2` pivots; smaller values favor faster `1×1` pivots when
    /// diagonals are well-conditioned.
    pub pivot_threshold: f64,
    /// Pivot columns whose maximum entry magnitude is `≤ zero_pivot_tol` are classified as
    /// singular (or replaced via `static_reg` when `static_reg > 0.0`). Default: `1e-13`.
    pub zero_pivot_tol: f64,
    /// Optional Clarabel / OSQP-style static diagonal regularization applied whenever a pivot
    /// column has norm `≤ zero_pivot_tol` (default: `0.0`, disabled).
    ///
    /// When strictly positive, a singular pivot is perturbed to `+static_reg` (if the diagonal is
    /// `≥ 0`) or `-static_reg` (if the diagonal is `< 0`), keeping KKT factorizations nonsingular
    /// in interior-point and ADMM QP solvers.
    pub static_reg: f64,
    /// Relaxed supernode amalgamation settings ([`SupernodeConfig`]) used during symbolic
    /// analysis.
    pub supernode: SupernodeConfig,
    /// Optional symmetric equilibration (`D_s A D_s`) applied before numeric factorization and
    /// undone automatically during solve (default: [`EquilibrationMethod::None`]).
    ///
    /// Always runs in symmetric congruence mode (`D_r = D_c = D_s`), preserving symmetry and exact
    /// Sylvester [`Inertia`]. Recommended ([`EquilibrationMethod::RuizInf`] or
    /// [`EquilibrationMethod::Mc64`]) for badly scaled KKT and saddle-point systems.
    pub equilibration: EquilibrationMethod,
}

impl Default for LdltConfig {
    fn default() -> Self {
        Self {
            pivot_threshold: 0.01,
            zero_pivot_tol: 1e-13,
            static_reg: 0.0,
            supernode: SupernodeConfig {
                max_amalg_zeros: 16,
                relax_cols: 12,
                max_snode_cols: 256,
                max_fill_ratio: 0.10,
            },
            equilibration: EquilibrationMethod::None,
        }
    }
}

/// Device-resident inertia counter buffer (`[positive, negative, zero]` stored as three `u32`
/// elements) returned by [`SparseLdlt::factorize_device_status`].
///
/// Allows callers to enqueue numeric factorization without blocking the host and inspect the
/// resulting Sylvester [`Inertia`] lazily via [`Self::read_inertia`].
pub struct LdltInertiaStatus {
    handle: Handle,
    _marker: PhantomData<()>,
}

impl LdltInertiaStatus {
    /// Allocate a zero-initialized `[0, 0, 0]` device inertia status buffer.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to allocate the 3-element `u32` device buffer.
    ///
    /// # Returns
    /// A new [`LdltInertiaStatus`] initialized to zero counts on the device.
    pub fn zero(client: &Client) -> Self {
        let handle = client.create_from_slice(u32::as_bytes(&[0u32, 0u32, 0u32]));
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn from_handle(handle: Handle) -> Self {
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Synchronize and read the computed Sylvester [`Inertia`] back to the host.
    ///
    /// # Parameters
    /// - `&self`: Device-resident inertia buffer populated by
    ///   [`SparseLdlt::factorize_device_status`].
    /// - `client`: CubeCL compute client associated with the device owning this buffer.
    ///
    /// # Returns
    /// The host-side [`Inertia`] (`positive`, `negative`, `zero` eigenvalue counts).
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading the 3-element status buffer from the GPU
    ///   fails or returns fewer than 3 `u32` values.
    pub fn read_inertia(&self, client: &Client) -> Result<Inertia> {
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let s = u32::from_bytes(&bytes);
        if s.len() < 3 {
            return Err(LibreSparseError::DeviceError(
                "short LdltInertiaStatus read".to_string(),
            ));
        }
        Ok(Inertia {
            positive: s[0] as usize,
            negative: s[1] as usize,
            zero: s[2] as usize,
        })
    }
}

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
fn zero_l_and_inertia_kernel<F: Float>(l_values: &mut [F], inertia: &mut [u32], len: u32) {
    if ABSOLUTE_POS < 3 {
        inertia[ABSOLUTE_POS] = 0u32;
    }
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = len as usize;
    while i < limit {
        l_values[i] = F::new(0.0_f32);
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn init_l_and_inertia_kernel<F: Float>(
    a_values: &[F],
    l_init_src: &[u32],
    l_values: &mut [F],
    inertia: &mut [u32],
    len: u32,
) {
    if ABSOLUTE_POS < 3 {
        inertia[ABSOLUTE_POS] = 0u32;
    }
    let zero = F::new(0.0_f32);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = len as usize;
    while i < limit {
        let src = l_init_src[i];
        if src == 0xffff_ffffu32 {
            l_values[i] = zero;
        } else {
            l_values[i] = a_values[src as usize];
        }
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

#[cube(launch_unchecked)]
fn batched_zero_chunks_kernel<F: Float>(cb: &mut [F], chunks: &[u32], num_chunks: u32) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_chunks as usize {
        terminate!();
    }
    let base = chunks[bidx * 2] as usize;
    let len = chunks[bidx * 2 + 1] as usize;
    let mut i = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while i < len {
        cb[base + i] = F::new(0.0_f32);
        i += stride;
    }
}

/// Parent-centric extend-add (`c_moff <= 128`, zero float atomics) with SMEM-cached
/// `child_rel_maps`, zero-div/mod coalesced lower-triangle scatter, and optional fused CB zeroing
/// encoded in bit 31 of `parent_meta[pidx * 3]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ldlt_parent_extend_add_kernel<F: Float>(
    l_values: &mut [F],
    cb: &mut [F],
    snode_meta: &[u32],
    child_rel_maps: &[u32],
    parent_meta: &[u32],
    child_ids: &[u32],
    num_parents: u32,
    #[comptime] need_storage_sync: bool,
) {
    let pidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if pidx >= num_parents as usize {
        terminate!();
    }
    let p_raw = parent_meta[pidx * 3];
    let zero_cb = (p_raw & 0x8000_0000u32) != 0u32;
    let p = (p_raw & 0x7fff_ffffu32) as usize;
    let c_start = parent_meta[pidx * 3 + 1] as usize;
    let c_count = parent_meta[pidx * 3 + 2] as usize;

    let p_base = p * 8;
    let p_ncols = snode_meta[p_base + 1] as usize;
    let p_nrows = snode_meta[p_base + 2] as usize;
    let p_val_off = snode_meta[p_base + 3] as usize;
    let p_cb_off = snode_meta[p_base + 4] as usize;
    let p_moff = p_nrows - p_ncols;

    let tid = UNIT_POS_X as usize;
    let nthreads = CUBE_DIM_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;

    let mut s_rel = Shared::<[u32]>::new_slice(comptime!(PARENT_EXTEND_MAX_MOFF));

    if zero_cb && p_moff > 0 {
        let total = p_moff * p_moff;
        let mut zi = tid;
        while zi < total {
            cb[p_cb_off + zi] = F::new(0.0_f32);
            zi += nthreads;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
    }

    let mut ci = 0usize;
    while ci < c_count {
        let cid_raw = c_start + ci;
        let cid_idx = if cid_raw < child_ids.len() {
            cid_raw
        } else {
            0usize
        };
        let c = child_ids[cid_idx] as usize;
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
        let c_moff = c_nrows - c_ncols;

        if tid < c_moff && tid < PARENT_EXTEND_MAX_MOFF {
            s_rel[tid] = child_rel_maps[c_rel_off + tid];
        }
        sync_cube();

        if c_moff <= 16usize {
            let ic = tid & 15usize;
            let jc = tid >> 4usize;
            if ic < c_moff && jc < c_moff && ic >= jc {
                let ip = s_rel[ic] as usize;
                let jp = s_rel[jc] as usize;
                let val = cb[c_cb_off + ic + jc * c_moff];
                let r_dst = if ip >= jp { ip } else { jp };
                let c_dst = if ip >= jp { jp } else { ip };
                if c_dst < p_ncols {
                    l_values[p_val_off + r_dst + c_dst * p_nrows] += val;
                } else {
                    cb[p_cb_off + (r_dst - p_ncols) + (c_dst - p_ncols) * p_moff] += val;
                }
            }
        } else {
            let mut jc = warp;
            while jc < c_moff {
                let jc_safe = if jc < PARENT_EXTEND_MAX_MOFF {
                    jc
                } else {
                    0usize
                };
                let jp = s_rel[jc_safe] as usize;
                let col_off = c_cb_off + jc * c_moff;
                let mut ic = jc + lane;
                while ic < c_moff {
                    let ic_safe = if ic < PARENT_EXTEND_MAX_MOFF {
                        ic
                    } else {
                        0usize
                    };
                    let ip = s_rel[ic_safe] as usize;
                    let val = cb[col_off + ic];
                    let r_dst = if ip >= jp { ip } else { jp };
                    let c_dst = if ip >= jp { jp } else { ip };
                    if c_dst < p_ncols {
                        l_values[p_val_off + r_dst + c_dst * p_nrows] += val;
                    } else {
                        cb[p_cb_off + (r_dst - p_ncols) + (c_dst - p_ncols) * p_moff] += val;
                    }
                    ic += 32usize;
                }
                jc += 8usize;
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        ci += 1;
    }
}

/// Tiled conflict-free large extend-add (zero float atomics).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ldlt_large_extend_add_kernel<F: Float>(
    l_values: &mut [F],
    cb: &mut [F],
    snode_meta: &[u32],
    child_rel_maps: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let c = tiles[tidx * 4] as usize;
    let p = tiles[tidx * 4 + 1] as usize;
    let i0 = tiles[tidx * 4 + 2] as usize;
    let j0 = tiles[tidx * 4 + 3] as usize;

    let c_base = c * 8;
    let c_ncols = snode_meta[c_base + 1] as usize;
    let c_nrows = snode_meta[c_base + 2] as usize;
    let c_cb_off = snode_meta[c_base + 4] as usize;
    let c_rel_off = snode_meta[c_base + 6] as usize;
    let c_moff = c_nrows - c_ncols;

    let p_base = p * 8;
    let p_ncols = snode_meta[p_base + 1] as usize;
    let p_nrows = snode_meta[p_base + 2] as usize;
    let p_val_off = snode_meta[p_base + 3] as usize;
    let p_cb_off = snode_meta[p_base + 4] as usize;
    let p_moff = p_nrows - p_ncols;

    let ic = i0 + UNIT_POS_X as usize;
    let jc = j0 + UNIT_POS_Y as usize;
    if ic < c_moff && jc < c_moff && ic >= jc {
        let ip = child_rel_maps[c_rel_off + ic] as usize;
        let jp = child_rel_maps[c_rel_off + jc] as usize;
        let val = cb[c_cb_off + ic + jc * c_moff];
        let r_dst = if ip >= jp { ip } else { jp };
        let c_dst = if ip >= jp { jp } else { ip };
        if c_dst < p_ncols {
            let dst = p_val_off + r_dst + c_dst * p_nrows;
            l_values[dst] += val;
        } else {
            let dst = p_cb_off + (r_dst - p_ncols) + (c_dst - p_ncols) * p_moff;
            cb[dst] += val;
        }
    }
}

/// Helper: symmetric swap of rows/cols `(a, b)` (`a < b`) in lower-triangular SMEM `s[c * smem_stride + r]`,
/// including already-factored unit-lower columns `0..a` and `s_perm[a] <-> s_perm[b]`.
#[cube]
fn smem_sym_swap<F: Float>(
    s: &mut Shared<[F]>,
    s_perm: &mut Shared<[u32]>,
    a: usize,
    b: usize,
    k: usize,
    tid: usize,
    #[comptime] smem_stride: usize,
) {
    if tid == 0 {
        // Swap diagonals.
        let da = s[a * smem_stride + a];
        let db = s[b * smem_stride + b];
        s[a * smem_stride + a] = db;
        s[b * smem_stride + b] = da;
        // Swap permutation entries.
        let pa = s_perm[a];
        let pb = s_perm[b];
        s_perm[a] = pb;
        s_perm[b] = pa;
    }
    // Swap already-factored L rows a and b for columns 0..a.
    if tid < a {
        let la = s[tid * smem_stride + a];
        let lb = s[tid * smem_stride + b];
        s[tid * smem_stride + a] = lb;
        s[tid * smem_stride + b] = la;
    }
    // Swap between a+1..b: F[i, a] <-> F[b, i].
    if tid > a && tid < b {
        let va = s[a * smem_stride + tid];
        let vb = s[tid * smem_stride + b];
        s[a * smem_stride + tid] = vb;
        s[tid * smem_stride + b] = va;
    }
    // Swap below b (b+1..k): F[i, a] <-> F[i, b].
    if tid > b && tid < k {
        let va = s[a * smem_stride + tid];
        let vb = s[b * smem_stride + tid];
        s[a * smem_stride + tid] = vb;
        s[b * smem_stride + tid] = va;
    }
}

/// Shared-memory `<= max_k x max_k` (`max_k <= 32`) Bunch–Kaufman helper ($P_s F_{00} P_s^T = L_s D_s L_s^T$)
/// for 1 warp (32 threads). When `use_plane` is enabled, the caller loads full symmetric `F_00`
/// into `sm` (own row `tid`) and this helper runs exclusively in warp 0 (`tid < 32`) with strictly
/// own-row SMEM accesses and warp shuffles — **zero `sync_cube()` barriers** inside the `j` loop,
/// followed by one final `sync_cube()`. Accumulates inertia counts into `s_ctrl[3..6]` (caller
/// zeroes once per CTA) and pre-populates `s_inv_d[0..k]` with `1 / d` (1x1) or `1 / det` (2x2).
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn smem_bk_factorize_32<F: Float>(
    sm: &mut Shared<[F]>,
    s_perm: &mut Shared<[u32]>,
    s_d_diag: &mut Shared<[F]>,
    s_d_sub: &mut Shared<[F]>,
    s_d_type: &mut Shared<[u32]>,
    s_ctrl: &mut Shared<[u32]>,
    s_inv_d: &mut Shared<[F]>,
    k: usize,
    tid: usize,
    alpha: F,
    zero_tol: F,
    static_reg: F,
    #[comptime] use_plane: bool,
    #[comptime] max_k: usize,
    #[comptime] smem_stride: usize,
) {
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    if comptime!(use_plane) {
        if tid < 32usize {
            let mut my_perm = tid as u32;
            let mut my_d_diag = zero;
            let mut my_d_sub = zero;
            let mut my_d_type = 0u32;
            let mut my_inv_d = zero;
            let mut pos_cnt = 0u32;
            let mut neg_cnt = 0u32;
            let mut zero_cnt = 0u32;

            let mut j = 0usize;
            while j < k {
                let j_safe = if j < max_k { j } else { 0usize };
                let j1_safe = if j + 1 < max_k { j + 1 } else { 0usize };
                let mut mode = 0u32;
                let mut sw_a = j;
                let mut sw_b = j;

                let col_j_val = if tid < k {
                    sm[j_safe * smem_stride + tid]
                } else {
                    zero
                };
                let d_jj = plane_shuffle(col_j_val, j as u32);
                let ajj = F::abs(d_jj);
                let v = if tid > j && tid < k {
                    F::abs(col_j_val)
                } else {
                    F::new(-1.0_f32)
                };
                let wmax = plane_max(v);
                let cand = if v == wmax && tid > j && tid < k {
                    tid as u32
                } else {
                    k as u32
                };
                let r_u32 = plane_min(cand);
                let omega1 = if j + 1 < k { wmax } else { zero };
                let r = if j + 1 < k { r_u32 as usize } else { j };
                let r_safe = if r < max_k { r } else { 0usize };
                let max_col = if omega1 > ajj { omega1 } else { ajj };

                if max_col > zero_tol {
                    if ajj >= alpha * omega1 && ajj > zero_tol {
                        mode = 1u32;
                    } else {
                        let col_r_val = if tid < k {
                            sm[r_safe * smem_stride + tid]
                        } else {
                            zero
                        };
                        let vr = if tid >= j && tid < k && tid != r {
                            F::abs(col_r_val)
                        } else {
                            zero
                        };
                        let omega_r = plane_max(vr);
                        let d_rr = plane_shuffle(col_r_val, r as u32);
                        let arr = F::abs(d_rr);
                        if arr >= alpha * omega_r && arr > zero_tol {
                            mode = 1u32;
                            sw_a = j;
                            sw_b = r;
                        } else {
                            mode = 2u32;
                            sw_a = j + 1;
                            sw_b = r;
                        }
                    }
                }

                if sw_a != sw_b {
                    // Own-row symmetric permutation P * A * P^T (rows a <-> b across all cols 0..k,
                    // then cols a <-> b locally within own row tid >= j) + my_perm swap.
                    let mut c = 0usize;
                    while c < k {
                        let val = if tid < k {
                            sm[c * smem_stride + tid]
                        } else {
                            zero
                        };
                        let va = plane_shuffle(val, sw_a as u32);
                        let vb = plane_shuffle(val, sw_b as u32);
                        if tid == sw_a {
                            sm[c * smem_stride + tid] = vb;
                        } else if tid == sw_b {
                            sm[c * smem_stride + tid] = va;
                        }
                        c += 1;
                    }
                    if tid >= j && tid < k {
                        let pa = sw_a * smem_stride + tid;
                        let pb = sw_b * smem_stride + tid;
                        let tmp = sm[pa];
                        sm[pa] = sm[pb];
                        sm[pb] = tmp;
                    }
                    let pa = plane_shuffle(my_perm, sw_a as u32);
                    let pb = plane_shuffle(my_perm, sw_b as u32);
                    if tid == sw_a {
                        my_perm = pb;
                    } else if tid == sw_b {
                        my_perm = pa;
                    }
                }

                if mode == 0u32 {
                    let col_j = if tid < k {
                        sm[j_safe * smem_stride + tid]
                    } else {
                        zero
                    };
                    let diag_orig = plane_shuffle(col_j, j as u32);
                    if static_reg > zero {
                        let reg = if diag_orig < zero {
                            zero - static_reg
                        } else {
                            static_reg
                        };
                        if tid == j {
                            my_d_diag = reg;
                            my_d_sub = zero;
                            my_d_type = 1u32;
                            my_inv_d = one / reg;
                        }
                        if tid == 0 {
                            if reg > zero {
                                pos_cnt += 1u32;
                            } else {
                                neg_cnt += 1u32;
                            }
                        }
                    } else {
                        if tid == j {
                            my_d_diag = zero;
                            my_d_sub = zero;
                            my_d_type = 0u32;
                            my_inv_d = zero;
                        }
                        if tid == 0 {
                            zero_cnt += 1u32;
                        }
                    }
                    if tid == j {
                        sm[j_safe * smem_stride + j_safe] = one;
                    } else if tid > j && tid < k {
                        sm[j_safe * smem_stride + tid] = zero;
                    }
                    j += 1;
                } else if mode == 1u32 {
                    let col_j = if tid < k {
                        sm[j_safe * smem_stride + tid]
                    } else {
                        zero
                    };
                    let d = plane_shuffle(col_j, j as u32);
                    let inv0 = if tid == 0 { one / d } else { zero };
                    let inv_d = plane_shuffle(inv0, 0u32);
                    if tid == j {
                        my_d_diag = d;
                        my_d_sub = zero;
                        my_d_type = 1u32;
                        my_inv_d = inv_d;
                    }
                    if tid == 0 {
                        if d > zero {
                            pos_cnt += 1u32;
                        } else {
                            neg_cnt += 1u32;
                        }
                    }
                    let w_r = if tid > j && tid < k { col_j } else { zero };
                    let l_r = w_r * inv_d;
                    if tid == j {
                        sm[j_safe * smem_stride + j_safe] = one;
                    } else if tid > j && tid < k {
                        sm[j_safe * smem_stride + tid] = l_r;
                    }
                    // Update full symmetric trailing submatrix [j+1..k, j+1..k] in own row.
                    let mut c = j + 1;
                    while c < k {
                        let l_c = plane_shuffle(l_r, c as u32);
                        if tid > j && tid < k {
                            let pos = c * smem_stride + tid;
                            sm[pos] -= w_r * l_c;
                        }
                        c += 1;
                    }
                    j += 1;
                } else {
                    let col_j0 = if tid < k {
                        sm[j_safe * smem_stride + tid]
                    } else {
                        zero
                    };
                    let col_j1 = if tid < k {
                        sm[j1_safe * smem_stride + tid]
                    } else {
                        zero
                    };
                    let a = plane_shuffle(col_j0, j as u32);
                    let b = plane_shuffle(col_j0, (j + 1) as u32);
                    let c_val = plane_shuffle(col_j1, (j + 1) as u32);
                    let det = a * c_val - b * b;
                    let inv0 = if tid == 0 { one / det } else { zero };
                    let inv_det = plane_shuffle(inv0, 0u32);

                    if tid == j {
                        my_d_diag = a;
                        my_d_sub = b;
                        my_d_type = 2u32;
                        my_inv_d = inv_det;
                    } else if tid == j + 1 {
                        my_d_diag = c_val;
                        my_d_sub = b;
                        my_d_type = 3u32;
                        my_inv_d = zero;
                    }
                    if tid == 0 {
                        if det < zero {
                            pos_cnt += 1u32;
                            neg_cnt += 1u32;
                        } else if det > zero {
                            if a + c_val > zero {
                                pos_cnt += 2u32;
                            } else {
                                neg_cnt += 2u32;
                            }
                        } else if a + c_val > zero {
                            pos_cnt += 1u32;
                            zero_cnt += 1u32;
                        } else if a + c_val < zero {
                            neg_cnt += 1u32;
                            zero_cnt += 1u32;
                        } else {
                            zero_cnt += 2u32;
                        }
                    }

                    let w0 = if tid > j + 1 && tid < k { col_j0 } else { zero };
                    let w1 = if tid > j + 1 && tid < k { col_j1 } else { zero };
                    let l0 = (c_val * w0 - b * w1) * inv_det;
                    let l1 = (a * w1 - b * w0) * inv_det;
                    if tid == j {
                        sm[j_safe * smem_stride + j_safe] = one;
                    } else if tid == j + 1 {
                        sm[j_safe * smem_stride + j1_safe] = zero;
                        sm[j1_safe * smem_stride + j1_safe] = one;
                    } else if tid > j + 1 && tid < k {
                        sm[j_safe * smem_stride + tid] = l0;
                        sm[j1_safe * smem_stride + tid] = l1;
                    }
                    // Update full symmetric trailing submatrix [j+2..k, j+2..k] in own row.
                    let mut col = j + 2;
                    while col < k {
                        let lc0 = plane_shuffle(l0, col as u32);
                        let lc1 = plane_shuffle(l1, col as u32);
                        if tid > j + 1 && tid < k {
                            let pos = col * smem_stride + tid;
                            sm[pos] -= w0 * lc0 + w1 * lc1;
                        }
                        col += 1;
                    }
                    j += 2;
                }
            }

            if tid < k {
                s_perm[tid] = my_perm;
                s_d_diag[tid] = my_d_diag;
                s_d_sub[tid] = my_d_sub;
                s_d_type[tid] = my_d_type;
                s_inv_d[tid] = my_inv_d;
            }
            if tid == 0 {
                s_ctrl[3] += pos_cnt;
                s_ctrl[4] += neg_cnt;
                s_ctrl[5] += zero_cnt;
            }
        }
        sync_cube();
    } else {
        let mut j = 0usize;
        while j < k {
            let j_safe = if j < max_k { j } else { 0usize };
            let j1_safe = if j + 1 < max_k { j + 1 } else { 0usize };
            if tid == 0 {
                let d_jj = sm[j_safe * smem_stride + j_safe];
                let ajj = F::abs(d_jj);
                let mut omega1 = zero;
                let mut r = j;
                let mut i = j + 1;
                while i < k {
                    let i_safe = if i < max_k { i } else { 0usize };
                    let v = F::abs(sm[j_safe * smem_stride + i_safe]);
                    if v > omega1 {
                        omega1 = v;
                        r = i;
                    }
                    i += 1;
                }

                let mut max_col = ajj;
                if omega1 > max_col {
                    max_col = omega1;
                }

                if max_col <= zero_tol {
                    s_ctrl[0] = 0u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = j as u32;
                } else if ajj >= alpha * omega1 && ajj > zero_tol {
                    s_ctrl[0] = 1u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = j as u32;
                    s_inv_d[0] = one / d_jj;
                } else {
                    let r_safe = if r < max_k { r } else { 0usize };
                    let d_rr = sm[r_safe * smem_stride + r_safe];
                    let arr = F::abs(d_rr);
                    let mut omega_r = zero;
                    let mut ii = j;
                    while ii < k {
                        if ii != r {
                            let ii_safe = if ii < max_k { ii } else { 0usize };
                            let v = if ii > r {
                                F::abs(sm[r_safe * smem_stride + ii_safe])
                            } else {
                                F::abs(sm[ii_safe * smem_stride + r_safe])
                            };
                            if v > omega_r {
                                omega_r = v;
                            }
                        }
                        ii += 1;
                    }

                    if arr >= alpha * omega_r && arr > zero_tol {
                        s_ctrl[0] = 1u32;
                        s_ctrl[1] = j as u32;
                        s_ctrl[2] = r as u32;
                        s_inv_d[0] = one / d_rr;
                    } else {
                        let b_jr = sm[j_safe * smem_stride + r_safe];
                        s_ctrl[0] = 2u32;
                        s_ctrl[1] = (j + 1) as u32;
                        s_ctrl[2] = r as u32;
                        s_inv_d[0] = one / (d_jj * d_rr - b_jr * b_jr);
                    }
                }
            }
            sync_cube();
            let mode = s_ctrl[0];
            let sw_a = s_ctrl[1] as usize;
            let sw_b = s_ctrl[2] as usize;

            if sw_a != sw_b {
                smem_sym_swap(sm, s_perm, sw_a, sw_b, k, tid, smem_stride);
                sync_cube();
            }

            if mode == 0u32 {
                if tid == 0 {
                    let diag_orig = sm[j_safe * smem_stride + j_safe];
                    if static_reg > zero {
                        let reg = if diag_orig < zero {
                            zero - static_reg
                        } else {
                            static_reg
                        };
                        s_d_diag[j_safe] = reg;
                        s_d_sub[j_safe] = zero;
                        s_d_type[j_safe] = 1u32;
                        if reg > zero {
                            s_ctrl[3] += 1u32;
                        } else {
                            s_ctrl[4] += 1u32;
                        }
                    } else {
                        s_d_diag[j_safe] = zero;
                        s_d_sub[j_safe] = zero;
                        s_d_type[j_safe] = 0u32;
                        s_ctrl[5] += 1u32;
                    }
                    sm[j_safe * smem_stride + j_safe] = one;
                }
                if tid > j && tid < k {
                    sm[j_safe * smem_stride + tid] = zero;
                }
                sync_cube();
                j += 1;
            } else if mode == 1u32 {
                let d = sm[j_safe * smem_stride + j_safe];
                let inv_d = s_inv_d[0];
                if tid == 0 {
                    s_d_diag[j_safe] = d;
                    s_d_sub[j_safe] = zero;
                    s_d_type[j_safe] = 1u32;
                    if d > zero {
                        s_ctrl[3] += 1u32;
                    } else {
                        s_ctrl[4] += 1u32;
                    }
                }
                if tid > j && tid < k {
                    let w_i = sm[j_safe * smem_stride + tid];
                    sm[j_safe * smem_stride + tid] = w_i * inv_d;
                }
                sync_cube();

                if tid == 0 {
                    sm[j_safe * smem_stride + j_safe] = one;
                }
                if tid > j && tid < k {
                    let l_r = sm[j_safe * smem_stride + tid];
                    let w_r = l_r * d;
                    let mut c = j + 1;
                    while c <= tid {
                        let l_c = sm[j_safe * smem_stride + c];
                        let pos = c * smem_stride + tid;
                        let cur = sm[pos];
                        sm[pos] = cur - w_r * l_c;
                        c += 1;
                    }
                }
                sync_cube();
                j += 1;
            } else {
                let a = sm[j_safe * smem_stride + j_safe];
                let b = sm[j_safe * smem_stride + j1_safe];
                let c_val = sm[j1_safe * smem_stride + j1_safe];
                let det = a * c_val - b * b;
                let inv_det = s_inv_d[0];

                if tid == 0 {
                    s_d_diag[j_safe] = a;
                    s_d_sub[j_safe] = b;
                    s_d_type[j_safe] = 2u32;
                    s_d_diag[j1_safe] = c_val;
                    s_d_sub[j1_safe] = b;
                    s_d_type[j1_safe] = 3u32;
                    if det < zero {
                        s_ctrl[3] += 1u32;
                        s_ctrl[4] += 1u32;
                    } else if det > zero {
                        if a + c_val > zero {
                            s_ctrl[3] += 2u32;
                        } else {
                            s_ctrl[4] += 2u32;
                        }
                    } else if a + c_val > zero {
                        s_ctrl[3] += 1u32;
                        s_ctrl[5] += 1u32;
                    } else if a + c_val < zero {
                        s_ctrl[4] += 1u32;
                        s_ctrl[5] += 1u32;
                    } else {
                        s_ctrl[5] += 2u32;
                    }
                }

                if tid > j + 1 && tid < k {
                    let w0 = sm[j_safe * smem_stride + tid];
                    let w1 = sm[j1_safe * smem_stride + tid];
                    sm[j_safe * smem_stride + tid] = (c_val * w0 - b * w1) * inv_det;
                    sm[j1_safe * smem_stride + tid] = (a * w1 - b * w0) * inv_det;
                }
                sync_cube();

                if tid == 0 {
                    sm[j_safe * smem_stride + j_safe] = one;
                    sm[j_safe * smem_stride + j1_safe] = zero;
                    sm[j1_safe * smem_stride + j1_safe] = one;
                }
                if tid > j + 1 && tid < k {
                    let l0 = sm[j_safe * smem_stride + tid];
                    let l1 = sm[j1_safe * smem_stride + tid];
                    let w0 = a * l0 + b * l1;
                    let w1 = b * l0 + c_val * l1;
                    let mut col = j + 2;
                    while col <= tid {
                        let lc0 = sm[j_safe * smem_stride + col];
                        let lc1 = sm[j1_safe * smem_stride + col];
                        let pos = col * smem_stride + tid;
                        let cur = sm[pos];
                        sm[pos] = cur - (w0 * lc0 + w1 * lc1);
                        col += 1;
                    }
                }
                sync_cube();
                j += 2;
            }
        }

        // Pre-invert 1/d and 1/det once per column for downstream off-diagonal solve.
        if tid < k {
            let dt = s_d_type[tid];
            let tid1 = if tid + 1 < max_k { tid + 1 } else { 0usize };
            s_inv_d[tid] = if dt == 1u32 {
                one / s_d_diag[tid]
            } else if dt == 2u32 {
                let da = s_d_diag[tid];
                let db = s_d_sub[tid];
                let dc = s_d_diag[tid1];
                one / (da * dc - db * db)
            } else {
                zero
            };
        }
        sync_cube();
    }
}

/// Fused small-supernode (`ncols <= 32`) Bunch–Kaufman factorization + off-diagonal solve:
/// 1. Factors $P_s F_{00} P_s^T = L_s D_s L_s^T$ in SMEM.
/// 2. Keeps `L_s`, `D_s`, `local_perm`, and pre-inverted `D_s^{-1}` hot in SMEM to solve
///    `W_10 <- (F_10 * P_s^T) * L_s^{-T}` and `L_10 <- W_10 * D_s^{-1}` in the same launch
///    with `num_threads` (32, 64, or 128) threads in parallel across `m_off` rows.
///
/// Uses 8 storage buffers (`<= 8` WebGPU limit) and `~18.2 KB` (32t), `~26.4 KB` (64t), or
/// `~42.8 KB` (128t) SMEM in `f64`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_bk_small_fused_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    w_values: &mut [F],
    d_data: &mut [F],
    p_meta: &mut [u32],
    inertia: &mut [Atomic<u32>],
    snode_meta: &[u32],
    snode_w_off: &[u32],
    snode_ids: &[u32],
    alpha: InputScalar,
    zero_tol: InputScalar,
    static_reg: InputScalar,
    count: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_threads: usize,
) {
    let alpha = alpha.get::<F>();
    let zero_tol = zero_tol.get::<F>();
    let static_reg = static_reg.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= count as usize {
        terminate!();
    }
    let s = snode_ids[idx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let m_off = nrows - k;

    let tid = UNIT_POS_X as usize;
    let zero = F::new(0.0_f32);
    let w_stride = comptime!(num_threads + 1);

    let mut sm = Shared::<[F]>::new_slice(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_w = Shared::<[F]>::new_slice(comptime!(SMALL_SNODE_COLS * (num_threads + 1)));
    let mut s_perm = Shared::<[u32]>::new_slice(SMALL_SNODE_COLS);
    let mut s_d_diag = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);
    let mut s_d_sub = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);
    let mut s_d_type = Shared::<[u32]>::new_slice(SMALL_SNODE_COLS);
    let mut s_inv_d = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);
    let mut s_ctrl = Shared::<[u32]>::new_slice(6usize);

    if comptime!(use_plane) {
        if tid < k {
            let mut c = 0usize;
            while c < k {
                let v = if c <= tid {
                    l_values[val_off + tid + c * nrows]
                } else {
                    l_values[val_off + c + tid * nrows]
                };
                sm[c * SMALL_SMEM_STRIDE + tid] = v;
                c += 1;
            }
        }
        if tid == 0 {
            s_ctrl[3] = 0u32;
            s_ctrl[4] = 0u32;
            s_ctrl[5] = 0u32;
        }
    } else {
        if tid < k {
            s_perm[tid] = tid as u32;
            s_d_diag[tid] = zero;
            s_d_sub[tid] = zero;
            s_d_type[tid] = 0u32;
            let mut c = 0usize;
            while c <= tid {
                sm[c * SMALL_SMEM_STRIDE + tid] = l_values[val_off + tid + c * nrows];
                c += 1;
            }
        }
        if tid < 6 {
            s_ctrl[tid] = 0u32;
        }
        sync_cube();
    }

    smem_bk_factorize_32(
        &mut sm,
        &mut s_perm,
        &mut s_d_diag,
        &mut s_d_sub,
        &mut s_d_type,
        &mut s_ctrl,
        &mut s_inv_d,
        k,
        tid,
        alpha,
        zero_tol,
        static_reg,
        use_plane,
        SMALL_SNODE_COLS,
        SMALL_SMEM_STRIDE,
    );

    if tid < k {
        let gcol = col_start + tid;
        d_data[gcol * 2] = s_d_diag[tid];
        d_data[gcol * 2 + 1] = s_d_sub[tid];
        p_meta[gcol * 2] = s_d_type[tid];
        p_meta[gcol * 2 + 1] = s_perm[tid];
        let mut c = 0usize;
        while c <= tid {
            l_values[val_off + tid + c * nrows] = sm[c * SMALL_SMEM_STRIDE + tid];
            c += 1;
        }
    }
    if tid == 0 {
        if s_ctrl[3] > 0u32 {
            inertia[0].fetch_add(s_ctrl[3]);
        }
        if s_ctrl[4] > 0u32 {
            inertia[1].fetch_add(s_ctrl[4]);
        }
        if s_ctrl[5] > 0u32 {
            inertia[2].fetch_add(s_ctrl[5]);
        }
    }

    if m_off > 0 {
        let w_off = snode_w_off[s] as usize;
        let mut r = tid;
        while r < m_off {
            let mut j = 0usize;
            while j < k {
                let orig_c = s_perm[j] as usize;
                let mut acc = l_values[val_off + (k + r) + orig_c * nrows];
                let mut c = 0usize;
                while c < j {
                    acc -= s_w[c * w_stride + tid] * sm[c * SMALL_SMEM_STRIDE + j];
                    c += 1;
                }
                s_w[j * w_stride + tid] = acc;
                w_values[w_off + r + j * m_off] = acc;
                j += 1;
            }
            let mut j2 = 0usize;
            while j2 < k {
                let dt = s_d_type[j2];
                if dt == 1u32 {
                    l_values[val_off + (k + r) + j2 * nrows] =
                        s_w[j2 * w_stride + tid] * s_inv_d[j2];
                    j2 += 1;
                } else if dt == 2u32 {
                    let a = s_d_diag[j2];
                    let b = s_d_sub[j2];
                    let c_val = s_d_diag[j2 + 1];
                    let inv_det = s_inv_d[j2];
                    let w0 = s_w[j2 * w_stride + tid];
                    let w1 = s_w[(j2 + 1) * w_stride + tid];
                    l_values[val_off + (k + r) + j2 * nrows] = (c_val * w0 - b * w1) * inv_det;
                    l_values[val_off + (k + r) + (j2 + 1) * nrows] = (a * w1 - b * w0) * inv_det;
                    j2 += 2;
                } else {
                    l_values[val_off + (k + r) + j2 * nrows] = zero;
                    j2 += 1;
                }
            }
            r += num_threads;
        }
    }
}

/// Mega-fused small-supernode (`ncols <= 32`) level kernel:
/// 1. Optionally zeroes `CB_p` (when `cb_touched`) and runs parent-centric extend-add for all
///    children (`c_moff <= 128`) directly into `L_p` and `CB_p`.
/// 2. Runs Bunch–Kaufman factorization `P_s F_00 P_s^T = L_s D_s L_s^T` in SMEM.
/// 3. Solves off-diagonal `W_10` and `L_10` in parallel across `num_threads` (64 or 128) threads.
/// 4. When `fuse_schur == true` (`m_off <= 64`), keeps `W_10` (and `L_10` at 128 threads) in SMEM
///    (zero global `w_values` traffic) and computes the full lower-triangle Schur complement
///    `CB_p <- (cb_touched ? CB_p : 0) - L_10 * W_10^T` in the same launch!
///
/// Packs `[parent_meta (4*count) | child_pairs (2*num_kids) | rel_maps_slice]` into a single
/// `ext_tables` buffer to stay strictly at 8 storage buffers (`<= 8` WebGPU limit) and
/// `<= 14.0 KB` f32 / `<= 27.0 KB` f64 SMEM at 64 threads or `<= 22.3 KB` f32 / `<= 43.6 KB` f64
/// at 128 threads (`<= 32 KB` Metal f32, `<= 48 KB` CUDA/Vulkan f64).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_ldlt_small_ext_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    w_values: &mut [F],
    cb: &mut [F],
    d_data: &mut [F],
    p_meta: &mut [u32],
    inertia: &mut [Atomic<u32>],
    snode_meta: &[u32],
    ext_tables: &[u32], // [parent_meta (4*count) | child_pairs (2*num_kids) | rel_maps_slice]
    kids_base_u32: u32,
    count: u32,
    alpha: InputScalar,
    zero_tol: InputScalar,
    static_reg: InputScalar,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
    #[comptime] num_threads: usize,
    #[comptime] fuse_schur: bool,
    #[comptime] max_k: usize,
    #[comptime] use_4x4: bool,
) {
    let alpha = alpha.get::<F>();
    let zero_tol = zero_tol.get::<F>();
    let static_reg = static_reg.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= count as usize {
        terminate!();
    }
    let pm_off = idx * 4;
    let w0 = ext_tables[pm_off];
    let cb_touched = (w0 & 0x8000_0000u32) != 0u32;
    let s = (w0 & 0x7fff_ffffu32) as usize;
    let c_start = ext_tables[pm_off + 1] as usize;
    let c_end = ext_tables[pm_off + 2] as usize;
    let w_off = ext_tables[pm_off + 3] as usize;
    let kids_base = kids_base_u32 as usize;

    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let cb_off = snode_meta[base + 4] as usize;
    let m_off = nrows - k;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let num_warps = comptime!(num_threads >> 5);
    let zero = F::new(0.0_f32);
    let smem_stride = comptime!(max_k + 1);
    let w_stride = comptime!(if fuse_schur {
        if max_k <= 16usize {
            SMALL_CB_MOFF_K16 + 1
        } else {
            SMALL_CB_MOFF + 1
        }
    } else if num_threads > 128usize {
        129usize
    } else {
        num_threads + 1
    });

    let mut sm = Shared::<[F]>::new_slice(comptime!(max_k * smem_stride));
    let mut s_w = Shared::<[F]>::new_slice(comptime!(max_k * w_stride));
    let mut s_l10 = Shared::<[F]>::new_slice(comptime!(if fuse_schur && num_threads >= 128 {
        max_k * w_stride
    } else {
        1usize
    }));
    let mut s_perm = Shared::<[u32]>::new_slice(comptime!(max_k));
    let mut s_d_diag = Shared::<[F]>::new_slice(comptime!(max_k));
    let mut s_d_sub = Shared::<[F]>::new_slice(comptime!(max_k));
    let mut s_d_type = Shared::<[u32]>::new_slice(comptime!(max_k));
    let mut s_inv_d = Shared::<[F]>::new_slice(comptime!(max_k));
    let mut s_rel = Shared::<[u32]>::new_slice(PARENT_EXTEND_MAX_MOFF);
    let mut s_ctrl = Shared::<[u32]>::new_slice(6usize);

    // 1. Zero CB_p if touched by any child.
    if cb_touched && m_off > 0usize {
        let total = m_off * m_off;
        let mut zi = tid;
        while zi < total {
            cb[cb_off + zi] = zero;
            zi += num_threads;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
    }

    // 2. Parent-centric extend-add for all children of `s`.
    let mut e = c_start;
    while e < c_end {
        let k_off = kids_base + e * 2;
        let c = ext_tables[k_off] as usize;
        let rel_off = ext_tables[k_off + 1] as usize;
        let cbase = c * 8;
        let c_ncols = snode_meta[cbase + 1] as usize;
        let c_nrows = snode_meta[cbase + 2] as usize;
        let c_cb_off = snode_meta[cbase + 4] as usize;
        let c_moff = c_nrows - c_ncols;

        let mut ri = tid;
        while ri < c_moff {
            s_rel[ri] = ext_tables[rel_off + ri];
            ri += num_threads;
        }
        sync_cube();

        if c_moff <= 16usize {
            let r = tid & 15usize;
            let c_lane = tid >> 4usize;
            let mut j0 = 0usize;
            while j0 < c_moff {
                let j = j0 + c_lane;
                if j < c_moff && r < c_moff && r >= j {
                    let pj = s_rel[j] as usize;
                    let pr = s_rel[r] as usize;
                    let v = cb[c_cb_off + j * c_moff + r];
                    let r_dst = if pr >= pj { pr } else { pj };
                    let c_dst = if pr >= pj { pj } else { pr };
                    if c_dst < k {
                        l_values[val_off + c_dst * nrows + r_dst] += v;
                    } else {
                        cb[cb_off + (c_dst - k) * m_off + (r_dst - k)] += v;
                    }
                }
                j0 += comptime!(num_threads >> 4);
            }
        } else {
            let mut j = warp;
            while j < c_moff {
                let pj = s_rel[j] as usize;
                let src_col = c_cb_off + j * c_moff;
                let mut r = j + lane;
                while r < c_moff {
                    let pr = s_rel[r] as usize;
                    let v = cb[src_col + r];
                    let r_dst = if pr >= pj { pr } else { pj };
                    let c_dst = if pr >= pj { pj } else { pr };
                    if c_dst < k {
                        l_values[val_off + c_dst * nrows + r_dst] += v;
                    } else {
                        cb[cb_off + (c_dst - k) * m_off + (r_dst - k)] += v;
                    }
                    r += 32usize;
                }
                j += num_warps;
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        e += 1;
    }

    // 3. Load F_00 into SMEM (full symmetric when use_plane, lower triangle otherwise) and run BK.
    if comptime!(use_plane) {
        if tid < k {
            let mut c = 0usize;
            while c < k {
                let v = if c <= tid {
                    l_values[val_off + tid + c * nrows]
                } else {
                    l_values[val_off + c + tid * nrows]
                };
                sm[c * smem_stride + tid] = v;
                c += 1;
            }
        }
        if tid == 0 {
            s_ctrl[3] = 0u32;
            s_ctrl[4] = 0u32;
            s_ctrl[5] = 0u32;
        }
    } else {
        if tid < k {
            s_perm[tid] = tid as u32;
            s_d_diag[tid] = zero;
            s_d_sub[tid] = zero;
            s_d_type[tid] = 0u32;
            let mut c = 0usize;
            while c <= tid {
                sm[c * smem_stride + tid] = l_values[val_off + tid + c * nrows];
                c += 1;
            }
        }
        if tid < 6 {
            s_ctrl[tid] = 0u32;
        }
        sync_cube();
    }

    smem_bk_factorize_32(
        &mut sm,
        &mut s_perm,
        &mut s_d_diag,
        &mut s_d_sub,
        &mut s_d_type,
        &mut s_ctrl,
        &mut s_inv_d,
        k,
        tid,
        alpha,
        zero_tol,
        static_reg,
        use_plane,
        max_k,
        smem_stride,
    );

    if tid < k {
        let gcol = col_start + tid;
        d_data[gcol * 2] = s_d_diag[tid];
        d_data[gcol * 2 + 1] = s_d_sub[tid];
        p_meta[gcol * 2] = s_d_type[tid];
        p_meta[gcol * 2 + 1] = s_perm[tid];
        let mut c = 0usize;
        while c <= tid {
            l_values[val_off + tid + c * nrows] = sm[c * smem_stride + tid];
            c += 1;
        }
    }
    if tid == 0 {
        if s_ctrl[3] > 0u32 {
            inertia[0].fetch_add(s_ctrl[3]);
        }
        if s_ctrl[4] > 0u32 {
            inertia[1].fetch_add(s_ctrl[4]);
        }
        if s_ctrl[5] > 0u32 {
            inertia[2].fetch_add(s_ctrl[5]);
        }
    }

    // 4. Off-diagonal solve + optional fused SMEM Schur complement (m_off <= 64).
    if m_off > 0usize {
        if comptime!(fuse_schur) {
            if tid < m_off {
                let mut j = 0usize;
                while j < k {
                    let orig_c = s_perm[j] as usize;
                    let mut acc = l_values[val_off + (k + tid) + orig_c * nrows];
                    let mut c = 0usize;
                    while c < j {
                        acc -= s_w[c * w_stride + tid] * sm[c * smem_stride + j];
                        c += 1;
                    }
                    s_w[j * w_stride + tid] = acc;
                    j += 1;
                }
                let mut j2 = 0usize;
                while j2 < k {
                    let dt = s_d_type[j2];
                    if dt == 1u32 {
                        let lv = s_w[j2 * w_stride + tid] * s_inv_d[j2];
                        l_values[val_off + (k + tid) + j2 * nrows] = lv;
                        if comptime!(num_threads >= 128) {
                            s_l10[j2 * w_stride + tid] = lv;
                        }
                        j2 += 1;
                    } else if dt == 2u32 {
                        let a = s_d_diag[j2];
                        let b = s_d_sub[j2];
                        let c_val = s_d_diag[j2 + 1];
                        let inv_det = s_inv_d[j2];
                        let w0_v = s_w[j2 * w_stride + tid];
                        let w1_v = s_w[(j2 + 1) * w_stride + tid];
                        let lv0 = (c_val * w0_v - b * w1_v) * inv_det;
                        let lv1 = (a * w1_v - b * w0_v) * inv_det;
                        l_values[val_off + (k + tid) + j2 * nrows] = lv0;
                        l_values[val_off + (k + tid) + (j2 + 1) * nrows] = lv1;
                        if comptime!(num_threads >= 128) {
                            s_l10[j2 * w_stride + tid] = lv0;
                            s_l10[(j2 + 1) * w_stride + tid] = lv1;
                        }
                        j2 += 2;
                    } else {
                        l_values[val_off + (k + tid) + j2 * nrows] = zero;
                        if comptime!(num_threads >= 128) {
                            s_l10[j2 * w_stride + tid] = zero;
                        }
                        j2 += 1;
                    }
                }
            }
            sync_cube();

            // Lower-triangle Schur complement CB_p = (cb_touched ? CB_p : 0) - L_10 * W_10^T
            // directly from SMEM (2x4 for m_off <= 32, 4x4 for m_off > 32 across 16x8 threads).
            if comptime!(num_threads >= 128) {
                let tx = tid & 15usize;
                let ty = tid >> 4usize;
                if m_off <= 32usize {
                    let r0 = tx;
                    let r1 = tx + 16usize;
                    let c0 = ty;
                    let c1 = ty + 8usize;
                    let c2 = ty + 16usize;
                    let c3 = ty + 24usize;
                    let has_r0 = r0 < m_off;
                    let has_r1 = r1 < m_off;
                    let has_c0 = c0 < m_off;
                    let has_c1 = c1 < m_off;
                    let has_c2 = c2 < m_off;
                    let has_c3 = c3 < m_off;
                    let r0_s = if has_r0 { r0 } else { 0usize };
                    let r1_s = if has_r1 { r1 } else { 0usize };
                    let c0_s = if has_c0 { c0 } else { 0usize };
                    let c1_s = if has_c1 { c1 } else { 0usize };
                    let c2_s = if has_c2 { c2 } else { 0usize };
                    let c3_s = if has_c3 { c3 } else { 0usize };
                    let mut a00 = zero;
                    let mut a10 = zero;
                    let mut a01 = zero;
                    let mut a11 = zero;
                    let mut a02 = zero;
                    let mut a12 = zero;
                    let mut a03 = zero;
                    let mut a13 = zero;
                    let mut jj = 0usize;
                    while jj < k {
                        let j_off = jj * w_stride;
                        let l0 = s_l10[j_off + r0_s];
                        let l1 = s_l10[j_off + r1_s];
                        let w0 = s_w[j_off + c0_s];
                        let w1 = s_w[j_off + c1_s];
                        let w2 = s_w[j_off + c2_s];
                        let w3 = s_w[j_off + c3_s];
                        a00 += l0 * w0;
                        a10 += l1 * w0;
                        a01 += l0 * w1;
                        a11 += l1 * w1;
                        a02 += l0 * w2;
                        a12 += l1 * w2;
                        a03 += l0 * w3;
                        a13 += l1 * w3;
                        jj += 1;
                    }
                    if cb_touched {
                        if has_c0 {
                            let off = cb_off + c0 * m_off;
                            if has_r0 && r0 >= c0 {
                                cb[off + r0] -= a00;
                            }
                            if has_r1 && r1 >= c0 {
                                cb[off + r1] -= a10;
                            }
                        }
                        if has_c1 {
                            let off = cb_off + c1 * m_off;
                            if has_r0 && r0 >= c1 {
                                cb[off + r0] -= a01;
                            }
                            if has_r1 && r1 >= c1 {
                                cb[off + r1] -= a11;
                            }
                        }
                        if has_c2 {
                            let off = cb_off + c2 * m_off;
                            if has_r0 && r0 >= c2 {
                                cb[off + r0] -= a02;
                            }
                            if has_r1 && r1 >= c2 {
                                cb[off + r1] -= a12;
                            }
                        }
                        if has_c3 {
                            let off = cb_off + c3 * m_off;
                            if has_r0 && r0 >= c3 {
                                cb[off + r0] -= a03;
                            }
                            if has_r1 && r1 >= c3 {
                                cb[off + r1] -= a13;
                            }
                        }
                    } else {
                        if has_c0 {
                            let off = cb_off + c0 * m_off;
                            if has_r0 && r0 >= c0 {
                                cb[off + r0] = zero - a00;
                            }
                            if has_r1 && r1 >= c0 {
                                cb[off + r1] = zero - a10;
                            }
                        }
                        if has_c1 {
                            let off = cb_off + c1 * m_off;
                            if has_r0 && r0 >= c1 {
                                cb[off + r0] = zero - a01;
                            }
                            if has_r1 && r1 >= c1 {
                                cb[off + r1] = zero - a11;
                            }
                        }
                        if has_c2 {
                            let off = cb_off + c2 * m_off;
                            if has_r0 && r0 >= c2 {
                                cb[off + r0] = zero - a02;
                            }
                            if has_r1 && r1 >= c2 {
                                cb[off + r1] = zero - a12;
                            }
                        }
                        if has_c3 {
                            let off = cb_off + c3 * m_off;
                            if has_r0 && r0 >= c3 {
                                cb[off + r0] = zero - a03;
                            }
                            if has_r1 && r1 >= c3 {
                                cb[off + r1] = zero - a13;
                            }
                        }
                    }
                } else if comptime!(use_4x4) {
                    let mut c_base = 0usize;
                    while c_base < m_off {
                        let c0 = c_base + ty;
                        let c1 = c0 + 8usize;
                        let c2 = c0 + 16usize;
                        let c3 = c0 + 24usize;
                        let has_c0 = c0 < m_off;
                        let has_c1 = c1 < m_off;
                        let has_c2 = c2 < m_off;
                        let has_c3 = c3 < m_off;
                        let c0_s = if has_c0 { c0 } else { 0usize };
                        let c1_s = if has_c1 { c1 } else { 0usize };
                        let c2_s = if has_c2 { c2 } else { 0usize };
                        let c3_s = if has_c3 { c3 } else { 0usize };
                        let mut r_base = c_base;
                        while r_base < m_off {
                            let r0 = r_base + tx;
                            let r1 = r0 + 16usize;
                            let r2 = r0 + 32usize;
                            let r3 = r0 + 48usize;
                            let has_r0 = r0 < m_off;
                            let has_r1 = r1 < m_off;
                            let has_r2 = r2 < m_off;
                            let has_r3 = r3 < m_off;
                            let r0_s = if has_r0 { r0 } else { 0usize };
                            let r1_s = if has_r1 { r1 } else { 0usize };
                            let r2_s = if has_r2 { r2 } else { 0usize };
                            let r3_s = if has_r3 { r3 } else { 0usize };
                            let mut a00 = zero;
                            let mut a10 = zero;
                            let mut a20 = zero;
                            let mut a30 = zero;
                            let mut a01 = zero;
                            let mut a11 = zero;
                            let mut a21 = zero;
                            let mut a31 = zero;
                            let mut a02 = zero;
                            let mut a12 = zero;
                            let mut a22 = zero;
                            let mut a32 = zero;
                            let mut a03 = zero;
                            let mut a13 = zero;
                            let mut a23 = zero;
                            let mut a33 = zero;
                            let mut jj = 0usize;
                            while jj < k {
                                let j_off = jj * w_stride;
                                let l0 = s_l10[j_off + r0_s];
                                let l1 = s_l10[j_off + r1_s];
                                let l2 = s_l10[j_off + r2_s];
                                let l3 = s_l10[j_off + r3_s];
                                let w0 = s_w[j_off + c0_s];
                                let w1 = s_w[j_off + c1_s];
                                let w2 = s_w[j_off + c2_s];
                                let w3 = s_w[j_off + c3_s];
                                a00 += l0 * w0;
                                a10 += l1 * w0;
                                a20 += l2 * w0;
                                a30 += l3 * w0;
                                a01 += l0 * w1;
                                a11 += l1 * w1;
                                a21 += l2 * w1;
                                a31 += l3 * w1;
                                a02 += l0 * w2;
                                a12 += l1 * w2;
                                a22 += l2 * w2;
                                a32 += l3 * w2;
                                a03 += l0 * w3;
                                a13 += l1 * w3;
                                a23 += l2 * w3;
                                a33 += l3 * w3;
                                jj += 1;
                            }
                            if cb_touched {
                                if has_c0 {
                                    let off = cb_off + c0 * m_off;
                                    if has_r0 && r0 >= c0 {
                                        cb[off + r0] -= a00;
                                    }
                                    if has_r1 && r1 >= c0 {
                                        cb[off + r1] -= a10;
                                    }
                                    if has_r2 && r2 >= c0 {
                                        cb[off + r2] -= a20;
                                    }
                                    if has_r3 && r3 >= c0 {
                                        cb[off + r3] -= a30;
                                    }
                                }
                                if has_c1 {
                                    let off = cb_off + c1 * m_off;
                                    if has_r0 && r0 >= c1 {
                                        cb[off + r0] -= a01;
                                    }
                                    if has_r1 && r1 >= c1 {
                                        cb[off + r1] -= a11;
                                    }
                                    if has_r2 && r2 >= c1 {
                                        cb[off + r2] -= a21;
                                    }
                                    if has_r3 && r3 >= c1 {
                                        cb[off + r3] -= a31;
                                    }
                                }
                                if has_c2 {
                                    let off = cb_off + c2 * m_off;
                                    if has_r0 && r0 >= c2 {
                                        cb[off + r0] -= a02;
                                    }
                                    if has_r1 && r1 >= c2 {
                                        cb[off + r1] -= a12;
                                    }
                                    if has_r2 && r2 >= c2 {
                                        cb[off + r2] -= a22;
                                    }
                                    if has_r3 && r3 >= c2 {
                                        cb[off + r3] -= a32;
                                    }
                                }
                                if has_c3 {
                                    let off = cb_off + c3 * m_off;
                                    if has_r0 && r0 >= c3 {
                                        cb[off + r0] -= a03;
                                    }
                                    if has_r1 && r1 >= c3 {
                                        cb[off + r1] -= a13;
                                    }
                                    if has_r2 && r2 >= c3 {
                                        cb[off + r2] -= a23;
                                    }
                                    if has_r3 && r3 >= c3 {
                                        cb[off + r3] -= a33;
                                    }
                                }
                            } else {
                                if has_c0 {
                                    let off = cb_off + c0 * m_off;
                                    if has_r0 && r0 >= c0 {
                                        cb[off + r0] = zero - a00;
                                    }
                                    if has_r1 && r1 >= c0 {
                                        cb[off + r1] = zero - a10;
                                    }
                                    if has_r2 && r2 >= c0 {
                                        cb[off + r2] = zero - a20;
                                    }
                                    if has_r3 && r3 >= c0 {
                                        cb[off + r3] = zero - a30;
                                    }
                                }
                                if has_c1 {
                                    let off = cb_off + c1 * m_off;
                                    if has_r0 && r0 >= c1 {
                                        cb[off + r0] = zero - a01;
                                    }
                                    if has_r1 && r1 >= c1 {
                                        cb[off + r1] = zero - a11;
                                    }
                                    if has_r2 && r2 >= c1 {
                                        cb[off + r2] = zero - a21;
                                    }
                                    if has_r3 && r3 >= c1 {
                                        cb[off + r3] = zero - a31;
                                    }
                                }
                                if has_c2 {
                                    let off = cb_off + c2 * m_off;
                                    if has_r0 && r0 >= c2 {
                                        cb[off + r0] = zero - a02;
                                    }
                                    if has_r1 && r1 >= c2 {
                                        cb[off + r1] = zero - a12;
                                    }
                                    if has_r2 && r2 >= c2 {
                                        cb[off + r2] = zero - a22;
                                    }
                                    if has_r3 && r3 >= c2 {
                                        cb[off + r3] = zero - a32;
                                    }
                                }
                                if has_c3 {
                                    let off = cb_off + c3 * m_off;
                                    if has_r0 && r0 >= c3 {
                                        cb[off + r0] = zero - a03;
                                    }
                                    if has_r1 && r1 >= c3 {
                                        cb[off + r1] = zero - a13;
                                    }
                                    if has_r2 && r2 >= c3 {
                                        cb[off + r2] = zero - a23;
                                    }
                                    if has_r3 && r3 >= c3 {
                                        cb[off + r3] = zero - a33;
                                    }
                                }
                            }
                            r_base += 64usize;
                        }
                        c_base += 32usize;
                    }
                } else {
                    let mut c_base = 0usize;
                    while c_base < m_off {
                        let c0 = c_base + ty;
                        let c1 = c0 + 8usize;
                        let c2 = c0 + 16usize;
                        let c3 = c0 + 24usize;
                        let has_c0 = c0 < m_off;
                        let has_c1 = c1 < m_off;
                        let has_c2 = c2 < m_off;
                        let has_c3 = c3 < m_off;
                        let c0_s = if has_c0 { c0 } else { 0usize };
                        let c1_s = if has_c1 { c1 } else { 0usize };
                        let c2_s = if has_c2 { c2 } else { 0usize };
                        let c3_s = if has_c3 { c3 } else { 0usize };
                        let mut r_base = c_base;
                        while r_base < m_off {
                            let r0 = r_base + tx;
                            let r1 = r0 + 16usize;
                            let has_r0 = r0 < m_off;
                            let has_r1 = r1 < m_off;
                            let r0_s = if has_r0 { r0 } else { 0usize };
                            let r1_s = if has_r1 { r1 } else { 0usize };
                            let mut a00 = zero;
                            let mut a10 = zero;
                            let mut a01 = zero;
                            let mut a11 = zero;
                            let mut a02 = zero;
                            let mut a12 = zero;
                            let mut a03 = zero;
                            let mut a13 = zero;
                            let mut jj = 0usize;
                            while jj < k {
                                let j_off = jj * w_stride;
                                let l0 = s_l10[j_off + r0_s];
                                let l1 = s_l10[j_off + r1_s];
                                let w0 = s_w[j_off + c0_s];
                                let w1 = s_w[j_off + c1_s];
                                let w2 = s_w[j_off + c2_s];
                                let w3 = s_w[j_off + c3_s];
                                a00 += l0 * w0;
                                a10 += l1 * w0;
                                a01 += l0 * w1;
                                a11 += l1 * w1;
                                a02 += l0 * w2;
                                a12 += l1 * w2;
                                a03 += l0 * w3;
                                a13 += l1 * w3;
                                jj += 1;
                            }
                            if cb_touched {
                                if has_c0 {
                                    let off = cb_off + c0 * m_off;
                                    if has_r0 && r0 >= c0 {
                                        cb[off + r0] -= a00;
                                    }
                                    if has_r1 && r1 >= c0 {
                                        cb[off + r1] -= a10;
                                    }
                                }
                                if has_c1 {
                                    let off = cb_off + c1 * m_off;
                                    if has_r0 && r0 >= c1 {
                                        cb[off + r0] -= a01;
                                    }
                                    if has_r1 && r1 >= c1 {
                                        cb[off + r1] -= a11;
                                    }
                                }
                                if has_c2 {
                                    let off = cb_off + c2 * m_off;
                                    if has_r0 && r0 >= c2 {
                                        cb[off + r0] -= a02;
                                    }
                                    if has_r1 && r1 >= c2 {
                                        cb[off + r1] -= a12;
                                    }
                                }
                                if has_c3 {
                                    let off = cb_off + c3 * m_off;
                                    if has_r0 && r0 >= c3 {
                                        cb[off + r0] -= a03;
                                    }
                                    if has_r1 && r1 >= c3 {
                                        cb[off + r1] -= a13;
                                    }
                                }
                            } else {
                                if has_c0 {
                                    let off = cb_off + c0 * m_off;
                                    if has_r0 && r0 >= c0 {
                                        cb[off + r0] = zero - a00;
                                    }
                                    if has_r1 && r1 >= c0 {
                                        cb[off + r1] = zero - a10;
                                    }
                                }
                                if has_c1 {
                                    let off = cb_off + c1 * m_off;
                                    if has_r0 && r0 >= c1 {
                                        cb[off + r0] = zero - a01;
                                    }
                                    if has_r1 && r1 >= c1 {
                                        cb[off + r1] = zero - a11;
                                    }
                                }
                                if has_c2 {
                                    let off = cb_off + c2 * m_off;
                                    if has_r0 && r0 >= c2 {
                                        cb[off + r0] = zero - a02;
                                    }
                                    if has_r1 && r1 >= c2 {
                                        cb[off + r1] = zero - a12;
                                    }
                                }
                                if has_c3 {
                                    let off = cb_off + c3 * m_off;
                                    if has_r0 && r0 >= c3 {
                                        cb[off + r0] = zero - a03;
                                    }
                                    if has_r1 && r1 >= c3 {
                                        cb[off + r1] = zero - a13;
                                    }
                                }
                            }
                            r_base += 32usize;
                        }
                        c_base += 32usize;
                    }
                }
            } else if tid < m_off {
                let mut c0 = 0usize;
                while c0 < m_off {
                    if tid >= c0 {
                        let c1 = c0 + 1;
                        let c2 = c0 + 2;
                        let c3 = c0 + 3;
                        let has1 = c1 <= tid;
                        let has2 = c2 <= tid;
                        let has3 = c3 <= tid;
                        let c1_s = if has1 { c1 } else { c0 };
                        let c2_s = if has2 { c2 } else { c0 };
                        let c3_s = if has3 { c3 } else { c0 };
                        let mut a0 = zero;
                        let mut a1 = zero;
                        let mut a2 = zero;
                        let mut a3 = zero;
                        let mut jj = 0usize;
                        while jj < k {
                            let dt = s_d_type[jj];
                            if dt == 1u32 {
                                let j_off = jj * w_stride;
                                let lr = s_w[j_off + tid] * s_inv_d[jj];
                                a0 += lr * s_w[j_off + c0];
                                a1 += lr * s_w[j_off + c1_s];
                                a2 += lr * s_w[j_off + c2_s];
                                a3 += lr * s_w[j_off + c3_s];
                                jj += 1;
                            } else if dt == 2u32 {
                                let j0_off = jj * w_stride;
                                let j1_off = (jj + 1) * w_stride;
                                let w0_v = s_w[j0_off + tid];
                                let w1_v = s_w[j1_off + tid];
                                let da = s_d_diag[jj];
                                let db = s_d_sub[jj];
                                let dc = s_d_diag[jj + 1];
                                let inv_det = s_inv_d[jj];
                                let lr0 = (dc * w0_v - db * w1_v) * inv_det;
                                let lr1 = (da * w1_v - db * w0_v) * inv_det;
                                a0 += lr0 * s_w[j0_off + c0] + lr1 * s_w[j1_off + c0];
                                a1 += lr0 * s_w[j0_off + c1_s] + lr1 * s_w[j1_off + c1_s];
                                a2 += lr0 * s_w[j0_off + c2_s] + lr1 * s_w[j1_off + c2_s];
                                a3 += lr0 * s_w[j0_off + c3_s] + lr1 * s_w[j1_off + c3_s];
                                jj += 2;
                            } else {
                                jj += 1;
                            }
                        }
                        let dst0 = cb_off + c0 * m_off + tid;
                        if cb_touched {
                            cb[dst0] -= a0;
                        } else {
                            cb[dst0] = zero - a0;
                        }
                        if has1 {
                            let dst1 = dst0 + m_off;
                            if cb_touched {
                                cb[dst1] -= a1;
                            } else {
                                cb[dst1] = zero - a1;
                            }
                        }
                        if has2 {
                            let dst2 = dst0 + 2 * m_off;
                            if cb_touched {
                                cb[dst2] -= a2;
                            } else {
                                cb[dst2] = zero - a2;
                            }
                        }
                        if has3 {
                            let dst3 = dst0 + 3 * m_off;
                            if cb_touched {
                                cb[dst3] -= a3;
                            } else {
                                cb[dst3] = zero - a3;
                            }
                        }
                    }
                    c0 += 4usize;
                }
            }
        } else if comptime!(num_threads <= 128usize) || tid < 128usize {
            let r_step = comptime!(if num_threads > 128usize {
                128usize
            } else {
                num_threads
            });
            let mut r = tid;
            while r < m_off {
                let mut j = 0usize;
                while j < k {
                    let orig_c = s_perm[j] as usize;
                    let mut acc = l_values[val_off + (k + r) + orig_c * nrows];
                    let mut c = 0usize;
                    while c < j {
                        acc -= s_w[c * w_stride + tid] * sm[c * smem_stride + j];
                        c += 1;
                    }
                    s_w[j * w_stride + tid] = acc;
                    w_values[w_off + r + j * m_off] = acc;
                    j += 1;
                }
                let mut j2 = 0usize;
                while j2 < k {
                    let dt = s_d_type[j2];
                    if dt == 1u32 {
                        l_values[val_off + (k + r) + j2 * nrows] =
                            s_w[j2 * w_stride + tid] * s_inv_d[j2];
                        j2 += 1;
                    } else if dt == 2u32 {
                        let a = s_d_diag[j2];
                        let b = s_d_sub[j2];
                        let c_val = s_d_diag[j2 + 1];
                        let inv_det = s_inv_d[j2];
                        let w0_v = s_w[j2 * w_stride + tid];
                        let w1_v = s_w[(j2 + 1) * w_stride + tid];
                        l_values[val_off + (k + r) + j2 * nrows] =
                            (c_val * w0_v - b * w1_v) * inv_det;
                        l_values[val_off + (k + r) + (j2 + 1) * nrows] =
                            (a * w1_v - b * w0_v) * inv_det;
                        j2 += 2;
                    } else {
                        l_values[val_off + (k + r) + j2 * nrows] = zero;
                        j2 += 1;
                    }
                }
                r += r_step;
            }
        }
    }
}

/// Fused bottom-subtree multifrontal Bunch–Kaufman `L D L^T` factorization: processes an entire
/// bottom subtree (levels `0..K` with `ncols <= 32, m_off <= 64`) per warp (32 threads) in a
/// single GPU launch with zero global `w_values` traffic and one inertia atomic per subtree.
///
/// Packs `cb_scratch` at the tail of `cb_workspace` and `[ranges | nodes | children]` into one
/// `subtree_tables` buffer to stay strictly at 8 storage buffers (`<= 8` WebGPU limit) and
/// `~18.2 KB` SMEM in `f64` (`<= 32 KB` Metal limit).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_ldlt_subtree_factorize_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    cb_workspace: &mut [F],
    d_data: &mut [F],
    p_meta: &mut [u32],
    inertia: &mut [Atomic<u32>],
    snode_meta: &[u32],
    child_rel_maps: &[u32],
    subtree_tables: &[u32], // [ranges (2*num_subtrees) | nodes (4*num_nodes) | children (2*num_children)]
    num_subtrees: u32,
    nodes_base_u32: u32,
    children_base_u32: u32,
    alpha: InputScalar,
    zero_tol: InputScalar,
    static_reg: InputScalar,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
    #[comptime] max_k: usize,
    #[comptime] max_moff: usize,
) {
    let alpha = alpha.get::<F>();
    let zero_tol = zero_tol.get::<F>();
    let static_reg = static_reg.get::<F>();
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_subtrees as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let zero = F::new(0.0_f32);
    let nodes_base = nodes_base_u32 as usize;
    let children_base = children_base_u32 as usize;

    let mut sm = Shared::<[F]>::new_slice(comptime!(max_k * SMALL_SMEM_STRIDE));
    let mut s_w = Shared::<[F]>::new_slice(comptime!(max_k * SMALL_SMEM_STRIDE));
    let mut s_perm = Shared::<[u32]>::new_slice(comptime!(max_k));
    let mut s_d_diag = Shared::<[F]>::new_slice(comptime!(max_k));
    let mut s_d_sub = Shared::<[F]>::new_slice(comptime!(max_k));
    let mut s_d_type = Shared::<[u32]>::new_slice(comptime!(max_k));
    let mut s_inv_d = Shared::<[F]>::new_slice(comptime!(max_k));
    let mut s_rel = Shared::<[u32]>::new_slice(comptime!(max_moff));
    let mut s_ctrl = Shared::<[u32]>::new_slice(6usize);

    if tid < 6 {
        s_ctrl[tid] = 0u32;
    }
    sync_cube();

    let node_start = subtree_tables[bidx * 2] as usize;
    let node_end = subtree_tables[bidx * 2 + 1] as usize;

    let mut node_idx = node_start;
    while node_idx < node_end {
        let nb_raw = nodes_base + node_idx * 4;
        let nb = if nb_raw + 3 < subtree_tables.len() {
            nb_raw
        } else {
            0usize
        };
        let p = subtree_tables[nb] as usize;
        let w1 = subtree_tables[nb + 1];
        let c_end = subtree_tables[nb + 2] as usize;
        let dst_cb_off = subtree_tables[nb + 3] as usize;
        let cb_touched = (w1 & 0x8000_0000u32) != 0u32;
        let c_start = (w1 & 0x7fff_ffffu32) as usize;

        let pbase_raw = p * 8;
        let pbase = if pbase_raw + 7 < snode_meta.len() {
            pbase_raw
        } else {
            0usize
        };
        let col_start = snode_meta[pbase] as usize;
        let k = snode_meta[pbase + 1] as usize;
        let nrows = snode_meta[pbase + 2] as usize;
        let val_off = snode_meta[pbase + 3] as usize;
        let m_off = nrows - k;

        // 1. Zero CB_p when at least one child contributes to CB_p.
        if cb_touched && m_off > 0usize {
            let total = m_off * m_off;
            let mut zi = tid;
            while zi < total {
                cb_workspace[dst_cb_off + zi] = zero;
                zi += 32usize;
            }
            if comptime!(need_storage_sync) {
                sync_storage();
            }
            sync_cube();
        }

        // 2. Extend-add all children of `p` from private L1-hot `cb_workspace` tail into L_p and CB_p.
        if c_start < c_end {
            let mut e = c_start;
            while e < c_end {
                let e_raw = children_base + e * 2;
                let e_off = if e_raw + 1 < subtree_tables.len() {
                    e_raw
                } else {
                    0usize
                };
                let c = subtree_tables[e_off] as usize;
                let c_cb_off = subtree_tables[e_off + 1] as usize;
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
                            let v = cb_workspace[c_cb_off + j * m_off_c + r];
                            let r_dst = if pr >= pj { pr } else { pj };
                            let c_dst = if pr >= pj { pj } else { pr };
                            if c_dst < k {
                                l_values[val_off + c_dst * nrows + r_dst] += v;
                            } else {
                                cb_workspace[dst_cb_off + (c_dst - k) * m_off + (r_dst - k)] += v;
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
                            let v = cb_workspace[c_cb_off + j * m_off_c + r];
                            let r_dst = if pr >= pj { pr } else { pj };
                            let c_dst = if pr >= pj { pj } else { pr };
                            if c_dst < k {
                                l_values[val_off + c_dst * nrows + r_dst] += v;
                            } else {
                                cb_workspace[dst_cb_off + (c_dst - k) * m_off + (r_dst - k)] += v;
                            }
                        }
                        j0 += 2usize;
                    }
                } else {
                    let mut j = 0usize;
                    while j < m_off_c {
                        let j_safe = if j < max_moff { j } else { 0usize };
                        let pj = s_rel[j_safe] as usize;
                        let mut r = j + tid;
                        while r < m_off_c {
                            let pr = s_rel[r] as usize;
                            let v = cb_workspace[c_cb_off + j * m_off_c + r];
                            let r_dst = if pr >= pj { pr } else { pj };
                            let c_dst = if pr >= pj { pj } else { pr };
                            if c_dst < k {
                                l_values[val_off + c_dst * nrows + r_dst] += v;
                            } else {
                                cb_workspace[dst_cb_off + (c_dst - k) * m_off + (r_dst - k)] += v;
                            }
                            r += 32usize;
                        }
                        j += 1;
                    }
                }
                if comptime!(need_storage_sync) {
                    sync_storage();
                }
                sync_cube();
                e += 1;
            }
        }

        // 3. Load F_00 into SMEM (full symmetric when use_plane, lower triangle otherwise) and run BK.
        if comptime!(use_plane) {
            if tid < k {
                let mut c = 0usize;
                while c < k {
                    let v = if c <= tid {
                        l_values[val_off + tid + c * nrows]
                    } else {
                        l_values[val_off + c + tid * nrows]
                    };
                    sm[c * SMALL_SMEM_STRIDE + tid] = v;
                    c += 1;
                }
            }
        } else {
            if tid < k {
                s_perm[tid] = tid as u32;
                s_d_diag[tid] = zero;
                s_d_sub[tid] = zero;
                s_d_type[tid] = 0u32;
                let mut c = 0usize;
                while c <= tid {
                    sm[c * SMALL_SMEM_STRIDE + tid] = l_values[val_off + tid + c * nrows];
                    c += 1;
                }
            }
            sync_cube();
        }

        smem_bk_factorize_32(
            &mut sm,
            &mut s_perm,
            &mut s_d_diag,
            &mut s_d_sub,
            &mut s_d_type,
            &mut s_ctrl,
            &mut s_inv_d,
            k,
            tid,
            alpha,
            zero_tol,
            static_reg,
            use_plane,
            max_k,
            SMALL_SMEM_STRIDE,
        );

        // Write L_s, d_data, p_meta back to global memory.
        if tid < k {
            let gcol = col_start + tid;
            d_data[gcol * 2] = s_d_diag[tid];
            d_data[gcol * 2 + 1] = s_d_sub[tid];
            p_meta[gcol * 2] = s_d_type[tid];
            p_meta[gcol * 2 + 1] = s_perm[tid];
            let mut c = 0usize;
            while c <= tid {
                l_values[val_off + tid + c * nrows] = sm[c * SMALL_SMEM_STRIDE + tid];
                c += 1;
            }
        }

        // 4. Off-diagonal solve + 4-column register-blocked SMEM Schur complement (zero w_values!).
        if m_off > 0usize {
            if m_off <= SMALL_SNODE_COLS {
                // Fast path (m_off <= 32): solve W_10 into s_w, then L_10 into l_values & sm.
                if tid < m_off {
                    let mut j = 0usize;
                    while j < k {
                        let orig_c = s_perm[j] as usize;
                        let mut acc = l_values[val_off + (k + tid) + orig_c * nrows];
                        let mut c = 0usize;
                        while c < j {
                            acc -= s_w[c * SMALL_SMEM_STRIDE + tid] * sm[c * SMALL_SMEM_STRIDE + j];
                            c += 1;
                        }
                        s_w[j * SMALL_SMEM_STRIDE + tid] = acc;
                        j += 1;
                    }
                }
                sync_cube();
                if tid < m_off {
                    let mut j2 = 0usize;
                    while j2 < k {
                        let dt = s_d_type[j2];
                        if dt == 1u32 {
                            let lv = s_w[j2 * SMALL_SMEM_STRIDE + tid] * s_inv_d[j2];
                            l_values[val_off + (k + tid) + j2 * nrows] = lv;
                            sm[j2 * SMALL_SMEM_STRIDE + tid] = lv;
                            j2 += 1;
                        } else if dt == 2u32 {
                            let a = s_d_diag[j2];
                            let b = s_d_sub[j2];
                            let c_val = s_d_diag[j2 + 1];
                            let inv_det = s_inv_d[j2];
                            let w0 = s_w[j2 * SMALL_SMEM_STRIDE + tid];
                            let w1 = s_w[(j2 + 1) * SMALL_SMEM_STRIDE + tid];
                            let l0 = (c_val * w0 - b * w1) * inv_det;
                            let l1 = (a * w1 - b * w0) * inv_det;
                            l_values[val_off + (k + tid) + j2 * nrows] = l0;
                            l_values[val_off + (k + tid) + (j2 + 1) * nrows] = l1;
                            sm[j2 * SMALL_SMEM_STRIDE + tid] = l0;
                            sm[(j2 + 1) * SMALL_SMEM_STRIDE + tid] = l1;
                            j2 += 2;
                        } else {
                            l_values[val_off + (k + tid) + j2 * nrows] = zero;
                            sm[j2 * SMALL_SMEM_STRIDE + tid] = zero;
                            j2 += 1;
                        }
                    }
                }
                sync_cube();

                // CB_p = (cb_touched ? CB_p : 0) - L_10 * W_10^T directly from sm * s_w^T!
                if tid < m_off {
                    let mut c0 = 0usize;
                    while c0 < m_off {
                        if tid >= c0 {
                            let c1 = c0 + 1;
                            let c2 = c0 + 2;
                            let c3 = c0 + 3;
                            let has1 = c1 <= tid;
                            let has2 = c2 <= tid;
                            let has3 = c3 <= tid;
                            let c1_s = if has1 { c1 } else { c0 };
                            let c2_s = if has2 { c2 } else { c0 };
                            let c3_s = if has3 { c3 } else { c0 };
                            let mut a0 = zero;
                            let mut a1 = zero;
                            let mut a2 = zero;
                            let mut a3 = zero;
                            let mut jj = 0usize;
                            while jj < k {
                                let j_off = jj * SMALL_SMEM_STRIDE;
                                let lr = sm[j_off + tid];
                                a0 += lr * s_w[j_off + c0];
                                a1 += lr * s_w[j_off + c1_s];
                                a2 += lr * s_w[j_off + c2_s];
                                a3 += lr * s_w[j_off + c3_s];
                                jj += 1;
                            }
                            let dst0 = dst_cb_off + c0 * m_off + tid;
                            if cb_touched {
                                cb_workspace[dst0] -= a0;
                            } else {
                                cb_workspace[dst0] = zero - a0;
                            }
                            if has1 {
                                let dst1 = dst0 + m_off;
                                if cb_touched {
                                    cb_workspace[dst1] -= a1;
                                } else {
                                    cb_workspace[dst1] = zero - a1;
                                }
                            }
                            if has2 {
                                let dst2 = dst0 + 2 * m_off;
                                if cb_touched {
                                    cb_workspace[dst2] -= a2;
                                } else {
                                    cb_workspace[dst2] = zero - a2;
                                }
                            }
                            if has3 {
                                let dst3 = dst0 + 3 * m_off;
                                if cb_touched {
                                    cb_workspace[dst3] -= a3;
                                } else {
                                    cb_workspace[dst3] = zero - a3;
                                }
                            }
                        }
                        c0 += 4usize;
                    }
                }
            } else if comptime!(max_moff > SMALL_SNODE_COLS) {
                // 32 < m_off <= 64: solve strip 0 (0..32) and strip 1 (32..m_off) of L_10,
                // keep L_10[0..32] in sm and L_10[32..m_off] in s_w, then compute Schur via
                // row-side W_r = L_r * D_s (1x mul per 4 columns).
                // Strip 0:
                let mut j = 0usize;
                while j < k {
                    let orig_c = s_perm[j] as usize;
                    let mut acc = l_values[val_off + (k + tid) + orig_c * nrows];
                    let mut c = 0usize;
                    while c < j {
                        acc -= s_w[c * SMALL_SMEM_STRIDE + tid] * sm[c * SMALL_SMEM_STRIDE + j];
                        c += 1;
                    }
                    s_w[j * SMALL_SMEM_STRIDE + tid] = acc;
                    j += 1;
                }
                let mut j2 = 0usize;
                while j2 < k {
                    let dt = s_d_type[j2];
                    if dt == 1u32 {
                        l_values[val_off + (k + tid) + j2 * nrows] =
                            s_w[j2 * SMALL_SMEM_STRIDE + tid] * s_inv_d[j2];
                        j2 += 1;
                    } else if dt == 2u32 {
                        let a = s_d_diag[j2];
                        let b = s_d_sub[j2];
                        let c_val = s_d_diag[j2 + 1];
                        let inv_det = s_inv_d[j2];
                        let w0 = s_w[j2 * SMALL_SMEM_STRIDE + tid];
                        let w1 = s_w[(j2 + 1) * SMALL_SMEM_STRIDE + tid];
                        l_values[val_off + (k + tid) + j2 * nrows] =
                            (c_val * w0 - b * w1) * inv_det;
                        l_values[val_off + (k + tid) + (j2 + 1) * nrows] =
                            (a * w1 - b * w0) * inv_det;
                        j2 += 2;
                    } else {
                        l_values[val_off + (k + tid) + j2 * nrows] = zero;
                        j2 += 1;
                    }
                }
                sync_cube();

                // Strip 1:
                let r1 = tid + 32usize;
                if r1 < m_off {
                    let mut j = 0usize;
                    while j < k {
                        let orig_c = s_perm[j] as usize;
                        let mut acc = l_values[val_off + (k + r1) + orig_c * nrows];
                        let mut c = 0usize;
                        while c < j {
                            acc -= s_w[c * SMALL_SMEM_STRIDE + tid] * sm[c * SMALL_SMEM_STRIDE + j];
                            c += 1;
                        }
                        s_w[j * SMALL_SMEM_STRIDE + tid] = acc;
                        j += 1;
                    }
                }
                sync_cube();

                // Store strip 1 L_10 to l_values & overwrite s_w in-place; reload strip 0 into sm.
                if r1 < m_off {
                    let mut j2 = 0usize;
                    while j2 < k {
                        let dt = s_d_type[j2];
                        if dt == 1u32 {
                            let lv = s_w[j2 * SMALL_SMEM_STRIDE + tid] * s_inv_d[j2];
                            l_values[val_off + (k + r1) + j2 * nrows] = lv;
                            s_w[j2 * SMALL_SMEM_STRIDE + tid] = lv;
                            j2 += 1;
                        } else if dt == 2u32 {
                            let a = s_d_diag[j2];
                            let b = s_d_sub[j2];
                            let c_val = s_d_diag[j2 + 1];
                            let inv_det = s_inv_d[j2];
                            let w0 = s_w[j2 * SMALL_SMEM_STRIDE + tid];
                            let w1 = s_w[(j2 + 1) * SMALL_SMEM_STRIDE + tid];
                            let l0 = (c_val * w0 - b * w1) * inv_det;
                            let l1 = (a * w1 - b * w0) * inv_det;
                            l_values[val_off + (k + r1) + j2 * nrows] = l0;
                            l_values[val_off + (k + r1) + (j2 + 1) * nrows] = l1;
                            s_w[j2 * SMALL_SMEM_STRIDE + tid] = l0;
                            s_w[(j2 + 1) * SMALL_SMEM_STRIDE + tid] = l1;
                            j2 += 2;
                        } else {
                            l_values[val_off + (k + r1) + j2 * nrows] = zero;
                            s_w[j2 * SMALL_SMEM_STRIDE + tid] = zero;
                            j2 += 1;
                        }
                    }
                }
                let mut jl = 0usize;
                while jl < k {
                    sm[jl * SMALL_SMEM_STRIDE + tid] = l_values[val_off + (k + tid) + jl * nrows];
                    jl += 1;
                }
                sync_cube();

                // Q00: r = tid in 0..32, c0 in 0..32 (step 4).
                let mut c0 = 0usize;
                while c0 < 32usize {
                    if tid >= c0 {
                        let c1 = c0 + 1;
                        let c2 = c0 + 2;
                        let c3 = c0 + 3;
                        let has1 = c1 <= tid;
                        let has2 = c2 <= tid;
                        let has3 = c3 <= tid;
                        let mut a0 = zero;
                        let mut a1 = zero;
                        let mut a2 = zero;
                        let mut a3 = zero;
                        let mut jj = 0usize;
                        while jj < k {
                            let dt = s_d_type[jj];
                            if dt == 1u32 {
                                let j_off = jj * SMALL_SMEM_STRIDE;
                                let wr = sm[j_off + tid] * s_d_diag[jj];
                                a0 += wr * sm[j_off + c0];
                                if has1 {
                                    a1 += wr * sm[j_off + c1];
                                }
                                if has2 {
                                    a2 += wr * sm[j_off + c2];
                                }
                                if has3 {
                                    a3 += wr * sm[j_off + c3];
                                }
                                jj += 1;
                            } else if dt == 2u32 {
                                let j0_off = jj * SMALL_SMEM_STRIDE;
                                let j1_off = (jj + 1) * SMALL_SMEM_STRIDE;
                                let lr0 = sm[j0_off + tid];
                                let lr1 = sm[j1_off + tid];
                                let da = s_d_diag[jj];
                                let db = s_d_sub[jj];
                                let dc = s_d_diag[jj + 1];
                                let wr0 = da * lr0 + db * lr1;
                                let wr1 = db * lr0 + dc * lr1;
                                a0 += wr0 * sm[j0_off + c0] + wr1 * sm[j1_off + c0];
                                if has1 {
                                    a1 += wr0 * sm[j0_off + c1] + wr1 * sm[j1_off + c1];
                                }
                                if has2 {
                                    a2 += wr0 * sm[j0_off + c2] + wr1 * sm[j1_off + c2];
                                }
                                if has3 {
                                    a3 += wr0 * sm[j0_off + c3] + wr1 * sm[j1_off + c3];
                                }
                                jj += 2;
                            } else {
                                jj += 1;
                            }
                        }
                        let dst0 = dst_cb_off + c0 * m_off + tid;
                        if cb_touched {
                            cb_workspace[dst0] -= a0;
                        } else {
                            cb_workspace[dst0] = zero - a0;
                        }
                        if has1 {
                            let dst1 = dst0 + m_off;
                            if cb_touched {
                                cb_workspace[dst1] -= a1;
                            } else {
                                cb_workspace[dst1] = zero - a1;
                            }
                        }
                        if has2 {
                            let dst2 = dst0 + 2 * m_off;
                            if cb_touched {
                                cb_workspace[dst2] -= a2;
                            } else {
                                cb_workspace[dst2] = zero - a2;
                            }
                        }
                        if has3 {
                            let dst3 = dst0 + 3 * m_off;
                            if cb_touched {
                                cb_workspace[dst3] -= a3;
                            } else {
                                cb_workspace[dst3] = zero - a3;
                            }
                        }
                    }
                    c0 += 4usize;
                }

                // Q10 & Q11: r = 32 + tid < m_off.
                if r1 < m_off {
                    // Q10: c0 in 0..32 (all 4 columns strictly < r1).
                    let mut c0 = 0usize;
                    while c0 < 32usize {
                        let c1 = c0 + 1;
                        let c2 = c0 + 2;
                        let c3 = c0 + 3;
                        let mut a0 = zero;
                        let mut a1 = zero;
                        let mut a2 = zero;
                        let mut a3 = zero;
                        let mut jj = 0usize;
                        while jj < k {
                            let dt = s_d_type[jj];
                            if dt == 1u32 {
                                let j_off = jj * SMALL_SMEM_STRIDE;
                                let wr = s_w[j_off + tid] * s_d_diag[jj];
                                a0 += wr * sm[j_off + c0];
                                a1 += wr * sm[j_off + c1];
                                a2 += wr * sm[j_off + c2];
                                a3 += wr * sm[j_off + c3];
                                jj += 1;
                            } else if dt == 2u32 {
                                let j0_off = jj * SMALL_SMEM_STRIDE;
                                let j1_off = (jj + 1) * SMALL_SMEM_STRIDE;
                                let lr0 = s_w[j0_off + tid];
                                let lr1 = s_w[j1_off + tid];
                                let da = s_d_diag[jj];
                                let db = s_d_sub[jj];
                                let dc = s_d_diag[jj + 1];
                                let wr0 = da * lr0 + db * lr1;
                                let wr1 = db * lr0 + dc * lr1;
                                a0 += wr0 * sm[j0_off + c0] + wr1 * sm[j1_off + c0];
                                a1 += wr0 * sm[j0_off + c1] + wr1 * sm[j1_off + c1];
                                a2 += wr0 * sm[j0_off + c2] + wr1 * sm[j1_off + c2];
                                a3 += wr0 * sm[j0_off + c3] + wr1 * sm[j1_off + c3];
                                jj += 2;
                            } else {
                                jj += 1;
                            }
                        }
                        let dst0 = dst_cb_off + c0 * m_off + r1;
                        if cb_touched {
                            cb_workspace[dst0] -= a0;
                            cb_workspace[dst0 + m_off] -= a1;
                            cb_workspace[dst0 + 2 * m_off] -= a2;
                            cb_workspace[dst0 + 3 * m_off] -= a3;
                        } else {
                            cb_workspace[dst0] = zero - a0;
                            cb_workspace[dst0 + m_off] = zero - a1;
                            cb_workspace[dst0 + 2 * m_off] = zero - a2;
                            cb_workspace[dst0 + 3 * m_off] = zero - a3;
                        }
                        c0 += 4usize;
                    }

                    // Q11: c0_rel in 0..m_hi (c = 32 + c0_rel <= r1).
                    let m_hi = m_off - 32usize;
                    let mut c0 = 0usize;
                    while c0 < m_hi {
                        if tid >= c0 {
                            let c1 = c0 + 1;
                            let c2 = c0 + 2;
                            let c3 = c0 + 3;
                            let has1 = c1 <= tid;
                            let has2 = c2 <= tid;
                            let has3 = c3 <= tid;
                            let mut a0 = zero;
                            let mut a1 = zero;
                            let mut a2 = zero;
                            let mut a3 = zero;
                            let mut jj = 0usize;
                            while jj < k {
                                let dt = s_d_type[jj];
                                if dt == 1u32 {
                                    let j_off = jj * SMALL_SMEM_STRIDE;
                                    let wr = s_w[j_off + tid] * s_d_diag[jj];
                                    a0 += wr * s_w[j_off + c0];
                                    if has1 {
                                        a1 += wr * s_w[j_off + c1];
                                    }
                                    if has2 {
                                        a2 += wr * s_w[j_off + c2];
                                    }
                                    if has3 {
                                        a3 += wr * s_w[j_off + c3];
                                    }
                                    jj += 1;
                                } else if dt == 2u32 {
                                    let j0_off = jj * SMALL_SMEM_STRIDE;
                                    let j1_off = (jj + 1) * SMALL_SMEM_STRIDE;
                                    let lr0 = s_w[j0_off + tid];
                                    let lr1 = s_w[j1_off + tid];
                                    let da = s_d_diag[jj];
                                    let db = s_d_sub[jj];
                                    let dc = s_d_diag[jj + 1];
                                    let wr0 = da * lr0 + db * lr1;
                                    let wr1 = db * lr0 + dc * lr1;
                                    a0 += wr0 * s_w[j0_off + c0] + wr1 * s_w[j1_off + c0];
                                    if has1 {
                                        a1 += wr0 * s_w[j0_off + c1] + wr1 * s_w[j1_off + c1];
                                    }
                                    if has2 {
                                        a2 += wr0 * s_w[j0_off + c2] + wr1 * s_w[j1_off + c2];
                                    }
                                    if has3 {
                                        a3 += wr0 * s_w[j0_off + c3] + wr1 * s_w[j1_off + c3];
                                    }
                                    jj += 2;
                                } else {
                                    jj += 1;
                                }
                            }
                            let dst0 = dst_cb_off + (32usize + c0) * m_off + r1;
                            if cb_touched {
                                cb_workspace[dst0] -= a0;
                            } else {
                                cb_workspace[dst0] = zero - a0;
                            }
                            if has1 {
                                let dst1 = dst0 + m_off;
                                if cb_touched {
                                    cb_workspace[dst1] -= a1;
                                } else {
                                    cb_workspace[dst1] = zero - a1;
                                }
                            }
                            if has2 {
                                let dst2 = dst0 + 2 * m_off;
                                if cb_touched {
                                    cb_workspace[dst2] -= a2;
                                } else {
                                    cb_workspace[dst2] = zero - a2;
                                }
                            }
                            if has3 {
                                let dst3 = dst0 + 3 * m_off;
                                if cb_touched {
                                    cb_workspace[dst3] -= a3;
                                } else {
                                    cb_workspace[dst3] = zero - a3;
                                }
                            }
                        }
                        c0 += 4usize;
                    }
                }
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        node_idx += 1;
    }

    // One inertia atomic accumulation per subtree.
    if tid == 0 {
        if s_ctrl[3] > 0u32 {
            inertia[0].fetch_add(s_ctrl[3]);
        }
        if s_ctrl[4] > 0u32 {
            inertia[1].fetch_add(s_ctrl[4]);
        }
        if s_ctrl[5] > 0u32 {
            inertia[2].fetch_add(s_ctrl[5]);
        }
    }
}

/// Global-memory helper: symmetric swap of `(a, b)` in a large `k x k` diagonal block of `l_values`.
#[cube]
fn global_sym_swap<F: Float>(
    l_values: &mut [F],
    p_meta: &mut [u32],
    val_off: usize,
    nrows: usize,
    col_start: usize,
    a: usize,
    b: usize,
    k: usize,
    tid: usize,
    nthreads: usize,
) {
    if tid == 0 {
        let pa = val_off + a + a * nrows;
        let pb = val_off + b + b * nrows;
        let da = l_values[pa];
        let db = l_values[pb];
        l_values[pa] = db;
        l_values[pb] = da;

        let p0 = p_meta[(col_start + a) * 2 + 1];
        let p1 = p_meta[(col_start + b) * 2 + 1];
        p_meta[(col_start + a) * 2 + 1] = p1;
        p_meta[(col_start + b) * 2 + 1] = p0;
    }
    let mut c = tid;
    while c < a {
        let pa = val_off + a + c * nrows;
        let pb = val_off + b + c * nrows;
        let la = l_values[pa];
        let lb = l_values[pb];
        l_values[pa] = lb;
        l_values[pb] = la;
        c += nthreads;
    }
    let mut i = a + 1 + tid;
    while i < b {
        let pa = val_off + i + a * nrows;
        let pb = val_off + b + i * nrows;
        let va = l_values[pa];
        let vb = l_values[pb];
        l_values[pa] = vb;
        l_values[pb] = va;
        i += nthreads;
    }
    let mut r = b + 1 + tid;
    while r < k {
        let pa = val_off + r + a * nrows;
        let pb = val_off + r + b * nrows;
        let va = l_values[pa];
        let vb = l_values[pb];
        l_values[pa] = vb;
        l_values[pb] = va;
        r += nthreads;
    }
}

/// Level-batched all-in-SMEM Bunch–Kaufman factorization kernel for medium supernodes
/// (`ncols <= smem_cols`, `has_j0 = false`) and large-supernode terminal tail finishes
/// (`k - j0 <= smem_cols`, `has_j0 = true`).
///
/// Loads the entire lower triangle of `F[j_start..k, j_start..k]` into padded shared memory
/// `s_a[smem_cols * (smem_cols + 1)]`, runs all `m = k - j_start` Bunch–Kaufman steps with
/// **zero global memory traffic** (2 barriers/col on the 95%+ 1×1 unswapped fast path), writes
/// `L`, `D`, `p_meta`, and `inertia` back once, and (when `has_j0 && j_start > 0 && any_swapped`)
/// fuses left-column row permutations across `0..j_start` using `s_a` as an 8-column scratch.
///
/// Uses 7 storage buffers (`<= 8` WebGPU limit) and `<= 47.7 KB` (`HI`), `<= 32.0 KB` (`LO`,
/// Metal-safe), or `<= 15.0 KB` (`MIN`, WebGPU-safe) SMEM.
/// Shared all-in-SMEM Bunch–Kaufman panel body (256 threads / 8 warps) used by both
/// `batched_snode_bk_smem_panel_kernel` and `batched_ldlt_ext_smem_panel_kernel`.
/// Register-blocked lower-triangular SMEM SYRK flush for deferred fast-path 1x1 Bunch-Kaufman
/// updates: `s_a[r, c] -= sum_{p=0..b_cnt} L[r, j0+p] * D[j0+p] * L[c, j0+p]` for all
/// `j_lim <= c <= r < m`. Uses 2x2 per thread when `m - j_lim <= 32` and 4x4 per thread
/// (skipping strictly upper-triangular 64x64 tiles) when `m - j_lim > 32`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn bk_syrk_flush_smem<F: Float>(
    s_a: &mut Shared<[F]>,
    s_bd: &Shared<[F]>,
    m: usize,
    m2_1: usize,
    j0: usize,
    b_cnt: usize,
    j_lim: usize,
    tid: usize,
    #[comptime] use_4x4: bool,
) {
    let zero = F::new(0.0_f32);
    let tx = tid & 15usize;
    let ty = tid >> 4usize;
    let n_trail = m - j_lim;

    if n_trail <= 32usize {
        let r0 = tx;
        let r1 = tx + 16usize;
        let c0 = ty;
        let c1 = ty + 16usize;
        let has_r0 = r0 < n_trail;
        let has_r1 = r1 < n_trail;
        let has_c0 = c0 < n_trail;
        let has_c1 = c1 < n_trail;
        let sr0 = if has_r0 { j_lim + r0 } else { 0usize };
        let sr1 = if has_r1 { j_lim + r1 } else { 0usize };
        let sc0 = if has_c0 { j_lim + c0 } else { 0usize };
        let sc1 = if has_c1 { j_lim + c1 } else { 0usize };
        let mut a00 = zero;
        let mut a10 = zero;
        let mut a01 = zero;
        let mut a11 = zero;
        let mut kp = 0usize;
        while kp < b_cnt {
            let p = j0 + kp;
            let po = (p * (m2_1 - p)) >> 1usize;
            let dp = s_bd[kp];
            let l0 = s_a[po + sr0];
            let l1 = s_a[po + sr1];
            let w0 = s_a[po + sc0] * dp;
            let w1 = s_a[po + sc1] * dp;
            a00 += l0 * w0;
            a10 += l1 * w0;
            a01 += l0 * w1;
            a11 += l1 * w1;
            kp += 1;
        }
        if has_c0 {
            let off0 = (sc0 * (m2_1 - sc0)) >> 1usize;
            if has_r0 && sr0 >= sc0 {
                s_a[off0 + sr0] -= a00;
            }
            if has_r1 && sr1 >= sc0 {
                s_a[off0 + sr1] -= a10;
            }
        }
        if has_c1 {
            let off1 = (sc1 * (m2_1 - sc1)) >> 1usize;
            if has_r0 && sr0 >= sc1 {
                s_a[off1 + sr0] -= a01;
            }
            if has_r1 && sr1 >= sc1 {
                s_a[off1 + sr1] -= a11;
            }
        }
    } else if n_trail <= 48usize {
        let r0 = tx;
        let r1 = tx + 16usize;
        let r2 = tx + 32usize;
        let c0 = ty;
        let c1 = ty + 16usize;
        let c2 = ty + 32usize;
        let has_r0 = r0 < n_trail;
        let has_r1 = r1 < n_trail;
        let has_r2 = r2 < n_trail;
        let has_c0 = c0 < n_trail;
        let has_c1 = c1 < n_trail;
        let has_c2 = c2 < n_trail;
        let sr0 = if has_r0 { j_lim + r0 } else { 0usize };
        let sr1 = if has_r1 { j_lim + r1 } else { 0usize };
        let sr2 = if has_r2 { j_lim + r2 } else { 0usize };
        let sc0 = if has_c0 { j_lim + c0 } else { 0usize };
        let sc1 = if has_c1 { j_lim + c1 } else { 0usize };
        let sc2 = if has_c2 { j_lim + c2 } else { 0usize };
        let mut a00 = zero;
        let mut a10 = zero;
        let mut a20 = zero;
        let mut a01 = zero;
        let mut a11 = zero;
        let mut a21 = zero;
        let mut a02 = zero;
        let mut a12 = zero;
        let mut a22 = zero;
        let mut kp = 0usize;
        while kp < b_cnt {
            let p = j0 + kp;
            let po = (p * (m2_1 - p)) >> 1usize;
            let dp = s_bd[kp];
            let l0 = s_a[po + sr0];
            let l1 = s_a[po + sr1];
            let l2 = s_a[po + sr2];
            let w0 = s_a[po + sc0] * dp;
            let w1 = s_a[po + sc1] * dp;
            let w2 = s_a[po + sc2] * dp;
            a00 += l0 * w0;
            a10 += l1 * w0;
            a20 += l2 * w0;
            a01 += l0 * w1;
            a11 += l1 * w1;
            a21 += l2 * w1;
            a02 += l0 * w2;
            a12 += l1 * w2;
            a22 += l2 * w2;
            kp += 1;
        }
        if has_c0 {
            let off0 = (sc0 * (m2_1 - sc0)) >> 1usize;
            if has_r0 && sr0 >= sc0 {
                s_a[off0 + sr0] -= a00;
            }
            if has_r1 && sr1 >= sc0 {
                s_a[off0 + sr1] -= a10;
            }
            if has_r2 && sr2 >= sc0 {
                s_a[off0 + sr2] -= a20;
            }
        }
        if has_c1 {
            let off1 = (sc1 * (m2_1 - sc1)) >> 1usize;
            if has_r0 && sr0 >= sc1 {
                s_a[off1 + sr0] -= a01;
            }
            if has_r1 && sr1 >= sc1 {
                s_a[off1 + sr1] -= a11;
            }
            if has_r2 && sr2 >= sc1 {
                s_a[off1 + sr2] -= a21;
            }
        }
        if has_c2 {
            let off2 = (sc2 * (m2_1 - sc2)) >> 1usize;
            if has_r0 && sr0 >= sc2 {
                s_a[off2 + sr0] -= a02;
            }
            if has_r1 && sr1 >= sc2 {
                s_a[off2 + sr1] -= a12;
            }
            if has_r2 && sr2 >= sc2 {
                s_a[off2 + sr2] -= a22;
            }
        }
    } else if comptime!(use_4x4) {
        let mut c_base = 0usize;
        while c_base < n_trail {
            let c0 = c_base + ty;
            let c1 = c0 + 16usize;
            let c2 = c0 + 32usize;
            let c3 = c0 + 48usize;
            let has_c0 = c0 < n_trail;
            let has_c1 = c1 < n_trail;
            let has_c2 = c2 < n_trail;
            let has_c3 = c3 < n_trail;
            let sc0 = if has_c0 { j_lim + c0 } else { 0usize };
            let sc1 = if has_c1 { j_lim + c1 } else { 0usize };
            let sc2 = if has_c2 { j_lim + c2 } else { 0usize };
            let sc3 = if has_c3 { j_lim + c3 } else { 0usize };
            let off0 = (sc0 * (m2_1 - sc0)) >> 1usize;
            let off1 = (sc1 * (m2_1 - sc1)) >> 1usize;
            let off2 = (sc2 * (m2_1 - sc2)) >> 1usize;
            let off3 = (sc3 * (m2_1 - sc3)) >> 1usize;

            let mut r_base = c_base;
            while r_base < n_trail {
                let r0 = r_base + tx;
                let r1 = r0 + 16usize;
                let r2 = r0 + 32usize;
                let r3 = r0 + 48usize;
                let has_r0 = r0 < n_trail;
                let has_r1 = r1 < n_trail;
                let has_r2 = r2 < n_trail;
                let has_r3 = r3 < n_trail;
                let sr0 = if has_r0 { j_lim + r0 } else { 0usize };
                let sr1 = if has_r1 { j_lim + r1 } else { 0usize };
                let sr2 = if has_r2 { j_lim + r2 } else { 0usize };
                let sr3 = if has_r3 { j_lim + r3 } else { 0usize };
                let mut a00 = zero;
                let mut a10 = zero;
                let mut a20 = zero;
                let mut a30 = zero;
                let mut a01 = zero;
                let mut a11 = zero;
                let mut a21 = zero;
                let mut a31 = zero;
                let mut a02 = zero;
                let mut a12 = zero;
                let mut a22 = zero;
                let mut a32 = zero;
                let mut a03 = zero;
                let mut a13 = zero;
                let mut a23 = zero;
                let mut a33 = zero;
                let mut kp = 0usize;
                while kp < b_cnt {
                    let p = j0 + kp;
                    let po = (p * (m2_1 - p)) >> 1usize;
                    let dp = s_bd[kp];
                    let l0 = s_a[po + sr0];
                    let l1 = s_a[po + sr1];
                    let l2 = s_a[po + sr2];
                    let l3 = s_a[po + sr3];
                    let w0 = s_a[po + sc0] * dp;
                    let w1 = s_a[po + sc1] * dp;
                    let w2 = s_a[po + sc2] * dp;
                    let w3 = s_a[po + sc3] * dp;
                    a00 += l0 * w0;
                    a10 += l1 * w0;
                    a20 += l2 * w0;
                    a30 += l3 * w0;
                    a01 += l0 * w1;
                    a11 += l1 * w1;
                    a21 += l2 * w1;
                    a31 += l3 * w1;
                    a02 += l0 * w2;
                    a12 += l1 * w2;
                    a22 += l2 * w2;
                    a32 += l3 * w2;
                    a03 += l0 * w3;
                    a13 += l1 * w3;
                    a23 += l2 * w3;
                    a33 += l3 * w3;
                    kp += 1;
                }
                if has_c0 {
                    if has_r0 && sr0 >= sc0 {
                        s_a[off0 + sr0] -= a00;
                    }
                    if has_r1 && sr1 >= sc0 {
                        s_a[off0 + sr1] -= a10;
                    }
                    if has_r2 && sr2 >= sc0 {
                        s_a[off0 + sr2] -= a20;
                    }
                    if has_r3 && sr3 >= sc0 {
                        s_a[off0 + sr3] -= a30;
                    }
                }
                if has_c1 {
                    if has_r0 && sr0 >= sc1 {
                        s_a[off1 + sr0] -= a01;
                    }
                    if has_r1 && sr1 >= sc1 {
                        s_a[off1 + sr1] -= a11;
                    }
                    if has_r2 && sr2 >= sc1 {
                        s_a[off1 + sr2] -= a21;
                    }
                    if has_r3 && sr3 >= sc1 {
                        s_a[off1 + sr3] -= a31;
                    }
                }
                if has_c2 {
                    if has_r0 && sr0 >= sc2 {
                        s_a[off2 + sr0] -= a02;
                    }
                    if has_r1 && sr1 >= sc2 {
                        s_a[off2 + sr1] -= a12;
                    }
                    if has_r2 && sr2 >= sc2 {
                        s_a[off2 + sr2] -= a22;
                    }
                    if has_r3 && sr3 >= sc2 {
                        s_a[off2 + sr3] -= a32;
                    }
                }
                if has_c3 {
                    if has_r0 && sr0 >= sc3 {
                        s_a[off3 + sr0] -= a03;
                    }
                    if has_r1 && sr1 >= sc3 {
                        s_a[off3 + sr1] -= a13;
                    }
                    if has_r2 && sr2 >= sc3 {
                        s_a[off3 + sr2] -= a23;
                    }
                    if has_r3 && sr3 >= sc3 {
                        s_a[off3 + sr3] -= a33;
                    }
                }
                r_base += 64usize;
            }
            c_base += 64usize;
        }
    } else {
        let mut c_base = 0usize;
        while c_base < n_trail {
            let c0 = c_base + ty;
            let c1 = c0 + 16usize;
            let has_c0 = c0 < n_trail;
            let has_c1 = c1 < n_trail;
            let sc0 = if has_c0 { j_lim + c0 } else { 0usize };
            let sc1 = if has_c1 { j_lim + c1 } else { 0usize };
            let off0 = (sc0 * (m2_1 - sc0)) >> 1usize;
            let off1 = (sc1 * (m2_1 - sc1)) >> 1usize;

            let mut r_base = c_base;
            while r_base < n_trail {
                let r0 = r_base + tx;
                let r1 = r0 + 16usize;
                let has_r0 = r0 < n_trail;
                let has_r1 = r1 < n_trail;
                let sr0 = if has_r0 { j_lim + r0 } else { 0usize };
                let sr1 = if has_r1 { j_lim + r1 } else { 0usize };
                let mut a00 = zero;
                let mut a10 = zero;
                let mut a01 = zero;
                let mut a11 = zero;
                let mut kp = 0usize;
                while kp < b_cnt {
                    let p = j0 + kp;
                    let po = (p * (m2_1 - p)) >> 1usize;
                    let dp = s_bd[kp];
                    let l0 = s_a[po + sr0];
                    let l1 = s_a[po + sr1];
                    let w0 = s_a[po + sc0] * dp;
                    let w1 = s_a[po + sc1] * dp;
                    a00 += l0 * w0;
                    a10 += l1 * w0;
                    a01 += l0 * w1;
                    a11 += l1 * w1;
                    kp += 1;
                }
                if has_c0 {
                    if has_r0 && sr0 >= sc0 {
                        s_a[off0 + sr0] -= a00;
                    }
                    if has_r1 && sr1 >= sc0 {
                        s_a[off0 + sr1] -= a10;
                    }
                }
                if has_c1 {
                    if has_r0 && sr0 >= sc1 {
                        s_a[off1 + sr0] -= a01;
                    }
                    if has_r1 && sr1 >= sc1 {
                        s_a[off1 + sr1] -= a11;
                    }
                }
                r_base += 32usize;
            }
            c_base += 32usize;
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn bk_smem_panel_body<F: Float>(
    l_values: &mut [F],
    w_values: &mut [F],
    d_data: &mut [F],
    p_meta: &mut [u32],
    inertia: &mut [Atomic<u32>],
    col_start: usize,
    k: usize,
    nrows: usize,
    val_off: usize,
    w_off: usize,
    j_start: usize,
    alpha: F,
    zero_tol: F,
    static_reg: F,
    #[comptime] smem_cols: usize,
    #[comptime] use_plane: bool,
    #[comptime] _need_storage_sync: bool,
    #[comptime] red_len: usize,
    #[comptime] has_j0: bool,
    #[comptime] fuse_offdiag: bool,
    #[comptime] use_4x4: bool,
) {
    let m = k - j_start;
    let m2_1 = 2usize * m - 1usize;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    // Packed lower-triangular SMEM: column c (0 <= c < m), row r (c <= r < m) lives at
    // `((c * (2*m - 1 - c)) >> 1) + r`. Consecutive rows are adjacent -> zero bank conflicts.
    let mut s_a = Shared::<[F]>::new_slice(comptime!(smem_cols * (smem_cols + 1) / 2));
    let mut s_wcol = Shared::<[F]>::new_slice(smem_cols);
    let mut s_perm = Shared::<[u32]>::new_slice(smem_cols);
    let mut s_orig_perm = Shared::<[u32]>::new_slice(comptime!(if has_j0 { smem_cols } else { 1 }));
    let mut s_max_val = Shared::<[F]>::new_slice(red_len);
    let mut s_max_idx = Shared::<[u32]>::new_slice(red_len);
    // [0]=mode, [1]=sw_a, [2]=sw_b, [3]=pos, [4]=neg, [5]=zero, [6]=need_r, [7]=any_swapped
    let mut s_ctrl = Shared::<[u32]>::new_slice(8usize);
    let mut s_inv_d = Shared::<[F]>::new_slice(1usize);
    let mut s_bd = Shared::<[F]>::new_slice(comptime!(if use_plane && smem_cols > 32 {
        16usize
    } else {
        1usize
    }));
    let mut s_dt = Shared::<[u32]>::new_slice(comptime!(if fuse_offdiag && use_plane {
        smem_cols
    } else {
        1
    }));
    let mut s_d_diag = Shared::<[F]>::new_slice(comptime!(if fuse_offdiag && use_plane {
        smem_cols
    } else {
        1
    }));
    let mut s_d_sub = Shared::<[F]>::new_slice(comptime!(if fuse_offdiag && use_plane {
        smem_cols
    } else {
        1
    }));
    let mut s_d_inv = Shared::<[F]>::new_slice(comptime!(if fuse_offdiag && use_plane {
        smem_cols
    } else {
        1
    }));
    let mut s_w_tile = Shared::<[F]>::new_slice(comptime!(if fuse_offdiag && use_plane {
        smem_cols * 17usize
    } else {
        1usize
    }));

    // 1. Load lower triangle of F[j_start..k, j_start..k] into packed s_a.
    let mut lc = warp;
    while lc < m {
        let g_col = val_off + j_start + (j_start + lc) * nrows;
        let s_col = (lc * (m2_1 - lc)) >> 1usize;
        let mut r = lc + lane;
        while r < m {
            s_a[s_col + r] = l_values[g_col + r];
            r += 32usize;
        }
        lc += 8usize;
    }
    if tid < m {
        s_perm[tid] = tid as u32;
        if comptime!(has_j0) {
            s_orig_perm[tid] = p_meta[(col_start + j_start + tid) * 2 + 1];
        }
    }
    if tid < 8usize {
        s_ctrl[tid] = 0u32;
    }
    sync_cube();

    // 2. All-in-SMEM Bunch-Kaufman factorization on packed lower-triangular s_a.
    //    When `use_plane && smem_cols > 32`, consecutive fast-path 1x1 pivots defer trailing
    //    updates on columns `>= j_lim = min(j0 + 16, m)` into register-blocked rank-16 SYRKs.
    let n_piv_warps = comptime!(if smem_cols <= 64 { 2usize } else { 4usize });
    let mut j = 0usize;
    let mut j0 = 0usize;
    while j < m {
        let j_lim = if comptime!(use_plane && smem_cols > 32) {
            if j0 + 16usize < m { j0 + 16usize } else { m }
        } else {
            m
        };
        let j_col = (j * (m2_1 - j)) >> 1usize;
        let r_arg = j + tid;
        let mut best_v = F::new(-1.0_f32);
        let mut best_r = m as u32;
        if tid == 0usize {
            let val = s_a[j_col + j];
            s_wcol[j] = val;
            s_inv_d[0] = if F::abs(val) > zero_tol {
                one / val
            } else {
                zero
            };
        } else if r_arg < m {
            let val = s_a[j_col + r_arg];
            s_wcol[r_arg] = val;
            best_v = F::abs(val);
            best_r = r_arg as u32;
        }

        let mut handled_fast = false;
        if comptime!(use_plane) {
            let wmax = plane_max(best_v);
            let cand = if best_v == wmax { best_r } else { m as u32 };
            let widx = plane_min(cand);
            if warp < n_piv_warps && lane == 0usize {
                s_max_val[warp] = wmax;
                s_max_idx[warp] = widx;
            }
            sync_cube();

            let mut mv = s_max_val[0];
            let mut mi = s_max_idx[0];
            if comptime!(smem_cols <= 64) {
                let wv = s_max_val[1];
                let wi = s_max_idx[1];
                if wv > mv || (wv == mv && wi < mi) {
                    mv = wv;
                    mi = wi;
                }
            } else {
                #[unroll]
                for w in 1usize..4usize {
                    let wv = s_max_val[w];
                    let wi = s_max_idx[w];
                    if wv > mv || (wv == mv && wi < mi) {
                        mv = wv;
                        mi = wi;
                    }
                }
            }
            let d0 = s_wcol[j];
            let ajj = F::abs(d0);
            let omega1 = if j + 1 < m { mv } else { zero };
            let r_idx = if j + 1 < m { mi } else { j as u32 };
            let max_col = if omega1 > ajj { omega1 } else { ajj };

            if max_col > zero_tol && ajj >= alpha * omega1 && ajj > zero_tol {
                // Fast path (95%+): 1x1 unswapped pivot, 2 barriers/col total.
                handled_fast = true;
                let inv_d = s_inv_d[0];
                if tid == 0usize {
                    let gcol = col_start + j_start + j;
                    d_data[gcol * 2] = d0;
                    d_data[gcol * 2 + 1] = zero;
                    p_meta[gcol * 2] = 1u32;
                    if comptime!(use_plane && smem_cols > 32) {
                        s_bd[j - j0] = d0;
                    }
                    if comptime!(fuse_offdiag && use_plane) {
                        s_dt[j] = 1u32;
                        s_d_inv[j] = inv_d;
                    }
                    if d0 > zero {
                        s_ctrl[3] += 1u32;
                    } else {
                        s_ctrl[4] += 1u32;
                    }
                    s_a[j_col + j] = one;
                } else if r_arg < m {
                    s_a[j_col + r_arg] = s_wcol[r_arg] * inv_d;
                }

                // Update only remaining columns inside the active panel `[j+1, j_lim)`.
                let mut col = j + 1 + warp;
                while col < j_lim {
                    let lc_v = s_wcol[col] * inv_d;
                    let c_off = (col * (m2_1 - col)) >> 1usize;
                    let mut r = col + lane;
                    while r < m {
                        s_a[c_off + r] -= s_wcol[r] * lc_v;
                        r += 32usize;
                    }
                    col += 8usize;
                }
                sync_cube();
                j += 1;
                if comptime!(use_plane && smem_cols > 32) {
                    if j == j_lim && j_lim < m {
                        bk_syrk_flush_smem::<F>(
                            &mut s_a,
                            &s_bd,
                            m,
                            m2_1,
                            j0,
                            j - j0,
                            j_lim,
                            tid,
                            use_4x4,
                        );
                        sync_cube();
                        j0 = j;
                    }
                }
            } else if tid == 0usize {
                if max_col <= zero_tol {
                    s_ctrl[0] = 0u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = j as u32;
                    s_ctrl[6] = 0u32;
                } else {
                    s_ctrl[2] = r_idx;
                    s_ctrl[6] = 1u32;
                }
            }
            if !handled_fast {
                sync_cube();
            }
        } else {
            if tid < 128usize {
                s_max_val[tid] = best_v;
                s_max_idx[tid] = best_r;
            }
            sync_cube();

            let mut step = 64usize;
            while step > 0usize {
                if tid < step {
                    let va = s_max_val[tid];
                    let ia = s_max_idx[tid];
                    let vb = s_max_val[tid + step];
                    let ib = s_max_idx[tid + step];
                    if vb > va || (vb == va && ib < ia) {
                        s_max_val[tid] = vb;
                        s_max_idx[tid] = ib;
                    }
                }
                sync_cube();
                step >>= 1;
            }
            if tid == 0usize {
                let d0 = s_wcol[j];
                let ajj = F::abs(d0);
                let omega1 = if j + 1 < m { s_max_val[0] } else { zero };
                let r_idx = if j + 1 < m { s_max_idx[0] } else { j as u32 };
                let max_col = if omega1 > ajj { omega1 } else { ajj };
                if max_col <= zero_tol {
                    s_ctrl[0] = 0u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = j as u32;
                    s_ctrl[6] = 0u32;
                } else if ajj >= alpha * omega1 && ajj > zero_tol {
                    s_ctrl[0] = 1u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = j as u32;
                    s_ctrl[6] = 0u32;
                } else {
                    s_ctrl[2] = r_idx;
                    s_ctrl[6] = 1u32;
                }
            }
            sync_cube();
        }

        if !handled_fast {
            if comptime!(use_plane && smem_cols > 32) {
                if j > j0 && j_lim < m {
                    bk_syrk_flush_smem::<F>(
                        &mut s_a,
                        &s_bd,
                        m,
                        m2_1,
                        j0,
                        j - j0,
                        j_lim,
                        tid,
                        use_4x4,
                    );
                    sync_cube();
                }
            }
            if s_ctrl[6] == 1u32 {
                let r = s_ctrl[2] as usize;
                let r_col = (r * (m2_1 - r)) >> 1usize;
                let ii = j + tid;
                let mut best_vr = zero;
                if ii < m && ii != r {
                    let val = if ii > r {
                        s_a[r_col + ii]
                    } else {
                        s_a[((ii * (m2_1 - ii)) >> 1usize) + r]
                    };
                    best_vr = F::abs(val);
                }

                if comptime!(use_plane) {
                    let wmax = plane_max(best_vr);
                    if warp < 4usize && lane == 0usize {
                        s_max_val[warp] = wmax;
                    }
                    sync_cube();
                    if tid == 0usize {
                        let mut omega_r = s_max_val[0];
                        #[unroll]
                        for w in 1usize..4usize {
                            let wv = s_max_val[w];
                            if wv > omega_r {
                                omega_r = wv;
                            }
                        }
                        let d_rr = s_a[r_col + r];
                        let arr = F::abs(d_rr);
                        if arr >= alpha * omega_r && arr > zero_tol {
                            s_ctrl[0] = 1u32;
                            s_ctrl[1] = j as u32;
                            s_ctrl[2] = r as u32;
                            s_inv_d[0] = one / d_rr;
                        } else {
                            let a_jj = s_a[j_col + j];
                            let b_jr = s_a[j_col + r];
                            s_ctrl[0] = 2u32;
                            s_ctrl[1] = (j + 1) as u32;
                            s_ctrl[2] = r as u32;
                            s_inv_d[0] = one / (a_jj * d_rr - b_jr * b_jr);
                        }
                    }
                    sync_cube();
                } else {
                    if tid < 128usize {
                        s_max_val[tid] = best_vr;
                    }
                    sync_cube();
                    let mut step = 64usize;
                    while step > 0usize {
                        if tid < step {
                            let va = s_max_val[tid];
                            let vb = s_max_val[tid + step];
                            if vb > va {
                                s_max_val[tid] = vb;
                            }
                        }
                        sync_cube();
                        step >>= 1;
                    }
                    if tid == 0usize {
                        let omega_r = s_max_val[0];
                        let d_rr = s_a[r_col + r];
                        let arr = F::abs(d_rr);
                        if arr >= alpha * omega_r && arr > zero_tol {
                            s_ctrl[0] = 1u32;
                            s_ctrl[1] = j as u32;
                            s_ctrl[2] = r as u32;
                            s_inv_d[0] = one / d_rr;
                        } else {
                            let a_jj = s_a[j_col + j];
                            let b_jr = s_a[j_col + r];
                            s_ctrl[0] = 2u32;
                            s_ctrl[1] = (j + 1) as u32;
                            s_ctrl[2] = r as u32;
                            s_inv_d[0] = one / (a_jj * d_rr - b_jr * b_jr);
                        }
                    }
                    sync_cube();
                }
            }

            let mode = s_ctrl[0];
            let sw_a = s_ctrl[1] as usize;
            let sw_b = s_ctrl[2] as usize;

            // Symmetric swap (sw_a, sw_b) directly inside packed SMEM s_a.
            if sw_a != sw_b {
                let sw_a_col = (sw_a * (m2_1 - sw_a)) >> 1usize;
                let sw_b_col = (sw_b * (m2_1 - sw_b)) >> 1usize;
                if tid == 0usize {
                    let pa = sw_a_col + sw_a;
                    let pb = sw_b_col + sw_b;
                    let da = s_a[pa];
                    let db = s_a[pb];
                    s_a[pa] = db;
                    s_a[pb] = da;

                    let p0 = s_perm[sw_a];
                    let p1 = s_perm[sw_b];
                    s_perm[sw_a] = p1;
                    s_perm[sw_b] = p0;
                    s_ctrl[7] = 1u32;
                }
                if tid < sw_a {
                    let t_col = (tid * (m2_1 - tid)) >> 1usize;
                    let pa = t_col + sw_a;
                    let pb = t_col + sw_b;
                    let la = s_a[pa];
                    let lb = s_a[pb];
                    s_a[pa] = lb;
                    s_a[pb] = la;
                }
                let ii = sw_a + 1 + tid;
                if ii < sw_b {
                    let pa = sw_a_col + ii;
                    let pb = ((ii * (m2_1 - ii)) >> 1usize) + sw_b;
                    let va = s_a[pa];
                    let vb = s_a[pb];
                    s_a[pa] = vb;
                    s_a[pb] = va;
                }
                let rr = sw_b + 1 + tid;
                if rr < m {
                    let pa = sw_a_col + rr;
                    let pb = sw_b_col + rr;
                    let va = s_a[pa];
                    let vb = s_a[pb];
                    s_a[pa] = vb;
                    s_a[pb] = va;
                }
                sync_cube();
            }

            if mode == 0u32 {
                if tid == 0usize {
                    let diag_orig = s_a[j_col + j];
                    let gcol = col_start + j_start + j;
                    if static_reg > zero {
                        let reg = if diag_orig < zero {
                            zero - static_reg
                        } else {
                            static_reg
                        };
                        d_data[gcol * 2] = reg;
                        d_data[gcol * 2 + 1] = zero;
                        p_meta[gcol * 2] = 1u32;
                        if comptime!(fuse_offdiag && use_plane) {
                            s_dt[j] = 1u32;
                            s_d_inv[j] = one / reg;
                        }
                        if reg > zero {
                            s_ctrl[3] += 1u32;
                        } else {
                            s_ctrl[4] += 1u32;
                        }
                    } else {
                        d_data[gcol * 2] = zero;
                        d_data[gcol * 2 + 1] = zero;
                        p_meta[gcol * 2] = 0u32;
                        if comptime!(fuse_offdiag && use_plane) {
                            s_dt[j] = 0u32;
                            s_d_inv[j] = zero;
                        }
                        s_ctrl[5] += 1u32;
                    }
                    s_a[j_col + j] = one;
                } else if r_arg < m {
                    s_a[j_col + r_arg] = zero;
                }
                sync_cube();
                j += 1;
            } else if mode == 1u32 {
                if sw_a != sw_b {
                    if r_arg < m {
                        s_wcol[r_arg] = s_a[j_col + r_arg];
                    }
                    sync_cube();
                }
                let d0 = s_wcol[j];
                let inv_d = s_inv_d[0];
                if tid == 0usize {
                    let gcol = col_start + j_start + j;
                    d_data[gcol * 2] = d0;
                    d_data[gcol * 2 + 1] = zero;
                    p_meta[gcol * 2] = 1u32;
                    if comptime!(fuse_offdiag && use_plane) {
                        s_dt[j] = 1u32;
                        s_d_inv[j] = inv_d;
                    }
                    if d0 > zero {
                        s_ctrl[3] += 1u32;
                    } else {
                        s_ctrl[4] += 1u32;
                    }
                    s_a[j_col + j] = one;
                } else if r_arg < m {
                    s_a[j_col + r_arg] = s_wcol[r_arg] * inv_d;
                }

                let mut col = j + 1 + warp;
                while col < m {
                    let lc_v = s_wcol[col] * inv_d;
                    let c_off = (col * (m2_1 - col)) >> 1usize;
                    let mut r = col + lane;
                    while r < m {
                        s_a[c_off + r] -= s_wcol[r] * lc_v;
                        r += 32usize;
                    }
                    col += 8usize;
                }
                sync_cube();
                j += 1;
            } else {
                let j1 = j + 1;
                let j1_col = (j1 * (m2_1 - j1)) >> 1usize;
                let a = s_a[j_col + j];
                let b = s_a[j_col + j1];
                let c_val = s_a[j1_col + j1];
                let det = a * c_val - b * b;
                let inv_det = s_inv_d[0];

                if tid == 0usize {
                    let g0 = col_start + j_start + j;
                    let g1 = g0 + 1;
                    d_data[g0 * 2] = a;
                    d_data[g0 * 2 + 1] = b;
                    p_meta[g0 * 2] = 2u32;
                    d_data[g1 * 2] = c_val;
                    d_data[g1 * 2 + 1] = b;
                    p_meta[g1 * 2] = 3u32;
                    if comptime!(fuse_offdiag && use_plane) {
                        s_dt[j] = 2u32;
                        s_dt[j1] = 3u32;
                        s_d_diag[j] = a;
                        s_d_sub[j] = b;
                        s_d_diag[j1] = c_val;
                        s_d_inv[j] = inv_det;
                    }
                    if det < zero {
                        s_ctrl[3] += 1u32;
                        s_ctrl[4] += 1u32;
                    } else if det > zero {
                        if a + c_val > zero {
                            s_ctrl[3] += 2u32;
                        } else {
                            s_ctrl[4] += 2u32;
                        }
                    } else if a + c_val > zero {
                        s_ctrl[3] += 1u32;
                        s_ctrl[5] += 1u32;
                    } else if a + c_val < zero {
                        s_ctrl[4] += 1u32;
                        s_ctrl[5] += 1u32;
                    } else {
                        s_ctrl[5] += 2u32;
                    }
                    s_a[j_col + j] = one;
                    s_a[j_col + j1] = zero;
                    s_a[j1_col + j1] = one;
                }
                let r2 = j + 2 + tid;
                if r2 < m {
                    let w0 = s_a[j_col + r2];
                    let w1 = s_a[j1_col + r2];
                    s_a[j_col + r2] = (c_val * w0 - b * w1) * inv_det;
                    s_a[j1_col + r2] = (a * w1 - b * w0) * inv_det;
                }
                sync_cube();

                let mut col = j + 2 + warp;
                while col < m {
                    let lc0 = s_a[j_col + col];
                    let lc1 = s_a[j1_col + col];
                    let wc0 = a * lc0 + b * lc1;
                    let wc1 = b * lc0 + c_val * lc1;
                    let c_off = (col * (m2_1 - col)) >> 1usize;
                    let mut r = col + lane;
                    while r < m {
                        let l0 = s_a[j_col + r];
                        let l1 = s_a[j1_col + r];
                        s_a[c_off + r] -= l0 * wc0 + l1 * wc1;
                        r += 32usize;
                    }
                    col += 8usize;
                }
                sync_cube();
                j += 2;
            }
            if comptime!(use_plane && smem_cols > 32) {
                j0 = j;
            }
        }
    }

    // 3. Write factored lower triangle s_a, p_meta, and inertia back to global memory.
    let mut wc = warp;
    while wc < m {
        let g_col = val_off + j_start + (j_start + wc) * nrows;
        let s_col = (wc * (m2_1 - wc)) >> 1usize;
        let mut r = wc + lane;
        while r < m {
            l_values[g_col + r] = s_a[s_col + r];
            r += 32usize;
        }
        wc += 8usize;
    }
    if tid < m {
        p_meta[(col_start + j_start + tid) * 2 + 1] = if comptime!(has_j0) {
            s_orig_perm[s_perm[tid] as usize]
        } else {
            s_perm[tid]
        };
    }
    if tid == 0usize {
        if s_ctrl[3] > 0u32 {
            inertia[0].fetch_add(s_ctrl[3]);
        }
        if s_ctrl[4] > 0u32 {
            inertia[1].fetch_add(s_ctrl[4]);
        }
        if s_ctrl[5] > 0u32 {
            inertia[2].fetch_add(s_ctrl[5]);
        }
    }

    // 4. Fused left-column row permutations for 0..j_start if any swap occurred in the tail block.
    //    Reuses `s_a` (len >= 8 * smem_cols for all smem_cols >= 16) as 8-column scratch.
    if comptime!(has_j0) {
        if j_start > 0usize {
            sync_cube();
            if comptime!(use_plane) {
                if s_ctrl[7] != 0u32 {
                    let mut col0 = 0usize;
                    while col0 < j_start {
                        let col = col0 + warp;
                        if col < j_start {
                            let g_col = val_off + j_start + col * nrows;
                            let s_col = warp * smem_cols;
                            let mut r = lane;
                            while r < m {
                                s_a[s_col + r] = l_values[g_col + r];
                                r += 32usize;
                            }
                        }
                        sync_cube();
                        if col < j_start {
                            let g_col = val_off + j_start + col * nrows;
                            let s_col = warp * smem_cols;
                            let mut r = lane;
                            while r < m {
                                let src_r = s_perm[r] as usize;
                                l_values[g_col + r] = s_a[s_col + src_r];
                                r += 32usize;
                            }
                        }
                        sync_cube();
                        col0 += 8usize;
                    }
                }
            } else {
                let do_lswap = s_ctrl[7] != 0u32;
                let mut col0 = 0usize;
                while col0 < j_start {
                    let col = col0 + warp;
                    if do_lswap && col < j_start {
                        let g_col = val_off + j_start + col * nrows;
                        let s_col = warp * smem_cols;
                        let mut r = lane;
                        while r < m {
                            s_a[s_col + r] = l_values[g_col + r];
                            r += 32usize;
                        }
                    }
                    sync_cube();
                    if do_lswap && col < j_start {
                        let g_col = val_off + j_start + col * nrows;
                        let s_col = warp * smem_cols;
                        let mut r = lane;
                        while r < m {
                            let src_r = s_perm[r] as usize;
                            l_values[g_col + r] = s_a[s_col + src_r];
                            r += 32usize;
                        }
                    }
                    sync_cube();
                    col0 += 8usize;
                }
            }
        }
    }

    if comptime!(fuse_offdiag && use_plane) {
        let m_off = nrows - k;
        if m_off > 0usize {
            // 5-6. Fused SMEM-tiled off-diagonal solve W_10 = F_10 * P_s * L_s^{-T} and
            //      L_10 = W_10 * D_s^{-1} (16 rows/strip, coalesced 16x16 global loads/stores,
            //      8 warps x 2 rows/warp register + plane_shuffle solve with zero sync_cube
            //      inside the k-loop).
            let lr = tid & 15usize;
            let c_grp = tid >> 4usize;
            let lr0 = warp * 2usize;
            let lr1 = lr0 + 1usize;
            let c0 = lane;
            let c1 = lane + 32usize;
            let has_c0 = c0 < k;
            let has_c1 = c1 < k;

            let mut r0 = 0usize;
            while r0 < m_off {
                let r = r0 + lr;
                let in_r = r < m_off;
                let mut lc = c_grp;
                while lc < k {
                    let orig_c = s_perm[lc] as usize;
                    s_w_tile[lc * 17usize + lr] = if in_r {
                        l_values[val_off + k + r + orig_c * nrows]
                    } else {
                        zero
                    };
                    lc += 16usize;
                }
                sync_cube();

                let mut w00 = if has_c0 {
                    s_w_tile[c0 * 17usize + lr0]
                } else {
                    zero
                };
                let mut w01 = if has_c0 {
                    s_w_tile[c0 * 17usize + lr1]
                } else {
                    zero
                };
                let mut w10 = if has_c1 {
                    s_w_tile[c1 * 17usize + lr0]
                } else {
                    zero
                };
                let mut w11 = if has_c1 {
                    s_w_tile[c1 * 17usize + lr1]
                } else {
                    zero
                };

                let mut jj = 0usize;
                while jj < k {
                    let jj_col = (jj * (m2_1 - jj)) >> 1usize;
                    if jj < 32usize {
                        let wj0 = plane_shuffle(w00, jj as u32);
                        let wj1 = plane_shuffle(w01, jj as u32);
                        if c0 > jj && has_c0 {
                            let lv = s_a[jj_col + c0];
                            w00 -= wj0 * lv;
                            w01 -= wj1 * lv;
                        }
                        if has_c1 {
                            let lv = s_a[jj_col + c1];
                            w10 -= wj0 * lv;
                            w11 -= wj1 * lv;
                        }
                    } else {
                        let wj0 = plane_shuffle(w10, (jj - 32usize) as u32);
                        let wj1 = plane_shuffle(w11, (jj - 32usize) as u32);
                        if c1 > jj && has_c1 {
                            let lv = s_a[jj_col + c1];
                            w10 -= wj0 * lv;
                            w11 -= wj1 * lv;
                        }
                    }
                    jj += 1usize;
                }

                if has_c0 {
                    s_w_tile[c0 * 17usize + lr0] = w00;
                    s_w_tile[c0 * 17usize + lr1] = w01;
                }
                if has_c1 {
                    s_w_tile[c1 * 17usize + lr0] = w10;
                    s_w_tile[c1 * 17usize + lr1] = w11;
                }
                sync_cube();

                let mut sc = c_grp;
                while sc < k {
                    if in_r {
                        let w_val = s_w_tile[sc * 17usize + lr];
                        w_values[w_off + r + sc * m_off] = w_val;
                        let dt = s_dt[sc];
                        let l_val = if dt == 1u32 {
                            w_val * s_d_inv[sc]
                        } else if dt == 2u32 && sc + 1usize < k {
                            let inv_det = s_d_inv[sc];
                            let b = s_d_sub[sc];
                            let c_val = s_d_diag[sc + 1usize];
                            let w1 = s_w_tile[(sc + 1usize) * 17usize + lr];
                            (c_val * w_val - b * w1) * inv_det
                        } else if dt == 3u32 && sc > 0usize {
                            let prev = sc - 1usize;
                            let inv_det = s_d_inv[prev];
                            let a = s_d_diag[prev];
                            let b = s_d_sub[prev];
                            let w0 = s_w_tile[prev * 17usize + lr];
                            (a * w_val - b * w0) * inv_det
                        } else {
                            zero
                        };
                        l_values[val_off + k + r + sc * nrows] = l_val;
                    }
                    sc += 16usize;
                }
                r0 += 16usize;
                if r0 < m_off {
                    sync_cube();
                }
            }
        }
    }
}

/// Level-batched all-in-SMEM Bunch–Kaufman panel factorization kernel (256 threads / 8 warps).
/// Uses 8 storage buffers (`<= 8` WebGPU limit) and `<= 47.7 KB` (`HI`), `<= 32.0 KB` (`LO`,
/// Metal-safe), or `<= 15.0 KB` (`MIN`, WebGPU-safe) SMEM.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_bk_smem_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    w_values: &mut [F],
    d_data: &mut [F],
    p_meta: &mut [u32],
    inertia: &mut [Atomic<u32>],
    bk_state: &[u32],
    snode_meta: &[u32],
    snode_ids: &[u32], // [s] when !has_j0, or [s, w_base] (panel_meta) when has_j0
    j0_u32: u32,
    count: u32,
    alpha: InputScalar,
    zero_tol: InputScalar,
    static_reg: InputScalar,
    #[comptime] smem_cols: usize,
    #[comptime] use_plane: bool,
    #[comptime] red_len: usize,
    #[comptime] has_j0: bool,
    #[comptime] use_4x4: bool,
) {
    let alpha = alpha.get::<F>();
    let zero_tol = zero_tol.get::<F>();
    let static_reg = static_reg.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= count as usize {
        terminate!();
    }
    let s = if comptime!(has_j0) {
        snode_ids[idx * 2] as usize
    } else {
        snode_ids[idx] as usize
    };
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;

    let mut j_start = 0usize;
    if comptime!(has_j0) {
        let j0 = j0_u32 as usize;
        if j0 >= k {
            terminate!();
        }
        j_start = j0 + (bk_state[idx] as usize);
        if j_start >= k {
            terminate!();
        }
    }
    bk_smem_panel_body::<F>(
        l_values, w_values, d_data, p_meta, inertia, col_start, k, nrows, val_off, 0usize, j_start,
        alpha, zero_tol, static_reg, smem_cols, use_plane, false, red_len, has_j0, false, use_4x4,
    );
}

/// Fused CB-zero + parent-centric child extend-add + all-in-SMEM Bunch–Kaufman panel kernel
/// (256 threads / 8 warps) with optional fused off-diagonal solve (`fuse_offdiag`) for `f32`/`f64`
/// upper levels where every supernode fits in `sc <= 64` and every child has
/// `c_moff <= PARENT_EXTEND_MAX_MOFF`.
///
/// Uses 8 storage buffers (`<= 8` WebGPU limit) and `<= 15.1 KB` (`f32`) / `<= 28.8 KB` (`f64`) SMEM
/// when `fuse_offdiag` is enabled (`<= 32 KB` Metal-safe).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_ldlt_ext_smem_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    w_values: &mut [F],
    cb: &mut [F],
    d_data: &mut [F],
    p_meta: &mut [u32],
    inertia: &mut [Atomic<u32>],
    snode_meta: &[u32],
    ext_tables: &[u32], // [parent_meta (4*count: w0, c_start, c_end, w_off) | child_pairs (2*num_kids) | rel_maps_slice]
    kids_base_u32: u32,
    count: u32,
    alpha: InputScalar,
    zero_tol: InputScalar,
    static_reg: InputScalar,
    #[comptime] smem_cols: usize,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
    #[comptime] red_len: usize,
    #[comptime] fuse_offdiag: bool,
    #[comptime] use_4x4: bool,
) {
    let alpha = alpha.get::<F>();
    let zero_tol = zero_tol.get::<F>();
    let static_reg = static_reg.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= count as usize {
        terminate!();
    }
    let pm_off = idx * 4;
    let w0 = ext_tables[pm_off];
    let cb_touched = (w0 & 0x8000_0000u32) != 0u32;
    let s = (w0 & 0x7fff_ffffu32) as usize;
    let c_start = ext_tables[pm_off + 1] as usize;
    let c_end = ext_tables[pm_off + 2] as usize;
    let w_off = ext_tables[pm_off + 3] as usize;
    let kids_base = kids_base_u32 as usize;

    let base = if s * 8 + 7 < snode_meta.len() {
        s * 8
    } else {
        0usize
    };
    let col_start = snode_meta[base] as usize;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let cb_off = snode_meta[base + 4] as usize;
    let m_off = nrows - k;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let mut s_rel = Shared::<[u32]>::new_slice(comptime!(PARENT_EXTEND_MAX_MOFF));

    // 0a. Zero CB_s when touched by at least one child.
    if cb_touched && m_off > 0usize {
        let total = m_off * m_off;
        let mut zi = tid;
        while zi < total {
            cb[cb_off + zi] = zero;
            zi += BK_SMEM_THREADS;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
    }

    // 0b. Parent-centric child extend-add (SMEM-cached rel_maps, 768 B).
    let ext_len = ext_tables.len();
    let mut ci = c_start;
    while ci < c_end {
        let pair_raw = kids_base + ci * 2;
        let pair_safe = if pair_raw + 1 < ext_len {
            pair_raw
        } else {
            0usize
        };
        let c = ext_tables[pair_safe] as usize;
        let rel_off = ext_tables[pair_safe + 1] as usize;
        let c_base_raw = c * 8;
        let c_base = if c_base_raw + 7 < snode_meta.len() {
            c_base_raw
        } else {
            0usize
        };
        let c_ncols = snode_meta[c_base + 1] as usize;
        let c_nrows = snode_meta[c_base + 2] as usize;
        let c_cb_off = snode_meta[c_base + 4] as usize;
        let c_moff = c_nrows - c_ncols;

        if tid < c_moff && tid < PARENT_EXTEND_MAX_MOFF {
            let ri_g = if rel_off + tid < ext_len {
                rel_off + tid
            } else {
                0usize
            };
            s_rel[tid] = ext_tables[ri_g];
        }
        sync_cube();

        if c_moff <= 16usize {
            let ic = tid & 15usize;
            let jc = tid >> 4usize;
            if ic < c_moff && jc < c_moff && ic >= jc {
                let ip = s_rel[ic] as usize;
                let jp = s_rel[jc] as usize;
                let val = cb[c_cb_off + ic + jc * c_moff];
                let r_dst = if ip >= jp { ip } else { jp };
                let c_dst = if ip >= jp { jp } else { ip };
                if c_dst < k {
                    l_values[val_off + r_dst + c_dst * nrows] += val;
                } else {
                    cb[cb_off + (r_dst - k) + (c_dst - k) * m_off] += val;
                }
            }
        } else {
            let mut jc = warp;
            while jc < c_moff {
                let jc_safe = if jc < PARENT_EXTEND_MAX_MOFF {
                    jc
                } else {
                    0usize
                };
                let jp = s_rel[jc_safe] as usize;
                let col_off = c_cb_off + jc * c_moff;
                let mut ic = jc + lane;
                while ic < c_moff {
                    let ic_safe = if ic < PARENT_EXTEND_MAX_MOFF {
                        ic
                    } else {
                        0usize
                    };
                    let ip = s_rel[ic_safe] as usize;
                    let val = cb[col_off + ic];
                    let r_dst = if ip >= jp { ip } else { jp };
                    let c_dst = if ip >= jp { jp } else { ip };
                    if c_dst < k {
                        l_values[val_off + r_dst + c_dst * nrows] += val;
                    } else {
                        cb[cb_off + (r_dst - k) + (c_dst - k) * m_off] += val;
                    }
                    ic += 32usize;
                }
                jc += 8usize;
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        ci += 1;
    }

    // 1-3. All-in-SMEM Bunch-Kaufman factorization on F[0..k, 0..k] (+ optional fused offdiag).
    bk_smem_panel_body::<F>(
        l_values,
        w_values,
        d_data,
        p_meta,
        inertia,
        col_start,
        k,
        nrows,
        val_off,
        w_off,
        0usize,
        alpha,
        zero_tol,
        static_reg,
        smem_cols,
        use_plane,
        need_storage_sync,
        red_len,
        false,
        fuse_offdiag,
        use_4x4,
    );
}

/// Level-batched blocked Bunch–Kaufman (`lasyf`-style) panel factorization kernel for all large
/// supernodes (`k > 160`) at a tree level in lockstep (`j0 = 0, 32, 64, ...`).
///
/// Each CTA factors panel `j0..j0+jb` (plus 1 straddling column `j0+jb` if column `j0+jb-1` picks
/// a `2x2` pivot, signaled via `bk_state[bidx] = 1` with **zero host synchronization**), using
/// `plane_max`/`plane_min` warp reductions (`1` barrier instead of `8`).
///
/// Uses 8 storage buffers (`<= 8`) and `<= 3.5 KB` shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_bk_lasyf_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    w_panel: &mut [F],
    d_data: &mut [F],
    p_meta: &mut [u32],
    inertia: &mut [Atomic<u32>],
    bk_state: &mut [u32],
    snode_meta: &[u32],
    panel_meta: &[u32], // [s, w_base]
    j0_u32: u32,
    num_panels: u32,
    alpha: InputScalar,
    zero_tol: InputScalar,
    static_reg: InputScalar,
    #[comptime] use_plane: bool,
    #[comptime] red_len: usize,
    #[comptime] nb: usize,
) {
    let alpha = alpha.get::<F>();
    let zero_tol = zero_tol.get::<F>();
    let static_reg = static_reg.get::<F>();
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_panels as usize {
        terminate!();
    }
    let s = panel_meta[bidx * 2] as usize;
    let w_base = panel_meta[bidx * 2 + 1] as usize;
    let sbase = s * 8;
    let col_start = snode_meta[sbase] as usize;
    let k = snode_meta[sbase + 1] as usize;
    let nrows = snode_meta[sbase + 2] as usize;
    let val_off = snode_meta[sbase + 3] as usize;

    let j0 = j0_u32 as usize;
    if j0 >= k {
        terminate!();
    }
    let rem = k - j0;
    let mut jb = rem;
    if jb > nb {
        jb = nb;
    }

    let tid = UNIT_POS_X as usize;
    let nthreads = CUBE_DIM_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let scratch_col = nb + 1;

    let mut s_max_val = Shared::<[F]>::new_slice(red_len);
    let mut s_max_idx = Shared::<[u32]>::new_slice(red_len);
    let mut s_wrow = Shared::<[F]>::new_slice(comptime!(nb + 2));
    let mut s_ctrl = Shared::<[u32]>::new_slice(8usize); // [mode, sw_a, sw_b, pos, neg, zero, need_r, c_start]
    let mut s_diag = Shared::<[F]>::new_slice(1usize);
    let mut s_inv_d = Shared::<[F]>::new_slice(1usize);
    let mut s_wnext = Shared::<[F]>::new_slice(1usize);

    // Initialize local permutation on first panel; otherwise read straddle skip flag.
    if j0 == 0 {
        let mut init_i = tid;
        while init_i < k {
            p_meta[(col_start + init_i) * 2 + 1] = init_i as u32;
            init_i += nthreads;
        }
        if tid == 0 {
            s_ctrl[7] = 0u32;
        }
    } else if tid == 0 {
        s_ctrl[7] = bk_state[bidx];
    }
    if tid < 7 {
        s_ctrl[tid] = 0u32;
    }
    sync_cube();

    let c_start = s_ctrl[7] as usize;

    // Zero skipped column 0 (if straddled from previous panel) and optional straddle column jb.
    if c_start == 1 {
        let mut zi = j0 + tid;
        while zi < k {
            w_panel[w_base + zi] = F::new(0.0_f32);
            zi += nthreads;
        }
    }
    if j0 + jb < k {
        let jb_off = w_base + jb * k;
        let mut zi = j0 + tid;
        while zi < k {
            w_panel[jb_off + zi] = F::new(0.0_f32);
            zi += nthreads;
        }
    }
    sync_cube();

    let mut c = c_start;
    while c < jb {
        let j = j0 + c;
        let wc_off = w_base + c * k;

        // 1a+1b fused: compute updated column j into w_panel[wc_off + j..k] using a single
        // 4x-unrolled MLP inner loop (zero warp divergence, minimal register pressure) and
        // simultaneously accumulate (best_v, best_r). Invariant: s_wrow[c_start..c] is preloaded.
        let mut best_v = F::new(-1.0_f32);
        let mut best_r = k as u32;
        let mut i = j + tid;
        while i < k {
            let mut val = l_values[val_off + i + j * nrows];
            let mut p = c_start;
            while p + 4 <= c {
                let col_p = val_off + i + (j0 + p) * nrows;
                let l0 = l_values[col_p];
                let l1 = l_values[col_p + nrows];
                let l2 = l_values[col_p + nrows * 2];
                let l3 = l_values[col_p + nrows * 3];
                val = val
                    - l0 * s_wrow[p]
                    - l1 * s_wrow[p + 1]
                    - l2 * s_wrow[p + 2]
                    - l3 * s_wrow[p + 3];
                p += 4;
            }
            while p < c {
                val -= l_values[val_off + i + (j0 + p) * nrows] * s_wrow[p];
                p += 1;
            }
            w_panel[wc_off + i] = val;
            if i == j {
                s_diag[0] = val;
                s_inv_d[0] = if F::abs(val) > zero_tol {
                    F::new(1.0_f32) / val
                } else {
                    F::new(0.0_f32)
                };
            } else {
                if i == j + 1 {
                    s_wnext[0] = val;
                }
                let av = F::abs(val);
                if av > best_v || (av == best_v && (i as u32) < best_r) {
                    best_v = av;
                    best_r = i as u32;
                }
            }
            i += nthreads;
        }

        let mut handled_fast = false;
        if comptime!(use_plane) {
            let wmax = plane_max(best_v);
            let cand = if best_v == wmax { best_r } else { k as u32 };
            let widx = plane_min(cand);
            if lane == 0 {
                s_max_val[warp] = wmax;
                s_max_idx[warp] = widx;
            }
            sync_cube();

            // All 256 threads reduce the 8 warp winners -> zero s_ctrl barrier in the 95%+ fast path!
            let mut mv = s_max_val[0];
            let mut mi = s_max_idx[0];
            let mut w = 1usize;
            while w < 8usize {
                let wv = s_max_val[w];
                let wi = s_max_idx[w];
                if wv > mv || (wv == mv && wi < mi) {
                    mv = wv;
                    mi = wi;
                }
                w += 1;
            }
            let d0 = s_diag[0];
            let ajj = F::abs(d0);
            let omega1 = if j + 1 < k { mv } else { F::new(0.0_f32) };
            let r_idx = if j + 1 < k { mi } else { j as u32 };
            let max_col = if omega1 > ajj { omega1 } else { ajj };

            if max_col > zero_tol && ajj >= alpha * omega1 && ajj > zero_tol {
                // Fast path: 1x1 unswapped diagonal pivot (2 barriers total, 1 div).
                handled_fast = true;
                let inv_d = s_inv_d[0];
                if tid == 0 {
                    let gcol = col_start + j;
                    d_data[gcol * 2] = d0;
                    d_data[gcol * 2 + 1] = F::new(0.0_f32);
                    p_meta[gcol * 2] = 1u32;
                    if d0 > F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                    } else {
                        s_ctrl[4] += 1u32;
                    }
                    l_values[val_off + j + j * nrows] = F::new(1.0_f32);
                }
                let mut ri = j + 1 + tid;
                while ri < k {
                    l_values[val_off + ri + j * nrows] = w_panel[wc_off + ri] * inv_d;
                    ri += nthreads;
                }
                // Preload s_wrow[c_start..c+1] for next column j+1 before the single end-of-step barrier.
                if c + 1 < jb {
                    if tid >= c_start && tid < c {
                        s_wrow[tid] = w_panel[w_base + (j + 1) + tid * k];
                    }
                    if tid == c {
                        s_wrow[c] = s_wnext[0];
                    }
                }
                sync_cube();
                c += 1;
            } else if tid == 0 {
                if max_col <= zero_tol {
                    s_ctrl[0] = 0u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = j as u32;
                    s_ctrl[6] = 0u32;
                } else {
                    s_ctrl[2] = r_idx;
                    s_ctrl[6] = 1u32;
                }
            }
            if !handled_fast {
                sync_cube();
            }
        } else {
            s_max_val[tid] = best_v;
            s_max_idx[tid] = best_r;
            sync_cube();

            let mut stride = nthreads >> 1;
            while stride > 0 {
                if tid < stride {
                    let va = s_max_val[tid];
                    let ia = s_max_idx[tid];
                    let vb = s_max_val[tid + stride];
                    let ib = s_max_idx[tid + stride];
                    if vb > va || (vb == va && ib < ia) {
                        s_max_val[tid] = vb;
                        s_max_idx[tid] = ib;
                    }
                }
                sync_cube();
                stride >>= 1;
            }
            if tid == 0 {
                let ajj = F::abs(s_diag[0]);
                let omega1 = if j + 1 < k {
                    s_max_val[0]
                } else {
                    F::new(0.0_f32)
                };
                let r_idx = if j + 1 < k { s_max_idx[0] } else { j as u32 };
                let max_col = if omega1 > ajj { omega1 } else { ajj };
                if max_col <= zero_tol {
                    s_ctrl[0] = 0u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = j as u32;
                    s_ctrl[6] = 0u32;
                } else if ajj >= alpha * omega1 && ajj > zero_tol {
                    s_ctrl[0] = 1u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = j as u32;
                    s_ctrl[6] = 0u32;
                } else {
                    s_ctrl[2] = r_idx;
                    s_ctrl[6] = 1u32;
                }
            }
            sync_cube();
        }

        if !handled_fast {
            // 1c. If needed, compute updated column r into w_panel[w_base + scratch_col*k + j..k] and find omega_r.
            if s_ctrl[6] == 1u32 {
                let r = s_ctrl[2] as usize;
                if c > c_start {
                    if tid >= c_start && tid < c {
                        s_wrow[tid] = w_panel[w_base + r + tid * k];
                    }
                }
                sync_cube();

                let sc_off = w_base + scratch_col * k;
                let mut best_vr = F::new(0.0_f32);
                let mut ii = j + tid;
                while ii < k {
                    let mut val = if ii >= r {
                        l_values[val_off + ii + r * nrows]
                    } else {
                        l_values[val_off + r + ii * nrows]
                    };
                    let mut p = c_start;
                    while p < c {
                        val -= l_values[val_off + ii + (j0 + p) * nrows] * s_wrow[p];
                        p += 1;
                    }
                    w_panel[sc_off + ii] = val;
                    if ii != r {
                        let av = F::abs(val);
                        if av > best_vr {
                            best_vr = av;
                        }
                    }
                    ii += nthreads;
                }

                if comptime!(use_plane) {
                    let wmax = plane_max(best_vr);
                    if lane == 0 {
                        s_max_val[warp] = wmax;
                    }
                    sync_cube();
                    if tid == 0 {
                        let mut omega_r = s_max_val[0];
                        #[unroll]
                        for w in 1usize..8usize {
                            let wv = s_max_val[w];
                            if wv > omega_r {
                                omega_r = wv;
                            }
                        }
                        let d_rr = w_panel[sc_off + r];
                        let arr = F::abs(d_rr);
                        if arr >= alpha * omega_r && arr > zero_tol {
                            s_ctrl[0] = 1u32;
                            s_ctrl[1] = j as u32;
                            s_ctrl[2] = r as u32;
                            s_inv_d[0] = F::new(1.0_f32) / d_rr;
                        } else {
                            let a_jj = s_diag[0];
                            let b_jr = w_panel[wc_off + r];
                            s_ctrl[0] = 2u32;
                            s_ctrl[1] = (j + 1) as u32;
                            s_ctrl[2] = r as u32;
                            s_inv_d[0] = F::new(1.0_f32) / (a_jj * d_rr - b_jr * b_jr);
                        }
                    }
                    sync_cube();
                } else {
                    s_max_val[tid] = best_vr;
                    sync_cube();

                    let mut s2 = nthreads >> 1;
                    while s2 > 0 {
                        if tid < s2 {
                            let va = s_max_val[tid];
                            let vb = s_max_val[tid + s2];
                            if vb > va {
                                s_max_val[tid] = vb;
                            }
                        }
                        sync_cube();
                        s2 >>= 1;
                    }
                    if tid == 0 {
                        let d_rr = w_panel[sc_off + r];
                        let arr = F::abs(d_rr);
                        let omega_r = s_max_val[0];
                        if arr >= alpha * omega_r && arr > zero_tol {
                            s_ctrl[0] = 1u32;
                            s_ctrl[1] = j as u32;
                            s_ctrl[2] = r as u32;
                            s_inv_d[0] = F::new(1.0_f32) / d_rr;
                        } else {
                            let a_jj = s_diag[0];
                            let b_jr = w_panel[wc_off + r];
                            s_ctrl[0] = 2u32;
                            s_ctrl[1] = (j + 1) as u32;
                            s_ctrl[2] = r as u32;
                            s_inv_d[0] = F::new(1.0_f32) / (a_jj * d_rr - b_jr * b_jr);
                        }
                    }
                    sync_cube();
                }
            }

            let mode = s_ctrl[0];
            let sw_a = s_ctrl[1] as usize;
            let sw_b = s_ctrl[2] as usize;

            // 1d. Symmetric swap (sw_a, sw_b) in untouched l_values, prior factored L, and w_panel.
            if sw_a != sw_b {
                global_sym_swap(
                    l_values, p_meta, val_off, nrows, col_start, sw_a, sw_b, k, tid, nthreads,
                );
                let w_end = if mode == 2u32 { c + 1 } else { c };
                if tid >= c_start && tid < w_end {
                    let po = w_base + tid * k;
                    let wa = w_panel[po + sw_a];
                    let wb = w_panel[po + sw_b];
                    w_panel[po + sw_a] = wb;
                    w_panel[po + sw_b] = wa;
                }
                sync_cube();
            }

            if mode == 0u32 {
                if tid == 0 {
                    let diag_orig = w_panel[wc_off + j];
                    let gcol = col_start + j;
                    if static_reg > F::new(0.0_f32) {
                        let reg = if diag_orig < F::new(0.0_f32) {
                            F::new(0.0_f32) - static_reg
                        } else {
                            static_reg
                        };
                        d_data[gcol * 2] = reg;
                        d_data[gcol * 2 + 1] = F::new(0.0_f32);
                        p_meta[gcol * 2] = 1u32;
                        if reg > F::new(0.0_f32) {
                            s_ctrl[3] += 1u32;
                        } else {
                            s_ctrl[4] += 1u32;
                        }
                    } else {
                        d_data[gcol * 2] = F::new(0.0_f32);
                        d_data[gcol * 2 + 1] = F::new(0.0_f32);
                        p_meta[gcol * 2] = 0u32;
                        s_ctrl[5] += 1u32;
                    }
                    l_values[val_off + j + j * nrows] = F::new(1.0_f32);
                    w_panel[wc_off + j] = F::new(0.0_f32);
                }
                let mut r0 = j + 1 + tid;
                while r0 < k {
                    l_values[val_off + r0 + j * nrows] = F::new(0.0_f32);
                    w_panel[wc_off + r0] = F::new(0.0_f32);
                    r0 += nthreads;
                }
                sync_cube();
                c += 1;
            } else if mode == 1u32 {
                if sw_a != sw_b {
                    let sc_off = w_base + scratch_col * k;
                    let mut ri = j + tid;
                    while ri < k {
                        let src_i = if ri == j {
                            sw_b
                        } else if ri == sw_b {
                            j
                        } else {
                            ri
                        };
                        w_panel[wc_off + ri] = w_panel[sc_off + src_i];
                        ri += nthreads;
                    }
                    sync_cube();
                }

                let d = w_panel[wc_off + j];
                let inv_d = s_inv_d[0];
                if tid == 0 {
                    let gcol = col_start + j;
                    d_data[gcol * 2] = d;
                    d_data[gcol * 2 + 1] = F::new(0.0_f32);
                    p_meta[gcol * 2] = 1u32;
                    if d > F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                    } else {
                        s_ctrl[4] += 1u32;
                    }
                    l_values[val_off + j + j * nrows] = F::new(1.0_f32);
                }
                let mut ri = j + 1 + tid;
                while ri < k {
                    l_values[val_off + ri + j * nrows] = w_panel[wc_off + ri] * inv_d;
                    ri += nthreads;
                }
                sync_cube();
                c += 1;
            } else {
                let wc1_off = w_base + (c + 1) * k;
                let sc_off = w_base + scratch_col * k;
                let mut ri = j + tid;
                while ri < k {
                    let src_i = if ri == j + 1 {
                        sw_b
                    } else if ri == sw_b {
                        j + 1
                    } else {
                        ri
                    };
                    w_panel[wc1_off + ri] = w_panel[sc_off + src_i];
                    ri += nthreads;
                }
                sync_cube();

                let a = w_panel[wc_off + j];
                let b = w_panel[wc_off + (j + 1)];
                let c_val = w_panel[wc1_off + (j + 1)];
                let det = a * c_val - b * b;
                let inv_det = s_inv_d[0];

                if tid == 0 {
                    let g0 = col_start + j;
                    let g1 = col_start + j + 1;
                    d_data[g0 * 2] = a;
                    d_data[g0 * 2 + 1] = b;
                    p_meta[g0 * 2] = 2u32;
                    d_data[g1 * 2] = c_val;
                    d_data[g1 * 2 + 1] = b;
                    p_meta[g1 * 2] = 3u32;
                    if det < F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                        s_ctrl[4] += 1u32;
                    } else if det > F::new(0.0_f32) {
                        if a + c_val > F::new(0.0_f32) {
                            s_ctrl[3] += 2u32;
                        } else {
                            s_ctrl[4] += 2u32;
                        }
                    } else if a + c_val > F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                        s_ctrl[5] += 1u32;
                    } else if a + c_val < F::new(0.0_f32) {
                        s_ctrl[4] += 1u32;
                        s_ctrl[5] += 1u32;
                    } else {
                        s_ctrl[5] += 2u32;
                    }
                    l_values[val_off + j + j * nrows] = F::new(1.0_f32);
                    l_values[val_off + (j + 1) + j * nrows] = F::new(0.0_f32);
                    l_values[val_off + (j + 1) + (j + 1) * nrows] = F::new(1.0_f32);
                }

                let mut r2 = j + 2 + tid;
                while r2 < k {
                    let w0 = w_panel[wc_off + r2];
                    let w1 = w_panel[wc1_off + r2];
                    l_values[val_off + r2 + j * nrows] = (c_val * w0 - b * w1) * inv_det;
                    l_values[val_off + r2 + (j + 1) * nrows] = (a * w1 - b * w0) * inv_det;
                    r2 += nthreads;
                }
                sync_cube();
                c += 2;
            }

            // Maintain invariant: preload s_wrow[c_start..c] for next column j0 + c.
            if c < jb {
                let next_j = j0 + c;
                if tid >= c_start && tid < c {
                    s_wrow[tid] = w_panel[w_base + next_j + tid * k];
                }
                sync_cube();
            }
        }
    }

    // Record straddle flag for next panel and zero row j0+jb of w_panel if straddled.
    if c > jb {
        if tid <= jb {
            w_panel[w_base + (j0 + jb) + tid * k] = F::new(0.0_f32);
        }
        if tid == 0 {
            bk_state[bidx] = 1u32;
        }
    } else if tid == 0 {
        bk_state[bidx] = 0u32;
    }

    if tid == 0 {
        if s_ctrl[3] > 0u32 {
            inertia[0].fetch_add(s_ctrl[3]);
        }
        if s_ctrl[4] > 0u32 {
            inertia[1].fetch_add(s_ctrl[4]);
        }
        if s_ctrl[5] > 0u32 {
            inertia[2].fetch_add(s_ctrl[5]);
        }
    }
}

/// Level-batched lower-triangular `32x32` register-blocked trailing update for `bk_large` panels:
/// `L_s[t_start..k, t_start..k] -= L_s[t_start..k, j0..j0+k_panel] * W_s[t_start..k, 0..k_panel]^T`,
/// where `t_start = j0 + BK_PANEL_NB` and `k_panel = BK_PANEL_NB + bk_state[bidx]`.
///
/// Skipping writes to column `c == 0` when `bk_state[bidx] == 1` eliminates any read/write race
/// on a straddling 2x2 pivot column while skipping the upper triangle (2× fewer FLOPs than GEMM).
///
/// Uses 6 storage buffers (`<= 8`) and `<= 8.4 KB` SMEM in `f64`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_bk_trailing_32_kernel<F: Float>(
    l_values: &mut [F],
    w_panel: &[F],
    bk_state: &[u32],
    snode_meta: &[u32],
    panel_meta: &[u32], // [s, w_base]
    tiles: &[u32],      // [bidx, bi, bj]
    j0_u32: u32,
    num_tiles: u32,
    #[comptime] nb: usize,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let bidx = tiles[tidx * 3] as usize;
    let row_base = (tiles[tidx * 3 + 1] as usize) * SMALL_SNODE_COLS;
    let col_base = (tiles[tidx * 3 + 2] as usize) * SMALL_SNODE_COLS;

    let s = panel_meta[bidx * 2] as usize;
    let w_base = panel_meta[bidx * 2 + 1] as usize;
    let sbase = s * 8;
    let k = snode_meta[sbase + 1] as usize;
    let nrows = snode_meta[sbase + 2] as usize;
    let val_off = snode_meta[sbase + 3] as usize;

    let j0 = j0_u32 as usize;
    let t_start = j0 + nb;
    let trail = k - t_start;
    let straddled = bk_state[bidx] as usize;
    let k_panel = nb + straddled;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let mut sa = Shared::<[F]>::new_slice(SCHUR_HALF_SMEM);
    let mut sb = Shared::<[F]>::new_slice(SCHUR_HALF_SMEM);

    let mut c00 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);

    let load_r = tid & 31usize;
    let load_k0 = tid >> 5usize; // 0..8
    let load_k1 = load_k0 + 8; // 8..16
    let g_r = row_base + load_r;
    let g_c = col_base + load_r;

    let mut k0 = 0usize;
    while k0 < k_panel {
        let g_k0 = k0 + load_k0;
        let g_k1 = k0 + load_k1;
        sa[load_k0 * SMALL_SMEM_STRIDE + load_r] = if g_r < trail && g_k0 < k_panel {
            l_values[val_off + (t_start + g_r) + (j0 + g_k0) * nrows]
        } else {
            F::new(0.0_f32)
        };
        sa[load_k1 * SMALL_SMEM_STRIDE + load_r] = if g_r < trail && g_k1 < k_panel {
            l_values[val_off + (t_start + g_r) + (j0 + g_k1) * nrows]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k0 * SMALL_SMEM_STRIDE + load_r] = if g_c < trail && g_k0 < k_panel {
            w_panel[w_base + (t_start + g_c) + g_k0 * k]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k1 * SMALL_SMEM_STRIDE + load_r] = if g_c < trail && g_k1 < k_panel {
            w_panel[w_base + (t_start + g_c) + g_k1 * k]
        } else {
            F::new(0.0_f32)
        };
        sync_cube();

        let rem = k_panel - k0;
        let mut k_len = 16usize;
        if rem < 16 {
            k_len = rem;
        }
        let mut kk = 0usize;
        while kk < k_len {
            let col_off = kk * SMALL_SMEM_STRIDE;
            let a0 = sa[col_off + tx];
            let a1 = sa[col_off + tx + 16];
            let b0 = sb[col_off + ty];
            let b1 = sb[col_off + ty + 16];
            c00 += a0 * b0;
            c10 += a1 * b0;
            c01 += a0 * b1;
            c11 += a1 * b1;
            kk += 1;
        }
        sync_cube();
        k0 += 16;
    }

    let r_a = row_base + tx;
    let r_b = r_a + 16;
    let c_a = col_base + ty;
    let c_b = c_a + 16;
    if r_a < trail && c_a >= straddled && c_a <= r_a {
        l_values[val_off + (t_start + r_a) + (t_start + c_a) * nrows] -= c00;
    }
    if r_b < trail && c_a >= straddled && c_a <= r_b {
        l_values[val_off + (t_start + r_b) + (t_start + c_a) * nrows] -= c10;
    }
    if r_a < trail && c_b >= straddled && c_b <= r_a {
        l_values[val_off + (t_start + r_a) + (t_start + c_b) * nrows] -= c01;
    }
    if r_b < trail && c_b >= straddled && c_b <= r_b {
        l_values[val_off + (t_start + r_b) + (t_start + c_b) * nrows] -= c11;
    }
}

/// Level-batched lower-triangular `16x16` trailing update for `bk_large` panels when
/// `trail <= BK_TRAIL16_MAX_TRAIL` (192): provides 4× more CTAs than `32x32` tiles to saturate
/// desktop GPUs on the root supernode's smaller trailing updates.
///
/// Uses 6 storage buffers (`<= 8`) and `<= 4.4 KB` SMEM in `f64` (`2.2 KB` in `f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_bk_trailing_16_kernel<F: Float>(
    l_values: &mut [F],
    w_panel: &[F],
    bk_state: &[u32],
    snode_meta: &[u32],
    panel_meta: &[u32], // [s, w_base]
    tiles: &[u32],      // [bidx, bi, bj]
    j0_u32: u32,
    num_tiles: u32,
    #[comptime] nb: usize,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let bidx = tiles[tidx * 3] as usize;
    let row_base = (tiles[tidx * 3 + 1] as usize) * 16usize;
    let col_base = (tiles[tidx * 3 + 2] as usize) * 16usize;

    let s = panel_meta[bidx * 2] as usize;
    let w_base = panel_meta[bidx * 2 + 1] as usize;
    let sbase = s * 8;
    let k = snode_meta[sbase + 1] as usize;
    let nrows = snode_meta[sbase + 2] as usize;
    let val_off = snode_meta[sbase + 3] as usize;

    let j0 = j0_u32 as usize;
    let t_start = j0 + nb;
    let trail = k - t_start;
    let straddled = bk_state[bidx] as usize;
    let k_panel = nb + straddled;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let g_r = row_base + tx;
    let g_c = col_base + tx;
    let zero = F::new(0.0_f32);

    let mut sa = Shared::<[F]>::new_slice(BK_TRAIL16_SMEM);
    let mut sb = Shared::<[F]>::new_slice(BK_TRAIL16_SMEM);
    let mut acc = zero;

    let mut k0 = 0usize;
    while k0 < k_panel {
        let g_k = k0 + ty;
        sa[ty * 17usize + tx] = if g_r < trail && g_k < k_panel {
            l_values[val_off + (t_start + g_r) + (j0 + g_k) * nrows]
        } else {
            zero
        };
        sb[ty * 17usize + tx] = if g_c < trail && g_k < k_panel {
            w_panel[w_base + (t_start + g_c) + g_k * k]
        } else {
            zero
        };
        sync_cube();

        let rem = k_panel - k0;
        let mut k_len = 16usize;
        if rem < 16usize {
            k_len = rem;
        }
        let mut kk = 0usize;
        while kk < k_len {
            let off = kk * 17usize;
            acc += sa[off + tx] * sb[off + ty];
            kk += 1;
        }
        sync_cube();
        k0 += 16usize;
    }

    let r = row_base + tx;
    let c = col_base + ty;
    if r < trail && c >= straddled && c <= r {
        l_values[val_off + (t_start + r) + (t_start + c) * nrows] -= acc;
    }
}

/// Level-batched 16-row tiled off-diagonal solve for all `ncols > 32` supernodes at a tree level
/// in a single launch:
/// 1. Fuses `local_perm` gather of `F_10` columns on the fly.
/// 2. Solves unit-lower `W_10 <- (F_10 * P_s^T) * L_s^{-T}` in 32-column panels (16x32x16
///    register-blocked trailing GEMM + warp `plane_shuffle` / SMEM diagonal solve).
/// 3. Fuses epilogue `L_10 <- W_10 * D_s^{-1}` (handling 1x1, 2x2, and zero pivots in parallel)
///    back into `l_values` once all `F_10` reads for the 16-row strip have completed.
///
/// Uses 7 storage buffers (`<= 8`) and `<= 12.8 KB` SMEM in `f64` (`6.4 KB` in `f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_offdiag_tiled_kernel<F: Float>(
    l_values: &mut [F],
    w_values: &mut [F],
    d_data: &[F],
    p_meta: &[u32],
    snode_meta: &[u32],
    snode_w_off: &[u32],
    tiles: &[u32], // [s, r0]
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
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let m_off = nrows - ncols;
    let w_off = snode_w_off[s] as usize;

    let rem_r = m_off - r0;
    let mut nr = rem_r;
    if nr > 16 {
        nr = 16;
    }
    let row_base = val_off + ncols + r0;

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * SMALL_SNODE_COLS + lane;
    let tx = tid & 15usize;
    let ty = tid >> 4usize;
    let load_r = tid & 31usize;
    let load_k0 = tid >> 5usize; // 0..8
    let load_k1 = load_k0 + 8; // 8..16

    let mut s_l = Shared::<[F]>::new_slice(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_x = Shared::<[F]>::new_slice(16usize * SMALL_SMEM_STRIDE);
    let mut s_perm = Shared::<[u32]>::new_slice(SMALL_SNODE_COLS);

    let mut j0 = 0usize;
    while j0 < ncols {
        let rem_c = ncols - j0;
        let mut jb = rem_c;
        if jb > SMALL_SNODE_COLS {
            jb = SMALL_SNODE_COLS;
        }

        // Load panel permutation indices into SMEM.
        if warp == 0 && lane < jb {
            s_perm[lane] = p_meta[(col_start + j0 + lane) * 2 + 1];
        }
        sync_cube();

        // Load permuted F_10 strip [r0..r0+nr, j0..j0+jb] into registers.
        let mut acc0 = if tx < nr && ty < jb {
            let orig_c = s_perm[ty] as usize;
            l_values[row_base + tx + orig_c * nrows]
        } else {
            F::new(0.0_f32)
        };
        let mut acc1 = if tx < nr && ty + 16 < jb {
            let orig_c = s_perm[ty + 16] as usize;
            l_values[row_base + tx + orig_c * nrows]
        } else {
            F::new(0.0_f32)
        };

        // 1. Trailing update: W[:, j0..j0+jb] -= W[:, 0..j0] * L_s[j0..j0+jb, 0..j0]^T.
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
            s_l[SCHUR_HALF_SMEM + ty * SMALL_SMEM_STRIDE + tx] = if tx < nr {
                w_values[w_off + (r0 + tx) + (k0 + ty) * m_off]
            } else {
                F::new(0.0_f32)
            };
            sync_cube();

            if jb > 16usize {
                #[unroll]
                for kk in 0usize..16usize {
                    let x_val = s_l[SCHUR_HALF_SMEM + kk * SMALL_SMEM_STRIDE + tx];
                    let l0 = s_l[kk * SMALL_SMEM_STRIDE + ty];
                    let l1 = s_l[kk * SMALL_SMEM_STRIDE + ty + 16];
                    acc0 -= x_val * l0;
                    acc1 -= x_val * l1;
                }
            } else {
                #[unroll]
                for kk in 0usize..16usize {
                    let x_val = s_l[SCHUR_HALF_SMEM + kk * SMALL_SMEM_STRIDE + tx];
                    let l0 = s_l[kk * SMALL_SMEM_STRIDE + ty];
                    acc0 -= x_val * l0;
                }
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

        // 2. Load strictly-lower unit diagonal block L_s[j0..j0+jb, j0..j0+jb] into s_l.
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane > c {
                    s_l[c * SMALL_SMEM_STRIDE + lane] =
                        l_values[val_off + (j0 + lane) + (j0 + c) * nrows];
                }
                c += 8;
            }
        }
        sync_cube();

        // 3. Solve unit-lower s_x <- s_x * L_diag^{-T}.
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
                let xka = plane_shuffle(xa, kk as u32);
                let xkb = plane_shuffle(xb, kk as u32);
                if lane > kk && lane < jb {
                    let l_ck = s_l[kk * SMALL_SMEM_STRIDE + lane];
                    xa -= l_ck * xka;
                    xb -= l_ck * xkb;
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
                    sum -= s_x[rb_s + jj] * s_l[jj * SMALL_SMEM_STRIDE + col];
                    jj += 1;
                }
                s_x[rb_s + col] = sum;
                col += 1;
            }
        }
        sync_cube();

        // 4. Write solved W_10 strip into w_values and publish for subsequent panels.
        if tx < nr {
            if ty < jb {
                w_values[w_off + (r0 + tx) + (j0 + ty) * m_off] = s_x[tx * SMALL_SMEM_STRIDE + ty];
            }
            if ty + 16 < jb {
                w_values[w_off + (r0 + tx) + (j0 + ty + 16) * m_off] =
                    s_x[tx * SMALL_SMEM_STRIDE + ty + 16];
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();

        j0 += SMALL_SNODE_COLS;
    }

    // 5. Fused epilogue: L_10 = W_10 * D_s^{-1}, caching pre-inverted 1/d and 1/det once per column
    // in dead `s_l` SMEM (`[0..32]=inv_d, [32..64]=da, [64..96]=db, [96..128]=dc`, `s_perm[0..32]=dt`)
    // to eliminate 16x redundant FP64 divisions per strip.
    let mut je = 0usize;
    while je < ncols {
        let rem_e = ncols - je;
        let mut eb = rem_e;
        if eb > SMALL_SNODE_COLS {
            eb = SMALL_SNODE_COLS;
        }
        if warp == 0 && lane < eb {
            let g0 = col_start + je + lane;
            let dt = p_meta[g0 * 2];
            s_perm[lane] = dt;
            if dt == 1u32 {
                s_l[lane] = F::new(1.0_f32) / d_data[g0 * 2];
            } else if dt == 2u32 {
                let a = d_data[g0 * 2];
                let b = d_data[g0 * 2 + 1];
                let c_val = d_data[(g0 + 1) * 2];
                s_l[lane] = F::new(1.0_f32) / (a * c_val - b * b);
                s_l[32usize + lane] = a;
                s_l[64usize + lane] = b;
                s_l[96usize + lane] = c_val;
            } else if dt == 3u32 {
                let a = d_data[(g0 - 1) * 2];
                let b = d_data[(g0 - 1) * 2 + 1];
                let c_val = d_data[g0 * 2];
                s_l[lane] = F::new(1.0_f32) / (a * c_val - b * b);
                s_l[32usize + lane] = a;
                s_l[64usize + lane] = b;
                s_l[96usize + lane] = c_val;
            } else {
                s_l[lane] = F::new(0.0_f32);
            }
        }
        sync_cube();

        if tx < nr {
            if ty < eb {
                let j = je + ty;
                let dt = s_perm[ty];
                let inv_d = s_l[ty];
                let l_val = if dt == 1u32 {
                    w_values[w_off + (r0 + tx) + j * m_off] * inv_d
                } else if dt == 2u32 {
                    let b = s_l[64usize + ty];
                    let c_val = s_l[96usize + ty];
                    let w0 = w_values[w_off + (r0 + tx) + j * m_off];
                    let w1 = w_values[w_off + (r0 + tx) + (j + 1) * m_off];
                    (c_val * w0 - b * w1) * inv_d
                } else if dt == 3u32 {
                    let a = s_l[32usize + ty];
                    let b = s_l[64usize + ty];
                    let w0 = w_values[w_off + (r0 + tx) + (j - 1) * m_off];
                    let w1 = w_values[w_off + (r0 + tx) + j * m_off];
                    (a * w1 - b * w0) * inv_d
                } else {
                    F::new(0.0_f32)
                };
                l_values[row_base + tx + j * nrows] = l_val;
            }
            if ty + 16 < eb {
                let t2 = ty + 16;
                let j = je + t2;
                let dt = s_perm[t2];
                let inv_d = s_l[t2];
                let l_val = if dt == 1u32 {
                    w_values[w_off + (r0 + tx) + j * m_off] * inv_d
                } else if dt == 2u32 {
                    let b = s_l[64usize + t2];
                    let c_val = s_l[96usize + t2];
                    let w0 = w_values[w_off + (r0 + tx) + j * m_off];
                    let w1 = w_values[w_off + (r0 + tx) + (j + 1) * m_off];
                    (c_val * w0 - b * w1) * inv_d
                } else if dt == 3u32 {
                    let a = s_l[32usize + t2];
                    let b = s_l[64usize + t2];
                    let w0 = w_values[w_off + (r0 + tx) + (j - 1) * m_off];
                    let w1 = w_values[w_off + (r0 + tx) + j * m_off];
                    (a * w1 - b * w0) * inv_d
                } else {
                    F::new(0.0_f32)
                };
                l_values[row_base + tx + j * nrows] = l_val;
            }
        }
        sync_cube();
        je += SMALL_SNODE_COLS;
    }
}

/// Batched lower-triangular `16x16` register-blocked Schur complement update
/// `U <- U - L_10 * W_10^T` (or overwrite `-L_10 * W_10^T` when bit 31 is set) for upper
/// levels with low tile counts where `32x32` tiles under-utilize the GPU's SMs.
/// Uses `8x8` threads (`2x2` outputs/thread), `<= 4.4 KB` SMEM in `f64`, and 6 storage buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_ldlt_schur_16_kernel<F: Float>(
    l_values: &[F],
    w_values: &[F],
    cb: &mut [F],
    snode_meta: &[u32],
    snode_w_off: &[u32],
    tiles: &[u32], // [s, bi, bj]
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s_raw = tiles[tidx * 3];
    let overwrite = (s_raw & 0x8000_0000u32) != 0u32;
    let s = (s_raw & 0x7fff_ffffu32) as usize;
    let row_base = (tiles[tidx * 3 + 1] as usize) * SCHUR16_TILE;
    let col_base = (tiles[tidx * 3 + 2] as usize) * SCHUR16_TILE;

    let base = s * 8;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let cb_off = snode_meta[base + 4] as usize;
    let m_off = nrows - k;
    let w_off = snode_w_off[s] as usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 8usize + tx;
    let zero = F::new(0.0_f32);

    let mut sa = Shared::<[F]>::new_slice(SCHUR16_SMEM);
    let mut sb = Shared::<[F]>::new_slice(SCHUR16_SMEM);

    let mut c00 = zero;
    let mut c10 = zero;
    let mut c01 = zero;
    let mut c11 = zero;

    let load_r = tid & 15usize;
    let load_k_base = tid >> 4usize; // 0..4
    let g_r = row_base + load_r;
    let g_c = col_base + load_r;

    let mut k0 = 0usize;
    while k0 < k {
        #[unroll]
        for t in 0usize..4usize {
            let lk = load_k_base + t * 4usize;
            let gk = k0 + lk;
            sa[lk * SCHUR16_STRIDE + load_r] = if g_r < m_off && gk < k {
                l_values[val_off + (k + g_r) + gk * nrows]
            } else {
                zero
            };
            sb[lk * SCHUR16_STRIDE + load_r] = if g_c < m_off && gk < k {
                w_values[w_off + g_c + gk * m_off]
            } else {
                zero
            };
        }
        sync_cube();

        let rem = k - k0;
        if rem >= 16usize {
            #[unroll]
            for kk in 0usize..16usize {
                let col_off = kk * SCHUR16_STRIDE;
                let a0 = sa[col_off + tx];
                let a1 = sa[col_off + tx + 8usize];
                let b0 = sb[col_off + ty];
                let b1 = sb[col_off + ty + 8usize];
                c00 += a0 * b0;
                c10 += a1 * b0;
                c01 += a0 * b1;
                c11 += a1 * b1;
            }
        } else {
            let mut kk = 0usize;
            while kk + 4usize <= rem {
                #[unroll]
                for q in 0usize..4usize {
                    let col_off = (kk + q) * SCHUR16_STRIDE;
                    let a0 = sa[col_off + tx];
                    let a1 = sa[col_off + tx + 8usize];
                    let b0 = sb[col_off + ty];
                    let b1 = sb[col_off + ty + 8usize];
                    c00 += a0 * b0;
                    c10 += a1 * b0;
                    c01 += a0 * b1;
                    c11 += a1 * b1;
                }
                kk += 4usize;
            }
            while kk < rem {
                let col_off = kk * SCHUR16_STRIDE;
                let a0 = sa[col_off + tx];
                let a1 = sa[col_off + tx + 8usize];
                let b0 = sb[col_off + ty];
                let b1 = sb[col_off + ty + 8usize];
                c00 += a0 * b0;
                c10 += a1 * b0;
                c01 += a0 * b1;
                c11 += a1 * b1;
                kk += 1;
            }
        }
        k0 += 16usize;
        if k0 < k {
            sync_cube();
        }
    }

    let r_a = row_base + tx;
    let r_b = r_a + 8usize;
    let c_a = col_base + ty;
    let c_b = c_a + 8usize;
    if overwrite {
        if r_a < m_off && c_a <= r_a {
            cb[cb_off + r_a + c_a * m_off] = zero - c00;
        }
        if r_b < m_off && c_a <= r_b {
            cb[cb_off + r_b + c_a * m_off] = zero - c10;
        }
        if r_a < m_off && c_b <= r_a {
            cb[cb_off + r_a + c_b * m_off] = zero - c01;
        }
        if r_b < m_off && c_b <= r_b {
            cb[cb_off + r_b + c_b * m_off] = zero - c11;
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

/// Batched lower-triangular `32x32` register-blocked Schur complement update
/// `U <- U - L_10 * W_10^T` covering all supernodes with `m_off <= BATCHED_SCHUR_MAX_MOFF`
/// in one launch (`16x16` threads, `2x2` outputs/thread, `<= 8.4 KB` SMEM in `f64`, 6 storage buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_ldlt_schur_32_kernel<F: Float>(
    l_values: &[F],
    w_values: &[F],
    cb: &mut [F],
    snode_meta: &[u32],
    snode_w_off: &[u32],
    tiles: &[u32], // [s, bi, bj]
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s_raw = tiles[tidx * 3];
    let overwrite = (s_raw & 0x8000_0000u32) != 0u32;
    let s = (s_raw & 0x7fff_ffffu32) as usize;
    let row_base = (tiles[tidx * 3 + 1] as usize) * SMALL_SNODE_COLS;
    let col_base = (tiles[tidx * 3 + 2] as usize) * SMALL_SNODE_COLS;

    let base = s * 8;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let cb_off = snode_meta[base + 4] as usize;
    let m_off = nrows - k;
    let w_off = snode_w_off[s] as usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let mut sa = Shared::<[F]>::new_slice(SCHUR_HALF_SMEM);
    let mut sb = Shared::<[F]>::new_slice(SCHUR_HALF_SMEM);

    let mut c00 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);

    let load_r = tid & 31usize;
    let load_k0 = tid >> 5usize; // 0..8
    let load_k1 = load_k0 + 8; // 8..16
    let g_r = row_base + load_r;
    let g_c = col_base + load_r;

    let mut k0 = 0usize;
    while k0 < k {
        let g_k0 = k0 + load_k0;
        let g_k1 = k0 + load_k1;
        sa[load_k0 * SMALL_SMEM_STRIDE + load_r] = if g_r < m_off && g_k0 < k {
            l_values[val_off + (k + g_r) + g_k0 * nrows]
        } else {
            F::new(0.0_f32)
        };
        sa[load_k1 * SMALL_SMEM_STRIDE + load_r] = if g_r < m_off && g_k1 < k {
            l_values[val_off + (k + g_r) + g_k1 * nrows]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k0 * SMALL_SMEM_STRIDE + load_r] = if g_c < m_off && g_k0 < k {
            w_values[w_off + g_c + g_k0 * m_off]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k1 * SMALL_SMEM_STRIDE + load_r] = if g_c < m_off && g_k1 < k {
            w_values[w_off + g_c + g_k1 * m_off]
        } else {
            F::new(0.0_f32)
        };
        sync_cube();

        let rem = k - k0;
        if rem >= 16usize {
            #[unroll]
            for kk in 0usize..16usize {
                let col_off = kk * SMALL_SMEM_STRIDE;
                let a0 = sa[col_off + tx];
                let a1 = sa[col_off + tx + 16];
                let b0 = sb[col_off + ty];
                let b1 = sb[col_off + ty + 16];
                c00 += a0 * b0;
                c10 += a1 * b0;
                c01 += a0 * b1;
                c11 += a1 * b1;
            }
        } else {
            let mut kk = 0usize;
            while kk < rem {
                let col_off = kk * SMALL_SMEM_STRIDE;
                let a0 = sa[col_off + tx];
                let a1 = sa[col_off + tx + 16];
                let b0 = sb[col_off + ty];
                let b1 = sb[col_off + ty + 16];
                c00 += a0 * b0;
                c10 += a1 * b0;
                c01 += a0 * b1;
                c11 += a1 * b1;
                kk += 1;
            }
        }
        k0 += 16;
        if k0 < k {
            sync_cube();
        }
    }

    let zero = F::new(0.0_f32);
    let r_a = row_base + tx;
    let r_b = r_a + 16;
    let c_a = col_base + ty;
    let c_b = c_a + 16;
    if overwrite {
        if r_a < m_off && c_a <= r_a {
            cb[cb_off + r_a + c_a * m_off] = zero - c00;
        }
        if r_b < m_off && c_a <= r_b {
            cb[cb_off + r_b + c_a * m_off] = zero - c10;
        }
        if r_a < m_off && c_b <= r_a {
            cb[cb_off + r_a + c_b * m_off] = zero - c01;
        }
        if r_b < m_off && c_b <= r_b {
            cb[cb_off + r_b + c_b * m_off] = zero - c11;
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

/// Map a compact 1D triangular block index `0 <= bid < T*(T+1)/2` to lower-triangular
/// `(block_row, block_col)` with `block_row >= block_col` (no idle off-triangle workgroups).
#[cube]
fn decode_tri_block_lower(bid: usize) -> (usize, usize) {
    let disc = f32::cast_from(8usize * bid + 1usize);
    let est = (f32::sqrt(disc) - 1.0f32) * 0.5f32;
    let mut r = usize::cast_from(est);
    while (r + 1) * (r + 2) / 2 <= bid {
        r += 1;
    }
    while r * (r + 1) / 2 > bid {
        r -= 1;
    }
    let c = bid - r * (r + 1) / 2;
    (r, c)
}

/// Batched lower-triangular `64x64x8` register-blocked asymmetric Schur complement update
/// `U <- U - L_10 * W_10^T` (or `U <- -L_10 * W_10^T` when bit 31 of `tasks[bidx*3]` is set)
/// across all supernodes at a level with `32 < m_off <= BATCHED_SCHUR_MAX_MOFF`.
///
/// `16x16` threads, `4x4` outputs/thread, `8.3 KB` SMEM in `f64`, 6 storage buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_ldlt_schur_64_kernel<F: Float>(
    l_values: &[F],
    w_values: &[F],
    cb: &mut [F],
    snode_meta: &[u32],
    snode_w_off: &[u32],
    tasks: &[u32], // [s | (overwrite << 31), bi, bj]
    num_tasks: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tasks as usize {
        terminate!();
    }
    let s_raw = tasks[bidx * 3];
    let overwrite = (s_raw & 0x8000_0000u32) != 0u32;
    let s = (s_raw & 0x7fff_ffffu32) as usize;
    let bi = tasks[bidx * 3 + 1] as usize;
    let bj = tasks[bidx * 3 + 2] as usize;

    let base = s * 8;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let cb_off = snode_meta[base + 4] as usize;
    let w_off = snode_w_off[s] as usize;
    let m_off = nrows - k;
    let l_off = val_off + k;

    let row_base = bi * SCHUR64_TILE;
    let col_base = bj * SCHUR64_TILE;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let mut sa = Shared::<[F]>::new_slice(SCHUR64_SMEM);
    let mut sb = Shared::<[F]>::new_slice(SCHUR64_SMEM);

    let mut c00 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c20 = F::new(0.0_f32);
    let mut c30 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);
    let mut c21 = F::new(0.0_f32);
    let mut c31 = F::new(0.0_f32);
    let mut c02 = F::new(0.0_f32);
    let mut c12 = F::new(0.0_f32);
    let mut c22 = F::new(0.0_f32);
    let mut c32 = F::new(0.0_f32);
    let mut c03 = F::new(0.0_f32);
    let mut c13 = F::new(0.0_f32);
    let mut c23 = F::new(0.0_f32);
    let mut c33 = F::new(0.0_f32);

    let load_r = tid & 63usize;
    let load_k0 = tid >> 6usize; // 0..4
    let load_k1 = load_k0 + 4; // 4..8
    let load_k2 = load_k0 + 8; // 8..12
    let load_k3 = load_k0 + 12; // 12..16
    let g_r = row_base + load_r;
    let g_c = col_base + load_r;

    let mut k0 = 0usize;
    while k0 < k {
        let g_k0 = k0 + load_k0;
        let g_k1 = k0 + load_k1;
        let g_k2 = k0 + load_k2;
        let g_k3 = k0 + load_k3;
        sa[load_k0 * SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k0 < k {
            l_values[l_off + g_r + g_k0 * nrows]
        } else {
            F::new(0.0_f32)
        };
        sa[load_k1 * SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k1 < k {
            l_values[l_off + g_r + g_k1 * nrows]
        } else {
            F::new(0.0_f32)
        };
        sa[load_k2 * SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k2 < k {
            l_values[l_off + g_r + g_k2 * nrows]
        } else {
            F::new(0.0_f32)
        };
        sa[load_k3 * SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k3 < k {
            l_values[l_off + g_r + g_k3 * nrows]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k0 * SCHUR64_STRIDE + load_r] = if g_c < m_off && g_k0 < k {
            w_values[w_off + g_c + g_k0 * m_off]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k1 * SCHUR64_STRIDE + load_r] = if g_c < m_off && g_k1 < k {
            w_values[w_off + g_c + g_k1 * m_off]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k2 * SCHUR64_STRIDE + load_r] = if g_c < m_off && g_k2 < k {
            w_values[w_off + g_c + g_k2 * m_off]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k3 * SCHUR64_STRIDE + load_r] = if g_c < m_off && g_k3 < k {
            w_values[w_off + g_c + g_k3 * m_off]
        } else {
            F::new(0.0_f32)
        };
        sync_cube();

        let rem = k - k0;
        if rem >= SCHUR64_K {
            #[unroll]
            for kk in 0usize..SCHUR64_K {
                let off = kk * SCHUR64_STRIDE;
                let a0 = sa[off + tx];
                let a1 = sa[off + tx + 16];
                let a2 = sa[off + tx + 32];
                let a3 = sa[off + tx + 48];
                let b0 = sb[off + ty];
                let b1 = sb[off + ty + 16];
                let b2 = sb[off + ty + 32];
                let b3 = sb[off + ty + 48];
                c00 += a0 * b0;
                c10 += a1 * b0;
                c20 += a2 * b0;
                c30 += a3 * b0;
                c01 += a0 * b1;
                c11 += a1 * b1;
                c21 += a2 * b1;
                c31 += a3 * b1;
                c02 += a0 * b2;
                c12 += a1 * b2;
                c22 += a2 * b2;
                c32 += a3 * b2;
                c03 += a0 * b3;
                c13 += a1 * b3;
                c23 += a2 * b3;
                c33 += a3 * b3;
            }
        } else {
            let mut kk = 0usize;
            while kk < rem {
                let off = kk * SCHUR64_STRIDE;
                let a0 = sa[off + tx];
                let a1 = sa[off + tx + 16];
                let a2 = sa[off + tx + 32];
                let a3 = sa[off + tx + 48];
                let b0 = sb[off + ty];
                let b1 = sb[off + ty + 16];
                let b2 = sb[off + ty + 32];
                let b3 = sb[off + ty + 48];
                c00 += a0 * b0;
                c10 += a1 * b0;
                c20 += a2 * b0;
                c30 += a3 * b0;
                c01 += a0 * b1;
                c11 += a1 * b1;
                c21 += a2 * b1;
                c31 += a3 * b1;
                c02 += a0 * b2;
                c12 += a1 * b2;
                c22 += a2 * b2;
                c32 += a3 * b2;
                c03 += a0 * b3;
                c13 += a1 * b3;
                c23 += a2 * b3;
                c33 += a3 * b3;
                kk += 1;
            }
        }
        k0 += SCHUR64_K;
        if k0 < k {
            sync_cube();
        }
    }

    let zero = F::new(0.0_f32);
    let r0 = row_base + tx;
    let r1 = r0 + 16;
    let r2 = r0 + 32;
    let r3 = r0 + 48;
    let c0 = col_base + ty;
    let c1 = c0 + 16;
    let c2 = c0 + 32;
    let c3 = c0 + 48;

    if overwrite {
        if r0 < m_off && c0 <= r0 {
            cb[cb_off + r0 + c0 * m_off] = zero - c00;
        }
        if r1 < m_off && c0 <= r1 {
            cb[cb_off + r1 + c0 * m_off] = zero - c10;
        }
        if r2 < m_off && c0 <= r2 {
            cb[cb_off + r2 + c0 * m_off] = zero - c20;
        }
        if r3 < m_off && c0 <= r3 {
            cb[cb_off + r3 + c0 * m_off] = zero - c30;
        }
        if r0 < m_off && c1 <= r0 {
            cb[cb_off + r0 + c1 * m_off] = zero - c01;
        }
        if r1 < m_off && c1 <= r1 {
            cb[cb_off + r1 + c1 * m_off] = zero - c11;
        }
        if r2 < m_off && c1 <= r2 {
            cb[cb_off + r2 + c1 * m_off] = zero - c21;
        }
        if r3 < m_off && c1 <= r3 {
            cb[cb_off + r3 + c1 * m_off] = zero - c31;
        }
        if r0 < m_off && c2 <= r0 {
            cb[cb_off + r0 + c2 * m_off] = zero - c02;
        }
        if r1 < m_off && c2 <= r1 {
            cb[cb_off + r1 + c2 * m_off] = zero - c12;
        }
        if r2 < m_off && c2 <= r2 {
            cb[cb_off + r2 + c2 * m_off] = zero - c22;
        }
        if r3 < m_off && c2 <= r3 {
            cb[cb_off + r3 + c2 * m_off] = zero - c32;
        }
        if r0 < m_off && c3 <= r0 {
            cb[cb_off + r0 + c3 * m_off] = zero - c03;
        }
        if r1 < m_off && c3 <= r1 {
            cb[cb_off + r1 + c3 * m_off] = zero - c13;
        }
        if r2 < m_off && c3 <= r2 {
            cb[cb_off + r2 + c3 * m_off] = zero - c23;
        }
        if r3 < m_off && c3 <= r3 {
            cb[cb_off + r3 + c3 * m_off] = zero - c33;
        }
    } else {
        if r0 < m_off && c0 <= r0 {
            cb[cb_off + r0 + c0 * m_off] -= c00;
        }
        if r1 < m_off && c0 <= r1 {
            cb[cb_off + r1 + c0 * m_off] -= c10;
        }
        if r2 < m_off && c0 <= r2 {
            cb[cb_off + r2 + c0 * m_off] -= c20;
        }
        if r3 < m_off && c0 <= r3 {
            cb[cb_off + r3 + c0 * m_off] -= c30;
        }
        if r0 < m_off && c1 <= r0 {
            cb[cb_off + r0 + c1 * m_off] -= c01;
        }
        if r1 < m_off && c1 <= r1 {
            cb[cb_off + r1 + c1 * m_off] -= c11;
        }
        if r2 < m_off && c1 <= r2 {
            cb[cb_off + r2 + c1 * m_off] -= c21;
        }
        if r3 < m_off && c1 <= r3 {
            cb[cb_off + r3 + c1 * m_off] -= c31;
        }
        if r0 < m_off && c2 <= r0 {
            cb[cb_off + r0 + c2 * m_off] -= c02;
        }
        if r1 < m_off && c2 <= r1 {
            cb[cb_off + r1 + c2 * m_off] -= c12;
        }
        if r2 < m_off && c2 <= r2 {
            cb[cb_off + r2 + c2 * m_off] -= c22;
        }
        if r3 < m_off && c2 <= r3 {
            cb[cb_off + r3 + c2 * m_off] -= c32;
        }
        if r0 < m_off && c3 <= r0 {
            cb[cb_off + r0 + c3 * m_off] -= c03;
        }
        if r1 < m_off && c3 <= r1 {
            cb[cb_off + r1 + c3 * m_off] -= c13;
        }
        if r2 < m_off && c3 <= r2 {
            cb[cb_off + r2 + c3 * m_off] -= c23;
        }
        if r3 < m_off && c3 <= r3 {
            cb[cb_off + r3 + c3 * m_off] -= c33;
        }
    }
}

/// Lower-triangular `64x64x8` register-blocked asymmetric Schur complement update
/// `U <- U - L_10 * W_10^T` (or `U <- -L_10 * W_10^T` when `overwrite_u32 != 0`) for large
/// supernodes (`m_off > BATCHED_SCHUR_MAX_MOFF`).
///
/// Computes only the lower triangle (`r >= c`) via compact 1D triangular block dispatch
/// (`16x16` threads, `4x4` outputs/thread, `8.3 KB` SMEM in `f64`, 3 storage buffers),
/// halving FLOPs and global writes relative to a full rectangular GEMM.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ldlt_schur_64_kernel<F: Float>(
    l_values: &[F],
    w_values: &[F],
    cb: &mut [F],
    l_off_u32: u32,
    l_ld_u32: u32,
    w_off_u32: u32,
    cb_off_u32: u32,
    m_off_u32: u32,
    k_u32: u32,
    total_blocks: u32,
    overwrite_u32: u32,
) {
    let bid = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bid >= total_blocks as usize {
        terminate!();
    }
    let (bi, bj) = decode_tri_block_lower(bid);
    let row_base = bi * SCHUR64_TILE;
    let col_base = bj * SCHUR64_TILE;

    let l_off = l_off_u32 as usize;
    let l_ld = l_ld_u32 as usize;
    let w_off = w_off_u32 as usize;
    let cb_off = cb_off_u32 as usize;
    let m_off = m_off_u32 as usize;
    let k = k_u32 as usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let mut sa = Shared::<[F]>::new_slice(SCHUR64_SMEM);
    let mut sb = Shared::<[F]>::new_slice(SCHUR64_SMEM);

    let mut c00 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c20 = F::new(0.0_f32);
    let mut c30 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);
    let mut c21 = F::new(0.0_f32);
    let mut c31 = F::new(0.0_f32);
    let mut c02 = F::new(0.0_f32);
    let mut c12 = F::new(0.0_f32);
    let mut c22 = F::new(0.0_f32);
    let mut c32 = F::new(0.0_f32);
    let mut c03 = F::new(0.0_f32);
    let mut c13 = F::new(0.0_f32);
    let mut c23 = F::new(0.0_f32);
    let mut c33 = F::new(0.0_f32);

    let load_r = tid & 63usize;
    let load_k0 = tid >> 6usize; // 0..4
    let load_k1 = load_k0 + 4; // 4..8
    let load_k2 = load_k0 + 8; // 8..12
    let load_k3 = load_k0 + 12; // 12..16
    let g_r = row_base + load_r;
    let g_c = col_base + load_r;

    let mut k0 = 0usize;
    while k0 < k {
        let g_k0 = k0 + load_k0;
        let g_k1 = k0 + load_k1;
        let g_k2 = k0 + load_k2;
        let g_k3 = k0 + load_k3;
        sa[load_k0 * SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k0 < k {
            l_values[l_off + g_r + g_k0 * l_ld]
        } else {
            F::new(0.0_f32)
        };
        sa[load_k1 * SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k1 < k {
            l_values[l_off + g_r + g_k1 * l_ld]
        } else {
            F::new(0.0_f32)
        };
        sa[load_k2 * SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k2 < k {
            l_values[l_off + g_r + g_k2 * l_ld]
        } else {
            F::new(0.0_f32)
        };
        sa[load_k3 * SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k3 < k {
            l_values[l_off + g_r + g_k3 * l_ld]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k0 * SCHUR64_STRIDE + load_r] = if g_c < m_off && g_k0 < k {
            w_values[w_off + g_c + g_k0 * m_off]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k1 * SCHUR64_STRIDE + load_r] = if g_c < m_off && g_k1 < k {
            w_values[w_off + g_c + g_k1 * m_off]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k2 * SCHUR64_STRIDE + load_r] = if g_c < m_off && g_k2 < k {
            w_values[w_off + g_c + g_k2 * m_off]
        } else {
            F::new(0.0_f32)
        };
        sb[load_k3 * SCHUR64_STRIDE + load_r] = if g_c < m_off && g_k3 < k {
            w_values[w_off + g_c + g_k3 * m_off]
        } else {
            F::new(0.0_f32)
        };
        sync_cube();

        #[unroll]
        for kk in 0usize..SCHUR64_K {
            let off = kk * SCHUR64_STRIDE;
            let a0 = sa[off + tx];
            let a1 = sa[off + tx + 16];
            let a2 = sa[off + tx + 32];
            let a3 = sa[off + tx + 48];
            let b0 = sb[off + ty];
            let b1 = sb[off + ty + 16];
            let b2 = sb[off + ty + 32];
            let b3 = sb[off + ty + 48];
            c00 += a0 * b0;
            c10 += a1 * b0;
            c20 += a2 * b0;
            c30 += a3 * b0;
            c01 += a0 * b1;
            c11 += a1 * b1;
            c21 += a2 * b1;
            c31 += a3 * b1;
            c02 += a0 * b2;
            c12 += a1 * b2;
            c22 += a2 * b2;
            c32 += a3 * b2;
            c03 += a0 * b3;
            c13 += a1 * b3;
            c23 += a2 * b3;
            c33 += a3 * b3;
        }
        sync_cube();
        k0 += SCHUR64_K;
    }

    let zero = F::new(0.0_f32);
    let r0 = row_base + tx;
    let r1 = r0 + 16;
    let r2 = r0 + 32;
    let r3 = r0 + 48;
    let c0 = col_base + ty;
    let c1 = c0 + 16;
    let c2 = c0 + 32;
    let c3 = c0 + 48;

    if overwrite_u32 != 0u32 {
        if r0 < m_off && c0 <= r0 {
            cb[cb_off + r0 + c0 * m_off] = zero - c00;
        }
        if r1 < m_off && c0 <= r1 {
            cb[cb_off + r1 + c0 * m_off] = zero - c10;
        }
        if r2 < m_off && c0 <= r2 {
            cb[cb_off + r2 + c0 * m_off] = zero - c20;
        }
        if r3 < m_off && c0 <= r3 {
            cb[cb_off + r3 + c0 * m_off] = zero - c30;
        }
        if r0 < m_off && c1 <= r0 {
            cb[cb_off + r0 + c1 * m_off] = zero - c01;
        }
        if r1 < m_off && c1 <= r1 {
            cb[cb_off + r1 + c1 * m_off] = zero - c11;
        }
        if r2 < m_off && c1 <= r2 {
            cb[cb_off + r2 + c1 * m_off] = zero - c21;
        }
        if r3 < m_off && c1 <= r3 {
            cb[cb_off + r3 + c1 * m_off] = zero - c31;
        }
        if r0 < m_off && c2 <= r0 {
            cb[cb_off + r0 + c2 * m_off] = zero - c02;
        }
        if r1 < m_off && c2 <= r1 {
            cb[cb_off + r1 + c2 * m_off] = zero - c12;
        }
        if r2 < m_off && c2 <= r2 {
            cb[cb_off + r2 + c2 * m_off] = zero - c22;
        }
        if r3 < m_off && c2 <= r3 {
            cb[cb_off + r3 + c2 * m_off] = zero - c32;
        }
        if r0 < m_off && c3 <= r0 {
            cb[cb_off + r0 + c3 * m_off] = zero - c03;
        }
        if r1 < m_off && c3 <= r1 {
            cb[cb_off + r1 + c3 * m_off] = zero - c13;
        }
        if r2 < m_off && c3 <= r2 {
            cb[cb_off + r2 + c3 * m_off] = zero - c23;
        }
        if r3 < m_off && c3 <= r3 {
            cb[cb_off + r3 + c3 * m_off] = zero - c33;
        }
    } else {
        if r0 < m_off && c0 <= r0 {
            cb[cb_off + r0 + c0 * m_off] -= c00;
        }
        if r1 < m_off && c0 <= r1 {
            cb[cb_off + r1 + c0 * m_off] -= c10;
        }
        if r2 < m_off && c0 <= r2 {
            cb[cb_off + r2 + c0 * m_off] -= c20;
        }
        if r3 < m_off && c0 <= r3 {
            cb[cb_off + r3 + c0 * m_off] -= c30;
        }
        if r0 < m_off && c1 <= r0 {
            cb[cb_off + r0 + c1 * m_off] -= c01;
        }
        if r1 < m_off && c1 <= r1 {
            cb[cb_off + r1 + c1 * m_off] -= c11;
        }
        if r2 < m_off && c1 <= r2 {
            cb[cb_off + r2 + c1 * m_off] -= c21;
        }
        if r3 < m_off && c1 <= r3 {
            cb[cb_off + r3 + c1 * m_off] -= c31;
        }
        if r0 < m_off && c2 <= r0 {
            cb[cb_off + r0 + c2 * m_off] -= c02;
        }
        if r1 < m_off && c2 <= r1 {
            cb[cb_off + r1 + c2 * m_off] -= c12;
        }
        if r2 < m_off && c2 <= r2 {
            cb[cb_off + r2 + c2 * m_off] -= c22;
        }
        if r3 < m_off && c2 <= r3 {
            cb[cb_off + r3 + c2 * m_off] -= c32;
        }
        if r0 < m_off && c3 <= r0 {
            cb[cb_off + r0 + c3 * m_off] -= c03;
        }
        if r1 < m_off && c3 <= r1 {
            cb[cb_off + r1 + c3 * m_off] -= c13;
        }
        if r2 < m_off && c3 <= r2 {
            cb[cb_off + r2 + c3 * m_off] -= c23;
        }
        if r3 < m_off && c3 <= r3 {
            cb[cb_off + r3 + c3 * m_off] -= c33;
        }
    }
}

// ============================================================================
// Solve Kernels (Permute, Forward L, Diagonal D, Backward L^T, Unpermute)
// ============================================================================

#[cube(launch_unchecked)]
fn permute_vec_kernel<F: Float>(src: &[F], perm: &[u32], dst: &mut [F], n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        dst[i] = src[perm[i] as usize];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn unpermute_vec_kernel<F: Float>(src: &[F], inv_perm: &[u32], dst: &mut [F], n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        dst[i] = src[inv_perm[i] as usize];
        i += stride;
    }
}

/// Fused bottom-subtree forward solve (`L z = y_work`) across all levels `0..start_lvl` in one
/// launch (1 warp per subtree, 8 storage buffers, `~0.3 KB` SMEM).
///
/// Traverses each subtree in post-order: internal ancestor updates subtract directly from
/// CTA-private `y_work[g_row]` (zero atomics, L1-hot), while boundary rows going to ancestors at
/// levels `>= start_lvl` write to compact offsets in `fwd_work` for one subsequent gather launch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_ldlt_subtree_fwd_kernel<F: Float>(
    l_values: &[F],
    p_meta: &[u32],
    snode_rows: &[u32],
    y_work: &mut [F],
    z_buf: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    subtree_solve_tables: &[u32], // [ranges (2*num_subtrees) | nodes (3*num_nodes: s, internal_cnt, bnd_off)]
    num_subtrees: u32,
    nodes_base_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_subtrees as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let nodes_base = nodes_base_u32 as usize;
    let zero = F::new(0.0_f32);
    let mut s_z =
        Shared::<[F]>::new_slice(comptime!(if use_plane { 1usize } else { SMALL_SNODE_COLS }));

    let node_start = subtree_solve_tables[bidx * 2] as usize;
    let node_end = subtree_solve_tables[bidx * 2 + 1] as usize;

    let mut node_idx = node_start;
    while node_idx < node_end {
        let nb_raw = nodes_base + node_idx * 3;
        let nb = if nb_raw + 2 < subtree_solve_tables.len() {
            nb_raw
        } else {
            0usize
        };
        let s = subtree_solve_tables[nb] as usize;
        let internal_count = subtree_solve_tables[nb + 1] as usize;
        let bnd_off = subtree_solve_tables[nb + 2] as usize;

        let base_raw = s * 8;
        let base = if base_raw + 7 < snode_meta.len() {
            base_raw
        } else {
            0usize
        };
        let col_start = snode_meta[base] as usize;
        let k = snode_meta[base + 1] as usize;
        let nrows = snode_meta[base + 2] as usize;
        let val_off = snode_meta[base + 3] as usize;
        let row_off = snode_meta[base + 5] as usize;
        let m_off = nrows - k;

        if comptime!(use_plane) {
            let mut zi = if tid < k {
                let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
                y_work[col_start + orig]
            } else {
                zero
            };
            let mut c = 0usize;
            while c < k {
                let zc = plane_shuffle(zi, c as u32);
                if tid > c && tid < k {
                    zi -= l_values[val_off + tid + c * nrows] * zc;
                }
                c += 1;
            }
            if tid < k {
                z_buf[col_start + tid] = zi;
            }

            let mut r0 = 0usize;
            while r0 < m_off {
                let r = r0 + tid;
                let mut acc = zero;
                let mut col = 0usize;
                while col < k {
                    let zc = plane_shuffle(zi, col as u32);
                    if r < m_off {
                        acc += l_values[val_off + (k + r) + col * nrows] * zc;
                    }
                    col += 1;
                }
                if r < m_off {
                    if r < internal_count {
                        let g_row = snode_rows[row_off + k + r] as usize;
                        y_work[g_row] -= acc;
                    } else {
                        fwd_work[bnd_off + (r - internal_count)] = acc;
                    }
                }
                r0 += 32usize;
            }
        } else {
            if tid < k {
                let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
                s_z[tid] = y_work[col_start + orig];
            }
            sync_cube();

            let mut c = 0usize;
            while c < k {
                let c_safe = if c < SMALL_SNODE_COLS { c } else { 0usize };
                let zc = s_z[c_safe];
                if tid > c && tid < k {
                    s_z[tid] -= l_values[val_off + tid + c * nrows] * zc;
                }
                sync_cube();
                c += 1;
            }
            if tid < k {
                z_buf[col_start + tid] = s_z[tid];
            }

            let mut r = tid;
            while r < m_off {
                let mut acc = zero;
                let mut col = 0usize;
                while col < k {
                    acc += l_values[val_off + (k + r) + col * nrows] * s_z[col];
                    col += 1;
                }
                if r < internal_count {
                    let g_row = snode_rows[row_off + k + r] as usize;
                    y_work[g_row] -= acc;
                } else {
                    fwd_work[bnd_off + (r - internal_count)] = acc;
                }
                r += 32usize;
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        node_idx += 1;
    }
}

/// Fused bottom-subtree backward solve (`L^T x_perm = w_buf`, writing `x_perm` into `y_work`)
/// across all levels `0..start_lvl` in one launch with zero gather (1 warp per subtree,
/// 7 storage buffers, `<= 0.5 KB` SMEM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_ldlt_subtree_bwd_kernel<F: Float>(
    l_values: &[F],
    d_data: &[F],
    p_meta: &[u32],
    snode_rows: &[u32],
    src_buf: &[F],
    y_work: &mut [F],
    snode_meta: &[u32],
    subtree_solve_tables: &[u32], // [ranges (2*num_subtrees) | nodes (3*num_nodes)]
    num_subtrees: u32,
    nodes_base_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] fuse_diag: bool,
    #[comptime] need_storage_sync: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_subtrees as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let nodes_base = nodes_base_u32 as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let mut s_x = Shared::<[F]>::new_slice(comptime!(if use_plane {
        128usize
    } else {
        SMALL_SNODE_COLS
    }));
    let mut s_w =
        Shared::<[F]>::new_slice(comptime!(if use_plane { 1usize } else { SMALL_SNODE_COLS }));

    let node_start = subtree_solve_tables[bidx * 2] as usize;
    let node_end = subtree_solve_tables[bidx * 2 + 1] as usize;
    let count = node_end - node_start;

    let mut step = 0usize;
    while step < count {
        let node_idx = if step < count {
            node_end - 1 - step
        } else {
            node_start
        };
        let nb_raw = nodes_base + node_idx * 3;
        let nb = if nb_raw < subtree_solve_tables.len() {
            nb_raw
        } else {
            0usize
        };
        let s = subtree_solve_tables[nb] as usize;
        let base_raw = s * 8;
        let base = if base_raw + 7 < snode_meta.len() {
            base_raw
        } else {
            0usize
        };
        let col_start = snode_meta[base] as usize;
        let k = snode_meta[base + 1] as usize;
        let nrows = snode_meta[base + 2] as usize;
        let val_off = snode_meta[base + 3] as usize;
        let row_off = snode_meta[base + 5] as usize;
        let m_off = nrows - k;

        let mut acc = zero;
        if tid < k {
            let gi = col_start + tid;
            if comptime!(fuse_diag) {
                let dt = p_meta[gi * 2];
                if dt == 1u32 {
                    acc = src_buf[gi] / d_data[gi * 2];
                } else if dt == 2u32 {
                    let a = d_data[gi * 2];
                    let b = d_data[gi * 2 + 1];
                    let c_val = d_data[(gi + 1) * 2];
                    let inv_det = one / (a * c_val - b * b);
                    acc = (c_val * src_buf[gi] - b * src_buf[gi + 1]) * inv_det;
                } else if dt == 3u32 {
                    let a = d_data[(gi - 1) * 2];
                    let b = d_data[(gi - 1) * 2 + 1];
                    let c_val = d_data[gi * 2];
                    let inv_det = one / (a * c_val - b * b);
                    acc = (a * src_buf[gi] - b * src_buf[gi - 1]) * inv_det;
                }
            } else {
                acc = src_buf[gi];
            }
        }

        if comptime!(use_plane) {
            // 1. Coalesced 4-column L_21^T * y_work GEMV (128-row SMEM chunks, stride-1 reads).
            let mut i0 = 0usize;
            while i0 < m_off {
                let rem = m_off - i0;
                let mut chunk = rem;
                if chunk > 128usize {
                    chunk = 128usize;
                }
                let mut g = tid;
                while g < chunk {
                    let g_row = snode_rows[row_off + k + i0 + g] as usize;
                    s_x[g] = y_work[g_row];
                    g += 32usize;
                }
                sync_cube();

                let mut col = 0usize;
                while col + 4usize <= k {
                    let b0 = val_off + k + i0 + col * nrows;
                    let b1 = b0 + nrows;
                    let b2 = b1 + nrows;
                    let b3 = b2 + nrows;
                    let mut p0 = zero;
                    let mut p1 = zero;
                    let mut p2 = zero;
                    let mut p3 = zero;
                    let mut i = tid;
                    while i < chunk {
                        let xv = s_x[i];
                        p0 += l_values[b0 + i] * xv;
                        p1 += l_values[b1 + i] * xv;
                        p2 += l_values[b2 + i] * xv;
                        p3 += l_values[b3 + i] * xv;
                        i += 32usize;
                    }
                    let d0 = plane_sum(p0);
                    let d1 = plane_sum(p1);
                    let d2 = plane_sum(p2);
                    let d3 = plane_sum(p3);
                    if tid == col {
                        acc -= d0;
                    }
                    if tid == col + 1usize {
                        acc -= d1;
                    }
                    if tid == col + 2usize {
                        acc -= d2;
                    }
                    if tid == col + 3usize {
                        acc -= d3;
                    }
                    col += 4usize;
                }
                while col < k {
                    let b0 = val_off + k + i0 + col * nrows;
                    let mut p0 = zero;
                    let mut i = tid;
                    while i < chunk {
                        p0 += l_values[b0 + i] * s_x[i];
                        i += 32usize;
                    }
                    let d0 = plane_sum(p0);
                    if tid == col {
                        acc -= d0;
                    }
                    col += 1usize;
                }
                sync_cube();
                i0 += 128usize;
            }

            // 2. Coalesced column-dot unit-upper back-substitution L_11^T * v = w.
            if k > 1usize {
                let mut bstep = 1usize;
                while bstep < k {
                    let c = k - 1usize - bstep;
                    let term = if tid > c && tid < k {
                        l_values[val_off + c * nrows + tid] * acc
                    } else {
                        zero
                    };
                    let dot = plane_sum(term);
                    if tid == c {
                        acc -= dot;
                    }
                    bstep += 1usize;
                }
            }
            if tid < k {
                let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
                y_work[col_start + orig] = acc;
            }
        } else {
            let mut r0 = 0usize;
            while r0 < m_off {
                let rr = r0 + tid;
                if rr < m_off {
                    let g_row = snode_rows[row_off + k + rr] as usize;
                    s_x[tid] = y_work[g_row];
                }
                sync_cube();
                if tid < k {
                    let mut r_end = m_off - r0;
                    if r_end > 32usize {
                        r_end = 32usize;
                    }
                    let col_off = val_off + (k + r0) + tid * nrows;
                    let mut dr = 0usize;
                    while dr < r_end {
                        acc -= l_values[col_off + dr] * s_x[dr];
                        dr += 1;
                    }
                }
                sync_cube();
                r0 += 32usize;
            }

            if tid < k {
                s_w[tid] = acc;
            }
            sync_cube();
            let mut bstep = 0usize;
            while bstep < k {
                let c_raw = k - 1 - bstep;
                let c = if bstep < k && c_raw < SMALL_SNODE_COLS {
                    c_raw
                } else {
                    0usize
                };
                let vc = s_w[c];
                if tid < c {
                    s_w[tid] -= l_values[val_off + c + tid * nrows] * vc;
                }
                sync_cube();
                bstep += 1;
            }
            if tid < k {
                let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
                y_work[col_start + orig] = s_w[tid];
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        step += 1;
    }
}

/// Forward solve for small supernodes (`k <= 32`, 1 CTA of 32 threads per supernode) with `z_1`
/// kept in registers (`use_plane`) / shared memory during the triangular solve and off-diagonal GEMV,
/// plus optional in-kernel pull-gather of descendant `fwd_work` updates.
///
/// Uses 8 storage buffers (`<= 8` WebGPU limit).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ldlt_fwd_snode_small_kernel<F: Float>(
    l_values: &[F],
    p_meta: &[u32],
    y_work: &[F],
    z_buf: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    fwd_pull_tables: &[u32],
    level_snodes: &[u32],
    num_snodes: u32,
    pull_src_base_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] use_pull_gather: bool,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let s = level_snodes[idx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let fwd_off = snode_meta[base + 7] as usize;
    let m_off = nrows - k;
    let pull_src_base = pull_src_base_u32 as usize;

    let tid = UNIT_POS_X as usize;
    let mut s_z = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);

    if comptime!(use_plane) {
        let mut zi = if tid < k {
            let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
            let g_row = col_start + orig;
            let mut v = y_work[g_row];
            if comptime!(use_pull_gather) {
                let ps = fwd_pull_tables[g_row] as usize;
                let pe = fwd_pull_tables[g_row + 1] as usize;
                let mut pp = ps;
                while pp < pe {
                    let src_i = fwd_pull_tables[pull_src_base + pp] as usize;
                    v -= fwd_work[src_i];
                    pp += 1;
                }
            }
            v
        } else {
            F::new(0.0_f32)
        };
        let mut c = 0usize;
        while c < k {
            let zc = plane_shuffle(zi, c as u32);
            if tid > c && tid < k {
                zi -= l_values[val_off + tid + c * nrows] * zc;
            }
            c += 1;
        }
        if tid < k {
            s_z[tid] = zi;
            z_buf[col_start + tid] = zi;
        }
        sync_cube();
    } else {
        if tid < k {
            let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
            let g_row = col_start + orig;
            let mut v = y_work[g_row];
            if comptime!(use_pull_gather) {
                let ps = fwd_pull_tables[g_row] as usize;
                let pe = fwd_pull_tables[g_row + 1] as usize;
                let mut pp = ps;
                while pp < pe {
                    let src_i = fwd_pull_tables[pull_src_base + pp] as usize;
                    v -= fwd_work[src_i];
                    pp += 1;
                }
            }
            s_z[tid] = v;
        }
        sync_cube();

        let mut c = 0usize;
        while c < k {
            let c_safe = if c < SMALL_SNODE_COLS { c } else { 0usize };
            let zc = s_z[c_safe];
            if tid > c && tid < k {
                s_z[tid] -= l_values[val_off + tid + c * nrows] * zc;
            }
            sync_cube();
            c += 1;
        }

        if tid < k {
            z_buf[col_start + tid] = s_z[tid];
        }
    }

    let mut r = tid;
    while r < m_off {
        let mut acc = F::new(0.0_f32);
        let mut col = 0usize;
        while col < k {
            acc += l_values[val_off + (k + r) + col * nrows] * s_z[col];
            col += 1;
        }
        fwd_work[fwd_off + r] = acc;
        r += 32;
    }
}

#[cube(launch_unchecked)]
fn ldlt_permute_sub_kernel<F: Float>(
    y_work: &[F],
    p_meta: &[u32],
    z_buf: &mut [F],
    col_start_u32: u32,
    k_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let col_start = col_start_u32 as usize;
    let k = k_u32 as usize;
    while i < k {
        let orig = p_meta[(col_start + i) * 2 + 1] as usize;
        z_buf[col_start + i] = y_work[col_start + orig];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn ldlt_unpermute_sub_kernel<F: Float>(
    w_buf: &[F],
    p_meta: &[u32],
    x_perm: &mut [F],
    col_start_u32: u32,
    k_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let col_start = col_start_u32 as usize;
    let k = k_u32 as usize;
    while i < k {
        let orig = p_meta[(col_start + i) * 2 + 1] as usize;
        x_perm[col_start + orig] = w_buf[col_start + i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn ldlt_fwd_gather_sub_kernel<F: Float>(
    fwd_work: &[F],
    target_rows: &[u32],
    row_ptr: &[u32],
    src_indices: &[u32],
    y_work: &mut [F],
    num_targets: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = num_targets as usize;
    while i < limit {
        let row = target_rows[i] as usize;
        let s = row_ptr[i] as usize;
        let e = row_ptr[i + 1] as usize;
        let mut sum = F::new(0.0_f32);
        let mut p = s;
        while p < e {
            sum += fwd_work[src_indices[p] as usize];
            p += 1;
        }
        y_work[row] -= sum;
        i += stride;
    }
}

/// Block-diagonal solve `D * w = z` in one parallel launch over all `n` entries.
#[cube(launch_unchecked)]
fn ldlt_diag_solve_kernel<F: Float>(
    d_data: &[F],
    p_meta: &[u32],
    z_buf: &[F],
    w_buf: &mut [F],
    n: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        let dt = p_meta[i * 2];
        if dt == 1u32 {
            w_buf[i] = z_buf[i] / d_data[i * 2];
        } else if dt == 2u32 {
            let a = d_data[i * 2];
            let b = d_data[i * 2 + 1];
            let c_val = d_data[(i + 1) * 2];
            let inv_det = F::new(1.0_f32) / (a * c_val - b * b);
            let z0 = z_buf[i];
            let z1 = z_buf[i + 1];
            w_buf[i] = (c_val * z0 - b * z1) * inv_det;
            w_buf[i + 1] = (a * z1 - b * z0) * inv_det;
        } else if dt == 0u32 {
            w_buf[i] = F::new(0.0_f32);
        }
        // dt == 3u32 is written by its partner i - 1 (dt == 2u32).
        i += stride;
    }
}

/// Backward solve for small supernodes (`k <= 32`, 1 CTA of 32 threads per supernode) with `w_1`
/// kept in registers (`use_plane`) / shared memory, optional fused `D^{-1}` block solve, and
/// ancestor `x` tiled cooperatively in chunks of 32.
///
/// Uses 8 storage buffers (`<= 8` WebGPU limit).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ldlt_bwd_snode_small_kernel<F: Float>(
    l_values: &[F],
    d_data: &[F],
    p_meta: &[u32],
    snode_rows: &[u32],
    src_buf: &[F],
    x_perm: &mut [F],
    snode_meta: &[u32],
    level_snodes: &[u32],
    num_snodes: u32,
    #[comptime] use_plane: bool,
    #[comptime] fuse_diag: bool,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let s = level_snodes[idx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let row_off = snode_meta[base + 5] as usize;
    let m_off = nrows - k;

    let tid = UNIT_POS_X as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let mut s_x = Shared::<[F]>::new_slice(comptime!(if use_plane {
        128usize
    } else {
        SMALL_SNODE_COLS
    }));

    let mut acc = zero;
    if tid < k {
        let gi = col_start + tid;
        if comptime!(fuse_diag) {
            let dt = p_meta[gi * 2];
            if dt == 1u32 {
                acc = src_buf[gi] / d_data[gi * 2];
            } else if dt == 2u32 {
                let a = d_data[gi * 2];
                let b = d_data[gi * 2 + 1];
                let c_val = d_data[(gi + 1) * 2];
                let inv_det = one / (a * c_val - b * b);
                acc = (c_val * src_buf[gi] - b * src_buf[gi + 1]) * inv_det;
            } else if dt == 3u32 {
                let a = d_data[(gi - 1) * 2];
                let b = d_data[(gi - 1) * 2 + 1];
                let c_val = d_data[gi * 2];
                let inv_det = one / (a * c_val - b * b);
                acc = (a * src_buf[gi] - b * src_buf[gi - 1]) * inv_det;
            }
        } else {
            acc = src_buf[gi];
        }
    }

    if comptime!(use_plane) {
        // 1. Coalesced 4-column L_21^T * x_perm GEMV (128-row SMEM chunks, stride-1 reads).
        let mut i0 = 0usize;
        while i0 < m_off {
            let rem = m_off - i0;
            let mut chunk = rem;
            if chunk > 128usize {
                chunk = 128usize;
            }
            let mut g = tid;
            while g < chunk {
                let g_row = snode_rows[row_off + k + i0 + g] as usize;
                s_x[g] = x_perm[g_row];
                g += 32usize;
            }
            sync_cube();

            let mut col = 0usize;
            while col + 4usize <= k {
                let b0 = val_off + k + i0 + col * nrows;
                let b1 = b0 + nrows;
                let b2 = b1 + nrows;
                let b3 = b2 + nrows;
                let mut p0 = zero;
                let mut p1 = zero;
                let mut p2 = zero;
                let mut p3 = zero;
                let mut i = tid;
                while i < chunk {
                    let xv = s_x[i];
                    p0 += l_values[b0 + i] * xv;
                    p1 += l_values[b1 + i] * xv;
                    p2 += l_values[b2 + i] * xv;
                    p3 += l_values[b3 + i] * xv;
                    i += 32usize;
                }
                let d0 = plane_sum(p0);
                let d1 = plane_sum(p1);
                let d2 = plane_sum(p2);
                let d3 = plane_sum(p3);
                if tid == col {
                    acc -= d0;
                }
                if tid == col + 1usize {
                    acc -= d1;
                }
                if tid == col + 2usize {
                    acc -= d2;
                }
                if tid == col + 3usize {
                    acc -= d3;
                }
                col += 4usize;
            }
            while col < k {
                let b0 = val_off + k + i0 + col * nrows;
                let mut p0 = zero;
                let mut i = tid;
                while i < chunk {
                    p0 += l_values[b0 + i] * s_x[i];
                    i += 32usize;
                }
                let d0 = plane_sum(p0);
                if tid == col {
                    acc -= d0;
                }
                col += 1usize;
            }
            sync_cube();
            i0 += 128usize;
        }

        // 2. Coalesced column-dot unit-upper back-substitution L_11^T * v = w.
        if k > 1usize {
            let mut bstep = 1usize;
            while bstep < k {
                let c = k - 1usize - bstep;
                let term = if tid > c && tid < k {
                    l_values[val_off + c * nrows + tid] * acc
                } else {
                    zero
                };
                let dot = plane_sum(term);
                if tid == c {
                    acc -= dot;
                }
                bstep += 1usize;
            }
        }
        if tid < k {
            let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
            x_perm[col_start + orig] = acc;
        }
    } else {
        // Cooperative tiled gather of ancestor x_perm into s_x in chunks of 32.
        let mut r0 = 0usize;
        while r0 < m_off {
            let rr = r0 + tid;
            if rr < m_off {
                let g_row = snode_rows[row_off + k + rr] as usize;
                s_x[tid] = x_perm[g_row];
            }
            sync_cube();
            if tid < k {
                let mut r_end = m_off - r0;
                if r_end > 32 {
                    r_end = 32;
                }
                let col_off = val_off + (k + r0) + tid * nrows;
                let mut dr = 0usize;
                while dr < r_end {
                    acc -= l_values[col_off + dr] * s_x[dr];
                    dr += 1;
                }
            }
            sync_cube();
            r0 += 32;
        }

        let mut s_w = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);
        if tid < k {
            s_w[tid] = acc;
        }
        sync_cube();

        // Unit-upper back-substitution L_s^T v_1 = w_1 in SMEM.
        let mut bstep = 0usize;
        while bstep < k {
            let c_raw = k - 1 - bstep;
            let c = if bstep < k && c_raw < SMALL_SNODE_COLS {
                c_raw
            } else {
                0usize
            };
            let vc = s_w[c];
            if tid < c {
                s_w[tid] -= l_values[val_off + c + tid * nrows] * vc;
            }
            sync_cube();
            bstep += 1;
        }

        if tid < k {
            let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
            x_perm[col_start + orig] = s_w[tid];
        }
    }
}

/// Level-batched forward unit-lower solve for medium supernodes (`k <= 512`) with optional
/// fused descendant pull-gather (`use_pull_gather`) and fused off-diagonal GEMV when
/// `0 < m_off <= SOLVE_MED_FUSE_MAX_MOFF` (256).
///
/// Uses 8 storage buffers (`<= 8` WebGPU limit) and `<= 12.5 KB` SMEM in `f64` (`<= 6.3 KB` in `f32`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn batched_ldlt_fwd_trsv_kernel<F: Float>(
    l_values: &[F],
    p_meta: &[u32],
    y_work: &[F],
    z_buf: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    fwd_pull_tables: &[u32], // [ptr (n+1) | src]
    snode_ids: &[u32],
    num_snodes: u32,
    pull_src_base_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] use_pull_gather: bool,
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
    let m_off = nrows - ncols;
    let pull_src_base = pull_src_base_u32 as usize;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;

    let mut sx = Shared::<[F]>::new_slice(SOLVE_TRSV_MAX_COLS);
    let mut sa = Shared::<[F]>::new_slice(SOLVE_TRSV_PANEL * SOLVE_TRSV_SMEM_STRIDE);

    let mut idx = tid;
    while idx < ncols {
        let orig = p_meta[(col_start + idx) * 2 + 1] as usize;
        let row = col_start + orig;
        let mut val = y_work[row];
        if comptime!(use_pull_gather) {
            let ps = fwd_pull_tables[row] as usize;
            let pe = fwd_pull_tables[row + 1] as usize;
            let mut pp = ps;
            while pp < pe {
                val -= fwd_work[fwd_pull_tables[pull_src_base + pp] as usize];
                pp += 1;
            }
        }
        sx[idx] = val;
        idx += 256;
    }
    sync_cube();

    let mut c0 = 0usize;
    while c0 < ncols {
        let rem = ncols - c0;
        let mut jb = rem;
        if jb > SOLVE_TRSV_PANEL {
            jb = SOLVE_TRSV_PANEL;
        }

        if lane < jb {
            let mut c = warp;
            while c < jb {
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
                let mut k = 0usize;
                while k < jb {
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
                let xk = sx[c0 + k];
                if tid > k && tid < jb {
                    sx[c0 + tid] -= sa[k * SOLVE_TRSV_SMEM_STRIDE + tid] * xk;
                }
                sync_cube();
                k += 1;
            }
        }

        let mut r = c0 + jb + tid;
        while r < ncols {
            let mut acc = sx[r];
            let col_base = val_off + r + c0 * nrows;
            if jb == SOLVE_TRSV_PANEL {
                #[unroll]
                for k in 0usize..SOLVE_TRSV_PANEL {
                    acc -= l_values[col_base + k * nrows] * sx[c0 + k];
                }
            } else {
                let mut k = 0usize;
                while k < jb {
                    acc -= l_values[col_base + k * nrows] * sx[c0 + k];
                    k += 1;
                }
            }
            sx[r] = acc;
            r += 256;
        }
        sync_cube();

        c0 += jb;
    }

    let mut out = tid;
    while out < ncols {
        z_buf[col_start + out] = sx[out];
        out += 256;
    }
    if m_off > 0usize && m_off <= SOLVE_MED_FUSE_MAX_MOFF && tid < m_off {
        let fwd_off = snode_meta[base + 7] as usize;
        let l_base = val_off + ncols + tid;
        let mut acc = F::new(0.0_f32);
        let mut kk = 0usize;
        while kk + 4usize <= ncols {
            acc += l_values[l_base + kk * nrows] * sx[kk];
            acc += l_values[l_base + (kk + 1) * nrows] * sx[kk + 1];
            acc += l_values[l_base + (kk + 2) * nrows] * sx[kk + 2];
            acc += l_values[l_base + (kk + 3) * nrows] * sx[kk + 3];
            kk += 4usize;
        }
        while kk < ncols {
            acc += l_values[l_base + kk * nrows] * sx[kk];
            kk += 1;
        }
        fwd_work[fwd_off + tid] = acc;
    }
}

/// Level-batched backward unit-upper solve for medium supernodes (`k <= 512`) with optional
/// fused `D^{-1}` block-diagonal solve (`fuse_diag`) and fused ancestor gather + GEMV^T when
/// `0 < m_off <= SOLVE_MED_FUSE_MAX_MOFF` (256).
///
/// Uses 8 storage buffers (`<= 8` WebGPU limit) and `<= 14.5 KB` SMEM in `f64` (`<= 7.3 KB` in `f32`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn batched_ldlt_bwd_trsv_kernel<F: Float>(
    l_values: &[F],
    d_data: &[F],
    p_meta: &[u32],
    src: &[F],
    x_perm: &mut [F],
    snode_meta: &[u32],
    snode_rows: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    #[comptime] use_plane: bool,
    #[comptime] fuse_diag: bool,
    #[comptime] sred_len: usize,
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
    let m_off = nrows - ncols;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut sx = Shared::<[F]>::new_slice(SOLVE_TRSV_MAX_COLS);
    let mut sa = Shared::<[F]>::new_slice(SOLVE_TRSV_PANEL * SOLVE_TRSV_SMEM_STRIDE);
    let mut sred = Shared::<[F]>::new_slice(sred_len);

    let mut idx = tid;
    while idx < ncols {
        let gi = col_start + idx;
        let mut val = zero;
        if comptime!(fuse_diag) {
            let dt = p_meta[gi * 2];
            if dt == 1u32 {
                val = src[gi] / d_data[gi * 2];
            } else if dt == 2u32 {
                let a = d_data[gi * 2];
                let b = d_data[gi * 2 + 1];
                let c_val = d_data[(gi + 1) * 2];
                let inv_det = one / (a * c_val - b * b);
                val = (c_val * src[gi] - b * src[gi + 1]) * inv_det;
            } else if dt == 3u32 {
                let a = d_data[(gi - 1) * 2];
                let b = d_data[(gi - 1) * 2 + 1];
                let c_val = d_data[gi * 2];
                let inv_det = one / (a * c_val - b * b);
                val = (a * src[gi] - b * src[gi - 1]) * inv_det;
            }
        } else {
            val = src[gi];
        }
        sx[idx] = val;
        idx += 256;
    }
    sync_cube();

    if m_off > 0usize && m_off <= SOLVE_MED_FUSE_MAX_MOFF {
        let row_off = snode_meta[base + 5] as usize;
        if tid < m_off {
            let g_row = snode_rows[row_off + ncols + tid] as usize;
            sa[tid] = x_perm[g_row];
        }
        sync_cube();

        let mut c0 = 0usize;
        while c0 < ncols {
            let col0 = c0 + warp * 2;
            let col1 = col0 + 1;
            let mut acc0 = zero;
            let mut acc1 = zero;
            if col1 < ncols {
                let col0_base = val_off + ncols + col0 * nrows;
                let col1_base = val_off + ncols + col1 * nrows;
                let mut r = lane;
                while r < m_off {
                    let xv = sa[r];
                    acc0 += l_values[col0_base + r] * xv;
                    acc1 += l_values[col1_base + r] * xv;
                    r += 32usize;
                }
            } else if col0 < ncols {
                let col0_base = val_off + ncols + col0 * nrows;
                let mut r = lane;
                while r < m_off {
                    acc0 += l_values[col0_base + r] * sa[r];
                    r += 32usize;
                }
            }
            if comptime!(use_plane) {
                let sum0 = plane_sum(acc0);
                let sum1 = plane_sum(acc1);
                if lane == 0usize && col0 < ncols {
                    sx[col0] -= sum0;
                }
                if lane == 0usize && col1 < ncols {
                    sx[col1] -= sum1;
                }
            } else {
                let wbase = warp * 32usize;
                sred[wbase + lane] = acc0;
                sync_cube();
                if lane < 16usize {
                    sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 16];
                }
                sync_cube();
                if lane < 8usize {
                    sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 8];
                }
                sync_cube();
                if lane < 4usize {
                    sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 4];
                }
                sync_cube();
                if lane < 2usize {
                    sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 2];
                }
                sync_cube();
                if lane == 0usize && col0 < ncols {
                    sx[col0] -= sred[wbase] + sred[wbase + 1];
                }
                sync_cube();

                sred[wbase + lane] = acc1;
                sync_cube();
                if lane < 16usize {
                    sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 16];
                }
                sync_cube();
                if lane < 8usize {
                    sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 8];
                }
                sync_cube();
                if lane < 4usize {
                    sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 4];
                }
                sync_cube();
                if lane < 2usize {
                    sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 2];
                }
                sync_cube();
                if lane == 0usize && col1 < ncols {
                    sx[col1] -= sred[wbase] + sred[wbase + 1];
                }
                sync_cube();
            }
            c0 += 16usize;
        }
        sync_cube();
    }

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

        let tail_start = c0 + jb;
        if tail_start < ncols {
            let mut step = 0usize;
            while step < 4 {
                let k = warp + step * 8;
                let mut acc = zero;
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
                if comptime!(use_plane) {
                    let dot = plane_sum(acc);
                    if k < jb && lane == 0 {
                        sx[c0 + k] -= dot;
                    }
                } else {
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
                }
                step += 1;
            }
            sync_cube();
        }

        if lane < jb {
            let mut r = warp;
            while r < jb {
                sa[lane * SOLVE_TRSV_SMEM_STRIDE + r] =
                    l_values[val_off + (c0 + lane) + (c0 + r) * nrows];
                r += 8;
            }
        }
        sync_cube();

        if comptime!(use_plane) {
            if warp == 0 {
                let mut xi = if lane < jb { sx[c0 + lane] } else { zero };
                let mut step = 0usize;
                while step < jb {
                    let k = if step < jb { jb - 1 - step } else { 0usize };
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

    let mut out = tid;
    while out < ncols {
        let orig = p_meta[(col_start + out) * 2 + 1] as usize;
        x_perm[col_start + orig] = sx[out];
        out += 256;
    }
}

/// Fused root-level `L_11^{-1} -> D_s^{-1} -> L_11^{-T}` solve for top-level supernodes
/// (`m_off == 0`, `ncols <= 512`), eliminating separate forward, diagonal, and backward launches
/// as well as all intermediate `z_buf` / `w_buf` global memory traffic.
///
/// Uses 8 storage buffers (`<= 8` WebGPU limit) and `<= 14.5 KB` SMEM in `f64` (`<= 7.3 KB` in `f32`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn batched_ldlt_root_fwd_bwd_kernel<F: Float>(
    l_values: &[F],
    d_data: &[F],
    p_meta: &[u32],
    y_work: &mut [F],
    fwd_work: &[F],
    snode_meta: &[u32],
    fwd_pull_tables: &[u32], // [ptr (n+1) | src]
    snode_ids: &[u32],
    num_snodes: u32,
    pull_src_base_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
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
    let pull_src_base = pull_src_base_u32 as usize;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut sx = Shared::<[F]>::new_slice(SOLVE_TRSV_MAX_COLS);
    let mut sa = Shared::<[F]>::new_slice(SOLVE_TRSV_PANEL * SOLVE_TRSV_SMEM_STRIDE);
    let mut sred = Shared::<[F]>::new_slice(sred_len);

    // 1. Pull-gather descendant contributions + local_perm load into sx.
    let mut idx = tid;
    while idx < ncols {
        let orig = p_meta[(col_start + idx) * 2 + 1] as usize;
        let row = col_start + orig;
        let mut val = y_work[row];
        let ps = fwd_pull_tables[row] as usize;
        let pe = fwd_pull_tables[row + 1] as usize;
        let mut pp = ps;
        while pp < pe {
            val -= fwd_work[fwd_pull_tables[pull_src_base + pp] as usize];
            pp += 1;
        }
        sx[idx] = val;
        idx += 256;
    }
    sync_cube();

    // 2. Forward unit-lower solve L_11 * z = P_s * y in SMEM.
    let mut c0 = 0usize;
    while c0 < ncols {
        let rem = ncols - c0;
        let mut jb = rem;
        if jb > SOLVE_TRSV_PANEL {
            jb = SOLVE_TRSV_PANEL;
        }

        if lane < jb {
            let mut c = warp;
            while c < jb {
                sa[c * SOLVE_TRSV_SMEM_STRIDE + lane] =
                    l_values[val_off + (c0 + lane) + (c0 + c) * nrows];
                c += 8;
            }
        }
        sync_cube();

        if comptime!(use_plane) {
            if warp == 0 {
                let mut xi = if lane < jb { sx[c0 + lane] } else { zero };
                let mut k = 0usize;
                while k < jb {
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
                let xk = sx[c0 + k];
                if tid > k && tid < jb {
                    sx[c0 + tid] -= sa[k * SOLVE_TRSV_SMEM_STRIDE + tid] * xk;
                }
                sync_cube();
                k += 1;
            }
        }

        let mut r = c0 + jb + tid;
        while r < ncols {
            let mut acc = sx[r];
            let col_base = val_off + r + c0 * nrows;
            if jb == SOLVE_TRSV_PANEL {
                #[unroll]
                for k in 0usize..SOLVE_TRSV_PANEL {
                    acc -= l_values[col_base + k * nrows] * sx[c0 + k];
                }
            } else {
                let mut k = 0usize;
                while k < jb {
                    acc -= l_values[col_base + k * nrows] * sx[c0 + k];
                    k += 1;
                }
            }
            sx[r] = acc;
            r += 256;
        }
        sync_cube();

        c0 += jb;
    }

    // 3. In-place block-diagonal solve D_s * w = z using `sa` (1056 >= 512 elems) as temp buffer.
    let mut d_idx = tid;
    while d_idx < ncols {
        let gi = col_start + d_idx;
        let dt = p_meta[gi * 2];
        let mut val = zero;
        if dt == 1u32 {
            val = sx[d_idx] / d_data[gi * 2];
        } else if dt == 2u32 {
            let a = d_data[gi * 2];
            let b = d_data[gi * 2 + 1];
            let c_val = d_data[(gi + 1) * 2];
            let inv_det = one / (a * c_val - b * b);
            val = (c_val * sx[d_idx] - b * sx[d_idx + 1]) * inv_det;
        } else if dt == 3u32 {
            let a = d_data[(gi - 1) * 2];
            let b = d_data[(gi - 1) * 2 + 1];
            let c_val = d_data[gi * 2];
            let inv_det = one / (a * c_val - b * b);
            val = (a * sx[d_idx] - b * sx[d_idx - 1]) * inv_det;
        }
        sa[d_idx] = val;
        d_idx += 256;
    }
    sync_cube();
    let mut d_idx2 = tid;
    while d_idx2 < ncols {
        sx[d_idx2] = sa[d_idx2];
        d_idx2 += 256;
    }
    sync_cube();

    // 4. Backward unit-upper solve L_11^T * v = w in SMEM.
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

        let tail_start = c0 + jb;
        if tail_start < ncols {
            let mut step = 0usize;
            while step < 4 {
                let k = warp + step * 8;
                let mut acc = zero;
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
                if comptime!(use_plane) {
                    let dot = plane_sum(acc);
                    if k < jb && lane == 0 {
                        sx[c0 + k] -= dot;
                    }
                } else {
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
                }
                step += 1;
            }
            sync_cube();
        }

        if lane < jb {
            let mut r = warp;
            while r < jb {
                sa[lane * SOLVE_TRSV_SMEM_STRIDE + r] =
                    l_values[val_off + (c0 + lane) + (c0 + r) * nrows];
                r += 8;
            }
        }
        sync_cube();

        if comptime!(use_plane) {
            if warp == 0 {
                let mut xi = if lane < jb { sx[c0 + lane] } else { zero };
                let mut step = 0usize;
                while step < jb {
                    let k = if step < jb { jb - 1 - step } else { 0usize };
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

    // 5. local_perm^T scatter directly back into y_work.
    let mut out = tid;
    while out < ncols {
        let orig = p_meta[(col_start + out) * 2 + 1] as usize;
        y_work[col_start + orig] = sx[out];
        out += 256;
    }
}

/// Fused multi-level apex solve (`apex_start .. num_levels`) executing the entire upper forward
/// sweep, root `L_11^{-1} -> D_s^{-1} -> L_11^{-T}` solve, and upper backward sweep inside a
/// single 256-thread (8-warp) CTA launch.
///
/// Small supernodes (`k <= 32`) are processed 8-at-a-time across the 8 warps using warp-shuffle
/// triangular solves and ancestor gathers (zero SMEM, zero intra-level barriers); medium and root
/// supernodes (`k <= 512`, `m_off <= 256`) run cooperatively across all 256 threads in `sx`/`sa`.
/// `y_work` is updated in-place (holding RHS on entry, intermediate `z_s` during the apex forward
/// sweep, and final unpermuted `x_perm` after the apex backward sweep).
///
/// Uses 8 storage buffers (`<= 8` WebGPU limit) and `12.5 KB` SMEM in `f64` (`6.3 KB` in `f32`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn batched_ldlt_apex_fwd_bwd_kernel<F: Float>(
    l_values: &[F],
    d_data: &[F],
    p_meta: &[u32],
    y_work: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    snode_rows: &[u32],
    apex_tables: &[u32], // [level_meta (3*L) | node_meta (2*N) | pull_ptrs | pull_srcs]
    num_apex_levels_u32: u32,
    node_meta_base_u32: u32,
    pull_ptr_base_u32: u32,
    pull_src_base_u32: u32,
    #[comptime] need_storage_sync: bool,
) {
    let num_levels = num_apex_levels_u32 as usize;
    let node_meta_base = node_meta_base_u32 as usize;
    let pull_ptr_base = pull_ptr_base_u32 as usize;
    let pull_src_base = pull_src_base_u32 as usize;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut sx = Shared::<[F]>::new_slice(SOLVE_TRSV_MAX_COLS);
    let mut sa = Shared::<[F]>::new_slice(SOLVE_TRSV_PANEL * SOLVE_TRSV_SMEM_STRIDE);

    // 1. Forward sweep across non-root apex levels (0 .. num_levels - 1).
    let mut lvl = 0usize;
    while lvl + 1usize < num_levels {
        let small_start = apex_tables[lvl * 3] as usize;
        let small_end = apex_tables[lvl * 3 + 1] as usize;
        let med_end = apex_tables[lvl * 3 + 2] as usize;

        // 1a. Small/medium supernodes (k <= 64): 8 warps process up to 8 independent supernodes
        //     in parallel using register + plane_shuffle only (zero intra-level sync_cube).
        let mut ni = small_start + warp;
        while ni < small_end {
            let s = apex_tables[node_meta_base + ni * 2] as usize;
            let ptr_off = apex_tables[node_meta_base + ni * 2 + 1] as usize;
            let base = s * 8;
            let col_start = snode_meta[base] as usize;
            let k = snode_meta[base + 1] as usize;
            let nrows = snode_meta[base + 2] as usize;
            let val_off = snode_meta[base + 3] as usize;
            let fwd_off = snode_meta[base + 7] as usize;
            let m_off = nrows - k;

            let k0 = if k <= 32usize { k } else { 32usize };
            let k1 = k - k0;
            let mut z0 = zero;
            if lane < k0 {
                let orig = p_meta[(col_start + lane) * 2 + 1] as usize;
                let mut v = y_work[col_start + orig];
                let ps = apex_tables[pull_ptr_base + ptr_off + orig] as usize;
                let pe = apex_tables[pull_ptr_base + ptr_off + orig + 1] as usize;
                let mut pp = ps;
                while pp < pe {
                    let src_i = apex_tables[pull_src_base + pp] as usize;
                    v -= fwd_work[src_i];
                    pp += 1;
                }
                z0 = v;
            }
            let mut z1 = zero;
            if lane < k1 {
                let orig = p_meta[(col_start + 32usize + lane) * 2 + 1] as usize;
                let mut v = y_work[col_start + orig];
                let ps = apex_tables[pull_ptr_base + ptr_off + orig] as usize;
                let pe = apex_tables[pull_ptr_base + ptr_off + orig + 1] as usize;
                let mut pp = ps;
                while pp < pe {
                    let src_i = apex_tables[pull_src_base + pp] as usize;
                    v -= fwd_work[src_i];
                    pp += 1;
                }
                z1 = v;
            }

            let mut c = 0usize;
            while c < k0 {
                let zc = plane_shuffle(z0, c as u32);
                let col_off = val_off + c * nrows;
                if lane > c && lane < k0 {
                    z0 -= l_values[col_off + lane] * zc;
                }
                if lane < k1 {
                    z1 -= l_values[col_off + 32usize + lane] * zc;
                }
                c += 1;
            }
            let mut c2 = 0usize;
            while c2 < k1 {
                let zc = plane_shuffle(z1, c2 as u32);
                if lane > c2 && lane < k1 {
                    z1 -= l_values[val_off + (32usize + lane) + (32usize + c2) * nrows] * zc;
                }
                c2 += 1;
            }

            if lane < k0 {
                y_work[col_start + lane] = z0;
            }
            if lane < k1 {
                y_work[col_start + 32usize + lane] = z1;
            }

            let mut off_r0 = 0usize;
            while off_r0 < m_off {
                let r = off_r0 + lane;
                let in_r = r < m_off;
                let l_row = val_off + k + r;
                let mut acc = zero;
                let mut col = 0usize;
                while col + 4usize <= k0 {
                    let zc0 = plane_shuffle(z0, col as u32);
                    let zc1 = plane_shuffle(z0, (col + 1usize) as u32);
                    let zc2 = plane_shuffle(z0, (col + 2usize) as u32);
                    let zc3 = plane_shuffle(z0, (col + 3usize) as u32);
                    if in_r {
                        let base_c = l_row + col * nrows;
                        acc += l_values[base_c] * zc0
                            + l_values[base_c + nrows] * zc1
                            + l_values[base_c + 2usize * nrows] * zc2
                            + l_values[base_c + 3usize * nrows] * zc3;
                    }
                    col += 4usize;
                }
                while col < k0 {
                    let zc = plane_shuffle(z0, col as u32);
                    if in_r {
                        acc += l_values[l_row + col * nrows] * zc;
                    }
                    col += 1;
                }
                let mut col2 = 0usize;
                while col2 + 4usize <= k1 {
                    let zc0 = plane_shuffle(z1, col2 as u32);
                    let zc1 = plane_shuffle(z1, (col2 + 1usize) as u32);
                    let zc2 = plane_shuffle(z1, (col2 + 2usize) as u32);
                    let zc3 = plane_shuffle(z1, (col2 + 3usize) as u32);
                    if in_r {
                        let base_c = l_row + (32usize + col2) * nrows;
                        acc += l_values[base_c] * zc0
                            + l_values[base_c + nrows] * zc1
                            + l_values[base_c + 2usize * nrows] * zc2
                            + l_values[base_c + 3usize * nrows] * zc3;
                    }
                    col2 += 4usize;
                }
                while col2 < k1 {
                    let zc = plane_shuffle(z1, col2 as u32);
                    if in_r {
                        acc += l_values[l_row + (32usize + col2) * nrows] * zc;
                    }
                    col2 += 1;
                }
                if in_r {
                    fwd_work[fwd_off + r] = acc;
                }
                off_r0 += 32usize;
            }

            ni += 8usize;
        }

        // 1b. Medium supernodes (32 < k <= 512, m_off <= 256): full 256-thread CTA per node.
        let mut mi = small_end;
        while mi < med_end {
            let s = apex_tables[node_meta_base + mi * 2] as usize;
            let ptr_off = apex_tables[node_meta_base + mi * 2 + 1] as usize;
            let base = s * 8;
            let col_start = snode_meta[base] as usize;
            let ncols = snode_meta[base + 1] as usize;
            let nrows = snode_meta[base + 2] as usize;
            let val_off = snode_meta[base + 3] as usize;
            let m_off = nrows - ncols;

            let mut idx = tid;
            while idx < ncols {
                let orig = p_meta[(col_start + idx) * 2 + 1] as usize;
                let mut val = y_work[col_start + orig];
                let ps = apex_tables[pull_ptr_base + ptr_off + orig] as usize;
                let pe = apex_tables[pull_ptr_base + ptr_off + orig + 1] as usize;
                let mut pp = ps;
                while pp < pe {
                    val -= fwd_work[apex_tables[pull_src_base + pp] as usize];
                    pp += 1;
                }
                sx[idx] = val;
                idx += 256usize;
            }
            sync_cube();

            let mut c0 = 0usize;
            while c0 < ncols {
                let rem = ncols - c0;
                let mut jb = rem;
                if jb > SOLVE_TRSV_PANEL {
                    jb = SOLVE_TRSV_PANEL;
                }
                if lane < jb {
                    let mut c = warp;
                    while c < jb {
                        sa[c * SOLVE_TRSV_SMEM_STRIDE + lane] =
                            l_values[val_off + (c0 + lane) + (c0 + c) * nrows];
                        c += 8usize;
                    }
                }
                sync_cube();

                if warp == 0usize {
                    let mut xi = if lane < jb { sx[c0 + lane] } else { zero };
                    let mut k = 0usize;
                    while k < jb {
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

                let mut r = c0 + jb + tid;
                while r < ncols {
                    let mut acc = sx[r];
                    let col_base = val_off + r + c0 * nrows;
                    if jb == SOLVE_TRSV_PANEL {
                        #[unroll]
                        for k in 0usize..SOLVE_TRSV_PANEL {
                            acc -= l_values[col_base + k * nrows] * sx[c0 + k];
                        }
                    } else {
                        let mut k = 0usize;
                        while k < jb {
                            acc -= l_values[col_base + k * nrows] * sx[c0 + k];
                            k += 1;
                        }
                    }
                    sx[r] = acc;
                    r += 256usize;
                }
                sync_cube();
                c0 += jb;
            }

            let mut out = tid;
            while out < ncols {
                y_work[col_start + out] = sx[out];
                out += 256usize;
            }
            if m_off > 0usize && tid < m_off {
                let fwd_off = snode_meta[base + 7] as usize;
                let l_base = val_off + ncols + tid;
                let mut acc = zero;
                let mut kk = 0usize;
                while kk + 4usize <= ncols {
                    acc += l_values[l_base + kk * nrows] * sx[kk];
                    acc += l_values[l_base + (kk + 1) * nrows] * sx[kk + 1];
                    acc += l_values[l_base + (kk + 2) * nrows] * sx[kk + 2];
                    acc += l_values[l_base + (kk + 3) * nrows] * sx[kk + 3];
                    kk += 4usize;
                }
                while kk < ncols {
                    acc += l_values[l_base + kk * nrows] * sx[kk];
                    kk += 1;
                }
                fwd_work[fwd_off + tid] = acc;
            }
            sync_cube();
            mi += 1;
        }

        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        lvl += 1;
    }

    // 2. Root level (lvl == num_levels - 1): fused pull-gather + L_11^{-1} + D_s^{-1} + L_11^{-T}.
    let root_lvl = num_levels - 1usize;
    let root_start = apex_tables[root_lvl * 3 + 1] as usize;
    let root_end = apex_tables[root_lvl * 3 + 2] as usize;
    let mut ri = root_start;
    while ri < root_end {
        let s = apex_tables[node_meta_base + ri * 2] as usize;
        let ptr_off = apex_tables[node_meta_base + ri * 2 + 1] as usize;
        let base = s * 8;
        let col_start = snode_meta[base] as usize;
        let ncols = snode_meta[base + 1] as usize;
        let nrows = snode_meta[base + 2] as usize;
        let val_off = snode_meta[base + 3] as usize;

        let mut idx = tid;
        while idx < ncols {
            let orig = p_meta[(col_start + idx) * 2 + 1] as usize;
            let mut val = y_work[col_start + orig];
            let ps = apex_tables[pull_ptr_base + ptr_off + orig] as usize;
            let pe = apex_tables[pull_ptr_base + ptr_off + orig + 1] as usize;
            let mut pp = ps;
            while pp < pe {
                val -= fwd_work[apex_tables[pull_src_base + pp] as usize];
                pp += 1;
            }
            sx[idx] = val;
            idx += 256usize;
        }
        sync_cube();

        // Forward L_11^{-1}
        let mut c0 = 0usize;
        while c0 < ncols {
            let rem = ncols - c0;
            let mut jb = rem;
            if jb > SOLVE_TRSV_PANEL {
                jb = SOLVE_TRSV_PANEL;
            }
            if lane < jb {
                let mut c = warp;
                while c < jb {
                    sa[c * SOLVE_TRSV_SMEM_STRIDE + lane] =
                        l_values[val_off + (c0 + lane) + (c0 + c) * nrows];
                    c += 8usize;
                }
            }
            sync_cube();

            if warp == 0usize {
                let mut xi = if lane < jb { sx[c0 + lane] } else { zero };
                let mut k = 0usize;
                while k < jb {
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

            let mut r = c0 + jb + tid;
            while r < ncols {
                let mut acc = sx[r];
                let col_base = val_off + r + c0 * nrows;
                if jb == SOLVE_TRSV_PANEL {
                    #[unroll]
                    for k in 0usize..SOLVE_TRSV_PANEL {
                        acc -= l_values[col_base + k * nrows] * sx[c0 + k];
                    }
                } else {
                    let mut k = 0usize;
                    while k < jb {
                        acc -= l_values[col_base + k * nrows] * sx[c0 + k];
                        k += 1;
                    }
                }
                sx[r] = acc;
                r += 256usize;
            }
            sync_cube();
            c0 += jb;
        }

        // In-place D_s^{-1} using `sa` as temp buffer.
        let mut d_idx = tid;
        while d_idx < ncols {
            let gi = col_start + d_idx;
            let dt = p_meta[gi * 2];
            let mut val = zero;
            if dt == 1u32 {
                val = sx[d_idx] / d_data[gi * 2];
            } else if dt == 2u32 {
                let a = d_data[gi * 2];
                let b = d_data[gi * 2 + 1];
                let c_val = d_data[(gi + 1) * 2];
                let inv_det = one / (a * c_val - b * b);
                val = (c_val * sx[d_idx] - b * sx[d_idx + 1]) * inv_det;
            } else if dt == 3u32 {
                let a = d_data[(gi - 1) * 2];
                let b = d_data[(gi - 1) * 2 + 1];
                let c_val = d_data[gi * 2];
                let inv_det = one / (a * c_val - b * b);
                val = (a * sx[d_idx] - b * sx[d_idx - 1]) * inv_det;
            }
            sa[d_idx] = val;
            d_idx += 256usize;
        }
        sync_cube();
        let mut d_idx2 = tid;
        while d_idx2 < ncols {
            sx[d_idx2] = sa[d_idx2];
            d_idx2 += 256usize;
        }
        sync_cube();

        // Backward L_11^{-T}
        let num_panels = (ncols + SOLVE_TRSV_PANEL - 1) / SOLVE_TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = num_panels - 1 - p_step;
            let c0 = p * SOLVE_TRSV_PANEL;
            let rem = ncols - c0;
            let mut jb = rem;
            if jb > SOLVE_TRSV_PANEL {
                jb = SOLVE_TRSV_PANEL;
            }

            let tail_start = c0 + jb;
            if tail_start < ncols {
                let mut step = 0usize;
                while step < 4usize {
                    let k = warp + step * 8;
                    let mut acc = zero;
                    if k < jb {
                        let col_base = val_off + (c0 + k) * nrows;
                        let mut r = tail_start + lane;
                        while r + 32usize < ncols {
                            acc += l_values[col_base + r] * sx[r];
                            acc += l_values[col_base + r + 32] * sx[r + 32];
                            r += 64usize;
                        }
                        while r < ncols {
                            acc += l_values[col_base + r] * sx[r];
                            r += 32usize;
                        }
                    }
                    let dot = plane_sum(acc);
                    if k < jb && lane == 0usize {
                        sx[c0 + k] -= dot;
                    }
                    step += 1;
                }
                sync_cube();
            }

            if lane < jb {
                let mut r = warp;
                while r < jb {
                    sa[lane * SOLVE_TRSV_SMEM_STRIDE + r] =
                        l_values[val_off + (c0 + lane) + (c0 + r) * nrows];
                    r += 8usize;
                }
            }
            sync_cube();

            if warp == 0usize {
                let mut xi = if lane < jb { sx[c0 + lane] } else { zero };
                let mut step = 0usize;
                while step < jb {
                    let k = jb - 1 - step;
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
            p_step += 1;
        }

        let mut out = tid;
        while out < ncols {
            let orig = p_meta[(col_start + out) * 2 + 1] as usize;
            y_work[col_start + orig] = sx[out];
            out += 256usize;
        }
        sync_cube();
        ri += 1;
    }
    if comptime!(need_storage_sync) {
        sync_storage();
    }
    sync_cube();

    // 3. Backward sweep across non-root apex levels (num_levels - 2 down to 0).
    let mut bstep = 0usize;
    while bstep + 1usize < num_levels {
        let blvl = num_levels - 2usize - bstep;
        let small_start = apex_tables[blvl * 3] as usize;
        let small_end = apex_tables[blvl * 3 + 1] as usize;
        let med_end = apex_tables[blvl * 3 + 2] as usize;

        // 3a. Medium supernodes: fused D_s^{-1} + ancestor gather/GEMV^T + L_11^{-T}.
        let mut mi = small_end;
        while mi < med_end {
            let s = apex_tables[node_meta_base + mi * 2] as usize;
            let base = s * 8;
            let col_start = snode_meta[base] as usize;
            let ncols = snode_meta[base + 1] as usize;
            let nrows = snode_meta[base + 2] as usize;
            let val_off = snode_meta[base + 3] as usize;
            let m_off = nrows - ncols;

            let mut idx = tid;
            while idx < ncols {
                let gi = col_start + idx;
                let dt = p_meta[gi * 2];
                let mut val = zero;
                if dt == 1u32 {
                    val = y_work[gi] / d_data[gi * 2];
                } else if dt == 2u32 {
                    let a = d_data[gi * 2];
                    let b = d_data[gi * 2 + 1];
                    let c_val = d_data[(gi + 1) * 2];
                    let inv_det = one / (a * c_val - b * b);
                    val = (c_val * y_work[gi] - b * y_work[gi + 1]) * inv_det;
                } else if dt == 3u32 {
                    let a = d_data[(gi - 1) * 2];
                    let b = d_data[(gi - 1) * 2 + 1];
                    let c_val = d_data[gi * 2];
                    let inv_det = one / (a * c_val - b * b);
                    val = (a * y_work[gi] - b * y_work[gi - 1]) * inv_det;
                }
                sx[idx] = val;
                idx += 256usize;
            }
            sync_cube();

            if m_off > 0usize {
                let row_off = snode_meta[base + 5] as usize;
                if tid < m_off {
                    let g_row = snode_rows[row_off + ncols + tid] as usize;
                    sa[tid] = y_work[g_row];
                }
                sync_cube();

                let mut c0 = 0usize;
                while c0 < ncols {
                    let col0 = c0 + warp * 2;
                    let col1 = col0 + 1;
                    let mut acc0 = zero;
                    let mut acc1 = zero;
                    if col1 < ncols {
                        let col0_base = val_off + ncols + col0 * nrows;
                        let col1_base = val_off + ncols + col1 * nrows;
                        let mut r = lane;
                        while r < m_off {
                            let xv = sa[r];
                            acc0 += l_values[col0_base + r] * xv;
                            acc1 += l_values[col1_base + r] * xv;
                            r += 32usize;
                        }
                    } else if col0 < ncols {
                        let col0_base = val_off + ncols + col0 * nrows;
                        let mut r = lane;
                        while r < m_off {
                            acc0 += l_values[col0_base + r] * sa[r];
                            r += 32usize;
                        }
                    }
                    let sum0 = plane_sum(acc0);
                    let sum1 = plane_sum(acc1);
                    if lane == 0usize && col0 < ncols {
                        sx[col0] -= sum0;
                    }
                    if lane == 0usize && col1 < ncols {
                        sx[col1] -= sum1;
                    }
                    c0 += 16usize;
                }
                sync_cube();
            }

            let num_panels = (ncols + SOLVE_TRSV_PANEL - 1) / SOLVE_TRSV_PANEL;
            let mut p_step = 0usize;
            while p_step < num_panels {
                let p = num_panels - 1 - p_step;
                let c0 = p * SOLVE_TRSV_PANEL;
                let rem = ncols - c0;
                let mut jb = rem;
                if jb > SOLVE_TRSV_PANEL {
                    jb = SOLVE_TRSV_PANEL;
                }

                let tail_start = c0 + jb;
                if tail_start < ncols {
                    let mut step = 0usize;
                    while step < 4usize {
                        let k = warp + step * 8;
                        let mut acc = zero;
                        if k < jb {
                            let col_base = val_off + (c0 + k) * nrows;
                            let mut r = tail_start + lane;
                            while r + 32usize < ncols {
                                acc += l_values[col_base + r] * sx[r];
                                acc += l_values[col_base + r + 32] * sx[r + 32];
                                r += 64usize;
                            }
                            while r < ncols {
                                acc += l_values[col_base + r] * sx[r];
                                r += 32usize;
                            }
                        }
                        let dot = plane_sum(acc);
                        if k < jb && lane == 0usize {
                            sx[c0 + k] -= dot;
                        }
                        step += 1;
                    }
                    sync_cube();
                }

                if lane < jb {
                    let mut r = warp;
                    while r < jb {
                        sa[lane * SOLVE_TRSV_SMEM_STRIDE + r] =
                            l_values[val_off + (c0 + lane) + (c0 + r) * nrows];
                        r += 8usize;
                    }
                }
                sync_cube();

                if warp == 0usize {
                    let mut xi = if lane < jb { sx[c0 + lane] } else { zero };
                    let mut step = 0usize;
                    while step < jb {
                        let k = jb - 1 - step;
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
                p_step += 1;
            }

            let mut out = tid;
            while out < ncols {
                let orig = p_meta[(col_start + out) * 2 + 1] as usize;
                y_work[col_start + orig] = sx[out];
                out += 256usize;
            }
            sync_cube();
            mi += 1;
        }

        // 3b. Small/medium supernodes (k <= 64): 8 warps in parallel, register + plane_shuffle only.
        let mut ni = small_start + warp;
        while ni < small_end {
            let s = apex_tables[node_meta_base + ni * 2] as usize;
            let base = s * 8;
            let col_start = snode_meta[base] as usize;
            let k = snode_meta[base + 1] as usize;
            let nrows = snode_meta[base + 2] as usize;
            let val_off = snode_meta[base + 3] as usize;
            let row_off = snode_meta[base + 5] as usize;
            let m_off = nrows - k;

            let next_lane = if lane + 1usize < 32usize {
                (lane + 1usize) as u32
            } else {
                0u32
            };
            let prev_lane = if lane > 0usize {
                (lane - 1usize) as u32
            } else {
                0u32
            };

            let k0 = if k <= 32usize { k } else { 32usize };
            let k1 = k - k0;
            let z0 = if lane < k0 {
                y_work[col_start + lane]
            } else {
                zero
            };
            let z1 = if lane < k1 {
                y_work[col_start + 32usize + lane]
            } else {
                zero
            };
            let z0_next_in = plane_shuffle(z0, next_lane);
            let z0_prev = plane_shuffle(z0, prev_lane);
            let z1_0 = plane_shuffle(z1, 0u32);
            let z0_31 = plane_shuffle(z0, 31u32);
            let z1_next = plane_shuffle(z1, next_lane);
            let z1_prev_in = plane_shuffle(z1, prev_lane);
            let z0_next = if lane < 31usize { z0_next_in } else { z1_0 };
            let z1_prev = if lane > 0usize { z1_prev_in } else { z0_31 };

            let mut acc0 = zero;
            if lane < k0 {
                let gi = col_start + lane;
                let dt = p_meta[gi * 2];
                if dt == 1u32 {
                    acc0 = z0 / d_data[gi * 2];
                } else if dt == 2u32 {
                    let a = d_data[gi * 2];
                    let b = d_data[gi * 2 + 1];
                    let c_val = d_data[(gi + 1) * 2];
                    let inv_det = one / (a * c_val - b * b);
                    acc0 = (c_val * z0 - b * z0_next) * inv_det;
                } else if dt == 3u32 {
                    let a = d_data[(gi - 1) * 2];
                    let b = d_data[(gi - 1) * 2 + 1];
                    let c_val = d_data[gi * 2];
                    let inv_det = one / (a * c_val - b * b);
                    acc0 = (a * z0 - b * z0_prev) * inv_det;
                }
            }
            let mut acc1 = zero;
            if lane < k1 {
                let gi = col_start + 32usize + lane;
                let dt = p_meta[gi * 2];
                if dt == 1u32 {
                    acc1 = z1 / d_data[gi * 2];
                } else if dt == 2u32 {
                    let a = d_data[gi * 2];
                    let b = d_data[gi * 2 + 1];
                    let c_val = d_data[(gi + 1) * 2];
                    let inv_det = one / (a * c_val - b * b);
                    acc1 = (c_val * z1 - b * z1_next) * inv_det;
                } else if dt == 3u32 {
                    let a = d_data[(gi - 1) * 2];
                    let b = d_data[(gi - 1) * 2 + 1];
                    let c_val = d_data[gi * 2];
                    let inv_det = one / (a * c_val - b * b);
                    acc1 = (a * z1 - b * z1_prev) * inv_det;
                }
            }

            let mut off_r0 = 0usize;
            while off_r0 < m_off {
                let rr = off_r0 + lane;
                let x_val = if rr < m_off {
                    let g_row = snode_rows[row_off + k + rr] as usize;
                    y_work[g_row]
                } else {
                    zero
                };
                let mut r_end = m_off - off_r0;
                if r_end > 32usize {
                    r_end = 32usize;
                }
                let col0_off = val_off + (k + off_r0) + lane * nrows;
                let col1_off = val_off + (k + off_r0) + (32usize + lane) * nrows;
                let mut dr = 0usize;
                while dr + 4usize <= r_end {
                    let xv0 = plane_shuffle(x_val, dr as u32);
                    let xv1 = plane_shuffle(x_val, (dr + 1usize) as u32);
                    let xv2 = plane_shuffle(x_val, (dr + 2usize) as u32);
                    let xv3 = plane_shuffle(x_val, (dr + 3usize) as u32);
                    if lane < k0 {
                        acc0 -= l_values[col0_off + dr] * xv0
                            + l_values[col0_off + dr + 1usize] * xv1
                            + l_values[col0_off + dr + 2usize] * xv2
                            + l_values[col0_off + dr + 3usize] * xv3;
                    }
                    if lane < k1 {
                        acc1 -= l_values[col1_off + dr] * xv0
                            + l_values[col1_off + dr + 1usize] * xv1
                            + l_values[col1_off + dr + 2usize] * xv2
                            + l_values[col1_off + dr + 3usize] * xv3;
                    }
                    dr += 4usize;
                }
                while dr < r_end {
                    let xv = plane_shuffle(x_val, dr as u32);
                    if lane < k0 {
                        acc0 -= l_values[col0_off + dr] * xv;
                    }
                    if lane < k1 {
                        acc1 -= l_values[col1_off + dr] * xv;
                    }
                    dr += 1;
                }
                off_r0 += 32usize;
            }

            let mut cstep = 0usize;
            while cstep < k1 {
                let c2 = k1 - 1usize - cstep;
                let c = 32usize + c2;
                let vc = plane_shuffle(acc1, c2 as u32);
                if lane < k0 {
                    acc0 -= l_values[val_off + c + lane * nrows] * vc;
                }
                if lane < c2 {
                    acc1 -= l_values[val_off + c + (32usize + lane) * nrows] * vc;
                }
                cstep += 1;
            }
            let mut cstep0 = 0usize;
            while cstep0 < k0 {
                let c = k0 - 1usize - cstep0;
                let vc = plane_shuffle(acc0, c as u32);
                if lane < c {
                    acc0 -= l_values[val_off + c + lane * nrows] * vc;
                }
                cstep0 += 1;
            }

            if lane < k0 {
                let orig0 = p_meta[(col_start + lane) * 2 + 1] as usize;
                y_work[col_start + orig0] = acc0;
            }
            if lane < k1 {
                let orig1 = p_meta[(col_start + 32usize + lane) * 2 + 1] as usize;
                y_work[col_start + orig1] = acc1;
            }

            ni += 8usize;
        }

        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        bstep += 1;
    }
}

/// Level-batched forward off-diagonal GEMV (`fwd_work = L_10 * z_1`) across all large supernodes
/// (`ncols > 32, m_off > 0`) at a tree level (5 storage buffers, 128 threads/CTA).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_ldlt_fwd_gemv_kernel<F: Float>(
    l_values: &[F],
    z_buf: &[F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32], // [s, r0]
    num_tiles: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[bidx * 2] as usize;
    let r0 = tiles[bidx * 2 + 1] as usize;

    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let fwd_off = snode_meta[base + 7] as usize;
    let m_off = nrows - ncols;

    let tid = UNIT_POS_X as usize;
    let row = r0 + tid;
    let valid_row = row < m_off;

    let mut s_z = Shared::<[F]>::new_slice(SOLVE_FWD_GEMV_KSTEP);
    let mut acc = F::new(0.0_f32);

    let mut k0 = 0usize;
    while k0 < ncols {
        let rem = ncols - k0;
        let mut k_len = rem;
        if k_len > SOLVE_FWD_GEMV_KSTEP {
            k_len = SOLVE_FWD_GEMV_KSTEP;
        }
        if tid < k_len {
            s_z[tid] = z_buf[col_start + k0 + tid];
        }
        sync_cube();

        if valid_row {
            let l_base = val_off + (ncols + row) + k0 * nrows;
            let mut kk = 0usize;
            while kk + 4 <= k_len {
                acc += l_values[l_base + kk * nrows] * s_z[kk];
                acc += l_values[l_base + (kk + 1) * nrows] * s_z[kk + 1];
                acc += l_values[l_base + (kk + 2) * nrows] * s_z[kk + 2];
                acc += l_values[l_base + (kk + 3) * nrows] * s_z[kk + 3];
                kk += 4;
            }
            while kk < k_len {
                acc += l_values[l_base + kk * nrows] * s_z[kk];
                kk += 1;
            }
        }
        sync_cube();

        k0 += SOLVE_FWD_GEMV_KSTEP;
    }

    if valid_row {
        fwd_work[fwd_off + row] = acc;
    }
}

/// Level-batched fused ancestor gather + backward off-diagonal GEMV^T (`w_1 -= L_10^T * x_perm[U_s]`)
/// across all large supernodes (`ncols > 32, m_off > 0`) at a tree level (6 storage buffers,
/// 256 threads = 8 warps × 2 cols/warp = 16 cols/CTA).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_ldlt_bwd_gemv_kernel<F: Float>(
    l_values: &[F],
    x_perm: &[F],
    w_buf: &mut [F],
    snode_meta: &[u32],
    snode_rows: &[u32],
    tiles: &[u32], // [s, c0]
    num_tiles: u32,
    #[comptime] use_plane: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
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

    let mut s_xu = Shared::<[F]>::new_slice(256usize);
    let mut acc0 = F::new(0.0_f32);
    let mut acc1 = F::new(0.0_f32);

    let mut i0 = 0usize;
    while i0 < m_off {
        let gi = i0 + tid;
        if gi < m_off {
            let r = snode_rows[row_off + ncols + gi] as usize;
            s_xu[tid] = x_perm[r];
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
                let xv = s_xu[r];
                acc0 += l_values[col0_base + i0 + r] * xv;
                acc1 += l_values[col1_base + i0 + r] * xv;
                r += 32;
            }
        } else if col0 < ncols {
            let mut r = lane;
            while r < chunk {
                acc0 += l_values[col0_base + i0 + r] * s_xu[r];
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
            w_buf[col_start + col0] -= sum0;
        }
        if lane == 0 && col1 < ncols {
            w_buf[col_start + col1] -= sum1;
        }
    } else {
        let wbase = warp * 32;
        s_xu[wbase + lane] = acc0;
        sync_cube();
        if lane < 16 {
            s_xu[wbase + lane] = s_xu[wbase + lane] + s_xu[wbase + lane + 16];
        }
        sync_cube();
        if lane < 8 {
            s_xu[wbase + lane] = s_xu[wbase + lane] + s_xu[wbase + lane + 8];
        }
        sync_cube();
        if lane < 4 {
            s_xu[wbase + lane] = s_xu[wbase + lane] + s_xu[wbase + lane + 4];
        }
        sync_cube();
        if lane < 2 {
            s_xu[wbase + lane] = s_xu[wbase + lane] + s_xu[wbase + lane + 2];
        }
        sync_cube();
        if lane == 0 && col0 < ncols {
            w_buf[col_start + col0] -= s_xu[wbase] + s_xu[wbase + 1];
        }
        sync_cube();

        s_xu[wbase + lane] = acc1;
        sync_cube();
        if lane < 16 {
            s_xu[wbase + lane] = s_xu[wbase + lane] + s_xu[wbase + lane + 16];
        }
        sync_cube();
        if lane < 8 {
            s_xu[wbase + lane] = s_xu[wbase + lane] + s_xu[wbase + lane + 8];
        }
        sync_cube();
        if lane < 4 {
            s_xu[wbase + lane] = s_xu[wbase + lane] + s_xu[wbase + lane + 4];
        }
        sync_cube();
        if lane < 2 {
            s_xu[wbase + lane] = s_xu[wbase + lane] + s_xu[wbase + lane + 2];
        }
        sync_cube();
        if lane == 0 && col1 < ncols {
            w_buf[col_start + col1] -= s_xu[wbase] + s_xu[wbase + 1];
        }
    }
}

// ============================================================================
// Level Execution Plan & SparseLdlt Struct
// ============================================================================

struct ParentExtendPlan {
    parent_meta: Handle,
    child_ids: Handle,
    num_parents: usize,
    num_children: usize,
}

struct LdltSmallExtPanelPlan {
    ext_tables: Handle, // [parent_meta (4*count) | child_pairs (2*num_kids) | rel_maps_slice]
    tables_len: usize,
    kids_base: usize,
    count: usize,
    num_threads: usize,
    fuse_schur: bool,
    max_k: usize,
}

struct LdltExtSmemPanelPlan {
    ext_tables: Handle, // [parent_meta (4*count: w0, c_start, c_end, w_off) | child_pairs (2*num_kids) | rel_maps_slice]
    tables_len: usize,
    kids_base: usize,
    count: usize,
    smem_cols: usize,
    fuse_offdiag: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BkTrailingKind {
    Tile16,
    Tile32,
}

type BkTrailingBatch = (Handle, usize, BkTrailingKind);

struct BkLargeLevelPlan {
    panel_meta: Handle, // [s, w_base] pairs
    num_panels: usize,
    steps: Vec<(usize, Option<BkTrailingBatch>)>,
    finish_j0: Option<usize>,
    finish_smem_cols: usize,
}

struct DeviceLdltSubtreeSchedule {
    cutoff_level: usize,
    num_subtrees: usize,
    nodes_base: usize,
    children_base: usize,
    tables_len: usize,
    subtree_tables: Handle,
    max_k: usize,
    max_moff: usize,
}

struct DeviceLdltSolveSubtreeSchedule {
    cutoff_level: usize,
    num_subtrees: usize,
    solve_nodes_base: usize,
    solve_tables_len: usize,
    subtree_solve_tables: Handle,
    fwd_target_rows: Handle,
    fwd_row_ptr: Handle,
    fwd_src_indices: Handle,
    fwd_num_targets: usize,
    fwd_src_len: usize,
}

struct LdltLevelPlan {
    small_ext_panel: Option<LdltSmallExtPanelPlan>,
    ext_smem_panel: Option<LdltExtSmemPanelPlan>,
    zero_chunks: Option<(Handle, usize)>,
    extend_small: Option<ParentExtendPlan>,
    extend_large_batches: Vec<(Handle, usize)>,
    bk_small: Option<(Handle, usize, usize)>, // (ids, count, num_threads)
    bk_smem_panel: Option<(Handle, usize, usize)>, // (ids, count, smem_cols)
    bk_large: Option<BkLargeLevelPlan>,
    offdiag_tiled: Option<(Handle, usize)>,
    schur16_batched: Option<(Handle, usize)>,
    schur_batched: Option<(Handle, usize)>,
    schur64_batched: Option<(Handle, usize)>,
    schur_large: Vec<(usize, usize, bool)>, // (snode_id, w_off, overwrite)
    solve_small_snodes: Option<(Handle, usize)>,
    solve_med_trsv: Option<(Handle, usize)>,
    solve_huge_trsv: Vec<usize>,
    solve_fwd_gemv_tiles: Option<(Handle, usize)>,
    solve_bwd_gemv_tiles: Option<(Handle, usize)>,
    fwd_target_rows: Handle,
    fwd_row_ptr: Handle,
    fwd_src_indices: Handle,
    fwd_num_targets: usize,
    fwd_src_len: usize,
}

fn bk_smem_cols_for<F: Float>(client: &Client, _use_plane: bool) -> usize {
    let max_smem = client.properties().hardware.max_shared_memory_size;
    if size_of::<F>() == 8 {
        if max_smem >= 47_500 {
            BK_SMEM_COLS_F64_HI
        } else if max_smem >= 32_500 {
            BK_SMEM_COLS_F64_LO
        } else {
            BK_SMEM_COLS_F64_MIN
        }
    } else if max_smem >= 36_000 {
        BK_SMEM_COLS_F32_HI
    } else if max_smem >= 30_500 {
        BK_SMEM_COLS_F32_LO
    } else {
        BK_SMEM_COLS_F32_MIN
    }
}

#[inline]
fn choose_bk_smem_cols(max_k: usize, cap: usize) -> usize {
    if max_k <= BK_SMEM_COLS_F64_MED && BK_SMEM_COLS_F64_MED <= cap {
        BK_SMEM_COLS_F64_MED
    } else {
        cap
    }
}

fn bk_panel_nb_for<F: Float>(client: &Client) -> usize {
    if size_of::<F>() == 8 {
        let max_smem = client.properties().hardware.max_shared_memory_size;
        if max_smem >= 47_500 {
            BK_PANEL_NB_F64_HI
        } else {
            BK_PANEL_NB_F64_LO
        }
    } else {
        BK_PANEL_NB_F32
    }
}

fn bk_small_threads_for<F: Float>(client: &Client, max_moff: usize) -> usize {
    if max_moff <= 32 {
        32
    } else if max_moff <= 64 {
        64
    } else {
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let can_128 = if size_of::<F>() == 4 {
            max_smem >= 24_000
        } else {
            max_smem >= 45_500
        };
        if can_128 { 128 } else { 64 }
    }
}

fn small_ext_threads_for<F: Float>(client: &Client, use_plane: bool, max_k: usize) -> usize {
    if !use_plane {
        return 64;
    }
    let max_smem = client.properties().hardware.max_shared_memory_size;
    let can_128 = if size_of::<F>() == 4 {
        max_smem >= 24_000
    } else if max_k <= 16 {
        max_smem >= 25_000
    } else if max_k <= 24 {
        max_smem >= 32_000
    } else {
        max_smem >= 45_500
    };
    if can_128 { 128 } else { 64 }
}

struct LdltApexSolvePlan {
    apex_start_lvl: usize,
    num_apex_levels: usize,
    apex_tables: Handle,
    apex_tables_len: usize,
    node_meta_base: usize,
    pull_ptr_base: usize,
    pull_src_base: usize,
}

/// GPU supernodal / multifrontal sparse symmetric indefinite `L D Lᵀ` direct solver
/// (`P A Pᵀ = L D Lᵀ`).
///
/// Designed for **symmetric indefinite** sparse systems where Cholesky factorization does not
/// exist — including KKT / saddle-point matrices (interior-point optimization, quadratic
/// programming, Stokes / mixed finite elements), Helmholtz / wave-propagation operators, and
/// shift-invert symmetric eigenvalue solves (`A - σ B`):
/// - Performs intra-supernode `1×1` and `2×2` Bunch–Kaufman symmetric pivoting with configurable
///   threshold `α`, preserving the static [`SymbolicCholesky`] fill structure so the solver
///   supports an **analyze-once, refactorize-many** workflow with zero workspace allocations.
/// - Optionally applies symmetric equilibration (`D_s A D_s`) and Clarabel/OSQP-style static
///   diagonal regularization via [`LdltConfig`].
/// - Computes and reports exact Sylvester [`Inertia`] (`positive`, `negative`, `zero` eigenvalue
///   counts) on every factorization.
///
/// For strictly symmetric positive definite (SPD) systems, prefer [`crate::SparseCholesky`].
pub struct SparseLdlt<F: Float + CubeElement> {
    pub(crate) symbolic: SymbolicCholesky,
    pub(crate) expected_pattern_id: Option<u64>,
    pub(crate) config: LdltConfig,
    graph_capture: bool,
    bk_panel_nb: usize,
    // Declared BEFORE all device handles so cached CUDA/HIP graphs and streams are destroyed
    // while referenced device memory is still valid.
    factorize_graph: CachedGraph,
    solve_graph: CachedGraph,
    streams: StreamPool,
    // Static symbolic tables on device.
    perm_dev: Handle,
    inv_perm_dev: Handle,
    snode_meta: Handle,
    snode_w_off: Handle,
    snode_rows: Handle,
    child_rel_maps: Handle,
    a_to_l_src: Handle,
    a_to_l_dst: Handle,
    a_to_l_count: usize,
    l_init_src: Option<Handle>,
    subtree: Option<DeviceLdltSubtreeSchedule>,
    solve_subtree: Option<DeviceLdltSolveSubtreeSchedule>,
    solve_fast_fused: bool,
    solve_root_fused: bool,
    solve_root_ids: Option<(Handle, usize)>,
    solve_apex: Option<LdltApexSolvePlan>,
    fwd_pull_tables: Handle,
    fwd_pull_src_base: usize,
    fwd_pull_tables_len: usize,
    levels: Vec<LdltLevelPlan>,
    // Pre-allocated numeric buffers (reused with zero allocs across factorize/solve).
    pub(crate) l_values: Handle,
    w_values: Handle,
    pub(crate) w_total_elems: usize,
    bk_w_buf: Handle,
    pub(crate) bk_w_elems: usize,
    bk_state: Handle,
    pub(crate) bk_state_len: usize,
    cb_workspace: Handle,
    cb_total_elems: usize,
    pub(crate) d_data: Handle,
    pub(crate) p_meta: Handle,
    y_work: Handle,
    z_buf: Handle,
    w_buf: Handle,
    fwd_work: Handle,
    fwd_work_len: usize,
    status: LdltInertiaStatus,
    last_inertia: Inertia,
    pub(crate) factorized: bool,
    pub(crate) eq_scale: Option<DeviceVec<F>>,
    eq_scaled_vals: Option<Handle>,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> SparseLdlt<F> {
    /// Run CPU symbolic analysis on a square 0-based CSR pattern with default [`LdltConfig`] and
    /// pre-allocate all GPU factor, pivot, and workspace buffers.
    ///
    /// Accepts full symmetric, lower-triangular, or upper-triangular CSR sparsity patterns.
    ///
    /// # References
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse Symmetric
    ///   Linear Equations*, ACM Trans. Math. Softw. 9(3), pp. 302–325 (MA27).
    /// - I. S. Duff (2004), *MA57 — A Code for the Solution of Sparse Symmetric Definite and
    ///   Indefinite Systems*, ACM Trans. Math. Softw. 30(2), pp. 118–144.
    /// - O. Schenk & K. Gärtner (2006), *On Fast Factorization Pivoting Methods for Sparse
    ///   Symmetric Indefinite Systems*, Electron. Trans. Numer. Anal. 23, pp. 158–179 (PARDISO).
    /// - J. R. Bunch & L. Kaufman (1977), *Some Stable Methods for Calculating Inertia and Solving
    ///   Symmetric Linear Systems*, Math. Comp. 31(137), pp. 163–179.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to upload symbolic metadata and allocate GPU buffers.
    /// - `n`: Matrix dimension (`A` is `n × n`).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]` with entries in `0..n`.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]).
    ///
    /// # Returns
    /// An unfactorized [`SparseLdlt`] solver ready for repeated [`Self::factorize`] calls.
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
        Self::analyze_with_config(client, n, row_ptr, col_ind, ordering, LdltConfig::default())
    }

    /// Run CPU symbolic analysis with an explicit [`LdltConfig`] and pre-allocate all GPU buffers.
    ///
    /// Allows configuring the Bunch–Kaufman pivot threshold, singular-pivot tolerance, optional
    /// static regularization, supernode amalgamation, and symmetric equilibration.
    ///
    /// # References
    /// - I. S. Duff (2004), *MA57 — A Code for the Solution of Sparse Symmetric Definite and
    ///   Indefinite Systems*, ACM Trans. Math. Softw. 30(2), pp. 118–144.
    /// - O. Schenk & K. Gärtner (2006), *On Fast Factorization Pivoting Methods for Sparse
    ///   Symmetric Indefinite Systems*, Electron. Trans. Numer. Anal. 23, pp. 158–179 (PARDISO).
    /// - J. R. Bunch & L. Kaufman (1977), *Some Stable Methods for Calculating Inertia and Solving
    ///   Symmetric Linear Systems*, Math. Comp. 31(137), pp. 163–179.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to allocate GPU buffers.
    /// - `n`: Matrix dimension (`A` is `n × n`).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]` with entries in `0..n`.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]).
    /// - `config`: Bunch–Kaufman pivoting, regularization, supernode, and equilibration settings
    ///   ([`LdltConfig`]).
    ///
    /// # Returns
    /// An unfactorized [`SparseLdlt`] solver ready for [`Self::factorize`].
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
        config: LdltConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_with_config")?;
        let symbolic =
            SymbolicCholesky::analyze_with_config(n, row_ptr, col_ind, ordering, config.supernode)?;
        Ok(Self::from_symbolic_with_config(client, symbolic, config))
    }

    /// Run symbolic `L D Lᵀ` analysis directly from a device-resident square [`CsrMatrix`] with
    /// default [`LdltConfig`] and bind this solver to `a`'s sparsity pattern identity.
    ///
    /// Downloads only the integer sparsity pattern (`row_ptr`, `col_ind`), ignoring numeric values.
    /// Supports mixed-precision patterns where `Src` differs from `F` (e.g., analyzing an `f64`
    /// matrix to construct an `f32` solver for mixed-precision iterative refinement).
    ///
    /// # References
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse Symmetric
    ///   Linear Equations*, ACM Trans. Math. Softw. 9(3), pp. 302–325 (MA27).
    /// - O. Schenk & K. Gärtner (2006), *On Fast Factorization Pivoting Methods for Sparse
    ///   Symmetric Indefinite Systems*, Electron. Trans. Numer. Anal. 23, pp. 158–179 (PARDISO).
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client associated with the device owning `a`.
    /// - `a`: Square (`n × n`) device-resident [`CsrMatrix`] (full symmetric, lower-triangular, or
    ///   upper-triangular storage).
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]).
    ///
    /// # Returns
    /// An unfactorized [`SparseLdlt`] solver bound to `a.pattern_id()`.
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
        Self::analyze_csr_with_config(client, a, ordering, LdltConfig::default())
    }

    /// Run symbolic `L D Lᵀ` analysis directly from a device-resident square [`CsrMatrix`] with an
    /// explicit [`LdltConfig`].
    ///
    /// Same as [`Self::analyze_csr`], applying custom Bunch–Kaufman, regularization, supernode,
    /// and equilibration settings.
    ///
    /// # References
    /// - I. S. Duff (2004), *MA57*, ACM Trans. Math. Softw. 30(2), pp. 118–144.
    /// - O. Schenk & K. Gärtner (2006), *PARDISO*, Electron. Trans. Numer. Anal. 23, pp. 158–179.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client associated with the device owning `a`.
    /// - `a`: Square (`n × n`) device-resident [`CsrMatrix`].
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]).
    /// - `config`: Solver configuration ([`LdltConfig`]).
    ///
    /// # Returns
    /// An unfactorized [`SparseLdlt`] solver bound to `a.pattern_id()`.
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
        config: LdltConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<Src>(client, "analyze_csr_with_config")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::analyze_csr (matrix must be square)",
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

    /// Construct a GPU [`SparseLdlt`] solver from a precomputed [`SymbolicCholesky`] plan using
    /// default [`LdltConfig`] settings.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to upload metadata and allocate GPU buffers.
    /// - `symbolic`: Precomputed [`SymbolicCholesky`] factorization plan.
    ///
    /// # Returns
    /// An unfactorized [`SparseLdlt`] solver ready for [`Self::factorize`] or
    /// [`Self::factorize_device_status`].
    pub fn from_symbolic(client: &Client, symbolic: SymbolicCholesky) -> Self {
        Self::from_symbolic_with_config(client, symbolic, LdltConfig::default())
    }

    /// Construct a GPU [`SparseLdlt`] solver from a precomputed [`SymbolicCholesky`] plan and an
    /// explicit [`LdltConfig`].
    ///
    /// Uploads all static symbolic tables and pre-allocates the supernodal factor buffer
    /// `l_values`, `W_10` workspace, `D` diagonal/subdiagonal buffer, intra-supernode pivot
    /// metadata, contribution-block workspace, and solve scratch vectors on the GPU.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to upload metadata and allocate GPU buffers.
    /// - `symbolic`: Precomputed [`SymbolicCholesky`] factorization plan.
    /// - `config`: Bunch–Kaufman pivoting, regularization, supernode, and equilibration settings
    ///   ([`LdltConfig`]).
    ///
    /// # Returns
    /// An unfactorized [`SparseLdlt`] solver ready for [`Self::factorize`] or
    /// [`Self::factorize_device_status`].
    pub fn from_symbolic_with_config(
        client: &Client,
        symbolic: SymbolicCholesky,
        config: LdltConfig,
    ) -> Self {
        let n = symbolic.n;
        let num_snodes = symbolic.snodes.len();

        let perm_u32: Vec<u32> = symbolic.perm.iter().map(|&p| p as u32).collect();
        let inv_perm_u32: Vec<u32> = symbolic.inv_perm.iter().map(|&p| p as u32).collect();
        let perm_dev = upload_u32_slice(client, &perm_u32);
        let inv_perm_dev = upload_u32_slice(client, &inv_perm_u32);

        let mut meta_flat = Vec::with_capacity(num_snodes * 8);
        for sm in &symbolic.snodes {
            meta_flat.push(sm.col_start as u32);
            meta_flat.push(sm.ncols as u32);
            meta_flat.push(sm.nrows as u32);
            meta_flat.push(sm.val_offset as u32);
            meta_flat.push(sm.cb_offset as u32);
            meta_flat.push(sm.row_offset as u32);
            meta_flat.push(sm.rel_map_offset as u32);
            meta_flat.push(sm.fwd_work_offset as u32);
        }
        let snode_rows = upload_u32_slice(client, &symbolic.snode_rows_flat);
        let child_rel_maps = upload_u32_slice(client, &symbolic.child_rel_maps_flat);

        let num_levels = symbolic.level_snodes.len();

        // Reconstruct supernode level indices, parent/children links, and CB touch flags.
        let mut snode_level = vec![0usize; num_snodes];
        for (lvl, nodes) in symbolic.level_snodes.iter().enumerate() {
            for &s in nodes {
                snode_level[s] = lvl;
            }
        }
        let mut cb_touched = vec![false; num_snodes];
        let mut snode_parent = vec![usize::MAX; num_snodes];
        let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); num_snodes];
        for lvl_batches in &symbolic.level_extend_batches {
            for batch in lvl_batches {
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c = c_u32 as usize;
                    let p = p_u32 as usize;
                    snode_parent[c] = p;
                    children_of[p].push(c);
                    let cm = &symbolic.snodes[c];
                    let c_moff = cm.nrows - cm.ncols;
                    if c_moff > 0 {
                        let pm_ncols = symbolic.snodes[p].ncols;
                        let rel = &symbolic.child_rel_maps_flat
                            [cm.rel_map_offset..cm.rel_map_offset + c_moff];
                        if rel.iter().any(|&r| (r as usize) >= pm_ncols) {
                            cb_touched[p] = true;
                        }
                    }
                }
            }
        }

        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let bk_smem_cols = bk_smem_cols_for::<F>(client, use_plane);
        let bk_panel_nb = bk_panel_nb_for::<F>(client);

        let (solve_max_nodes, solve_min_roots) = (64usize, 100usize);
        let (fact_max_nodes, fact_min_roots) = (SUBTREE_MAX_NODES, SUBTREE_MIN_ROOTS);

        // Choose largest bottom cutoff K in 2..num_levels (strictly < num_levels so Schur root
        // level is never fused) for factorize subtrees (`ncols <= 32, m_off <= 64`) and
        // independently for solve subtrees (`ncols <= 32`, arbitrary `m_off`).
        let mut best_k = 0usize;
        let mut best_k_solve = 0usize;
        if num_levels >= 3 {
            let mut sub_size = vec![0usize; num_snodes];
            for l in 0..num_levels {
                for &s in &symbolic.level_snodes[l] {
                    let mut sz = 1usize;
                    for &c in &children_of[s] {
                        sz += sub_size[c];
                    }
                    sub_size[s] = sz;
                }
            }
            // Factorize subtree cutoff.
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
                if num_roots >= fact_min_roots && max_sub_nodes <= fact_max_nodes {
                    best_k = k_cand;
                } else {
                    break;
                }
            }
            // Solve subtree cutoff (no m_off cap; batched_ldlt_subtree_{fwd,bwd} stream arbitrary m_off).
            for k_cand in 2..num_levels {
                let lvl_ok = symbolic.level_snodes[k_cand - 1]
                    .iter()
                    .all(|&s| symbolic.snodes[s].ncols <= SMALL_SNODE_COLS);
                if !lvl_ok {
                    break;
                }
                if k_cand == 2 {
                    let lvl0_ok = symbolic.level_snodes[0]
                        .iter()
                        .all(|&s| symbolic.snodes[s].ncols <= SMALL_SNODE_COLS);
                    if !lvl0_ok {
                        break;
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
                if num_roots >= solve_min_roots && max_sub_nodes <= solve_max_nodes {
                    best_k_solve = k_cand;
                } else {
                    break;
                }
            }
            // Guarantee solve_start_lvl >= start_lvl so levels 0..start_lvl are always covered.
            best_k_solve = best_k_solve.max(best_k);
        }

        let mut scratch_elems = 0usize;
        let subtree = if best_k >= 2 {
            // Collect roots of fused factorize subtrees and compute DFS post-order + work estimate.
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
            let scratch_base = symbolic.cb_workspace_elems;
            let mut scratch_cursor = 0usize;
            let mut local_cb_off = vec![0usize; num_snodes];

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
                        local_cb_off[p] = scratch_base + scratch_cursor + off;
                    }
                    for &c in &children_of[p] {
                        let sc = &symbolic.snodes[c];
                        let m_off_c = sc.nrows - sc.ncols;
                        if m_off_c > 0 {
                            let c_rel_off = local_cb_off[c] - (scratch_base + scratch_cursor);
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
                        let sc = &symbolic.snodes[c];
                        if sc.nrows > sc.ncols {
                            subtree_children_flat.push(c as u32);
                            subtree_children_flat.push(local_cb_off[c] as u32);
                        }
                    }
                    let c_end = (subtree_children_flat.len() / 2) as u32;
                    let sp = &symbolic.snodes[p];
                    let dst_cb_off = if p == r {
                        sp.cb_offset
                    } else {
                        local_cb_off[p]
                    };

                    subtree_nodes_flat.push(p as u32);
                    subtree_nodes_flat
                        .push(c_start | if cb_touched[p] { 0x8000_0000u32 } else { 0u32 });
                    subtree_nodes_flat.push(c_end);
                    subtree_nodes_flat.push(dst_cb_off as u32);
                }
                let node_end = (subtree_nodes_flat.len() / 4) as u32;
                subtree_ranges_flat.push(node_start);
                subtree_ranges_flat.push(node_end);
            }

            scratch_elems = scratch_cursor;

            let nodes_base = subtree_ranges_flat.len();
            let children_base = nodes_base + subtree_nodes_flat.len();
            let mut subtree_tables_vec =
                Vec::with_capacity(children_base + subtree_children_flat.len().max(2));
            subtree_tables_vec.extend_from_slice(&subtree_ranges_flat);
            subtree_tables_vec.extend_from_slice(&subtree_nodes_flat);
            if subtree_children_flat.is_empty() {
                subtree_tables_vec.extend_from_slice(&[0u32, 0u32]);
            } else {
                subtree_tables_vec.extend_from_slice(&subtree_children_flat);
            }
            let tables_len = subtree_tables_vec.len();

            let mut st_max_k = 0usize;
            let mut st_max_moff = 0usize;
            for l in 0..best_k {
                for &s in &symbolic.level_snodes[l] {
                    let sm = &symbolic.snodes[s];
                    st_max_k = st_max_k.max(sm.ncols);
                    st_max_moff = st_max_moff.max(sm.nrows - sm.ncols);
                }
            }
            let max_k = if st_max_k <= 16 {
                16usize
            } else {
                SMALL_SNODE_COLS
            };
            let max_moff = if st_max_moff <= SMALL_SNODE_COLS {
                SMALL_SNODE_COLS
            } else {
                SMALL_CB_MOFF
            };

            Some(DeviceLdltSubtreeSchedule {
                cutoff_level: best_k,
                num_subtrees,
                nodes_base,
                children_base,
                tables_len,
                subtree_tables: upload_u32_slice(client, &subtree_tables_vec),
                max_k,
                max_moff,
            })
        } else {
            None
        };

        let mut subtree_bnd_len = 0usize;
        let mut subtree_bnd_by_target: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let solve_subtree = if best_k_solve >= 2 {
            let mut solve_raw: Vec<(usize, usize, Vec<usize>)> = Vec::new();
            for l in 0..best_k_solve {
                for &r in &symbolic.level_snodes[l] {
                    let p = snode_parent[r];
                    if p == usize::MAX || snode_level[p] >= best_k_solve {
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
                                sm.ncols * sm.nrows
                            })
                            .sum();
                        solve_raw.push((work, r, post));
                    }
                }
            }
            solve_raw.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

            let num_subtrees = solve_raw.len();
            let mut solve_ranges_flat = Vec::<u32>::with_capacity(num_subtrees * 2);
            let mut solve_nodes_flat = Vec::<u32>::new();
            let mut bnd_cursor = 0usize;

            for (_, r, post) in &solve_raw {
                let sr = &symbolic.snodes[*r];
                let t_col_max = sr.col_start + sr.ncols;
                #[cfg(debug_assertions)]
                let t_col_min = post
                    .iter()
                    .map(|&u| symbolic.snodes[u].col_start)
                    .min()
                    .unwrap_or(0);

                let solve_node_start = (solve_nodes_flat.len() / 3) as u32;
                for &p in post {
                    let sp = &symbolic.snodes[p];
                    let m_off = sp.nrows - sp.ncols;
                    let off_rows = &symbolic.snode_rows_flat
                        [sp.row_offset + sp.ncols..sp.row_offset + sp.nrows];
                    let internal_count =
                        off_rows.partition_point(|&row| (row as usize) < t_col_max);
                    #[cfg(debug_assertions)]
                    debug_assert!(
                        off_rows[..internal_count]
                            .iter()
                            .all(|&row| (row as usize) >= t_col_min)
                    );
                    let bnd_off = bnd_cursor;
                    for &g_row in &off_rows[internal_count..m_off] {
                        subtree_bnd_by_target
                            .entry(g_row)
                            .or_default()
                            .push(bnd_cursor as u32);
                        bnd_cursor += 1;
                    }
                    solve_nodes_flat.push(p as u32);
                    solve_nodes_flat.push(internal_count as u32);
                    solve_nodes_flat.push(bnd_off as u32);
                }
                let solve_node_end = (solve_nodes_flat.len() / 3) as u32;
                solve_ranges_flat.push(solve_node_start);
                solve_ranges_flat.push(solve_node_end);
            }

            subtree_bnd_len = bnd_cursor;
            let solve_nodes_base = solve_ranges_flat.len();
            let mut solve_tables_vec =
                Vec::with_capacity(solve_nodes_base + solve_nodes_flat.len());
            solve_tables_vec.extend_from_slice(&solve_ranges_flat);
            solve_tables_vec.extend_from_slice(&solve_nodes_flat);
            let solve_tables_len = solve_tables_vec.len();

            let mut fwd_target_rows_vec = Vec::with_capacity(subtree_bnd_by_target.len());
            let mut fwd_row_ptr_vec = Vec::with_capacity(subtree_bnd_by_target.len() + 1);
            let mut fwd_src_indices_vec = Vec::with_capacity(bnd_cursor);
            fwd_row_ptr_vec.push(0u32);
            for (&row, srcs) in &subtree_bnd_by_target {
                fwd_target_rows_vec.push(row);
                fwd_src_indices_vec.extend_from_slice(srcs);
                fwd_row_ptr_vec.push(fwd_src_indices_vec.len() as u32);
            }
            let fwd_num_targets = fwd_target_rows_vec.len();
            let fwd_src_len = fwd_src_indices_vec.len();

            Some(DeviceLdltSolveSubtreeSchedule {
                cutoff_level: best_k_solve,
                num_subtrees,
                solve_nodes_base,
                solve_tables_len,
                subtree_solve_tables: upload_u32_slice(client, &solve_tables_vec),
                fwd_target_rows: upload_u32_slice(client, &fwd_target_rows_vec),
                fwd_row_ptr: upload_u32_slice(client, &fwd_row_ptr_vec),
                fwd_src_indices: upload_u32_slice(client, &fwd_src_indices_vec),
                fwd_num_targets,
                fwd_src_len,
            })
        } else {
            None
        };

        let start_lvl = subtree.as_ref().map_or(0, |s| s.cutoff_level);
        let solve_start_lvl = solve_subtree.as_ref().map_or(0, |s| s.cutoff_level);

        // Per-level W_10 offsets (reusable across levels; skip fused bottom levels `0..start_lvl`).
        let mut snode_w_off_vec = vec![0u32; num_snodes];
        let mut max_level_w = 0usize;
        for level_s in &symbolic.level_snodes[start_lvl..] {
            let mut off = 0usize;
            for &s in level_s {
                let sm = &symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                snode_w_off_vec[s] = off as u32;
                off += m_off * sm.ncols;
            }
            max_level_w = max_level_w.max(off);
        }
        let snode_w_off = upload_u32_slice(client, &snode_w_off_vec);

        let a_to_l_count = symbolic.a_to_l_src.len();
        let a_to_l_src = upload_u32_slice(client, &symbolic.a_to_l_src);
        let a_to_l_dst = upload_u32_slice(client, &symbolic.a_to_l_dst);
        let l_init_src = if symbolic.l_total_elems > 0 && symbolic.l_total_elems <= 2_000_000 {
            let mut tbl = vec![0xffff_ffffu32; symbolic.l_total_elems];
            let mut unique = true;
            for (&src, &dst) in symbolic.a_to_l_src.iter().zip(symbolic.a_to_l_dst.iter()) {
                let d = dst as usize;
                if d >= tbl.len() || tbl[d] != 0xffff_ffffu32 {
                    unique = false;
                    break;
                }
                tbl[d] = src;
            }
            if unique {
                Some(upload_u32_slice(client, &tbl))
            } else {
                None
            }
        } else {
            None
        };

        let mut levels = Vec::with_capacity(num_levels);
        let mut max_bk_w_elems = 1usize;
        let mut max_bk_panels = 1usize;
        let empty_u32 = upload_u32_slice(client, &[]);
        for lvl_idx in 0..num_levels {
            if lvl_idx < start_lvl {
                // Bottom levels `0..start_lvl` are handled by the fused subtree factorize & solve kernels.
                levels.push(LdltLevelPlan {
                    small_ext_panel: None,
                    ext_smem_panel: None,
                    zero_chunks: None,
                    extend_small: None,
                    extend_large_batches: Vec::new(),
                    bk_small: None,
                    bk_smem_panel: None,
                    bk_large: None,
                    offdiag_tiled: None,
                    schur16_batched: None,
                    schur_batched: None,
                    schur64_batched: None,
                    schur_large: Vec::new(),
                    solve_small_snodes: None,
                    solve_med_trsv: None,
                    solve_huge_trsv: Vec::new(),
                    solve_fwd_gemv_tiles: None,
                    solve_bwd_gemv_tiles: None,
                    fwd_target_rows: empty_u32.clone(),
                    fwd_row_ptr: empty_u32.clone(),
                    fwd_src_indices: empty_u32.clone(),
                    fwd_num_targets: 0,
                    fwd_src_len: 0,
                });
                continue;
            }

            let snodes_in_lvl = &symbolic.level_snodes[lvl_idx];
            let is_schur_root_lvl = symbolic.schur_dim > 0 && lvl_idx + 1 == num_levels;

            // Partition extend-add into small parent-centric (c_moff <= PARENT_EXTEND_MAX_MOFF)
            // vs tiled large rank batches first, so CB zeroing can be fused into parent extend-add,
            // `batched_ldlt_small_ext_panel_kernel`, or `batched_ldlt_ext_smem_panel_kernel`.
            let mut small_by_parent: BTreeMap<usize, (bool, Vec<u32>)> = BTreeMap::new();
            let mut extend_large_batches = Vec::new();
            for batch in &symbolic.level_extend_batches[lvl_idx] {
                let mut large_tiles = Vec::new();
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c = c_u32 as usize;
                    let p = p_u32 as usize;
                    let cm = &symbolic.snodes[c];
                    let c_moff = cm.nrows - cm.ncols;
                    if c_moff == 0 {
                        continue;
                    }
                    if c_moff <= PARENT_EXTEND_MAX_MOFF {
                        small_by_parent
                            .entry(p)
                            .or_insert_with(|| (false, Vec::new()))
                            .1
                            .push(c_u32);
                    } else {
                        let nb = c_moff.div_ceil(16);
                        for bi in 0..nb {
                            for bj in 0..=bi {
                                large_tiles.push(c_u32);
                                large_tiles.push(p_u32);
                                large_tiles.push((bi * 16) as u32);
                                large_tiles.push((bj * 16) as u32);
                            }
                        }
                    }
                }
                if !large_tiles.is_empty() {
                    let nt = large_tiles.len() / 4;
                    extend_large_batches.push((upload_u32_slice(client, &large_tiles), nt));
                }
            }

            let level_max_moff = snodes_in_lvl
                .iter()
                .map(|&s| symbolic.snodes[s].nrows - symbolic.snodes[s].ncols)
                .max()
                .unwrap_or(0);
            let all_small_ncols = !snodes_in_lvl.is_empty()
                && snodes_in_lvl
                    .iter()
                    .all(|&s| symbolic.snodes[s].ncols <= SMALL_SNODE_COLS);
            let has_gt_small = snodes_in_lvl
                .iter()
                .any(|&s| symbolic.snodes[s].ncols > SMALL_SNODE_COLS);
            let all_le_smem_cols = !snodes_in_lvl.is_empty()
                && snodes_in_lvl
                    .iter()
                    .all(|&s| symbolic.snodes[s].ncols <= bk_smem_cols);

            // Mega-fuse CB zero + parent extend-add + BK32 + offdiag (+ Schur when max_moff <= 64)
            // whenever every supernode on the level has ncols <= 32, every child has
            // c_moff <= PARENT_EXTEND_MAX_MOFF, and level_max_moff <= 256.
            let can_small_ext_panel = !is_schur_root_lvl
                && all_small_ncols
                && extend_large_batches.is_empty()
                && level_max_moff <= 256;

            // Fuse CB zero + parent extend-add + all-in-SMEM BK panel for upper levels where
            // every supernode fits in `bk_smem_cols`, every child fits in `PARENT_EXTEND_MAX_MOFF`,
            // and at least one child contributes to the level.
            let can_ext_smem_panel = !can_small_ext_panel
                && !is_schur_root_lvl
                && has_gt_small
                && all_le_smem_cols
                && extend_large_batches.is_empty()
                && !small_by_parent.is_empty()
                && level_max_moff <= BATCHED_SCHUR_MAX_MOFF;

            let (small_ext_panel, ext_smem_panel, zero_chunks, extend_small) =
                if can_small_ext_panel {
                    let count = snodes_in_lvl.len();
                    let level_max_k = snodes_in_lvl
                        .iter()
                        .map(|&s| symbolic.snodes[s].ncols)
                        .max()
                        .unwrap_or(0);
                    let max_k = if level_max_k <= 16 {
                        16usize
                    } else if level_max_k <= 24 {
                        24usize
                    } else {
                        SMALL_SNODE_COLS
                    };
                    let base_threads = small_ext_threads_for::<F>(client, use_plane, max_k);
                    let fuse_schur = level_max_moff <= SMALL_CB_MOFF
                        || (size_of::<F>() < 8
                            && max_k <= 16
                            && base_threads >= 128
                            && level_max_moff <= SMALL_CB_MOFF_K16);
                    let num_threads =
                        if !fuse_schur && use_plane && count <= 64 && base_threads == 128 {
                            256usize
                        } else {
                            base_threads
                        };
                    let kids_base = count * 4;
                    let mut parent_meta_vec = Vec::with_capacity(kids_base);
                    let mut child_pairs_raw: Vec<(u32, usize, usize)> = Vec::new();
                    for &s in snodes_in_lvl {
                        let c_start = child_pairs_raw.len() as u32;
                        if let Some((_, kids)) = small_by_parent.get(&s) {
                            for &c_u32 in kids {
                                let cm = &symbolic.snodes[c_u32 as usize];
                                let c_moff = cm.nrows - cm.ncols;
                                child_pairs_raw.push((c_u32, cm.rel_map_offset, c_moff));
                            }
                        }
                        let c_end = child_pairs_raw.len() as u32;
                        parent_meta_vec
                            .push((s as u32) | if cb_touched[s] { 0x8000_0000u32 } else { 0u32 });
                        parent_meta_vec.push(c_start);
                        parent_meta_vec.push(c_end);
                        parent_meta_vec.push(snode_w_off_vec[s]);
                    }
                    let num_kids = child_pairs_raw.len();
                    let rel_base = kids_base + num_kids.max(1) * 2;
                    let mut pairs_vec = Vec::with_capacity(num_kids.max(1) * 2);
                    let mut rel_vec = Vec::new();
                    for (c_u32, src_off, c_moff) in child_pairs_raw {
                        let dst_rel_off = rel_base + rel_vec.len();
                        pairs_vec.push(c_u32);
                        pairs_vec.push(dst_rel_off as u32);
                        rel_vec.extend_from_slice(
                            &symbolic.child_rel_maps_flat[src_off..src_off + c_moff],
                        );
                    }
                    if pairs_vec.is_empty() {
                        pairs_vec.extend_from_slice(&[0u32, 0u32]);
                    }
                    let mut ext_tables_vec = Vec::with_capacity(rel_base + rel_vec.len());
                    ext_tables_vec.extend_from_slice(&parent_meta_vec);
                    ext_tables_vec.extend_from_slice(&pairs_vec);
                    ext_tables_vec.extend_from_slice(&rel_vec);
                    let tables_len = ext_tables_vec.len();
                    (
                        Some(LdltSmallExtPanelPlan {
                            ext_tables: upload_u32_slice(client, &ext_tables_vec),
                            tables_len,
                            kids_base,
                            count,
                            num_threads,
                            fuse_schur,
                            max_k,
                        }),
                        None,
                        None,
                        None,
                    )
                } else if can_ext_smem_panel {
                    let count = snodes_in_lvl.len();
                    let kids_base = count * 4;
                    let mut parent_meta_vec = Vec::with_capacity(kids_base);
                    let mut child_pairs_raw: Vec<(u32, usize, usize)> = Vec::new();
                    for &s in snodes_in_lvl {
                        let c_start = child_pairs_raw.len() as u32;
                        if let Some((_, kids)) = small_by_parent.get(&s) {
                            for &c_u32 in kids {
                                let cm = &symbolic.snodes[c_u32 as usize];
                                let c_moff = cm.nrows - cm.ncols;
                                child_pairs_raw.push((c_u32, cm.rel_map_offset, c_moff));
                            }
                        }
                        let c_end = child_pairs_raw.len() as u32;
                        parent_meta_vec
                            .push((s as u32) | if cb_touched[s] { 0x8000_0000u32 } else { 0u32 });
                        parent_meta_vec.push(c_start);
                        parent_meta_vec.push(c_end);
                        parent_meta_vec.push(snode_w_off_vec[s]);
                    }
                    let num_kids = child_pairs_raw.len();
                    let rel_base = kids_base + num_kids.max(1) * 2;
                    let mut pairs_vec = Vec::with_capacity(num_kids.max(1) * 2);
                    let mut rel_vec = Vec::new();
                    for (c_u32, src_off, c_moff) in child_pairs_raw {
                        let dst_rel_off = rel_base + rel_vec.len();
                        pairs_vec.push(c_u32);
                        pairs_vec.push(dst_rel_off as u32);
                        rel_vec.extend_from_slice(
                            &symbolic.child_rel_maps_flat[src_off..src_off + c_moff],
                        );
                    }
                    if pairs_vec.is_empty() {
                        pairs_vec.extend_from_slice(&[0u32, 0u32]);
                    }
                    let mut ext_tables_vec = Vec::with_capacity(rel_base + rel_vec.len());
                    ext_tables_vec.extend_from_slice(&parent_meta_vec);
                    ext_tables_vec.extend_from_slice(&pairs_vec);
                    ext_tables_vec.extend_from_slice(&rel_vec);
                    let tables_len = ext_tables_vec.len();
                    let max_k = snodes_in_lvl
                        .iter()
                        .map(|&s| symbolic.snodes[s].ncols)
                        .max()
                        .unwrap_or(0);
                    let sc = choose_bk_smem_cols(max_k, bk_smem_cols);
                    // Keep multi-CTA tiled offdiag (`batched_ldlt_offdiag_tiled_kernel`) on upper
                    // levels: fusing 96-128 row TRSMs onto 1-4 CTAs serializes across SMs.
                    let fuse_offdiag = false;
                    (
                        None,
                        Some(LdltExtSmemPanelPlan {
                            ext_tables: upload_u32_slice(client, &ext_tables_vec),
                            tables_len,
                            kids_base,
                            count,
                            smem_cols: sc,
                            fuse_offdiag,
                        }),
                        None,
                        None,
                    )
                } else {
                    // Coalesce remaining contribution-block zero ranges for touched supernodes that were
                    // not fused into `extend_small`. Untouched supernodes use overwrite mode in Schur.
                    let mut ranges: Vec<(usize, usize)> = Vec::new();
                    for &s in snodes_in_lvl {
                        let sm = &symbolic.snodes[s];
                        let m_off = sm.nrows - sm.ncols;
                        if m_off > 0 && cb_touched[s] {
                            if let Some((zero_cb, _)) = small_by_parent.get_mut(&s)
                                && m_off <= 256
                            {
                                *zero_cb = true;
                            } else if !small_by_parent.is_empty() && m_off <= 128 {
                                small_by_parent.insert(s, (true, Vec::new()));
                            } else {
                                ranges.push((sm.cb_offset, sm.cb_offset + m_off * m_off));
                            }
                        }
                    }
                    ranges.sort_unstable();
                    let mut chunks_u32 = Vec::new();
                    for (start, end) in ranges {
                        let mut cur = start;
                        while cur < end {
                            let len = (end - cur).min(ZERO_CHUNK_ELEMS);
                            chunks_u32.push(cur as u32);
                            chunks_u32.push(len as u32);
                            cur += len;
                        }
                    }
                    let zero_chunks = if chunks_u32.is_empty() {
                        None
                    } else {
                        let cnt = chunks_u32.len() / 2;
                        Some((upload_u32_slice(client, &chunks_u32), cnt))
                    };

                    let extend_small = if small_by_parent.is_empty() {
                        None
                    } else {
                        let mut p_meta_vec = Vec::with_capacity(small_by_parent.len() * 3);
                        let mut c_ids_vec = Vec::new();
                        for (p, (zero_cb, children)) in small_by_parent {
                            p_meta_vec
                                .push((p as u32) | if zero_cb { 0x8000_0000u32 } else { 0u32 });
                            p_meta_vec.push(c_ids_vec.len() as u32);
                            p_meta_vec.push(children.len() as u32);
                            c_ids_vec.extend_from_slice(&children);
                        }
                        let np = p_meta_vec.len() / 3;
                        let nc = c_ids_vec.len();
                        Some(ParentExtendPlan {
                            parent_meta: upload_u32_slice(client, &p_meta_vec),
                            child_ids: upload_u32_slice(client, &c_ids_vec),
                            num_parents: np,
                            num_children: nc,
                        })
                    };
                    (None, None, zero_chunks, extend_small)
                };

            let schur_fused_in_ext = small_ext_panel.as_ref().is_some_and(|p| p.fuse_schur);

            let mut bk_small_ids = Vec::new();
            let mut bk_small_max_moff = 0usize;
            let mut bk_smem_panel_ids = Vec::new();
            let mut bk_large_ids = Vec::new();
            let mut offdiag_tiled_flat = Vec::new();
            let mut schur16_tiles = Vec::new();
            let mut schur_tiles = Vec::new();
            let mut schur64_tiles = Vec::new();
            let mut schur_large = Vec::new();
            let mut solve_small_ids = Vec::new();
            let mut solve_med_trsv_ids = Vec::new();
            let mut solve_huge_trsv = Vec::new();
            let mut solve_fwd_gemv_flat = Vec::new();
            let mut solve_bwd_gemv_flat = Vec::new();

            if !is_schur_root_lvl {
                let mut level_schur32_tiles = 0usize;
                let mut level_schur64_tiles = 0usize;
                let mut has_large_batched_schur = false;
                let mut all_batched_gt_64 = true;
                for &s in snodes_in_lvl {
                    let sm = &symbolic.snodes[s];
                    let m_off = sm.nrows - sm.ncols;
                    if m_off > 0 && m_off <= BATCHED_SCHUR_MAX_MOFF {
                        let nb32 = m_off.div_ceil(SMALL_SNODE_COLS);
                        level_schur32_tiles += nb32 * (nb32 + 1) / 2;
                        if m_off <= SCHUR64_TILE {
                            all_batched_gt_64 = false;
                        } else {
                            let nb = m_off.div_ceil(SCHUR64_TILE);
                            level_schur64_tiles += nb * (nb + 1) / 2;
                            if m_off > 256 {
                                has_large_batched_schur = true;
                            }
                        }
                    }
                }
                let use_schur64_lvl =
                    (level_schur64_tiles >= 64 && all_batched_gt_64) || has_large_batched_schur;
                let use_schur16_lvl = !use_schur64_lvl && level_schur32_tiles <= 128;
                let offdiag_fused_in_ext = ext_smem_panel.as_ref().is_some_and(|p| p.fuse_offdiag);

                let build_solve = lvl_idx >= solve_start_lvl;

                for &s in snodes_in_lvl {
                    let sm = &symbolic.snodes[s];
                    let m_off = sm.nrows - sm.ncols;
                    let w_off = snode_w_off_vec[s] as usize;

                    // Factorize panel + offdiag classification (skipped when handled by small_ext_panel).
                    if small_ext_panel.is_none() {
                        if !has_gt_small && sm.ncols <= SMALL_SNODE_COLS {
                            bk_small_ids.push(s as u32);
                            bk_small_max_moff = bk_small_max_moff.max(m_off);
                        } else {
                            if ext_smem_panel.is_none() {
                                if sm.ncols <= bk_smem_cols {
                                    bk_smem_panel_ids.push(s as u32);
                                } else {
                                    bk_large_ids.push(s);
                                }
                            }
                            if m_off > 0 && !offdiag_fused_in_ext {
                                let mut r0 = 0usize;
                                while r0 < m_off {
                                    offdiag_tiled_flat.push(s as u32);
                                    offdiag_tiled_flat.push(r0 as u32);
                                    r0 += 16;
                                }
                            }
                        }
                    }

                    // Solve classification (only for levels >= solve_start_lvl).
                    if build_solve {
                        if !has_gt_small && sm.ncols <= SMALL_SNODE_COLS {
                            solve_small_ids.push(s as u32);
                        } else if sm.ncols <= SOLVE_TRSV_MAX_COLS {
                            solve_med_trsv_ids.push(s as u32);
                            // `batched_ldlt_trsv_kernel` fuses fwd & bwd GEMV for m_off <= 256.
                            if m_off > SOLVE_MED_FUSE_MAX_MOFF {
                                let mut fr0 = 0usize;
                                while fr0 < m_off {
                                    solve_fwd_gemv_flat.push(s as u32);
                                    solve_fwd_gemv_flat.push(fr0 as u32);
                                    fr0 += SOLVE_FWD_GEMV_ROWS;
                                }
                                let mut bc0 = 0usize;
                                while bc0 < sm.ncols {
                                    solve_bwd_gemv_flat.push(s as u32);
                                    solve_bwd_gemv_flat.push(bc0 as u32);
                                    bc0 += SOLVE_BWD_GEMV_COLS;
                                }
                            }
                        } else {
                            solve_huge_trsv.push(s);
                            if m_off > 0 {
                                let mut fr0 = 0usize;
                                while fr0 < m_off {
                                    solve_fwd_gemv_flat.push(s as u32);
                                    solve_fwd_gemv_flat.push(fr0 as u32);
                                    fr0 += SOLVE_FWD_GEMV_ROWS;
                                }
                                let mut bc0 = 0usize;
                                while bc0 < sm.ncols {
                                    solve_bwd_gemv_flat.push(s as u32);
                                    solve_bwd_gemv_flat.push(bc0 as u32);
                                    bc0 += SOLVE_BWD_GEMV_COLS;
                                }
                            }
                        }
                    }

                    // Schur complement update (skipped when fused inside small_ext_panel).
                    if m_off > 0 && !schur_fused_in_ext {
                        let overwrite = !cb_touched[s];
                        if m_off <= BATCHED_SCHUR_MAX_MOFF {
                            let s_enc = (s as u32) | if overwrite { 0x8000_0000u32 } else { 0u32 };
                            if use_schur64_lvl && m_off > SCHUR64_TILE {
                                let nb = m_off.div_ceil(SCHUR64_TILE);
                                for bi in 0..nb {
                                    for bj in 0..=bi {
                                        schur64_tiles.push(s_enc);
                                        schur64_tiles.push(bi as u32);
                                        schur64_tiles.push(bj as u32);
                                    }
                                }
                            } else if use_schur16_lvl {
                                let nb = m_off.div_ceil(SCHUR16_TILE);
                                for bi in 0..nb {
                                    for bj in 0..=bi {
                                        schur16_tiles.push(s_enc);
                                        schur16_tiles.push(bi as u32);
                                        schur16_tiles.push(bj as u32);
                                    }
                                }
                            } else {
                                let nb = m_off.div_ceil(SMALL_SNODE_COLS);
                                for bi in 0..nb {
                                    for bj in 0..=bi {
                                        schur_tiles.push(s_enc);
                                        schur_tiles.push(bi as u32);
                                        schur_tiles.push(bj as u32);
                                    }
                                }
                            }
                        } else {
                            schur_large.push((s, w_off, overwrite));
                        }
                    }
                }
            }

            let bk_small = if bk_small_ids.is_empty() {
                None
            } else {
                let cnt = bk_small_ids.len();
                let num_threads = bk_small_threads_for::<F>(client, bk_small_max_moff);
                Some((upload_u32_slice(client, &bk_small_ids), cnt, num_threads))
            };
            let bk_smem_panel = if bk_smem_panel_ids.is_empty() {
                None
            } else {
                let cnt = bk_smem_panel_ids.len();
                let max_k = bk_smem_panel_ids
                    .iter()
                    .map(|&s| symbolic.snodes[s as usize].ncols)
                    .max()
                    .unwrap_or(0);
                let sc = choose_bk_smem_cols(max_k, bk_smem_cols);
                Some((upload_u32_slice(client, &bk_smem_panel_ids), cnt, sc))
            };
            let bk_panel_cols = bk_panel_nb + 2;
            let bk_large = if bk_large_ids.is_empty() {
                None
            } else {
                let num_panels = bk_large_ids.len();
                max_bk_panels = max_bk_panels.max(num_panels);
                let mut panel_meta_vec = Vec::with_capacity(num_panels * 2);
                let mut w_off_cur = 0usize;
                let mut lvl_max_k = 0usize;
                for &s in &bk_large_ids {
                    let k = symbolic.snodes[s].ncols;
                    panel_meta_vec.push(s as u32);
                    panel_meta_vec.push(w_off_cur as u32);
                    w_off_cur += k * bk_panel_cols;
                    lvl_max_k = lvl_max_k.max(k);
                }
                max_bk_w_elems = max_bk_w_elems.max(w_off_cur);
                let mut steps = Vec::new();
                let mut finish_j0 = None;
                let mut j0 = 0usize;
                while j0 < lvl_max_k {
                    if lvl_max_k - j0 <= bk_smem_cols {
                        finish_j0 = Some(j0);
                        break;
                    }
                    let mut max_trail = 0usize;
                    for &s in &bk_large_ids {
                        let k = symbolic.snodes[s].ncols;
                        let t_start = j0 + bk_panel_nb;
                        if t_start < k {
                            max_trail = max_trail.max(k - t_start);
                        }
                    }
                    let use_tile16 = max_trail > 0 && max_trail <= BK_TRAIL16_MAX_TRAIL;
                    let tile_dim = if use_tile16 {
                        16usize
                    } else {
                        SMALL_SNODE_COLS
                    };
                    let mut step_tiles = Vec::new();
                    for (bidx, &s) in bk_large_ids.iter().enumerate() {
                        let k = symbolic.snodes[s].ncols;
                        let t_start = j0 + bk_panel_nb;
                        if t_start < k {
                            let trail = k - t_start;
                            let nb = trail.div_ceil(tile_dim);
                            for bi in 0..nb {
                                for bj in 0..=bi {
                                    step_tiles.push(bidx as u32);
                                    step_tiles.push(bi as u32);
                                    step_tiles.push(bj as u32);
                                }
                            }
                        }
                    }
                    let trailing = if step_tiles.is_empty() {
                        None
                    } else {
                        let nt = step_tiles.len() / 3;
                        let kind = if use_tile16 {
                            BkTrailingKind::Tile16
                        } else {
                            BkTrailingKind::Tile32
                        };
                        Some((upload_u32_slice(client, &step_tiles), nt, kind))
                    };
                    steps.push((j0, trailing));
                    j0 += bk_panel_nb;
                }
                let finish_smem_cols = finish_j0
                    .map(|fj0| choose_bk_smem_cols(lvl_max_k.saturating_sub(fj0), bk_smem_cols))
                    .unwrap_or(bk_smem_cols);
                Some(BkLargeLevelPlan {
                    panel_meta: upload_u32_slice(client, &panel_meta_vec),
                    num_panels,
                    steps,
                    finish_j0,
                    finish_smem_cols,
                })
            };
            let offdiag_tiled = if offdiag_tiled_flat.is_empty() {
                None
            } else {
                let nt = offdiag_tiled_flat.len() / 2;
                Some((upload_u32_slice(client, &offdiag_tiled_flat), nt))
            };
            let schur16_batched = if schur16_tiles.is_empty() {
                None
            } else {
                let nt = schur16_tiles.len() / 3;
                Some((upload_u32_slice(client, &schur16_tiles), nt))
            };
            let schur_batched = if schur_tiles.is_empty() {
                None
            } else {
                let nt = schur_tiles.len() / 3;
                Some((upload_u32_slice(client, &schur_tiles), nt))
            };
            let schur64_batched = if schur64_tiles.is_empty() {
                None
            } else {
                let nt = schur64_tiles.len() / 3;
                Some((upload_u32_slice(client, &schur64_tiles), nt))
            };
            let solve_small_snodes = if solve_small_ids.is_empty() {
                None
            } else {
                let cnt = solve_small_ids.len();
                Some((upload_u32_slice(client, &solve_small_ids), cnt))
            };
            let solve_med_trsv = if solve_med_trsv_ids.is_empty() {
                None
            } else {
                let cnt = solve_med_trsv_ids.len();
                Some((upload_u32_slice(client, &solve_med_trsv_ids), cnt))
            };
            let solve_fwd_gemv_tiles = if solve_fwd_gemv_flat.is_empty() {
                None
            } else {
                let nt = solve_fwd_gemv_flat.len() / 2;
                Some((upload_u32_slice(client, &solve_fwd_gemv_flat), nt))
            };
            let solve_bwd_gemv_tiles = if solve_bwd_gemv_flat.is_empty() {
                None
            } else {
                let nt = solve_bwd_gemv_flat.len() / 2;
                Some((upload_u32_slice(client, &solve_bwd_gemv_flat), nt))
            };

            let (fwd_target_rows, fwd_row_ptr, fwd_src_indices, fwd_num_targets, fwd_src_len) =
                if lvl_idx >= solve_start_lvl {
                    let fg = &symbolic.level_fwd_gathers[lvl_idx];
                    (
                        upload_u32_slice(client, &fg.target_rows),
                        upload_u32_slice(client, &fg.row_ptr),
                        upload_u32_slice(client, &fg.src_indices),
                        fg.target_rows.len(),
                        fg.src_indices.len(),
                    )
                } else {
                    (
                        empty_u32.clone(),
                        empty_u32.clone(),
                        empty_u32.clone(),
                        0,
                        0,
                    )
                };

            levels.push(LdltLevelPlan {
                small_ext_panel,
                ext_smem_panel,
                zero_chunks,
                extend_small,
                extend_large_batches,
                bk_small,
                bk_smem_panel,
                bk_large,
                offdiag_tiled,
                schur16_batched,
                schur_batched,
                schur64_batched,
                schur_large,
                solve_small_snodes,
                solve_med_trsv,
                solve_huge_trsv,
                solve_fwd_gemv_tiles,
                solve_bwd_gemv_tiles,
                fwd_target_rows,
                fwd_row_ptr,
                fwd_src_indices,
                fwd_num_targets,
                fwd_src_len,
            });
        }

        let solve_fast_fused = symbolic.schur_dim == 0
            && levels[solve_start_lvl..].iter().all(|lvl| {
                lvl.solve_huge_trsv.is_empty()
                    && lvl.solve_fwd_gemv_tiles.is_none()
                    && lvl.solve_bwd_gemv_tiles.is_none()
            });
        let (solve_root_fused, solve_root_ids) =
            if solve_fast_fused && num_levels > 0 && solve_start_lvl < num_levels {
                let top_snodes = &symbolic.level_snodes[num_levels - 1];
                let ok = !top_snodes.is_empty()
                    && top_snodes.iter().all(|&s| {
                        let sm = &symbolic.snodes[s];
                        sm.ncols >= 1 && sm.ncols <= SOLVE_TRSV_MAX_COLS && sm.nrows == sm.ncols
                    });
                if ok {
                    let ids: Vec<u32> = top_snodes.iter().map(|&s| s as u32).collect();
                    let cnt = ids.len();
                    (true, Some((upload_u32_slice(client, &ids), cnt)))
                } else {
                    (false, None)
                }
            } else {
                (false, None)
            };

        let mut pull_fwd_cursor = subtree_bnd_len;
        let (fwd_pull_tables, fwd_pull_src_base, fwd_pull_tables_len, solve_apex) =
            if solve_fast_fused {
                let mut pull_by_row: Vec<Vec<u32>> = vec![Vec::new(); n];
                for (&row, srcs) in &subtree_bnd_by_target {
                    pull_by_row[row as usize].extend_from_slice(srcs);
                }
                for lvl_idx in solve_start_lvl..num_levels {
                    for &s in &symbolic.level_snodes[lvl_idx] {
                        let sm = &symbolic.snodes[s];
                        let m_off = sm.nrows - sm.ncols;
                        if m_off > 0 {
                            let fwd_off = pull_fwd_cursor;
                            meta_flat[s * 8 + 7] = fwd_off as u32;
                            let off_rows = &symbolic.snode_rows_flat
                                [sm.row_offset + sm.ncols..sm.row_offset + sm.nrows];
                            for (r, &g_row) in off_rows.iter().enumerate() {
                                pull_by_row[g_row as usize].push((fwd_off + r) as u32);
                            }
                            pull_fwd_cursor += m_off;
                        }
                    }
                }
                let total_srcs: usize = pull_by_row.iter().map(|v| v.len()).sum();
                let src_base = n + 1;
                let mut tables = Vec::with_capacity(src_base + total_srcs.max(1));
                let mut acc = 0u32;
                tables.push(0u32);
                for srcs in &pull_by_row {
                    acc += srcs.len() as u32;
                    tables.push(acc);
                }
                for srcs in &pull_by_row {
                    tables.extend_from_slice(srcs);
                }
                if total_srcs == 0 {
                    tables.push(0u32);
                }
                let len = tables.len();

                // Build fused multi-level apex solve plan (walking top-down from root).
                let apex_plan = if solve_root_fused
                    && num_levels >= 2
                    && solve_start_lvl + 1 < num_levels
                {
                    let is_f64 = size_of::<F>() >= 8;
                    let (max_level_snodes, max_nodes, max_cum_nnz, per_launch_budget) = if is_f64 {
                        (16usize, 40usize, 140_000usize, 16_000usize)
                    } else {
                        (16usize, 40usize, 180_000usize, 24_000usize)
                    };

                    let mut apex_start = num_levels - 1;
                    let root_snodes = &symbolic.level_snodes[num_levels - 1];
                    let mut cum_nodes = root_snodes.len();
                    let mut cum_nnz: usize = root_snodes
                        .iter()
                        .map(|&s| {
                            let sm = &symbolic.snodes[s];
                            sm.ncols * (sm.ncols + 1) / 2
                        })
                        .sum();

                    let mut lvl = num_levels - 1;
                    while lvl > solve_start_lvl {
                        lvl -= 1;
                        let snodes = &symbolic.level_snodes[lvl];
                        if snodes.is_empty() {
                            apex_start = lvl;
                            continue;
                        }
                        if snodes.len() > max_level_snodes {
                            break;
                        }
                        let mut ok = true;
                        let mut has_small = false;
                        let mut has_med = false;
                        let mut lvl_nnz = 0usize;
                        let mut small_cnt = 0usize;
                        let mut max_small_nnz = 0usize;
                        let mut med_nnz = 0usize;
                        let mut max_med_nnz = 0usize;
                        let level_small_cap = if snodes.len() >= 4 {
                            SOLVE_APEX_SMALL_COLS
                        } else {
                            SMALL_SNODE_COLS
                        };
                        for &s in snodes {
                            let sm = &symbolic.snodes[s];
                            let k = sm.ncols;
                            let m_off = sm.nrows - k;
                            if k == 0 || k > SOLVE_TRSV_MAX_COLS {
                                ok = false;
                                break;
                            }
                            let node_nnz = k * (k + 1) / 2 + k * m_off;
                            if k <= level_small_cap {
                                has_small = true;
                                small_cnt += 1;
                                if node_nnz > max_small_nnz {
                                    max_small_nnz = node_nnz;
                                }
                            } else {
                                if m_off > SOLVE_MED_FUSE_MAX_MOFF {
                                    ok = false;
                                    break;
                                }
                                has_med = true;
                                med_nnz += node_nnz;
                                if node_nnz > max_med_nnz {
                                    max_med_nnz = node_nnz;
                                }
                            }
                            lvl_nnz += node_nnz;
                        }
                        if !ok {
                            break;
                        }
                        // Up to 8 small supernodes run in parallel across the apex CTA's 8 warps.
                        let small_waves = small_cnt.div_ceil(8);
                        let small_extra = if small_waves <= 1 {
                            0usize
                        } else {
                            (small_waves - 1) * max_small_nnz
                        };
                        let med_extra = med_nnz.saturating_sub(max_med_nnz);
                        let extra_nnz = small_extra + med_extra;
                        let launches_saved = (if has_small { 2usize } else { 0 })
                            + (if has_med { 2usize } else { 0 });
                        if cum_nodes + snodes.len() > max_nodes
                            || cum_nnz + lvl_nnz > max_cum_nnz
                            || (snodes.len() > 1 && extra_nnz > launches_saved * per_launch_budget)
                        {
                            break;
                        }
                        cum_nodes += snodes.len();
                        cum_nnz += lvl_nnz;
                        apex_start = lvl;
                    }

                    let num_apex_levels = num_levels - apex_start;
                    if num_apex_levels >= 2 {
                        let mut level_meta: Vec<u32> = Vec::with_capacity(num_apex_levels * 3);
                        let mut node_meta: Vec<u32> = Vec::with_capacity(cum_nodes * 2);
                        let mut pull_ptrs: Vec<u32> = Vec::new();
                        let mut pull_srcs: Vec<u32> = Vec::new();
                        let mut node_cursor = 0usize;

                        for lvl_idx in apex_start..num_levels {
                            let is_root = lvl_idx + 1 == num_levels;
                            let lvl_snodes = &symbolic.level_snodes[lvl_idx];
                            let level_small_cap = if lvl_snodes.len() >= 4 {
                                SOLVE_APEX_SMALL_COLS
                            } else {
                                SMALL_SNODE_COLS
                            };
                            let mut smalls: Vec<usize> = Vec::new();
                            let mut meds: Vec<usize> = Vec::new();
                            for &s in lvl_snodes {
                                if !is_root && symbolic.snodes[s].ncols <= level_small_cap {
                                    smalls.push(s);
                                } else {
                                    meds.push(s);
                                }
                            }
                            let small_start = node_cursor as u32;
                            for &s in &smalls {
                                let sm = &symbolic.snodes[s];
                                let ptr_off = pull_ptrs.len() as u32;
                                node_meta.push(s as u32);
                                node_meta.push(ptr_off);
                                pull_ptrs.push(pull_srcs.len() as u32);
                                for orig in 0..sm.ncols {
                                    pull_srcs.extend_from_slice(&pull_by_row[sm.col_start + orig]);
                                    pull_ptrs.push(pull_srcs.len() as u32);
                                }
                                node_cursor += 1;
                            }
                            let small_end = node_cursor as u32;
                            for &s in &meds {
                                let sm = &symbolic.snodes[s];
                                let ptr_off = pull_ptrs.len() as u32;
                                node_meta.push(s as u32);
                                node_meta.push(ptr_off);
                                pull_ptrs.push(pull_srcs.len() as u32);
                                for orig in 0..sm.ncols {
                                    pull_srcs.extend_from_slice(&pull_by_row[sm.col_start + orig]);
                                    pull_ptrs.push(pull_srcs.len() as u32);
                                }
                                node_cursor += 1;
                            }
                            let med_end = node_cursor as u32;
                            level_meta.push(small_start);
                            level_meta.push(small_end);
                            level_meta.push(med_end);
                        }
                        if pull_srcs.is_empty() {
                            pull_srcs.push(0u32);
                        }
                        let node_meta_base = level_meta.len();
                        let pull_ptr_base = node_meta_base + node_meta.len();
                        let pull_src_base = pull_ptr_base + pull_ptrs.len();
                        let mut packed = Vec::with_capacity(pull_src_base + pull_srcs.len());
                        packed.extend_from_slice(&level_meta);
                        packed.extend_from_slice(&node_meta);
                        packed.extend_from_slice(&pull_ptrs);
                        packed.extend_from_slice(&pull_srcs);
                        let apex_tables_len = packed.len();
                        Some(LdltApexSolvePlan {
                            apex_start_lvl: apex_start,
                            num_apex_levels,
                            apex_tables: upload_u32_slice(client, &packed),
                            apex_tables_len,
                            node_meta_base,
                            pull_ptr_base,
                            pull_src_base,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };

                (upload_u32_slice(client, &tables), src_base, len, apex_plan)
            } else {
                (empty_u32.clone(), 0, 1, None)
            };
        let snode_meta = upload_u32_slice(client, &meta_flat);

        let elem_f = size_of::<F>();
        let bk_w_elems = max_bk_w_elems;
        let bk_state_len = max_bk_panels;
        let cb_total_elems = (symbolic.cb_workspace_elems + scratch_elems).max(1);
        let fwd_work_len = symbolic
            .max_fwd_work_len
            .max(subtree_bnd_len)
            .max(pull_fwd_cursor)
            .max(1);
        let l_values = client.empty(symbolic.l_total_elems.max(1) * elem_f);
        let w_values = client.empty(max_level_w.max(1) * elem_f);
        let bk_w_buf = client.empty(bk_w_elems * elem_f);
        let bk_state = upload_u32_slice(client, &vec![0u32; bk_state_len]);
        let cb_workspace = client.empty(cb_total_elems * elem_f);
        let d_data = client.empty((n.max(1) * 2) * elem_f);
        let p_meta = client.empty((n.max(1) * 2) * size_of::<u32>());
        let y_work = client.empty(n.max(1) * elem_f);
        let z_buf = client.empty(n.max(1) * elem_f);
        let w_buf = client.empty(n.max(1) * elem_f);
        let fwd_work = client.empty(fwd_work_len * elem_f);
        let status = LdltInertiaStatus::zero(client);

        let has_parallel_work = levels[start_lvl..].iter().any(|lvl| {
            (lvl.bk_large.is_some() && (lvl.bk_small.is_some() || lvl.bk_smem_panel.is_some()))
                || (lvl.bk_small.is_some() && lvl.bk_smem_panel.is_some())
                || lvl.schur_large.len() >= 2
                || (!lvl.schur_large.is_empty()
                    && (lvl.schur16_batched.is_some()
                        || lvl.schur_batched.is_some()
                        || lvl.schur64_batched.is_some()))
        });
        let streams = StreamPool::new(client, if has_parallel_work { 7 } else { 0 });

        Self {
            symbolic,
            expected_pattern_id: None,
            config,
            graph_capture: default_graph_capture(client),
            bk_panel_nb,
            factorize_graph: CachedGraph::Cold,
            solve_graph: CachedGraph::Cold,
            streams,
            perm_dev,
            inv_perm_dev,
            snode_meta,
            snode_w_off,
            snode_rows,
            child_rel_maps,
            a_to_l_src,
            a_to_l_dst,
            a_to_l_count,
            l_init_src,
            subtree,
            solve_subtree,
            solve_fast_fused,
            solve_root_fused,
            solve_root_ids,
            solve_apex,
            fwd_pull_tables,
            fwd_pull_src_base,
            fwd_pull_tables_len,
            levels,
            l_values,
            w_values,
            w_total_elems: max_level_w,
            bk_w_buf,
            bk_w_elems,
            bk_state,
            bk_state_len,
            cb_workspace,
            cb_total_elems,
            d_data,
            p_meta,
            y_work,
            z_buf,
            w_buf,
            fwd_work,
            fwd_work_len,
            status,
            last_inertia: Inertia::default(),
            factorized: false,
            eq_scale: None,
            eq_scaled_vals: None,
            _marker: PhantomData,
        }
    }

    /// Enable or disable GPU graph capture/replay for repeated [`factorize`](Self::factorize) and
    /// single-RHS [`solve`](Self::solve) calls.
    pub fn set_graph_capture(&mut self, enabled: bool) {
        self.graph_capture = enabled;
        if !enabled {
            self.factorize_graph.invalidate();
            self.solve_graph.invalidate();
        }
    }

    /// Return whether GPU graph capture/replay is currently enabled on this solver.
    #[inline]
    pub fn graph_capture(&self) -> bool {
        self.graph_capture
    }

    /// Return the matrix dimension `n` of the analyzed `n × n` symmetric matrix.
    ///
    /// # Parameters
    /// - `&self`: Solver instance.
    ///
    /// # Returns
    /// The matrix order `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.n
    }

    /// Return `true` if numeric `L D Lᵀ` factors are currently populated and valid for
    /// [`Self::solve`], [`Self::solve_mat`], and [`Self::solve_mat_in_place`].
    ///
    /// # Parameters
    /// - `&self`: Solver instance.
    ///
    /// # Returns
    /// `true` after a successful factorization; `false` otherwise.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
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

    /// Return the last Sylvester [`Inertia`] read back to the host by [`Self::factorize`].
    ///
    /// Note: if only [`Self::factorize_device_status`] was called, read the returned
    /// [`LdltInertiaStatus`] directly instead.
    ///
    /// # Parameters
    /// - `&self`: Solver instance.
    ///
    /// # Returns
    /// The cached [`Inertia`] (`positive`, `negative`, `zero` counts).
    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.last_inertia
    }

    /// Perform GPU numeric supernodal / multifrontal symmetric indefinite `L D Lᵀ` factorization
    /// (`P A Pᵀ = L D Lᵀ`, or `P D_s A D_s Pᵀ = L D Lᵀ` when symmetric equilibration is enabled)
    /// with **zero host synchronization** and **zero workspace allocations** (when equilibration is
    /// [`EquilibrationMethod::None`]).
    ///
    /// Sweeps bottom-up across elimination-tree levels: for each supernode, performs conflict-free
    /// child-to-parent extend-add, intra-supernode `1×1` / `2×2` Bunch–Kaufman pivoting on the
    /// diagonal block `F_11`, off-diagonal solve `W_10` / `L_21` respecting `1×1` and `2×2` pivot
    /// blocks, and symmetric Schur complement accumulation `C_s ← C_s - L_21 D_11 L_21ᵀ`.
    /// Accumulates Sylvester inertia counts into a device-resident [`LdltInertiaStatus`].
    ///
    /// # References
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse Symmetric
    ///   Linear Equations*, ACM Trans. Math. Softw. 9(3), pp. 302–325 (MA27).
    /// - I. S. Duff (2004), *MA57 — A Code for the Solution of Sparse Symmetric Definite and
    ///   Indefinite Systems*, ACM Trans. Math. Softw. 30(2), pp. 118–144.
    /// - O. Schenk & K. Gärtner (2006), *On Fast Factorization Pivoting Methods for Sparse
    ///   Symmetric Indefinite Systems*, Electron. Trans. Numer. Anal. 23, pp. 158–179 (PARDISO).
    /// - J. R. Bunch & L. Kaufman (1977), *Some Stable Methods for Calculating Inertia and Solving
    ///   Symmetric Linear Systems*, Math. Comp. 31(137), pp. 163–179.
    ///
    /// # Parameters
    /// - `&mut self`: Solver instance whose pre-allocated factor and pivot buffers will be
    ///   overwritten.
    /// - `client`: CubeCL compute client associated with the device owning `self` and `a`.
    /// - `a`: Square (`n × n`) symmetric [`CsrMatrix`] sharing the exact sparsity pattern analyzed
    ///   when creating `self`.
    ///
    /// # Returns
    /// An owned [`LdltInertiaStatus`] handle holding device-resident `[positive, negative, zero]`
    /// inertia counts.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != self.dim()`,
    ///   `a.ncols() != self.dim()`, or `a.nnz() != self.symbolic().nnz_a()`.
    /// - [`LibreSparseError::InvalidCsr`] if `self` was created via [`Self::analyze_csr`] and
    ///   `a.pattern_id()` does not match the analyzed matrix.
    /// - [`LibreSparseError::DeviceError`] if optional symmetric equilibration fails on the device.
    pub fn factorize_device_status(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
    ) -> Result<LdltInertiaStatus> {
        crate::context::require_float_support::<F>(client, "factorize_device_status")?;
        let n = self.symbolic.n;
        if a.nrows() != n || a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::factorize (A dimensions)",
                expected: n,
                actual: a.nrows().max(a.ncols()),
            });
        }
        if a.nnz() != self.symbolic.nnz_a {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::factorize (A nnz vs symbolic plan)",
                expected: self.symbolic.nnz_a,
                actual: a.nnz(),
            });
        }
        if let Some(expected) = self.expected_pattern_id
            && a.pattern_id() != expected
        {
            return Err(LibreSparseError::InvalidCsr(
                "SparseLdlt::factorize: matrix sparsity pattern does not match the matrix passed to analyze_csr; update values via update_values() or re-run analyze_csr()"
                    .into(),
            ));
        }

        let status = LdltInertiaStatus::from_handle(self.status.handle().clone());
        if n == 0 {
            self.factorized = true;
            return Ok(status);
        }

        self.stage_a_into_l(client, a)?;

        let mut graph = core::mem::replace(&mut self.factorize_graph, CachedGraph::Cold);
        let needs_retry = graph.execute_or_replay(client, self.graph_capture, || {
            self.factorize_interior(client);
        });
        self.factorize_graph = graph;
        if needs_retry {
            self.stage_a_into_l(client, a)?;
            self.factorize_interior(client);
        }

        self.factorized = true;
        Ok(status)
    }

    fn stage_a_into_l(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        let l_total = self.symbolic.l_total_elems;
        let l_len = l_total.max(1);
        let l_buf = RawBuf::new(&self.l_values, l_len);

        let scatter_vals: Handle = if self.config.equilibration != EquilibrationMethod::None {
            let eq = equilibrate_csr(
                client,
                a,
                &EquilibrationConfig {
                    method: self.config.equilibration,
                    symmetric: true,
                    ..Default::default()
                },
            )?;
            let nnz = a.nnz().max(1);
            let dst = self
                .eq_scaled_vals
                .get_or_insert_with(|| client.empty(nnz * size_of::<F>()))
                .clone();
            scale_csr_values_into_handle(client, a, &eq.row_scale, &eq.row_scale, &dst);
            self.eq_scale = Some(eq.row_scale);
            dst
        } else {
            self.eq_scale = None;
            a.values_handle().clone()
        };

        if let Some(ref l_init_src) = self.l_init_src {
            let (cc, cd) = launch_config_1d(l_total.max(3));
            unsafe {
                init_l_and_inertia_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(scatter_vals, a.nnz().max(1)),
                    BufferArg::from_raw_parts(l_init_src.clone(), l_len),
                    l_buf.as_arg(),
                    BufferArg::from_raw_parts(self.status.handle().clone(), 3),
                    l_total as u32,
                );
            }
        } else {
            // 0. Reset inertia and zero L panel buffer in a single launch, then scatter A values into L.
            let (cc, cd) = launch_config_1d(l_total.max(3));
            unsafe {
                zero_l_and_inertia_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    l_buf.as_arg(),
                    BufferArg::from_raw_parts(self.status.handle().clone(), 3),
                    l_total as u32,
                );
            }
            if self.a_to_l_count > 0 {
                let (cc, cd) = launch_config_1d(self.a_to_l_count);
                unsafe {
                    scatter_a_to_l_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        BufferArg::from_raw_parts(scatter_vals, a.nnz().max(1)),
                        BufferArg::from_raw_parts(self.a_to_l_src.clone(), self.a_to_l_count),
                        BufferArg::from_raw_parts(self.a_to_l_dst.clone(), self.a_to_l_count),
                        l_buf.as_arg(),
                        self.a_to_l_count as u32,
                    );
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_small_ext_panel(
        &self,
        client: &Client,
        plan: &LdltSmallExtPanelPlan,
        l_buf: RawBuf<'_>,
        w_buf: RawBuf<'_>,
        cb_buf: RawBuf<'_>,
        alpha: F,
        zero_tol: F,
        static_reg: F,
        use_plane: bool,
        need_storage_sync: bool,
    ) {
        let n = self.symbolic.n;
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let cc = grid_2d_for_blocks(plan.count, 1);
        let cd = CubeDim::new_1d(plan.num_threads as u32);
        macro_rules! go {
            ($nt:expr, $fs:expr, $mk:expr) => {
                unsafe {
                    batched_ldlt_small_ext_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        w_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.status.handle().clone(), 3),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(plan.ext_tables.clone(), plan.tables_len),
                        plan.kids_base as u32,
                        plan.count as u32,
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(zero_tol, F::elem_type_native()),
                        InputScalar::new(static_reg, F::elem_type_native()),
                        use_plane,
                        need_storage_sync,
                        $nt,
                        $fs,
                        $mk,
                        size_of::<F>() <= 4,
                    );
                }
            };
        }
        match (plan.num_threads, plan.fuse_schur, plan.max_k) {
            (64, true, 16) => go!(64, true, 16),
            (64, true, 24) => go!(64, true, 24),
            (64, true, _) => go!(64, true, SMALL_SNODE_COLS),
            (128, true, 16) => go!(128, true, 16),
            (128, true, 24) => go!(128, true, 24),
            (128, true, _) => go!(128, true, SMALL_SNODE_COLS),
            (256, false, 16) => go!(256, false, 16),
            (256, false, 24) => go!(256, false, 24),
            (256, false, _) => go!(256, false, SMALL_SNODE_COLS),
            (128, false, 16) => go!(128, false, 16),
            (128, false, 24) => go!(128, false, 24),
            (128, false, _) => go!(128, false, SMALL_SNODE_COLS),
            (_, false, 16) => go!(64, false, 16),
            (_, false, 24) => go!(64, false, 24),
            _ => go!(64, false, SMALL_SNODE_COLS),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bk_small(
        &self,
        client: &Client,
        ids: &Handle,
        count: usize,
        num_threads: usize,
        l_buf: RawBuf<'_>,
        w_buf: RawBuf<'_>,
        alpha: F,
        zero_tol: F,
        static_reg: F,
        use_plane: bool,
    ) {
        let n = self.symbolic.n;
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let snode_cnt = self.symbolic.snodes.len().max(1);
        let cc = grid_2d_for_blocks(count, 1);
        let cd = CubeDim::new_1d(num_threads as u32);
        macro_rules! go {
            ($nt:expr) => {
                unsafe {
                    batched_snode_bk_small_fused_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        w_buf.as_arg(),
                        BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.status.handle().clone(), 3),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                        BufferArg::from_raw_parts(ids.clone(), count),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(zero_tol, F::elem_type_native()),
                        InputScalar::new(static_reg, F::elem_type_native()),
                        count as u32,
                        use_plane,
                        $nt,
                    );
                }
            };
        }
        match num_threads {
            32 => go!(32),
            128 => go!(128),
            _ => go!(64),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_ext_smem_panel(
        &self,
        client: &Client,
        plan: &LdltExtSmemPanelPlan,
        l_buf: RawBuf<'_>,
        w_buf: RawBuf<'_>,
        cb_buf: RawBuf<'_>,
        alpha: F,
        zero_tol: F,
        static_reg: F,
        use_plane: bool,
        need_storage_sync: bool,
    ) {
        let n = self.symbolic.n;
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let red_len: usize = if use_plane { 4 } else { 128 };
        let cc = grid_2d_for_blocks(plan.count, 1);
        let cd = CubeDim::new_1d(BK_SMEM_THREADS as u32);
        macro_rules! go {
            ($cols:expr, $fo:expr) => {
                unsafe {
                    batched_ldlt_ext_smem_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        w_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.status.handle().clone(), 3),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(plan.ext_tables.clone(), plan.tables_len),
                        plan.kids_base as u32,
                        plan.count as u32,
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(zero_tol, F::elem_type_native()),
                        InputScalar::new(static_reg, F::elem_type_native()),
                        $cols,
                        use_plane,
                        need_storage_sync,
                        red_len,
                        $fo,
                        size_of::<F>() <= 4,
                    );
                }
            };
        }
        match (plan.smem_cols, plan.fuse_offdiag) {
            (BK_SMEM_COLS_F32_HI, _) => go!(BK_SMEM_COLS_F32_HI, false),
            (BK_SMEM_COLS_F32_LO, _) => go!(BK_SMEM_COLS_F32_LO, false),
            (BK_SMEM_COLS_F32_MIN, _) => go!(BK_SMEM_COLS_F32_MIN, false),
            (BK_SMEM_COLS_F64_HI, _) => go!(BK_SMEM_COLS_F64_HI, false),
            (BK_SMEM_COLS_F64_LO, _) => go!(BK_SMEM_COLS_F64_LO, false),
            (BK_SMEM_COLS_F64_MED, true) => go!(BK_SMEM_COLS_F64_MED, true),
            (BK_SMEM_COLS_F64_MED, false) => go!(BK_SMEM_COLS_F64_MED, false),
            (_, true) => go!(BK_SMEM_COLS_F64_MIN, true),
            (_, false) => go!(BK_SMEM_COLS_F64_MIN, false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bk_smem_panel(
        &self,
        client: &Client,
        ids: &Handle,
        ids_len: usize,
        count: usize,
        j0: usize,
        has_j0: bool,
        smem_cols: usize,
        l_buf: RawBuf<'_>,
        alpha: F,
        zero_tol: F,
        static_reg: F,
        use_plane: bool,
    ) {
        let n = self.symbolic.n;
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let w_len = self.w_total_elems.max(1);
        let red_len: usize = if use_plane { 4 } else { 128 };
        let cc = grid_2d_for_blocks(count, 1);
        let cd = CubeDim::new_1d(BK_SMEM_THREADS as u32);
        macro_rules! go {
            ($cols:expr, $hj0:expr) => {
                unsafe {
                    batched_snode_bk_smem_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.w_values.clone(), w_len),
                        BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.status.handle().clone(), 3),
                        BufferArg::from_raw_parts(self.bk_state.clone(), self.bk_state_len),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(ids.clone(), ids_len),
                        j0 as u32,
                        count as u32,
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(zero_tol, F::elem_type_native()),
                        InputScalar::new(static_reg, F::elem_type_native()),
                        $cols,
                        use_plane,
                        red_len,
                        $hj0,
                        size_of::<F>() <= 4,
                    );
                }
            };
        }
        match (smem_cols, has_j0) {
            (BK_SMEM_COLS_F32_HI, false) => go!(BK_SMEM_COLS_F32_HI, false),
            (BK_SMEM_COLS_F32_HI, true) => go!(BK_SMEM_COLS_F32_HI, true),
            (BK_SMEM_COLS_F32_LO, false) => go!(BK_SMEM_COLS_F32_LO, false),
            (BK_SMEM_COLS_F32_LO, true) => go!(BK_SMEM_COLS_F32_LO, true),
            (BK_SMEM_COLS_F32_MIN, false) => go!(BK_SMEM_COLS_F32_MIN, false),
            (BK_SMEM_COLS_F32_MIN, true) => go!(BK_SMEM_COLS_F32_MIN, true),
            (BK_SMEM_COLS_F64_HI, false) => go!(BK_SMEM_COLS_F64_HI, false),
            (BK_SMEM_COLS_F64_HI, true) => go!(BK_SMEM_COLS_F64_HI, true),
            (BK_SMEM_COLS_F64_LO, false) => go!(BK_SMEM_COLS_F64_LO, false),
            (BK_SMEM_COLS_F64_LO, true) => go!(BK_SMEM_COLS_F64_LO, true),
            (BK_SMEM_COLS_F64_MED, false) => go!(BK_SMEM_COLS_F64_MED, false),
            (BK_SMEM_COLS_F64_MED, true) => go!(BK_SMEM_COLS_F64_MED, true),
            (_, false) => go!(BK_SMEM_COLS_F64_MIN, false),
            (_, true) => go!(BK_SMEM_COLS_F64_MIN, true),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bk_large(
        &self,
        client: &Client,
        bkl: &BkLargeLevelPlan,
        l_buf: RawBuf<'_>,
        bk_w_raw: RawBuf<'_>,
        alpha: F,
        zero_tol: F,
        static_reg: F,
        use_plane: bool,
        large_red_len: usize,
    ) {
        let n = self.symbolic.n;
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let panel_cc = grid_2d_for_blocks(bkl.num_panels, 1);
        let panel_meta_len = bkl.num_panels * 2;
        macro_rules! run_steps {
            ($nb:expr) => {
                for &(j0, ref trailing) in &bkl.steps {
                    unsafe {
                        batched_bk_lasyf_panel_kernel::launch_unchecked::<F>(
                            client,
                            panel_cc.clone(),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            l_buf.as_arg(),
                            bk_w_raw.as_arg(),
                            BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                            BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                            BufferArg::from_raw_parts(self.status.handle().clone(), 3),
                            BufferArg::from_raw_parts(self.bk_state.clone(), self.bk_state_len),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(bkl.panel_meta.clone(), panel_meta_len),
                            j0 as u32,
                            bkl.num_panels as u32,
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(zero_tol, F::elem_type_native()),
                            InputScalar::new(static_reg, F::elem_type_native()),
                            use_plane,
                            large_red_len,
                            $nb,
                        );
                    }
                    if let Some((ref tiles, num_tiles, kind)) = *trailing {
                        match kind {
                            BkTrailingKind::Tile16 => unsafe {
                                batched_bk_trailing_16_kernel::launch_unchecked::<F>(
                                    client,
                                    grid_2d_for_blocks(num_tiles, 1),
                                    CubeDim::new_2d(16, 16),
                                    l_buf.as_arg(),
                                    bk_w_raw.as_arg(),
                                    BufferArg::from_raw_parts(
                                        self.bk_state.clone(),
                                        self.bk_state_len,
                                    ),
                                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                    BufferArg::from_raw_parts(
                                        bkl.panel_meta.clone(),
                                        panel_meta_len,
                                    ),
                                    BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                                    j0 as u32,
                                    num_tiles as u32,
                                    $nb,
                                );
                            },
                            BkTrailingKind::Tile32 => unsafe {
                                batched_bk_trailing_32_kernel::launch_unchecked::<F>(
                                    client,
                                    grid_2d_for_blocks(num_tiles, 1),
                                    CubeDim::new_2d(16, 16),
                                    l_buf.as_arg(),
                                    bk_w_raw.as_arg(),
                                    BufferArg::from_raw_parts(
                                        self.bk_state.clone(),
                                        self.bk_state_len,
                                    ),
                                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                    BufferArg::from_raw_parts(
                                        bkl.panel_meta.clone(),
                                        panel_meta_len,
                                    ),
                                    BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                                    j0 as u32,
                                    num_tiles as u32,
                                    $nb,
                                );
                            },
                        }
                    }
                }
            };
        }
        match self.bk_panel_nb {
            BK_PANEL_NB_F32 => run_steps!(BK_PANEL_NB_F32),
            BK_PANEL_NB_F64_HI => run_steps!(BK_PANEL_NB_F64_HI),
            _ => run_steps!(BK_PANEL_NB_F64_LO),
        }
        if let Some(fj0) = bkl.finish_j0 {
            self.launch_bk_smem_panel(
                client,
                &bkl.panel_meta,
                panel_meta_len,
                bkl.num_panels,
                fj0,
                true,
                bkl.finish_smem_cols,
                l_buf,
                alpha,
                zero_tol,
                static_reg,
                use_plane,
            );
        }
    }

    fn factorize_interior(&self, client: &Client) {
        let n = self.symbolic.n;
        let status = &self.status;
        let l_len = self.symbolic.l_total_elems.max(1);
        let w_len = self.w_total_elems.max(1);
        let cb_len = self.cb_total_elems;
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let snode_cnt = self.symbolic.snodes.len().max(1);
        let rel_len = self.symbolic.child_rel_maps_flat.len().max(1);

        let l_buf = RawBuf::new(&self.l_values, l_len);
        let w_buf = RawBuf::new(&self.w_values, w_len);
        let cb_buf = RawBuf::new(&self.cb_workspace, cb_len);
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;

        let large_red_len: usize = if use_plane {
            8
        } else {
            WORKGROUP_SIZE as usize
        };

        let alpha: F = num_traits::NumCast::from(self.config.pivot_threshold).unwrap();
        let zero_tol: F = num_traits::NumCast::from(self.config.zero_pivot_tol).unwrap();
        let static_reg: F = num_traits::NumCast::from(self.config.static_reg).unwrap();

        let streams = &self.streams;
        let can_stream = streams.is_multi_stream() && !client.is_capturing();
        let need_storage_sync = !crate::context::is_cuda_or_hip(client);

        // 1a. Fused bottom-subtree multifrontal L D L^T factorization across levels `0..start_lvl`.
        if let Some(ref st) = self.subtree {
            macro_rules! launch_st {
                ($mk:expr, $mm:expr) => {
                    unsafe {
                        batched_ldlt_subtree_factorize_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(st.num_subtrees, 1),
                            CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                            l_buf.as_arg(),
                            cb_buf.as_arg(),
                            BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                            BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                            BufferArg::from_raw_parts(status.handle().clone(), 3),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                            BufferArg::from_raw_parts(st.subtree_tables.clone(), st.tables_len),
                            st.num_subtrees as u32,
                            st.nodes_base as u32,
                            st.children_base as u32,
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(zero_tol, F::elem_type_native()),
                            InputScalar::new(static_reg, F::elem_type_native()),
                            use_plane,
                            need_storage_sync,
                            $mk,
                            $mm,
                        );
                    }
                };
            }
            match (st.max_k, st.max_moff) {
                (16, SMALL_SNODE_COLS) => launch_st!(16, SMALL_SNODE_COLS),
                (16, _) => launch_st!(16, SMALL_CB_MOFF),
                (_, SMALL_SNODE_COLS) => launch_st!(SMALL_SNODE_COLS, SMALL_SNODE_COLS),
                _ => launch_st!(SMALL_SNODE_COLS, SMALL_CB_MOFF),
            }
        }

        // 1b. Bottom-up level-scheduled multifrontal L D L^T factorization for `start_lvl..`.
        let start_lvl = self.subtree.as_ref().map_or(0, |s| s.cutoff_level);
        for lvl in &self.levels[start_lvl..] {
            if let Some(ref plan) = lvl.small_ext_panel {
                self.launch_small_ext_panel(
                    client,
                    plan,
                    l_buf,
                    w_buf,
                    cb_buf,
                    alpha,
                    zero_tol,
                    static_reg,
                    use_plane,
                    need_storage_sync,
                );
            } else {
                if let Some(ref plan) = lvl.ext_smem_panel {
                    self.launch_ext_smem_panel(
                        client,
                        plan,
                        l_buf,
                        w_buf,
                        cb_buf,
                        alpha,
                        zero_tol,
                        static_reg,
                        use_plane,
                        need_storage_sync,
                    );
                } else {
                    if let Some((ref chunks, num_chunks)) = lvl.zero_chunks {
                        unsafe {
                            batched_zero_chunks_kernel::launch_unchecked::<F>(
                                client,
                                grid_2d_for_blocks(num_chunks, 1),
                                CubeDim::new_1d(WORKGROUP_SIZE),
                                cb_buf.as_arg(),
                                BufferArg::from_raw_parts(chunks.clone(), num_chunks * 2),
                                num_chunks as u32,
                            );
                        }
                    }

                    if let Some(ref ext) = lvl.extend_small {
                        unsafe {
                            ldlt_parent_extend_add_kernel::launch_unchecked::<F>(
                                client,
                                grid_2d_for_blocks(ext.num_parents, 1),
                                CubeDim::new_1d(WORKGROUP_SIZE),
                                l_buf.as_arg(),
                                cb_buf.as_arg(),
                                BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                BufferArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                                BufferArg::from_raw_parts(
                                    ext.parent_meta.clone(),
                                    ext.num_parents * 3,
                                ),
                                BufferArg::from_raw_parts(
                                    ext.child_ids.clone(),
                                    ext.num_children.max(1),
                                ),
                                ext.num_parents as u32,
                                need_storage_sync,
                            );
                        }
                    }
                    for &(ref tiles, num_tiles) in &lvl.extend_large_batches {
                        unsafe {
                            ldlt_large_extend_add_kernel::launch_unchecked::<F>(
                                client,
                                grid_2d_for_blocks(num_tiles, 1),
                                CubeDim::new_2d(16, 16),
                                l_buf.as_arg(),
                                cb_buf.as_arg(),
                                BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                BufferArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                                BufferArg::from_raw_parts(tiles.clone(), num_tiles * 4),
                                num_tiles as u32,
                            );
                        }
                    }

                    // Diagonal block Bunch-Kaufman factorization (small supernodes fuse BK + offdiag).
                    let bk_w_raw = RawBuf::new(&self.bk_w_buf, self.bk_w_elems);
                    let has_bk_small_med = lvl.bk_small.is_some() || lvl.bk_smem_panel.is_some();
                    if lvl.bk_large.is_some() && has_bk_small_med && can_stream {
                        streams.wait_worker_on_primary(0);
                        let bk_large_client = streams.worker(0);
                        if let Some(ref bkl) = lvl.bk_large {
                            self.launch_bk_large(
                                bk_large_client,
                                bkl,
                                l_buf,
                                bk_w_raw,
                                alpha,
                                zero_tol,
                                static_reg,
                                use_plane,
                                large_red_len,
                            );
                        }
                        if let Some((ref ids, count, num_threads)) = lvl.bk_small {
                            self.launch_bk_small(
                                client,
                                ids,
                                count,
                                num_threads,
                                l_buf,
                                w_buf,
                                alpha,
                                zero_tol,
                                static_reg,
                                use_plane,
                            );
                        }
                        if let Some((ref ids, count, smem_cols)) = lvl.bk_smem_panel {
                            self.launch_bk_smem_panel(
                                client, ids, count, count, 0, false, smem_cols, l_buf, alpha,
                                zero_tol, static_reg, use_plane,
                            );
                        }
                        streams.wait_primary_on_worker(0);
                    } else if lvl.bk_large.is_none()
                        && lvl.bk_small.is_some()
                        && lvl.bk_smem_panel.is_some()
                        && can_stream
                    {
                        streams.wait_worker_on_primary(0);
                        let small_client = streams.worker(0);
                        if let Some((ref ids, count, num_threads)) = lvl.bk_small {
                            self.launch_bk_small(
                                small_client,
                                ids,
                                count,
                                num_threads,
                                l_buf,
                                w_buf,
                                alpha,
                                zero_tol,
                                static_reg,
                                use_plane,
                            );
                        }
                        if let Some((ref ids, count, smem_cols)) = lvl.bk_smem_panel {
                            self.launch_bk_smem_panel(
                                client, ids, count, count, 0, false, smem_cols, l_buf, alpha,
                                zero_tol, static_reg, use_plane,
                            );
                        }
                        streams.wait_primary_on_worker(0);
                    } else {
                        if let Some((ref ids, count, num_threads)) = lvl.bk_small {
                            self.launch_bk_small(
                                client,
                                ids,
                                count,
                                num_threads,
                                l_buf,
                                w_buf,
                                alpha,
                                zero_tol,
                                static_reg,
                                use_plane,
                            );
                        }
                        if let Some((ref ids, count, smem_cols)) = lvl.bk_smem_panel {
                            self.launch_bk_smem_panel(
                                client, ids, count, count, 0, false, smem_cols, l_buf, alpha,
                                zero_tol, static_reg, use_plane,
                            );
                        }
                        if let Some(ref bkl) = lvl.bk_large {
                            self.launch_bk_large(
                                client,
                                bkl,
                                l_buf,
                                bk_w_raw,
                                alpha,
                                zero_tol,
                                static_reg,
                                use_plane,
                                large_red_len,
                            );
                        }
                    }
                }

                // Off-diagonal panel for medium/large supernodes: W_10 <- (F_10 * P_s^T) * L_s^{-T}, L_10 <- W_10 * D_s^{-1}.
                if let Some((ref tiles, num_tiles)) = lvl.offdiag_tiled {
                    unsafe {
                        batched_snode_offdiag_tiled_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(num_tiles, 1),
                            CubeDim::new_2d(SMALL_SNODE_COLS as u32, 8),
                            l_buf.as_arg(),
                            w_buf.as_arg(),
                            BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                            BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                            BufferArg::from_raw_parts(tiles.clone(), num_tiles * 2),
                            num_tiles as u32,
                            use_plane,
                            need_storage_sync,
                        );
                    }
                }
            }

            // Schur complement update: U <- U - L_10 * W_10^T (or overwrite -L_10 * W_10^T).
            let has_schur_batched = lvl.schur16_batched.is_some()
                || lvl.schur_batched.is_some()
                || lvl.schur64_batched.is_some();
            if !lvl.schur_large.is_empty()
                && (lvl.schur_large.len() >= 2 || has_schur_batched)
                && can_stream
            {
                let total_jobs = lvl.schur_large.len() + usize::from(has_schur_batched);
                streams.fork_join_indexed(total_jobs, |c, idx| {
                    if has_schur_batched && idx == lvl.schur_large.len() {
                        if let Some((ref tiles, num_tiles)) = lvl.schur16_batched {
                            unsafe {
                                batched_ldlt_schur_16_kernel::launch_unchecked::<F>(
                                    c,
                                    grid_2d_for_blocks(num_tiles, 1),
                                    CubeDim::new_2d(8, 8),
                                    l_buf.as_arg(),
                                    w_buf.as_arg(),
                                    cb_buf.as_arg(),
                                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                    BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                                    BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                                    num_tiles as u32,
                                );
                            }
                        }
                        if let Some((ref tiles, num_tiles)) = lvl.schur_batched {
                            unsafe {
                                batched_ldlt_schur_32_kernel::launch_unchecked::<F>(
                                    c,
                                    grid_2d_for_blocks(num_tiles, 1),
                                    CubeDim::new_2d(16, 16),
                                    l_buf.as_arg(),
                                    w_buf.as_arg(),
                                    cb_buf.as_arg(),
                                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                    BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                                    BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                                    num_tiles as u32,
                                );
                            }
                        }
                        if let Some((ref tiles, num_tiles)) = lvl.schur64_batched {
                            unsafe {
                                batched_ldlt_schur_64_kernel::launch_unchecked::<F>(
                                    c,
                                    grid_2d_for_blocks(num_tiles, 1),
                                    CubeDim::new_2d(16, 16),
                                    l_buf.as_arg(),
                                    w_buf.as_arg(),
                                    cb_buf.as_arg(),
                                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                    BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                                    BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                                    num_tiles as u32,
                                );
                            }
                        }
                    } else {
                        let (s, w_off, overwrite) = lvl.schur_large[idx];
                        let sm = &self.symbolic.snodes[s];
                        let m_off = sm.nrows - sm.ncols;
                        let nb = m_off.div_ceil(SCHUR64_TILE);
                        let total_blocks = nb * (nb + 1) / 2;
                        unsafe {
                            ldlt_schur_64_kernel::launch_unchecked::<F>(
                                c,
                                grid_2d_for_blocks(total_blocks, 1),
                                CubeDim::new_2d(16, 16),
                                l_buf.as_arg(),
                                w_buf.as_arg(),
                                cb_buf.as_arg(),
                                (sm.val_offset + sm.ncols) as u32,
                                sm.nrows as u32,
                                w_off as u32,
                                sm.cb_offset as u32,
                                m_off as u32,
                                sm.ncols as u32,
                                total_blocks as u32,
                                u32::from(overwrite),
                            );
                        }
                    }
                });
            } else {
                if let Some((ref tiles, num_tiles)) = lvl.schur16_batched {
                    unsafe {
                        batched_ldlt_schur_16_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(num_tiles, 1),
                            CubeDim::new_2d(8, 8),
                            l_buf.as_arg(),
                            w_buf.as_arg(),
                            cb_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                            BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                            num_tiles as u32,
                        );
                    }
                }
                if let Some((ref tiles, num_tiles)) = lvl.schur_batched {
                    unsafe {
                        batched_ldlt_schur_32_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(num_tiles, 1),
                            CubeDim::new_2d(16, 16),
                            l_buf.as_arg(),
                            w_buf.as_arg(),
                            cb_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                            BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                            num_tiles as u32,
                        );
                    }
                }
                if let Some((ref tiles, num_tiles)) = lvl.schur64_batched {
                    unsafe {
                        batched_ldlt_schur_64_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(num_tiles, 1),
                            CubeDim::new_2d(16, 16),
                            l_buf.as_arg(),
                            w_buf.as_arg(),
                            cb_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                            BufferArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                            num_tiles as u32,
                        );
                    }
                }
                for &(s, w_off, overwrite) in &lvl.schur_large {
                    let sm = &self.symbolic.snodes[s];
                    let m_off = sm.nrows - sm.ncols;
                    let nb = m_off.div_ceil(SCHUR64_TILE);
                    let total_blocks = nb * (nb + 1) / 2;
                    unsafe {
                        ldlt_schur_64_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(total_blocks, 1),
                            CubeDim::new_2d(16, 16),
                            l_buf.as_arg(),
                            w_buf.as_arg(),
                            cb_buf.as_arg(),
                            (sm.val_offset + sm.ncols) as u32,
                            sm.nrows as u32,
                            w_off as u32,
                            sm.cb_offset as u32,
                            m_off as u32,
                            sm.ncols as u32,
                            total_blocks as u32,
                            u32::from(overwrite),
                        );
                    }
                }
            }
        }
    }
    /// Performs GPU numeric symmetric indefinite `L D Lᵀ` factorization and returns the
    /// matrix [`Inertia`].
    ///
    /// Executes the supernodal multifrontal Bunch–Kaufman factorization via
    /// [`Self::factorize_device_status`] and synchronizes once to read back the diagonal
    /// inertia counts and singularity status. On success, the solver caches the returned
    /// [`Inertia`] (accessible via [`Self::inertia`]) and marks the factors valid for
    /// [`Self::solve`], [`Self::solve_mat`], and [`Self::solve_mat_in_place`].
    ///
    /// This method can be called repeatedly on matrices sharing the same sparsity pattern
    /// (for example across interior-point or SQP iterations) while reusing the symbolic
    /// analysis and pre-allocated GPU buffers.
    ///
    /// # References
    ///
    /// - J. R. Bunch and L. Kaufman, *"Some Stable Methods for Calculating Inertia and Solving
    ///   Symmetric Linear Systems"*, Mathematics of Computation 31(137):163–179, 1977.
    /// - I. S. Duff, *"MA57—A Code for the Solution of Sparse Symmetric Definite and Indefinite
    ///   Systems"*, ACM TOMS 30(2):118–144, 2004.
    /// - O. Schenk and K. Gärtner, *"On Fast Factorization Pivoting Methods for Sparse
    ///   Symmetric Indefinite Systems"*, ETNA 23:158–179, 2006.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this solver; stores the numeric `L`, `D`, and intra-front
    ///   pivot factors and updates [`Self::inertia`] upon success.
    /// - `client`: Active CubeCL compute client used to run GPU kernels and read back inertia.
    /// - `a`: Symmetric sparse matrix in device CSR format matching the analyzed sparsity
    ///   pattern and dimension. Both full symmetric CSR and lower-triangular-only CSR are
    ///   accepted; only lower-triangular entries (`row ≥ col`) are assembled.
    ///
    /// # Returns
    ///
    /// The computed [`Inertia`] `(positive, negative, zero)` eigenvalue counts of `A` (which
    /// are preserved under congruence `P D_s A D_s Pᵀ = L D Lᵀ` by Sylvester's law of inertia).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or its dimension does not
    ///   match [`Self::dim`].
    /// - [`LibreSparseError::SingularMatrix`] if an unrecoverable singular pivot occurs (for
    ///   instance when `static_pivot_eps == 0.0` and a zero pivot is encountered).
    pub fn factorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<Inertia> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        self.factorized = false;
        let status = self.factorize_device_status(client, a)?;
        let inertia = match status.read_inertia(client) {
            Ok(inertia) => inertia,
            Err(err) => {
                self.factorized = false;
                return Err(err);
            }
        };
        self.last_inertia = inertia;
        self.factorized = true;
        Ok(inertia)
    }

    /// Solves the symmetric linear system `A x = b` using the current GPU `L D Lᵀ` factors.
    ///
    /// Executes the full five-stage solve entirely on the GPU with **zero workspace
    /// allocations** and **zero host synchronization**:
    ///
    /// 1. Optional symmetric equilibration `b̃ = D_s b` followed by fill-reducing permutation
    ///    `y = P b̃`.
    /// 2. Bottom-up supernodal forward substitution `L z = y` (applying intra-supernode
    ///    Bunch–Kaufman permutations).
    /// 3. Block-diagonal solve `D w = z` across 1×1 and 2×2 pivots.
    /// 4. Top-down supernodal backward substitution `Lᵀ x_p = w` (applying inverse
    ///    intra-supernode permutations).
    /// 5. Inverse permutation `x = Pᵀ x_p` and optional equilibration unscaling `x ← D_s x`.
    ///
    /// # References
    ///
    /// - J. R. Bunch and L. Kaufman, *"Some Stable Methods for Calculating Inertia and Solving
    ///   Symmetric Linear Systems"*, Mathematics of Computation 31(137):163–179, 1977.
    /// - J. W. H. Liu, *"The Multifrontal Method for Sparse Matrix Solution: Theory and Practice"*,
    ///   SIAM Review 34(1):82–109, 1992.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver (reuses internal device scratch
    ///   vectors).
    /// - `client`: Active CubeCL compute client.
    /// - `b`: Right-hand side device vector of length [`Self::dim`].
    /// - `x`: Output device vector of length [`Self::dim`] overwritten with the solution.
    ///
    /// # Returns
    ///
    /// `Ok(())` after enqueueing the GPU triangular and block-diagonal solve kernels.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] or
    ///   [`Self::factorize_device_status`] has not been called successfully.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len()` or `x.len()` does not equal
    ///   [`Self::dim`].
    pub fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseLdlt"));
        }
        let n = self.symbolic.n;
        if b.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::solve (b length)",
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::solve (x length)",
                expected: n,
                actual: x.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }

        let (cc_n, cd_n) = launch_config_1d(n);

        // 1. Optional symmetric equilibration D_s * b, then permute y_work <- P * (D_s * b).
        let permute_in = |s: &Self| -> Result<()> {
            let rhs_handle = if let Some(ref ds) = s.eq_scale {
                let mut z_vec = DeviceVec::<F>::from_handle(s.z_buf.clone(), n);
                scale_vec_with_device_factors(client, ds, b, &mut z_vec)?;
                s.z_buf.clone()
            } else {
                b.handle().clone()
            };
            unsafe {
                permute_vec_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    BufferArg::from_raw_parts(rhs_handle, n),
                    BufferArg::from_raw_parts(s.perm_dev.clone(), n),
                    BufferArg::from_raw_parts(s.y_work.clone(), n),
                    n as u32,
                );
            }
            Ok(())
        };
        permute_in(self)?;

        // 2-4. Forward solve, block-diagonal D solve, and backward solve (graph-cached when enabled).
        let mut graph = core::mem::replace(&mut self.solve_graph, CachedGraph::Cold);
        let needs_retry = graph.execute_or_replay(client, self.graph_capture, || {
            self.solve_interior(client);
        });
        self.solve_graph = graph;
        if needs_retry {
            permute_in(self)?;
            self.solve_interior(client);
        }

        // 5. Unpermute x <- P^T * x_perm.
        unsafe {
            unpermute_vec_kernel::launch_unchecked::<F>(
                client,
                cc_n,
                cd_n,
                BufferArg::from_raw_parts(self.y_work.clone(), n),
                BufferArg::from_raw_parts(self.inv_perm_dev.clone(), n),
                x.as_array_arg(),
                n as u32,
            );
        }
        if let Some(ref ds) = self.eq_scale {
            let x_ro = DeviceVec::<F>::from_handle(x.handle().clone(), n);
            scale_vec_with_device_factors(client, ds, &x_ro, x)?;
        }

        Ok(())
    }

    fn solve_interior(&self, client: &Client) {
        if self.solve_fast_fused {
            self.solve_interior_fused(client);
        } else {
            self.solve_forward_interior(client);
            self.solve_diag_interior(client, self.symbolic.n);
            self.solve_backward_interior(client);
        }
    }

    fn solve_interior_fused(&self, client: &Client) {
        let n = self.symbolic.n;
        let l_len = self.symbolic.l_total_elems.max(1);
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let rows_len = self.symbolic.snode_rows_flat.len().max(1);
        let fwd_len = self.fwd_work_len;
        let pull_len = self.fwd_pull_tables_len;
        let pull_src_base = self.fwd_pull_src_base as u32;
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let need_storage_sync = !crate::context::is_cuda_or_hip(client);
        let trsv_sred_len: usize = if use_plane { 1 } else { 256 };

        // 1. Fused bottom-subtree forward solve (no boundary gather launch; ancestors pull-gather).
        if let Some(ref st) = self.solve_subtree {
            unsafe {
                batched_ldlt_subtree_fwd_kernel::launch_unchecked::<F>(
                    client,
                    grid_2d_for_blocks(st.num_subtrees, 1),
                    CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                    BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                    BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                    BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                    BufferArg::from_raw_parts(self.y_work.clone(), n),
                    BufferArg::from_raw_parts(self.z_buf.clone(), n),
                    BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                    BufferArg::from_raw_parts(st.subtree_solve_tables.clone(), st.solve_tables_len),
                    st.num_subtrees as u32,
                    st.solve_nodes_base as u32,
                    use_plane,
                    need_storage_sync,
                );
            }
        }

        // 2. Forward sweep with fused descendant pull-gather (zero fwd_gather launches).
        let solve_start_lvl = self.solve_subtree.as_ref().map_or(0, |s| s.cutoff_level);
        let apex_active = if use_plane {
            self.solve_apex.as_ref()
        } else {
            None
        };
        let fwd_end_lvl = if let Some(apex) = apex_active {
            apex.apex_start_lvl
        } else if self.solve_root_fused {
            self.levels.len() - 1
        } else {
            self.levels.len()
        };
        for lvl in &self.levels[solve_start_lvl..fwd_end_lvl] {
            if let Some((ref small_ids, cnt)) = lvl.solve_small_snodes {
                unsafe {
                    ldlt_fwd_snode_small_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.z_buf.clone(), n),
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.fwd_pull_tables.clone(), pull_len),
                        BufferArg::from_raw_parts(small_ids.clone(), cnt),
                        cnt as u32,
                        pull_src_base,
                        use_plane,
                        true,
                    );
                }
            }
            if let Some((ref ids, cnt)) = lvl.solve_med_trsv {
                unsafe {
                    batched_ldlt_fwd_trsv_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.z_buf.clone(), n),
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.fwd_pull_tables.clone(), pull_len),
                        BufferArg::from_raw_parts(ids.clone(), cnt),
                        cnt as u32,
                        pull_src_base,
                        use_plane,
                        true,
                    );
                }
            }
        }

        // 3. Fused multi-level apex (or single-level root) fwd + D^{-1} + bwd -> y_work.
        if let Some(apex) = apex_active {
            unsafe {
                batched_ldlt_apex_fwd_bwd_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                    BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                    BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                    BufferArg::from_raw_parts(self.y_work.clone(), n),
                    BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                    BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                    BufferArg::from_raw_parts(apex.apex_tables.clone(), apex.apex_tables_len),
                    apex.num_apex_levels as u32,
                    apex.node_meta_base as u32,
                    apex.pull_ptr_base as u32,
                    apex.pull_src_base as u32,
                    need_storage_sync,
                );
            }
        } else if let Some((ref root_ids, cnt)) = self.solve_root_ids {
            unsafe {
                batched_ldlt_root_fwd_bwd_kernel::launch_unchecked::<F>(
                    client,
                    grid_2d_for_blocks(cnt, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                    BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                    BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                    BufferArg::from_raw_parts(self.y_work.clone(), n),
                    BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                    BufferArg::from_raw_parts(self.fwd_pull_tables.clone(), pull_len),
                    BufferArg::from_raw_parts(root_ids.clone(), cnt),
                    cnt as u32,
                    pull_src_base,
                    use_plane,
                    trsv_sred_len,
                );
            }
        }

        // 4. Backward sweep with fused D^{-1} (reads z_buf directly; zero diag_solve launch).
        for lvl in self.levels[solve_start_lvl..fwd_end_lvl].iter().rev() {
            if let Some((ref small_ids, cnt)) = lvl.solve_small_snodes {
                unsafe {
                    ldlt_bwd_snode_small_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                        BufferArg::from_raw_parts(self.z_buf.clone(), n),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(small_ids.clone(), cnt),
                        cnt as u32,
                        use_plane,
                        true,
                    );
                }
            }
            if let Some((ref ids, cnt)) = lvl.solve_med_trsv {
                unsafe {
                    batched_ldlt_bwd_trsv_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.z_buf.clone(), n),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                        BufferArg::from_raw_parts(ids.clone(), cnt),
                        cnt as u32,
                        use_plane,
                        true,
                        trsv_sred_len,
                    );
                }
            }
        }

        // 5. Fused bottom-subtree backward solve with fused D^{-1}.
        if let Some(ref st) = self.solve_subtree {
            unsafe {
                batched_ldlt_subtree_bwd_kernel::launch_unchecked::<F>(
                    client,
                    grid_2d_for_blocks(st.num_subtrees, 1),
                    CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                    BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                    BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                    BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                    BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                    BufferArg::from_raw_parts(self.z_buf.clone(), n),
                    BufferArg::from_raw_parts(self.y_work.clone(), n),
                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                    BufferArg::from_raw_parts(st.subtree_solve_tables.clone(), st.solve_tables_len),
                    st.num_subtrees as u32,
                    st.solve_nodes_base as u32,
                    use_plane,
                    true,
                    need_storage_sync,
                );
            }
        }
    }

    fn solve_forward_interior(&self, client: &Client) {
        let n = self.symbolic.n;
        let l_len = self.symbolic.l_total_elems.max(1);
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let rows_len = self.symbolic.snode_rows_flat.len().max(1);
        let fwd_len = self.fwd_work_len;
        let pull_len = self.fwd_pull_tables_len;
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let need_storage_sync = !crate::context::is_cuda_or_hip(client);

        let l_raw = RawBuf::new(&self.l_values, l_len);
        let z_raw = RawBuf::new(&self.z_buf, n);

        // 2a. Fused bottom-subtree forward solve across levels `0..solve_start_lvl` + single boundary gather.
        if let Some(ref st) = self.solve_subtree {
            unsafe {
                batched_ldlt_subtree_fwd_kernel::launch_unchecked::<F>(
                    client,
                    grid_2d_for_blocks(st.num_subtrees, 1),
                    CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                    BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                    BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                    BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                    BufferArg::from_raw_parts(self.y_work.clone(), n),
                    BufferArg::from_raw_parts(self.z_buf.clone(), n),
                    BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                    BufferArg::from_raw_parts(st.subtree_solve_tables.clone(), st.solve_tables_len),
                    st.num_subtrees as u32,
                    st.solve_nodes_base as u32,
                    use_plane,
                    need_storage_sync,
                );
            }
            if st.fwd_num_targets > 0 {
                let (cc_t, cd_t) = launch_config_1d(st.fwd_num_targets);
                unsafe {
                    ldlt_fwd_gather_sub_kernel::launch_unchecked::<F>(
                        client,
                        cc_t,
                        cd_t,
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(st.fwd_target_rows.clone(), st.fwd_num_targets),
                        BufferArg::from_raw_parts(st.fwd_row_ptr.clone(), st.fwd_num_targets + 1),
                        BufferArg::from_raw_parts(
                            st.fwd_src_indices.clone(),
                            st.fwd_src_len.max(1),
                        ),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        st.fwd_num_targets as u32,
                    );
                }
            }
        }

        // 2b. Forward solve L z = P b (bottom-up by level for `solve_start_lvl..`).
        let solve_start_lvl = self.solve_subtree.as_ref().map_or(0, |s| s.cutoff_level);
        for lvl in &self.levels[solve_start_lvl..] {
            if let Some((ref small_ids, cnt)) = lvl.solve_small_snodes {
                unsafe {
                    ldlt_fwd_snode_small_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.z_buf.clone(), n),
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.fwd_pull_tables.clone(), pull_len),
                        BufferArg::from_raw_parts(small_ids.clone(), cnt),
                        cnt as u32,
                        0u32,
                        use_plane,
                        false,
                    );
                }
            }
            if let Some((ref ids, cnt)) = lvl.solve_med_trsv {
                unsafe {
                    batched_ldlt_fwd_trsv_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.z_buf.clone(), n),
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.fwd_pull_tables.clone(), pull_len),
                        BufferArg::from_raw_parts(ids.clone(), cnt),
                        cnt as u32,
                        0u32,
                        use_plane,
                        false,
                    );
                }
            }
            for &s in &lvl.solve_huge_trsv {
                let sm = &self.symbolic.snodes[s];
                let k = sm.ncols;
                let (cc_k, cd_k) = launch_config_1d(k);
                unsafe {
                    ldlt_permute_sub_kernel::launch_unchecked::<F>(
                        client,
                        cc_k,
                        cd_k,
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.z_buf.clone(), n),
                        sm.col_start as u32,
                        k as u32,
                    );
                }
                trsv_submatrix::<F>(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    Diag::Unit,
                    k,
                    l_raw,
                    sm.val_offset,
                    sm.nrows,
                    z_raw,
                    sm.col_start,
                );
            }
            if let Some((ref tiles, num_tiles)) = lvl.solve_fwd_gemv_tiles {
                unsafe {
                    batched_ldlt_fwd_gemv_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(num_tiles, 1),
                        CubeDim::new_1d(SOLVE_FWD_GEMV_ROWS as u32),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.z_buf.clone(), n),
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(tiles.clone(), num_tiles * 2),
                        num_tiles as u32,
                    );
                }
            }
            if lvl.fwd_num_targets > 0 {
                let (cc_t, cd_t) = launch_config_1d(lvl.fwd_num_targets);
                unsafe {
                    ldlt_fwd_gather_sub_kernel::launch_unchecked::<F>(
                        client,
                        cc_t,
                        cd_t,
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(lvl.fwd_target_rows.clone(), lvl.fwd_num_targets),
                        BufferArg::from_raw_parts(lvl.fwd_row_ptr.clone(), lvl.fwd_num_targets + 1),
                        BufferArg::from_raw_parts(
                            lvl.fwd_src_indices.clone(),
                            lvl.fwd_src_len.max(1),
                        ),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        lvl.fwd_num_targets as u32,
                    );
                }
            }
        }
    }

    fn solve_diag_interior(&self, client: &Client, count: usize) {
        let n = self.symbolic.n;
        if count == 0 {
            return;
        }
        let (cc_c, cd_c) = launch_config_1d(count);
        // 3. Block-diagonal solve D * w = z on 0..count.
        unsafe {
            ldlt_diag_solve_kernel::launch_unchecked::<F>(
                client,
                cc_c,
                cd_c,
                BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                BufferArg::from_raw_parts(self.z_buf.clone(), n),
                BufferArg::from_raw_parts(self.w_buf.clone(), n),
                count as u32,
            );
        }
    }

    fn solve_backward_interior(&self, client: &Client) {
        let n = self.symbolic.n;
        let l_len = self.symbolic.l_total_elems.max(1);
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let rows_len = self.symbolic.snode_rows_flat.len().max(1);
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let trsv_sred_len: usize = if use_plane { 1 } else { 256 };
        let l_raw = RawBuf::new(&self.l_values, l_len);
        let w_raw = RawBuf::new(&self.w_buf, n);

        // 4a. Backward solve L^T x_perm = w (top-down by level for `solve_start_lvl..`), storing x_perm into y_work.
        let solve_start_lvl = self.solve_subtree.as_ref().map_or(0, |s| s.cutoff_level);
        for lvl in self.levels[solve_start_lvl..].iter().rev() {
            if let Some((ref small_ids, cnt)) = lvl.solve_small_snodes {
                unsafe {
                    ldlt_bwd_snode_small_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                        BufferArg::from_raw_parts(self.w_buf.clone(), n),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(small_ids.clone(), cnt),
                        cnt as u32,
                        use_plane,
                        false,
                    );
                }
            }
            if let Some((ref tiles, num_tiles)) = lvl.solve_bwd_gemv_tiles {
                unsafe {
                    batched_ldlt_bwd_gemv_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(num_tiles, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.w_buf.clone(), n),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                        BufferArg::from_raw_parts(tiles.clone(), num_tiles * 2),
                        num_tiles as u32,
                        use_plane,
                    );
                }
            }
            if let Some((ref ids, cnt)) = lvl.solve_med_trsv {
                unsafe {
                    batched_ldlt_bwd_trsv_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.w_buf.clone(), n),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                        BufferArg::from_raw_parts(ids.clone(), cnt),
                        cnt as u32,
                        use_plane,
                        false,
                        trsv_sred_len,
                    );
                }
            }
            for &s in &lvl.solve_huge_trsv {
                let sm = &self.symbolic.snodes[s];
                let k = sm.ncols;
                trsv_submatrix::<F>(
                    client,
                    Uplo::Lower,
                    Transpose::Trans,
                    Diag::Unit,
                    k,
                    l_raw,
                    sm.val_offset,
                    sm.nrows,
                    w_raw,
                    sm.col_start,
                );
                let (cc_k, cd_k) = launch_config_1d(k);
                unsafe {
                    ldlt_unpermute_sub_kernel::launch_unchecked::<F>(
                        client,
                        cc_k,
                        cd_k,
                        BufferArg::from_raw_parts(self.w_buf.clone(), n),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        sm.col_start as u32,
                        k as u32,
                    );
                }
            }
        }

        // 4b. Fused bottom-subtree backward solve across levels `0..solve_start_lvl` (zero gather).
        if let Some(ref st) = self.solve_subtree {
            let need_storage_sync = !crate::context::is_cuda_or_hip(client);
            unsafe {
                batched_ldlt_subtree_bwd_kernel::launch_unchecked::<F>(
                    client,
                    grid_2d_for_blocks(st.num_subtrees, 1),
                    CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                    BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                    BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                    BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                    BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                    BufferArg::from_raw_parts(self.w_buf.clone(), n),
                    BufferArg::from_raw_parts(self.y_work.clone(), n),
                    BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                    BufferArg::from_raw_parts(st.subtree_solve_tables.clone(), st.solve_tables_len),
                    st.num_subtrees as u32,
                    st.solve_nodes_base as u32,
                    use_plane,
                    false,
                    need_storage_sync,
                );
            }
        }
    }

    /// Solves the multi-right-hand-side symmetric linear system `A X = B` out-of-place for
    /// column-major [`DenseMatrix`]es.
    ///
    /// Matches the out-of-place signature of [`crate::SparseCholesky::solve_mat`]. Extracts
    /// each column of `b`, applies the full GPU `L D Lᵀ` solve (including any configured
    /// symmetric equilibration), and writes the resulting column into `x`.
    ///
    /// # References
    ///
    /// - J. R. Bunch and L. Kaufman, *"Some Stable Methods for Calculating Inertia and Solving
    ///   Symmetric Linear Systems"*, Mathematics of Computation 31(137):163–179, 1977.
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
    /// `Ok(())` after solving all `nrhs` columns on the GPU.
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
            return Err(LibreSparseError::NotFactorized("SparseLdlt"));
        }
        let n = self.symbolic.n;
        if b.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::solve_mat (B rows)",
                expected: n,
                actual: b.nrows(),
            });
        }
        if x.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::solve_mat (X rows)",
                expected: n,
                actual: x.nrows(),
            });
        }
        if b.ncols() != x.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::solve_mat (RHS count)",
                expected: b.ncols(),
                actual: x.ncols(),
            });
        }
        let nrhs = b.ncols();
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        let rhs_col = DeviceVec::<F>::uninit(client, n);
        let mut sol_col = DeviceVec::<F>::uninit(client, n);
        let ld_b = b.ld();
        let ld_x = x.ld();
        let (cc, cd) = launch_config_1d(n);
        for c in 0..nrhs {
            unsafe {
                copy_col_out_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    b.raw_buf().as_arg(),
                    rhs_col.as_array_arg(),
                    (c * ld_b) as u32,
                    n as u32,
                );
            }
            self.solve(client, &rhs_col, &mut sol_col)?;
            unsafe {
                copy_col_in_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    sol_col.as_array_arg(),
                    x.raw_buf().as_arg(),
                    (c * ld_x) as u32,
                    n as u32,
                );
            }
        }
        Ok(())
    }

    /// Solves the multi-right-hand-side symmetric linear system `A X = B` in-place, overwriting
    /// `b` with the solution `X`.
    ///
    /// Processes each column of `b` through [`Self::solve`] using reusable single-column device
    /// buffers, avoiding allocation of a separate `n × nrhs` output matrix.
    ///
    /// # References
    ///
    /// - J. R. Bunch and L. Kaufman, *"Some Stable Methods for Calculating Inertia and Solving
    ///   Symmetric Linear Systems"*, Mathematics of Computation 31(137):163–179, 1977.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `b`: Column-major right-hand side matrix `B` of dimensions `n × nrhs` (`n == self.dim()`)
    ///   that is overwritten in-place with the solution `X = A⁻¹ B`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after overwriting all columns of `b` with the corresponding solutions.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if the solver has not been factorized yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != self.dim()`.
    pub fn solve_mat_in_place(&mut self, client: &Client, b: &mut DenseMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat_in_place")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseLdlt"));
        }
        let n = self.symbolic.n;
        if b.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::solve_mat_in_place (B nrows)",
                expected: n,
                actual: b.nrows(),
            });
        }
        let nrhs = b.ncols();
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        // Solve each RHS column using pre-allocated buffers.
        let rhs_col = DeviceVec::<F>::uninit(client, n);
        let mut sol_col = DeviceVec::<F>::uninit(client, n);
        let ld = b.ld();
        let (cc, cd) = launch_config_1d(n);
        for c in 0..nrhs {
            unsafe {
                copy_col_out_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    b.raw_buf().as_arg(),
                    rhs_col.as_array_arg(),
                    (c * ld) as u32,
                    n as u32,
                );
            }
            self.solve(client, &rhs_col, &mut sol_col)?;
            unsafe {
                copy_col_in_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    sol_col.as_array_arg(),
                    b.raw_buf().as_arg(),
                    (c * ld) as u32,
                    n as u32,
                );
            }
        }
        Ok(())
    }

    /// Constrained-ordering multifrontal symbolic analysis for [`crate::SparseSchurSolver`]
    /// (`SchurFactorKind::Ldlt`).
    pub(crate) fn analyze_schur_pattern(
        client: &Client,
        a: &CsrMatrix<F>,
        row_ptr: &[i32],
        col_ind: &[i32],
        interior_indices: &[usize],
        schur_indices: &[usize],
        ordering: Ordering,
    ) -> Result<Self> {
        let config = LdltConfig::default();
        let symbolic = SymbolicCholesky::analyze_schur_with_config(
            a.nrows(),
            row_ptr,
            col_ind,
            interior_indices,
            schur_indices,
            ordering,
            config.supernode,
        )?;
        let mut solver = Self::from_symbolic_with_config(client, symbolic, config);
        solver.expected_pattern_id = Some(a.pattern_id());
        Ok(solver)
    }

    /// Numerically eliminate interior DOFs via multifrontal Bunch–Kaufman `L D Lᵀ` and write the
    /// exact symmetrized Schur complement `S = A₂₂ - A₂₁ A₁₁⁻¹ A₁₂` into `schur_out`.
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

        let inertia = match status.read_inertia(client) {
            Ok(inertia) => inertia,
            Err(err) => {
                self.factorized = false;
                return Err(err);
            }
        };
        self.last_inertia = inertia;
        self.factorized = true;
        Ok(())
    }

    /// Forward Schur elimination: `g_S = b₂ - A₂₁ A₁₁⁻¹ b₁` in a single bottom-up interior sweep.
    pub(crate) fn forward_eliminate_schur(
        &mut self,
        client: &Client,
        b: &DeviceVec<F>,
    ) -> Result<DeviceVec<F>> {
        let n = self.symbolic.n;
        let n2 = self.symbolic.schur_dim;
        let n1 = n - n2;
        let (cc_n, cd_n) = launch_config_1d(n);

        unsafe {
            permute_vec_kernel::launch_unchecked::<F>(
                client,
                cc_n,
                cd_n,
                BufferArg::from_raw_parts(b.handle().clone(), n),
                BufferArg::from_raw_parts(self.perm_dev.clone(), n),
                BufferArg::from_raw_parts(self.y_work.clone(), n),
                n as u32,
            );
        }

        self.solve_forward_interior(client);

        let g_s = DeviceVec::<F>::uninit(client, n2);
        let (cc2, cd2) = launch_config_1d(n2);
        unsafe {
            copy_subslice_kernel::launch_unchecked::<F>(
                client,
                cc2,
                cd2,
                BufferArg::from_raw_parts(self.y_work.clone(), n),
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
        let n = self.symbolic.n;
        let n2 = self.symbolic.schur_dim;
        let n1 = n - n2;
        let (cc_n, cd_n) = launch_config_1d(n);

        // 1. Permute y_work = P * b, forward solve L_11 z_1 = P_1 b_1, then D_1 w_1 = z_1.
        unsafe {
            permute_vec_kernel::launch_unchecked::<F>(
                client,
                cc_n.clone(),
                cd_n,
                BufferArg::from_raw_parts(b.handle().clone(), n),
                BufferArg::from_raw_parts(self.perm_dev.clone(), n),
                BufferArg::from_raw_parts(self.y_work.clone(), n),
                n as u32,
            );
        }
        self.solve_forward_interior(client);
        self.solve_diag_interior(client, n1);

        // 2. Write x2 into y_work[n1..n], then backward solve L_11^T x_1 = w_1 - L_21^T x2.
        let (cc2, cd2) = launch_config_1d(n2);
        unsafe {
            copy_subslice_kernel::launch_unchecked::<F>(
                client,
                cc2,
                cd2,
                x2.as_array_arg(),
                0u32,
                BufferArg::from_raw_parts(self.y_work.clone(), n),
                n1 as u32,
                n2 as u32,
            );
        }
        self.solve_backward_interior(client);

        // 3. Unpermute x_full = P^T * y_work.
        unsafe {
            unpermute_vec_kernel::launch_unchecked::<F>(
                client,
                cc_n,
                cd_n,
                BufferArg::from_raw_parts(self.y_work.clone(), n),
                BufferArg::from_raw_parts(self.inv_perm_dev.clone(), n),
                x_full.as_array_arg(),
                n as u32,
            );
        }
        Ok(())
    }
}

impl<F: Float + CubeElement + num_traits::Float> crate::traits::DirectSolver<F> for SparseLdlt<F> {
    #[inline]
    fn dim(&self) -> usize {
        self.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.is_factorized()
    }

    fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        SparseLdlt::solve(self, client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        SparseLdlt::solve_mat(self, client, b, x)
    }
}

#[cube(launch_unchecked)]
fn copy_col_out_kernel<F: Float>(mat: &[F], vec: &mut [F], col_off: u32, n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let off = col_off as usize;
    let limit = n as usize;
    while i < limit {
        vec[i] = mat[off + i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn copy_col_in_kernel<F: Float>(vec: &[F], mat: &mut [F], col_off: u32, n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let off = col_off as usize;
    let limit = n as usize;
    while i < limit {
        mat[off + i] = vec[i];
        i += stride;
    }
}
