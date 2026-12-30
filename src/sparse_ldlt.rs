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
const BK_MEDIUM_MAX_COLS: usize = 160;
const BK_MEDIUM_THREADS: usize = 256;
const BK_MEDIUM_NB: usize = 8;
const BK_MEDIUM_PANEL_COLS: usize = BK_MEDIUM_NB + 1; // 8-col mini-panel + 1 optional 2x2 straddle col
const BK_PANEL_NB_F64: usize = 16;
const BK_PANEL_NB_F32: usize = 32;
const SCHUR_HALF_SMEM: usize = 16 * SMALL_SMEM_STRIDE; // 528 elements (32 x 16 padded)
const SCHUR64_TILE: usize = 64;
const SCHUR64_STRIDE: usize = SCHUR64_TILE + 1;
const SCHUR64_K: usize = 8;
const SCHUR64_SMEM: usize = SCHUR64_K * SCHUR64_STRIDE; // 520 elements (64 x 8 padded, 8.3 KB total in f64)
const BATCHED_SCHUR_MAX_MOFF: usize = 384;
const SMALL_CB_MOFF: usize = 64;
const SOLVE_TRSV_MAX_COLS: usize = 512;
const SOLVE_TRSV_PANEL: usize = 32;
const SOLVE_TRSV_SMEM_STRIDE: usize = SOLVE_TRSV_PANEL + 1;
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
            supernode: SupernodeConfig::default(),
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
fn zero_u32_3_kernel(buf: &mut [u32]) {
    if ABSOLUTE_POS < 3 {
        buf[ABSOLUTE_POS] = 0u32;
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

/// Parent-centric small extend-add (zero float atomics).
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
) {
    let pidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if pidx >= num_parents as usize {
        terminate!();
    }
    let p = parent_meta[pidx * 3] as usize;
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
        let total = c_moff * c_moff;

        let mut idx = tid;
        while idx < total {
            let ic = idx / c_moff;
            let jc = idx - ic * c_moff;
            if ic >= jc {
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
            idx += nthreads;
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

/// Helper: symmetric swap of rows/cols `(a, b)` (`a < b`) in lower-triangular SMEM `s[c * 33 + r]`,
/// including already-factored unit-lower columns `0..a` and `s_perm[a] <-> s_perm[b]`.
#[cube]
fn smem_sym_swap<F: Float>(
    s: &mut Shared<[F]>,
    s_perm: &mut Shared<[u32]>,
    a: usize,
    b: usize,
    k: usize,
    tid: usize,
) {
    if tid == 0 {
        // Swap diagonals.
        let da = s[a * SMALL_SMEM_STRIDE + a];
        let db = s[b * SMALL_SMEM_STRIDE + b];
        s[a * SMALL_SMEM_STRIDE + a] = db;
        s[b * SMALL_SMEM_STRIDE + b] = da;
        // Swap permutation entries.
        let pa = s_perm[a];
        let pb = s_perm[b];
        s_perm[a] = pb;
        s_perm[b] = pa;
    }
    // Swap already-factored L rows a and b for columns 0..a.
    if tid < a {
        let la = s[tid * SMALL_SMEM_STRIDE + a];
        let lb = s[tid * SMALL_SMEM_STRIDE + b];
        s[tid * SMALL_SMEM_STRIDE + a] = lb;
        s[tid * SMALL_SMEM_STRIDE + b] = la;
    }
    // Swap between a+1..b: F[i, a] <-> F[b, i].
    if tid > a && tid < b {
        let va = s[a * SMALL_SMEM_STRIDE + tid];
        let vb = s[tid * SMALL_SMEM_STRIDE + b];
        s[a * SMALL_SMEM_STRIDE + tid] = vb;
        s[tid * SMALL_SMEM_STRIDE + b] = va;
    }
    // Swap below b (b+1..k): F[i, a] <-> F[i, b].
    if tid > b && tid < k {
        let va = s[a * SMALL_SMEM_STRIDE + tid];
        let vb = s[b * SMALL_SMEM_STRIDE + tid];
        s[a * SMALL_SMEM_STRIDE + tid] = vb;
        s[b * SMALL_SMEM_STRIDE + tid] = va;
    }
}

/// Batched small-supernode (`ncols <= 32`) Bunch–Kaufman $P_s F_{00} P_s^T = L_s D_s L_s^T$
/// kernel (1 CTA of 32 threads per supernode, 8 storage buffers).
///
/// Packs `d_data` as interleaved `[d_diag[col], d_sub[col]]` (length `2 * n`) and `p_meta` as
/// interleaved `[d_type[col] as u32, local_perm[col]]` (length `2 * n`) to stay strictly within
/// WebGPU's `<= 8` storage buffer limit.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_bk_small_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    d_data: &mut [F],   // [2*col] = d_diag, [2*col + 1] = d_sub
    p_meta: &mut [u32], // [2*col] = d_type (0=zero, 1=1x1, 2=2x2_first, 3=2x2_second), [2*col+1] = local_perm
    inertia: &mut [Atomic<u32>],
    snode_meta: &[u32],
    snode_ids: &[u32],
    alpha: InputScalar,
    zero_tol: InputScalar,
    static_reg: InputScalar,
    count: u32,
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

    let tid = UNIT_POS_X as usize;
    let mut sm = Shared::<[F]>::new_slice(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_perm = Shared::<[u32]>::new_slice(SMALL_SNODE_COLS);
    let mut s_d_diag = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);
    let mut s_d_sub = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);
    let mut s_d_type = Shared::<[u32]>::new_slice(SMALL_SNODE_COLS);
    // Scratch scalars for pivot decision: [0]=step_mode (1=1x1, 2=2x2, 0=zero), [1]=swap_a, [2]=swap_b, [3]=pos, [4]=neg, [5]=zero
    let mut s_ctrl = Shared::<[u32]>::new_slice(6usize);
    let mut s_inv_d = Shared::<[F]>::new_slice(1usize);

    if tid < k {
        s_perm[tid] = tid as u32;
        s_d_diag[tid] = F::new(0.0_f32);
        s_d_sub[tid] = F::new(0.0_f32);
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

    let mut j = 0usize;
    while j < k {
        // Thread 0 chooses 1x1 or 2x2 Bunch-Kaufman pivot inside the <= 32x32 SMEM block
        // and pre-inverts 1/d or 1/det once for all 32 threads.
        if tid == 0 {
            let d_jj = sm[j * SMALL_SMEM_STRIDE + j];
            let ajj = F::abs(d_jj);
            let mut omega1 = F::new(0.0_f32);
            let mut r = j;
            let mut i = j + 1;
            while i < k {
                let v = F::abs(sm[j * SMALL_SMEM_STRIDE + i]);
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
                s_inv_d[0] = F::new(1.0_f32) / d_jj;
            } else {
                // Scan row/col r for largest off-diagonal entry omega_r.
                let d_rr = sm[r * SMALL_SMEM_STRIDE + r];
                let arr = F::abs(d_rr);
                let mut omega_r = F::new(0.0_f32);
                let mut ii = j;
                while ii < k {
                    if ii != r {
                        let v = if ii > r {
                            F::abs(sm[r * SMALL_SMEM_STRIDE + ii])
                        } else {
                            F::abs(sm[ii * SMALL_SMEM_STRIDE + r])
                        };
                        if v > omega_r {
                            omega_r = v;
                        }
                    }
                    ii += 1;
                }

                if arr >= alpha * omega_r && arr > zero_tol {
                    // 1x1 pivot after swapping (j, r).
                    s_ctrl[0] = 1u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = r as u32;
                    s_inv_d[0] = F::new(1.0_f32) / d_rr;
                } else {
                    // 2x2 pivot on (j, r) -> swap (j+1, r).
                    let b_jr = sm[j * SMALL_SMEM_STRIDE + r];
                    s_ctrl[0] = 2u32;
                    s_ctrl[1] = (j + 1) as u32;
                    s_ctrl[2] = r as u32;
                    s_inv_d[0] = F::new(1.0_f32) / (d_jj * d_rr - b_jr * b_jr);
                }
            }
        }
        sync_cube();

        let mode = s_ctrl[0];
        let sw_a = s_ctrl[1] as usize;
        let sw_b = s_ctrl[2] as usize;

        if sw_a != sw_b {
            smem_sym_swap(&mut sm, &mut s_perm, sw_a, sw_b, k, tid);
            sync_cube();
        }

        if mode == 0u32 {
            if tid == 0 {
                let diag_orig = sm[j * SMALL_SMEM_STRIDE + j];
                if static_reg > F::new(0.0_f32) {
                    let reg = if diag_orig < F::new(0.0_f32) {
                        F::new(0.0_f32) - static_reg
                    } else {
                        static_reg
                    };
                    s_d_diag[j] = reg;
                    s_d_sub[j] = F::new(0.0_f32);
                    s_d_type[j] = 1u32;
                    if reg > F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                    } else {
                        s_ctrl[4] += 1u32;
                    }
                } else {
                    s_d_diag[j] = F::new(0.0_f32);
                    s_d_sub[j] = F::new(0.0_f32);
                    s_d_type[j] = 0u32;
                    s_ctrl[5] += 1u32;
                }
                sm[j * SMALL_SMEM_STRIDE + j] = F::new(1.0_f32);
            }
            if tid > j && tid < k {
                sm[j * SMALL_SMEM_STRIDE + tid] = F::new(0.0_f32);
            }
            sync_cube();
            j += 1;
        } else if mode == 1u32 {
            let d = sm[j * SMALL_SMEM_STRIDE + j];
            let inv_d = s_inv_d[0];
            if tid == 0 {
                s_d_diag[j] = d;
                s_d_sub[j] = F::new(0.0_f32);
                s_d_type[j] = 1u32;
                if d > F::new(0.0_f32) {
                    s_ctrl[3] += 1u32;
                } else {
                    s_ctrl[4] += 1u32;
                }
            }
            if tid > j && tid < k {
                let w_i = sm[j * SMALL_SMEM_STRIDE + tid];
                sm[j * SMALL_SMEM_STRIDE + tid] = w_i * inv_d;
            }
            sync_cube();
            if tid == 0 {
                sm[j * SMALL_SMEM_STRIDE + j] = F::new(1.0_f32);
            }

            if tid > j && tid < k {
                let l_r = sm[j * SMALL_SMEM_STRIDE + tid];
                let w_r = l_r * d;
                let mut c = j + 1;
                while c <= tid {
                    let l_c = sm[j * SMALL_SMEM_STRIDE + c];
                    let pos = c * SMALL_SMEM_STRIDE + tid;
                    let cur = sm[pos];
                    sm[pos] = cur - w_r * l_c;
                    c += 1;
                }
            }
            sync_cube();
            j += 1;
        } else {
            // 2x2 pivot at (j, j+1).
            let a = sm[j * SMALL_SMEM_STRIDE + j];
            let b = sm[j * SMALL_SMEM_STRIDE + (j + 1)];
            let c_val = sm[(j + 1) * SMALL_SMEM_STRIDE + (j + 1)];
            let det = a * c_val - b * b;
            let inv_det = s_inv_d[0];

            if tid == 0 {
                s_d_diag[j] = a;
                s_d_sub[j] = b;
                s_d_type[j] = 2u32;
                s_d_diag[j + 1] = c_val;
                s_d_sub[j + 1] = b;
                s_d_type[j + 1] = 3u32;
                // Inertia of 2x2 symmetric block [[a, b], [b, c]]:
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
            }

            if tid > j + 1 && tid < k {
                let w0 = sm[j * SMALL_SMEM_STRIDE + tid];
                let w1 = sm[(j + 1) * SMALL_SMEM_STRIDE + tid];
                sm[j * SMALL_SMEM_STRIDE + tid] = (c_val * w0 - b * w1) * inv_det;
                sm[(j + 1) * SMALL_SMEM_STRIDE + tid] = (a * w1 - b * w0) * inv_det;
            }
            sync_cube();
            if tid == 0 {
                sm[j * SMALL_SMEM_STRIDE + j] = F::new(1.0_f32);
                sm[j * SMALL_SMEM_STRIDE + (j + 1)] = F::new(0.0_f32);
                sm[(j + 1) * SMALL_SMEM_STRIDE + (j + 1)] = F::new(1.0_f32);
            }

            if tid > j + 1 && tid < k {
                let l0 = sm[j * SMALL_SMEM_STRIDE + tid];
                let l1 = sm[(j + 1) * SMALL_SMEM_STRIDE + tid];
                let w0 = a * l0 + b * l1;
                let w1 = b * l0 + c_val * l1;
                let mut col = j + 2;
                while col <= tid {
                    let lc0 = sm[j * SMALL_SMEM_STRIDE + col];
                    let lc1 = sm[(j + 1) * SMALL_SMEM_STRIDE + col];
                    let pos = col * SMALL_SMEM_STRIDE + tid;
                    let cur = sm[pos];
                    sm[pos] = cur - (w0 * lc0 + w1 * lc1);
                    col += 1;
                }
            }
            sync_cube();
            j += 2;
        }
    }

    // Write L_s, d_data, p_meta back to global memory and accumulate inertia.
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

/// Level-batched blocked medium-supernode (`32 < ncols <= 160`) Bunch–Kaufman factorization kernel.
///
/// Runs 1 CTA of 256 threads (8 warps) per supernode across all medium supernodes at a tree level
/// in a single launch (6 storage buffers, `<= 14.5 KB` SMEM in `f64`, zero workspace buffer).
/// Uses `NB = 8` (+1 optional 2x2 straddle) SMEM-resident mini-panels so trailing lower-triangle
/// updates stream global memory 8× less often, paired with warp `plane_max`/`plane_min` pivot
/// reductions (1 barrier per search instead of 8).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_bk_medium_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    d_data: &mut [F],
    p_meta: &mut [u32],
    inertia: &mut [Atomic<u32>],
    snode_meta: &[u32],
    snode_ids: &[u32],
    alpha: InputScalar,
    zero_tol: InputScalar,
    static_reg: InputScalar,
    count: u32,
    #[comptime] use_plane: bool,
    #[comptime] red_len: usize,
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

    let tid = UNIT_POS_X as usize;
    let nthreads = CUBE_DIM_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;

    let mut s_l = Shared::<[F]>::new_slice(BK_MEDIUM_PANEL_COLS * BK_MEDIUM_MAX_COLS);
    let mut s_wcur = Shared::<[F]>::new_slice(BK_MEDIUM_MAX_COLS);
    let mut s_walt = Shared::<[F]>::new_slice(BK_MEDIUM_MAX_COLS);
    let mut s_wrow = Shared::<[F]>::new_slice(BK_MEDIUM_PANEL_COLS);
    let mut s_da = Shared::<[F]>::new_slice(BK_MEDIUM_PANEL_COLS);
    let mut s_db = Shared::<[F]>::new_slice(BK_MEDIUM_PANEL_COLS);
    let mut s_dt = Shared::<[u32]>::new_slice(BK_MEDIUM_PANEL_COLS);
    let mut s_max_val = Shared::<[F]>::new_slice(red_len);
    let mut s_max_idx = Shared::<[u32]>::new_slice(red_len);
    // [0]=mode, [1]=sw_a, [2]=sw_b, [3]=pos, [4]=neg, [5]=zero, [6]=need_r
    let mut s_ctrl = Shared::<[u32]>::new_slice(7usize);
    let mut s_diag = Shared::<[F]>::new_slice(1usize);
    let mut s_inv_d = Shared::<[F]>::new_slice(1usize);

    if tid < k {
        p_meta[(col_start + tid) * 2 + 1] = tid as u32;
    }
    if tid < 7 {
        s_ctrl[tid] = 0u32;
    }
    sync_cube();

    let mut j0 = 0usize;
    while j0 < k {
        let rem = k - j0;
        let mut jb = rem;
        if jb > BK_MEDIUM_NB {
            jb = BK_MEDIUM_NB;
        }

        let mut c = 0usize;
        while c < jb {
            let j = j0 + c;

            // 1a+1b fused: compute updated column j into s_wcur[j..k] (k <= 160 < 256)
            // and immediately run max-abs search for (omega1, r) with zero intermediate barrier.
            // Invariant: for c > 0, s_wrow[0..c] was already preloaded before the prior sync_cube().
            let i_cur = j + tid;
            let mut best_v = F::new(-1.0_f32);
            let mut best_r = k as u32;
            if i_cur < k {
                let mut val = l_values[val_off + i_cur + j * nrows];
                let mut p = 0usize;
                while p < c {
                    val -= s_l[p * BK_MEDIUM_MAX_COLS + i_cur] * s_wrow[p];
                    p += 1;
                }
                s_wcur[i_cur] = val;
                if tid == 0 {
                    s_diag[0] = val;
                    s_inv_d[0] = if F::abs(val) > zero_tol {
                        F::new(1.0_f32) / val
                    } else {
                        F::new(0.0_f32)
                    };
                } else {
                    best_v = F::abs(val);
                    best_r = i_cur as u32;
                }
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

                // All 256 threads independently reduce the 8 warp winners -> zero s_ctrl barrier!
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
                    // 95%+ fast path: 1x1 unswapped diagonal pivot (2 barriers total, 1 div).
                    handled_fast = true;
                    let inv_d = s_inv_d[0];
                    if tid == 0 {
                        let gcol = col_start + j;
                        d_data[gcol * 2] = d0;
                        d_data[gcol * 2 + 1] = F::new(0.0_f32);
                        p_meta[gcol * 2] = 1u32;
                        s_da[c] = d0;
                        s_db[c] = F::new(0.0_f32);
                        s_dt[c] = 1u32;
                        if d0 > F::new(0.0_f32) {
                            s_ctrl[3] += 1u32;
                        } else {
                            s_ctrl[4] += 1u32;
                        }
                        l_values[val_off + j + j * nrows] = F::new(1.0_f32);
                    } else if i_cur < k {
                        let lv = s_wcur[i_cur] * inv_d;
                        l_values[val_off + i_cur + j * nrows] = lv;
                        s_l[c * BK_MEDIUM_MAX_COLS + i_cur] = lv;
                    }
                    // Preload s_wrow[0..c+1] for next column j+1 before the single end-of-step barrier.
                    if c + 1 < jb {
                        let next_j = j + 1;
                        if tid < c {
                            let dt = s_dt[tid];
                            let lj = s_l[tid * BK_MEDIUM_MAX_COLS + next_j];
                            let wv = if dt == 1u32 {
                                lj * s_da[tid]
                            } else if dt == 2u32 {
                                lj * s_da[tid]
                                    + s_l[(tid + 1) * BK_MEDIUM_MAX_COLS + next_j] * s_db[tid]
                            } else if dt == 3u32 {
                                s_l[(tid - 1) * BK_MEDIUM_MAX_COLS + next_j] * s_db[tid - 1]
                                    + lj * s_da[tid]
                            } else {
                                F::new(0.0_f32)
                            };
                            s_wrow[tid] = wv;
                        }
                        if tid == c {
                            s_wrow[c] = s_wcur[next_j];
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
                    let ajj = F::abs(s_wcur[j]);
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
                // 1c. If needed, compute updated column r into s_walt[j..k] and find omega_r.
                if s_ctrl[6] == 1u32 {
                    let r = s_ctrl[2] as usize;
                    if c > 0 && tid < c {
                        let dt = s_dt[tid];
                        let lr = s_l[tid * BK_MEDIUM_MAX_COLS + r];
                        let wv = if dt == 1u32 {
                            lr * s_da[tid]
                        } else if dt == 2u32 {
                            lr * s_da[tid] + s_l[(tid + 1) * BK_MEDIUM_MAX_COLS + r] * s_db[tid]
                        } else if dt == 3u32 {
                            s_l[(tid - 1) * BK_MEDIUM_MAX_COLS + r] * s_db[tid - 1] + lr * s_da[tid]
                        } else {
                            F::new(0.0_f32)
                        };
                        s_wrow[tid] = wv;
                    }
                    sync_cube();

                    let ii = j + tid;
                    let mut best_vr = F::new(0.0_f32);
                    if ii < k {
                        let mut val_r = if ii >= r {
                            l_values[val_off + ii + r * nrows]
                        } else {
                            l_values[val_off + r + ii * nrows]
                        };
                        let mut p = 0usize;
                        while p < c {
                            val_r -= s_l[p * BK_MEDIUM_MAX_COLS + ii] * s_wrow[p];
                            p += 1;
                        }
                        s_walt[ii] = val_r;
                        if ii != r {
                            best_vr = F::abs(val_r);
                        }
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
                            let d_rr = s_walt[r];
                            let arr = F::abs(d_rr);
                            if arr >= alpha * omega_r && arr > zero_tol {
                                s_ctrl[0] = 1u32;
                                s_ctrl[1] = j as u32;
                                s_ctrl[2] = r as u32;
                                s_inv_d[0] = F::new(1.0_f32) / d_rr;
                            } else {
                                let a_jj = s_wcur[j];
                                let b_jr = s_wcur[r];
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
                            let d_rr = s_walt[r];
                            let arr = F::abs(d_rr);
                            let omega_r = s_max_val[0];
                            if arr >= alpha * omega_r && arr > zero_tol {
                                s_ctrl[0] = 1u32;
                                s_ctrl[1] = j as u32;
                                s_ctrl[2] = r as u32;
                                s_inv_d[0] = F::new(1.0_f32) / d_rr;
                            } else {
                                let a_jj = s_wcur[j];
                                let b_jr = s_wcur[r];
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

                // 1d. Symmetric swap (sw_a, sw_b) in l_values, s_l[0..c], and s_wcur (if mode == 2).
                if sw_a != sw_b {
                    global_sym_swap(
                        l_values, p_meta, val_off, nrows, col_start, sw_a, sw_b, k, tid, nthreads,
                    );
                    if tid < c {
                        let lo = tid * BK_MEDIUM_MAX_COLS;
                        let la = s_l[lo + sw_a];
                        let lb = s_l[lo + sw_b];
                        s_l[lo + sw_a] = lb;
                        s_l[lo + sw_b] = la;
                    }
                    if mode == 2u32 && tid == 0 {
                        let wa = s_wcur[sw_a];
                        let wb = s_wcur[sw_b];
                        s_wcur[sw_a] = wb;
                        s_wcur[sw_b] = wa;
                    }
                    sync_cube();
                }

                if mode == 0u32 {
                    if tid == 0 {
                        let diag_orig = s_wcur[j];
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
                            s_da[c] = reg;
                            s_db[c] = F::new(0.0_f32);
                            s_dt[c] = 1u32;
                            if reg > F::new(0.0_f32) {
                                s_ctrl[3] += 1u32;
                            } else {
                                s_ctrl[4] += 1u32;
                            }
                        } else {
                            d_data[gcol * 2] = F::new(0.0_f32);
                            d_data[gcol * 2 + 1] = F::new(0.0_f32);
                            p_meta[gcol * 2] = 0u32;
                            s_da[c] = F::new(0.0_f32);
                            s_db[c] = F::new(0.0_f32);
                            s_dt[c] = 0u32;
                            s_ctrl[5] += 1u32;
                        }
                        l_values[val_off + j + j * nrows] = F::new(1.0_f32);
                    }
                    let r0 = j + 1 + tid;
                    if r0 < k {
                        l_values[val_off + r0 + j * nrows] = F::new(0.0_f32);
                        s_l[c * BK_MEDIUM_MAX_COLS + r0] = F::new(0.0_f32);
                    }
                    sync_cube();
                    c += 1;
                } else if mode == 1u32 {
                    let d = if sw_a != sw_b {
                        s_walt[sw_b]
                    } else {
                        s_wcur[j]
                    };
                    let inv_d = s_inv_d[0];
                    if tid == 0 {
                        let gcol = col_start + j;
                        d_data[gcol * 2] = d;
                        d_data[gcol * 2 + 1] = F::new(0.0_f32);
                        p_meta[gcol * 2] = 1u32;
                        s_da[c] = d;
                        s_db[c] = F::new(0.0_f32);
                        s_dt[c] = 1u32;
                        if d > F::new(0.0_f32) {
                            s_ctrl[3] += 1u32;
                        } else {
                            s_ctrl[4] += 1u32;
                        }
                        l_values[val_off + j + j * nrows] = F::new(1.0_f32);
                    }
                    let ri = j + 1 + tid;
                    if ri < k {
                        let wv = if sw_a != sw_b {
                            if ri == sw_b { s_walt[j] } else { s_walt[ri] }
                        } else {
                            s_wcur[ri]
                        };
                        let lv = wv * inv_d;
                        l_values[val_off + ri + j * nrows] = lv;
                        s_l[c * BK_MEDIUM_MAX_COLS + ri] = lv;
                    }
                    sync_cube();
                    c += 1;
                } else {
                    // 2x2 pivot on (j, j+1).
                    let a = s_wcur[j];
                    let b = s_wcur[j + 1];
                    let c_val = s_walt[sw_b];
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
                        s_da[c] = a;
                        s_db[c] = b;
                        s_dt[c] = 2u32;
                        s_da[c + 1] = c_val;
                        s_db[c + 1] = b;
                        s_dt[c + 1] = 3u32;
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
                        s_l[c * BK_MEDIUM_MAX_COLS + (j + 1)] = F::new(0.0_f32);
                    }

                    let r2 = j + 2 + tid;
                    if r2 < k {
                        let w0 = s_wcur[r2];
                        let w1 = if r2 == sw_b {
                            s_walt[j + 1]
                        } else {
                            s_walt[r2]
                        };
                        let l0 = (c_val * w0 - b * w1) * inv_det;
                        let l1 = (a * w1 - b * w0) * inv_det;
                        l_values[val_off + r2 + j * nrows] = l0;
                        l_values[val_off + r2 + (j + 1) * nrows] = l1;
                        s_l[c * BK_MEDIUM_MAX_COLS + r2] = l0;
                        s_l[(c + 1) * BK_MEDIUM_MAX_COLS + r2] = l1;
                    }
                    sync_cube();
                    c += 2;
                }

                // Maintain invariant: preload s_wrow[0..c] for next column j0 + c.
                if c < jb {
                    let next_j = j0 + c;
                    if tid < c {
                        let dt = s_dt[tid];
                        let lj = s_l[tid * BK_MEDIUM_MAX_COLS + next_j];
                        let wv = if dt == 1u32 {
                            lj * s_da[tid]
                        } else if dt == 2u32 {
                            lj * s_da[tid]
                                + s_l[(tid + 1) * BK_MEDIUM_MAX_COLS + next_j] * s_db[tid]
                        } else if dt == 3u32 {
                            s_l[(tid - 1) * BK_MEDIUM_MAX_COLS + next_j] * s_db[tid - 1]
                                + lj * s_da[tid]
                        } else {
                            F::new(0.0_f32)
                        };
                        s_wrow[tid] = wv;
                    }
                    sync_cube();
                }
            }
        }

        // Blocked lower-triangle rank-`nc` trailing update on l_values[j0+nc..k, j0+nc..k].
        let nc = c;
        let trail_start = j0 + nc;
        if comptime!(use_plane) {
            // Zero-barrier, zero-register-array warp-shuffle trailing update: each warp owns
            // independent columns `col` and broadcasts `W_panel[col, p]` on the fly via uniform
            // `plane_shuffle(wv, p)` across all 32 lanes (avoids 18-reg `f64` array spill).
            let mut col = trail_start + warp;
            while col < k {
                let mut wv = F::new(0.0_f32);
                if lane < nc {
                    let dt = s_dt[lane];
                    let lc = s_l[lane * BK_MEDIUM_MAX_COLS + col];
                    wv = if dt == 1u32 {
                        lc * s_da[lane]
                    } else if dt == 2u32 {
                        lc * s_da[lane] + s_l[(lane + 1) * BK_MEDIUM_MAX_COLS + col] * s_db[lane]
                    } else if dt == 3u32 {
                        s_l[(lane - 1) * BK_MEDIUM_MAX_COLS + col] * s_db[lane - 1]
                            + lc * s_da[lane]
                    } else {
                        F::new(0.0_f32)
                    };
                }
                let mut w_reg = Array::<F>::new(BK_MEDIUM_PANEL_COLS);
                #[unroll]
                for p in 0..BK_MEDIUM_PANEL_COLS {
                    w_reg[p] = plane_shuffle(wv, p as u32);
                }
                let col_off = val_off + col * nrows;
                let mut r = col + lane;
                while r < k {
                    let mut acc = l_values[col_off + r];
                    #[unroll]
                    for p in 0..BK_MEDIUM_PANEL_COLS {
                        if p < nc {
                            acc -= w_reg[p] * s_l[p * BK_MEDIUM_MAX_COLS + r];
                        }
                    }
                    l_values[col_off + r] = acc;
                    r += 32;
                }
                col += 8;
            }
            sync_cube();
        } else {
            let mut col_base = trail_start;
            while col_base < k {
                let col = col_base + warp;
                if col < k && lane < nc {
                    let dt = s_dt[lane];
                    let lc = s_l[lane * BK_MEDIUM_MAX_COLS + col];
                    let wv = if dt == 1u32 {
                        lc * s_da[lane]
                    } else if dt == 2u32 {
                        lc * s_da[lane] + s_l[(lane + 1) * BK_MEDIUM_MAX_COLS + col] * s_db[lane]
                    } else if dt == 3u32 {
                        s_l[(lane - 1) * BK_MEDIUM_MAX_COLS + col] * s_db[lane - 1]
                            + lc * s_da[lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    s_wcur[warp * 16 + lane] = wv;
                }
                sync_cube();

                if col < k {
                    let col_off = val_off + col * nrows;
                    let wbase = warp * 16;
                    let mut r = col + lane;
                    while r < k {
                        let mut acc = l_values[col_off + r];
                        let mut p = 0usize;
                        while p < nc {
                            acc -= s_wcur[wbase + p] * s_l[p * BK_MEDIUM_MAX_COLS + r];
                            p += 1;
                        }
                        l_values[col_off + r] = acc;
                        r += 32;
                    }
                }
                sync_cube();
                col_base += 8;
            }
        }

        j0 += nc;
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

/// Fused small-supernode (`ncols <= 32`) off-diagonal solve:
/// 1. Permute columns of `F_10` by `local_perm` into `W_10` (`w_values`).
/// 2. Solve unit-lower `W_10 <- W_10 * L_s^{-T}` with `L_s` hot in SMEM.
/// 3. Write `L_10 = W_10 * D_s^{-1}` back to `l_values` and keep `W_10` in `w_values`.
///
/// Uses 7 storage buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_offdiag_small_kernel<F: Float>(
    l_values: &mut [F],
    w_values: &mut [F],
    d_data: &[F],
    p_meta: &[u32],
    snode_meta: &[u32],
    snode_w_off: &[u32],
    snode_ids: &[u32],
    count: u32,
) {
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
    if m_off == 0 {
        terminate!();
    }
    let w_off = snode_w_off[s] as usize;

    let tid = UNIT_POS_X as usize;
    // Packed strictly-lower L_s (32*31/2 = 496 elems) + 32-row W tile (32*33 = 1056 elems) = 13.7 KB < 16 KB in f64.
    let mut s_l = Shared::<[F]>::new_slice(496usize);
    let mut s_w = Shared::<[F]>::new_slice(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_perm = Shared::<[u32]>::new_slice(SMALL_SNODE_COLS);
    let mut s_dtype = Shared::<[u32]>::new_slice(SMALL_SNODE_COLS);
    let mut s_da = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);
    let mut s_db = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);
    let mut s_inv_d = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);

    if tid < k {
        let gcol = col_start + tid;
        let dt = p_meta[gcol * 2];
        let da = d_data[gcol * 2];
        let db = d_data[gcol * 2 + 1];
        s_dtype[tid] = dt;
        s_perm[tid] = p_meta[gcol * 2 + 1];
        s_da[tid] = da;
        s_db[tid] = db;
        s_inv_d[tid] = if dt == 1u32 {
            F::new(1.0_f32) / da
        } else if dt == 2u32 {
            let dc = d_data[(gcol + 1) * 2];
            F::new(1.0_f32) / (da * dc - db * db)
        } else {
            F::new(0.0_f32)
        };
        let row_off = tid * (tid - 1) / 2;
        let mut c = 0usize;
        while c < tid {
            s_l[row_off + c] = l_values[val_off + tid + c * nrows];
            c += 1;
        }
    }
    sync_cube();

    // Process m_off rows in parallel (tid owns rows r = tid, tid+32, ... exclusively):
    // 1. Solve W_10[r, 0..k] in SMEM s_w (zero w_values global re-reads) and store to w_values.
    // 2. Immediately write L_10[r, 0..k] = W_10[r, 0..k] * D_s^{-1} from s_w using pre-inverted s_inv_d.
    let mut r = tid;
    while r < m_off {
        let mut j = 0usize;
        while j < k {
            let orig_c = s_perm[j] as usize;
            let mut acc = l_values[val_off + (k + r) + orig_c * nrows];
            let row_off = j * (j - 1) / 2;
            let mut c = 0usize;
            while c < j {
                acc -= s_w[c * SMALL_SMEM_STRIDE + tid] * s_l[row_off + c];
                c += 1;
            }
            s_w[j * SMALL_SMEM_STRIDE + tid] = acc;
            w_values[w_off + r + j * m_off] = acc;
            j += 1;
        }
        let mut j2 = 0usize;
        while j2 < k {
            let dt = s_dtype[j2];
            if dt == 1u32 {
                l_values[val_off + (k + r) + j2 * nrows] =
                    s_w[j2 * SMALL_SMEM_STRIDE + tid] * s_inv_d[j2];
                j2 += 1;
            } else if dt == 2u32 {
                let a = s_da[j2];
                let b = s_db[j2];
                let c_val = s_da[j2 + 1];
                let inv_det = s_inv_d[j2];
                let w0 = s_w[j2 * SMALL_SMEM_STRIDE + tid];
                let w1 = s_w[(j2 + 1) * SMALL_SMEM_STRIDE + tid];
                l_values[val_off + (k + r) + j2 * nrows] = (c_val * w0 - b * w1) * inv_det;
                l_values[val_off + (k + r) + (j2 + 1) * nrows] = (a * w1 - b * w0) * inv_det;
                j2 += 2;
            } else {
                l_values[val_off + (k + r) + j2 * nrows] = F::new(0.0_f32);
                j2 += 1;
            }
        }
        r += SMALL_SNODE_COLS;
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

            #[unroll]
            for kk in 0usize..16usize {
                let x_val = s_l[SCHUR_HALF_SMEM + kk * SMALL_SMEM_STRIDE + tx];
                let l0 = s_l[kk * SMALL_SMEM_STRIDE + ty];
                let l1 = s_l[kk * SMALL_SMEM_STRIDE + ty + 16];
                acc0 -= x_val * l0;
                acc1 -= x_val * l1;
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
        sync_storage();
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
    let s = tiles[tidx * 3] as usize;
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

/// Lower-triangular `64x64x8` register-blocked asymmetric Schur complement update
/// `U <- U - L_10 * W_10^T` for large supernodes (`m_off > BATCHED_SCHUR_MAX_MOFF`).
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
    let g_r = row_base + load_r;
    let g_c = col_base + load_r;

    let mut k0 = 0usize;
    while k0 < k {
        let g_k0 = k0 + load_k0;
        let g_k1 = k0 + load_k1;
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

    let r0 = row_base + tx;
    let r1 = r0 + 16;
    let r2 = r0 + 32;
    let r3 = r0 + 48;
    let c0 = col_base + ty;
    let c1 = c0 + 16;
    let c2 = c0 + 32;
    let c3 = c0 + 48;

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

/// Forward solve for small supernodes (`k <= 32`, 1 CTA of 32 threads per supernode) with `z_1`
/// kept in registers (`use_plane`) / shared memory during the triangular solve and off-diagonal GEMV.
///
/// Uses 7 storage buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ldlt_fwd_snode_small_kernel<F: Float>(
    l_values: &[F],
    p_meta: &[u32],
    y_work: &[F],
    z_buf: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    level_snodes: &[u32],
    num_snodes: u32,
    #[comptime] use_plane: bool,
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

    let tid = UNIT_POS_X as usize;
    let mut s_z = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);

    if comptime!(use_plane) {
        let mut zi = if tid < k {
            let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
            y_work[col_start + orig]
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
            s_z[tid] = y_work[col_start + orig];
        }
        sync_cube();

        let mut c = 0usize;
        while c < k {
            let zc = s_z[c];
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
/// kept in registers (`use_plane`) / shared memory and ancestor `x` tiled cooperatively in chunks of 32.
///
/// Uses 7 storage buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ldlt_bwd_snode_small_kernel<F: Float>(
    l_values: &[F],
    p_meta: &[u32],
    snode_rows: &[u32],
    w_buf: &[F],
    x_perm: &mut [F],
    snode_meta: &[u32],
    level_snodes: &[u32],
    num_snodes: u32,
    #[comptime] use_plane: bool,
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
    let mut s_x = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);

    let mut acc = if tid < k {
        w_buf[col_start + tid]
    } else {
        F::new(0.0_f32)
    };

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

    if comptime!(use_plane) {
        let mut c = k;
        while c > 0 {
            c -= 1;
            let vc = plane_shuffle(acc, c as u32);
            if tid < c {
                acc -= l_values[val_off + c + tid * nrows] * vc;
            }
        }
        if tid < k {
            let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
            x_perm[col_start + orig] = acc;
        }
    } else {
        let mut s_w = Shared::<[F]>::new_slice(SMALL_SNODE_COLS);
        if tid < k {
            s_w[tid] = acc;
        }
        sync_cube();

        // Unit-upper back-substitution L_s^T v_1 = w_1 in SMEM.
        let mut c = k;
        while c > 0 {
            c -= 1;
            let vc = s_w[c];
            if tid < c {
                s_w[tid] -= l_values[val_off + c + tid * nrows] * vc;
            }
            sync_cube();
        }

        if tid < k {
            let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
            x_perm[col_start + orig] = s_w[tid];
        }
    }
}

/// Level-batched unit-triangular diagonal solve for medium/large supernodes (`32 < k <= 512`):
/// - `!is_trans` (forward): fuses `local_perm` load from `src` (`y_work`), solves unit-lower
///   `L_s * z_1 = P_s * y_1`, and stores `z_1` into `dst` (`z_buf`).
/// - `is_trans` (backward): loads `w_1` from `src` (`w_buf`), solves unit-upper `L_s^T * v_1 = w_1`,
///   and fuses `local_perm^T` scatter into `dst` (`x_perm`).
///
/// Uses 6 storage buffers (`<= 8`) and `<= 12.5 KB` SMEM in `f64` (`<= 7.3 KB` in `f32`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn batched_ldlt_trsv_kernel<F: Float>(
    l_values: &[F],
    p_meta: &[u32],
    src: &[F],
    dst: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    #[comptime] is_trans: bool,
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

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;

    let mut sx = Shared::<[F]>::new_slice(SOLVE_TRSV_MAX_COLS);
    let mut sa = Shared::<[F]>::new_slice(SOLVE_TRSV_PANEL * SOLVE_TRSV_SMEM_STRIDE);
    let mut sred = Shared::<[F]>::new_slice(sred_len);

    if comptime!(!is_trans) {
        let mut idx = tid;
        while idx < ncols {
            let orig = p_meta[(col_start + idx) * 2 + 1] as usize;
            sx[idx] = src[col_start + orig];
            idx += 256;
        }
    } else {
        let mut idx = tid;
        while idx < ncols {
            sx[idx] = src[col_start + idx];
            idx += 256;
        }
    }
    sync_cube();

    if comptime!(!is_trans) {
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
    } else {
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
                    let mut xi = if lane < jb {
                        sx[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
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
    }

    if comptime!(!is_trans) {
        let mut out = tid;
        while out < ncols {
            dst[col_start + out] = sx[out];
            out += 256;
        }
    } else {
        let mut out = tid;
        while out < ncols {
            let orig = p_meta[(col_start + out) * 2 + 1] as usize;
            dst[col_start + orig] = sx[out];
            out += 256;
        }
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

struct BkLargeLevelPlan {
    panel_meta: Handle, // [s, w_base] pairs
    num_panels: usize,
    steps: Vec<(usize, Option<(Handle, usize)>)>, // (j0, optional trailing lower-tri tiles [bidx, bi, bj])
}

struct LdltLevelPlan {
    zero_chunks: Option<(Handle, usize)>,
    extend_small: Option<ParentExtendPlan>,
    extend_large_batches: Vec<(Handle, usize)>,
    bk_small: Option<(Handle, usize)>,
    bk_medium: Option<(Handle, usize)>,
    bk_large: Option<BkLargeLevelPlan>,
    offdiag_small: Option<(Handle, usize)>,
    offdiag_tiled: Option<(Handle, usize)>,
    schur_batched: Option<(Handle, usize)>,
    schur_large: Vec<(usize, usize)>, // (snode_id, w_off)
    solve_small_snodes: Option<(Handle, usize)>,
    solve_med_trsv: Option<(Handle, usize)>,
    solve_huge_trsv: Vec<usize>,
    solve_fwd_gemv_tiles: Option<(Handle, usize)>,
    solve_bwd_gemv_tiles: Option<(Handle, usize)>,
    fwd_target_rows: Handle,
    fwd_row_ptr: Handle,
    fwd_src_indices: Handle,
    fwd_num_targets: usize,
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
    pub(crate) d_data: Handle,
    pub(crate) p_meta: Handle,
    y_work: Handle,
    z_buf: Handle,
    w_buf: Handle,
    fwd_work: Handle,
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
        let snode_meta = upload_u32_slice(client, &meta_flat);
        let snode_rows = upload_u32_slice(client, &symbolic.snode_rows_flat);
        let child_rel_maps = upload_u32_slice(client, &symbolic.child_rel_maps_flat);

        // Per-level W_10 offsets (reusable across levels!).
        let mut snode_w_off_vec = vec![0u32; num_snodes];
        let mut max_level_w = 0usize;
        for level_s in &symbolic.level_snodes {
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

        let mut levels = Vec::with_capacity(symbolic.level_snodes.len());
        let mut max_bk_w_elems = 1usize;
        let mut max_bk_panels = 1usize;
        for lvl_idx in 0..symbolic.level_snodes.len() {
            let snodes_in_lvl = &symbolic.level_snodes[lvl_idx];

            // Coalesce contribution-block zero ranges.
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            for &s in snodes_in_lvl {
                let sm = &symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                if m_off > 0 {
                    ranges.push((sm.cb_offset, sm.cb_offset + m_off * m_off));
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

            // Partition extend-add into small parent-centric vs tiled large rank batches.
            let mut small_by_parent: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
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
                    if c_moff <= SMALL_CB_MOFF {
                        small_by_parent.entry(p).or_default().push(c_u32);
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
            let extend_small = if small_by_parent.is_empty() {
                None
            } else {
                let mut p_meta_vec = Vec::with_capacity(small_by_parent.len() * 3);
                let mut c_ids_vec = Vec::new();
                for (p, children) in small_by_parent {
                    p_meta_vec.push(p as u32);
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

            let mut bk_small_ids = Vec::new();
            let mut bk_medium_ids = Vec::new();
            let mut bk_large_ids = Vec::new();
            let mut offdiag_small_ids = Vec::new();
            let mut offdiag_tiled_flat = Vec::new();
            let mut schur_tiles = Vec::new();
            let mut schur_large = Vec::new();
            let mut solve_small_ids = Vec::new();
            let mut solve_med_trsv_ids = Vec::new();
            let mut solve_huge_trsv = Vec::new();
            let mut solve_fwd_gemv_flat = Vec::new();
            let mut solve_bwd_gemv_flat = Vec::new();

            let is_schur_root_lvl =
                symbolic.schur_dim > 0 && lvl_idx + 1 == symbolic.level_snodes.len();
            if !is_schur_root_lvl {
                for &s in snodes_in_lvl {
                    let sm = &symbolic.snodes[s];
                    let m_off = sm.nrows - sm.ncols;
                    let w_off = snode_w_off_vec[s] as usize;
                    if sm.ncols <= SMALL_SNODE_COLS {
                        bk_small_ids.push(s as u32);
                        solve_small_ids.push(s as u32);
                        if m_off > 0 {
                            offdiag_small_ids.push(s as u32);
                        }
                    } else {
                        if sm.ncols <= BK_MEDIUM_MAX_COLS {
                            bk_medium_ids.push(s as u32);
                        } else {
                            bk_large_ids.push(s);
                        }
                        if sm.ncols <= SOLVE_TRSV_MAX_COLS {
                            solve_med_trsv_ids.push(s as u32);
                        } else {
                            solve_huge_trsv.push(s);
                        }
                        if m_off > 0 {
                            let mut r0 = 0usize;
                            while r0 < m_off {
                                offdiag_tiled_flat.push(s as u32);
                                offdiag_tiled_flat.push(r0 as u32);
                                r0 += 16;
                            }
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

                    if m_off > 0 {
                        if m_off <= BATCHED_SCHUR_MAX_MOFF {
                            let nb = m_off.div_ceil(SMALL_SNODE_COLS);
                            for bi in 0..nb {
                                for bj in 0..=bi {
                                    schur_tiles.push(s as u32);
                                    schur_tiles.push(bi as u32);
                                    schur_tiles.push(bj as u32);
                                }
                            }
                        } else {
                            schur_large.push((s, w_off));
                        }
                    }
                }
            }

            let bk_small = if bk_small_ids.is_empty() {
                None
            } else {
                let cnt = bk_small_ids.len();
                Some((upload_u32_slice(client, &bk_small_ids), cnt))
            };
            let bk_medium = if bk_medium_ids.is_empty() {
                None
            } else {
                let cnt = bk_medium_ids.len();
                Some((upload_u32_slice(client, &bk_medium_ids), cnt))
            };
            let bk_panel_nb = if size_of::<F>() == 8 {
                BK_PANEL_NB_F64
            } else {
                BK_PANEL_NB_F32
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
                let mut j0 = 0usize;
                while j0 < lvl_max_k {
                    let mut step_tiles = Vec::new();
                    for (bidx, &s) in bk_large_ids.iter().enumerate() {
                        let k = symbolic.snodes[s].ncols;
                        let t_start = j0 + bk_panel_nb;
                        if t_start < k {
                            let trail = k - t_start;
                            let nb = trail.div_ceil(SMALL_SNODE_COLS);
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
                        Some((upload_u32_slice(client, &step_tiles), nt))
                    };
                    steps.push((j0, trailing));
                    j0 += bk_panel_nb;
                }
                Some(BkLargeLevelPlan {
                    panel_meta: upload_u32_slice(client, &panel_meta_vec),
                    num_panels,
                    steps,
                })
            };
            let offdiag_small = if offdiag_small_ids.is_empty() {
                None
            } else {
                let cnt = offdiag_small_ids.len();
                Some((upload_u32_slice(client, &offdiag_small_ids), cnt))
            };
            let offdiag_tiled = if offdiag_tiled_flat.is_empty() {
                None
            } else {
                let nt = offdiag_tiled_flat.len() / 2;
                Some((upload_u32_slice(client, &offdiag_tiled_flat), nt))
            };
            let schur_batched = if schur_tiles.is_empty() {
                None
            } else {
                let nt = schur_tiles.len() / 3;
                Some((upload_u32_slice(client, &schur_tiles), nt))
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

            let fg = &symbolic.level_fwd_gathers[lvl_idx];

            levels.push(LdltLevelPlan {
                zero_chunks,
                extend_small,
                extend_large_batches,
                bk_small,
                bk_medium,
                bk_large,
                offdiag_small,
                offdiag_tiled,
                schur_batched,
                schur_large,
                solve_small_snodes,
                solve_med_trsv,
                solve_huge_trsv,
                solve_fwd_gemv_tiles,
                solve_bwd_gemv_tiles,
                fwd_target_rows: upload_u32_slice(client, &fg.target_rows),
                fwd_row_ptr: upload_u32_slice(client, &fg.row_ptr),
                fwd_src_indices: upload_u32_slice(client, &fg.src_indices),
                fwd_num_targets: fg.target_rows.len(),
            });
        }

        let elem_f = size_of::<F>();
        let bk_w_elems = max_bk_w_elems;
        let bk_state_len = max_bk_panels;
        let l_values = client.empty(symbolic.l_total_elems.max(1) * elem_f);
        let w_values = client.empty(max_level_w.max(1) * elem_f);
        let bk_w_buf = client.empty(bk_w_elems * elem_f);
        let bk_state = upload_u32_slice(client, &vec![0u32; bk_state_len]);
        let cb_workspace = client.empty(symbolic.cb_workspace_elems.max(1) * elem_f);
        let d_data = client.empty((n.max(1) * 2) * elem_f);
        let p_meta = client.empty((n.max(1) * 2) * size_of::<u32>());
        let y_work = client.empty(n.max(1) * elem_f);
        let z_buf = client.empty(n.max(1) * elem_f);
        let w_buf = client.empty(n.max(1) * elem_f);
        let fwd_work = client.empty(symbolic.max_fwd_work_len.max(1) * elem_f);
        let status = LdltInertiaStatus::zero(client);

        let has_parallel_work = levels.iter().any(|lvl| {
            (lvl.bk_large.is_some() && (lvl.bk_small.is_some() || lvl.bk_medium.is_some()))
                || (lvl.bk_small.is_some() && lvl.bk_medium.is_some())
                || lvl.schur_large.len() >= 2
                || (!lvl.schur_large.is_empty() && lvl.schur_batched.is_some())
        });
        let streams = StreamPool::new(client, if has_parallel_work { 7 } else { 0 });

        Self {
            symbolic,
            expected_pattern_id: None,
            config,
            graph_capture: default_graph_capture(client),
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
            levels,
            l_values,
            w_values,
            w_total_elems: max_level_w,
            bk_w_buf,
            bk_w_elems,
            bk_state,
            bk_state_len,
            cb_workspace,
            d_data,
            p_meta,
            y_work,
            z_buf,
            w_buf,
            fwd_work,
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
        let l_len = self.symbolic.l_total_elems.max(1);
        let l_buf = RawBuf::new(&self.l_values, l_len);

        // 0. Reset inertia and zero L panel buffer, then scatter A values into L.
        unsafe {
            zero_u32_3_kernel::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                BufferArg::from_raw_parts(self.status.handle().clone(), 3),
            );
        }
        if self.symbolic.l_total_elems > 0 {
            let (cc, cd) = launch_config_1d(self.symbolic.l_total_elems);
            unsafe {
                zero_f_range_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    l_buf.as_arg(),
                    0u32,
                    self.symbolic.l_total_elems as u32,
                );
            }
        }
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
        Ok(())
    }

    fn factorize_interior(&self, client: &Client) {
        let n = self.symbolic.n;
        let status = &self.status;
        let l_len = self.symbolic.l_total_elems.max(1);
        let w_len = self.w_total_elems.max(1);
        let cb_len = self.symbolic.cb_workspace_elems.max(1);
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let snode_cnt = self.symbolic.snodes.len().max(1);
        let rel_len = self.symbolic.child_rel_maps_flat.len().max(1);

        let l_buf = RawBuf::new(&self.l_values, l_len);
        let w_buf = RawBuf::new(&self.w_values, w_len);
        let cb_buf = RawBuf::new(&self.cb_workspace, cb_len);
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;

        let bk_red_len: usize = if use_plane { 8 } else { BK_MEDIUM_THREADS };
        let large_red_len: usize = if use_plane {
            8
        } else {
            WORKGROUP_SIZE as usize
        };

        let alpha: F = num_traits::NumCast::from(self.config.pivot_threshold).unwrap();
        let zero_tol: F = num_traits::NumCast::from(self.config.zero_pivot_tol).unwrap();
        let static_reg: F = num_traits::NumCast::from(self.config.static_reg).unwrap();
        let bk_panel_nb = if size_of::<F>() == 8 {
            BK_PANEL_NB_F64
        } else {
            BK_PANEL_NB_F32
        };

        let streams = &self.streams;
        let can_stream = streams.is_multi_stream() && !client.is_capturing();

        // 1. Bottom-up level-scheduled multifrontal L D L^T factorization.
        for lvl in &self.levels {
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
                        BufferArg::from_raw_parts(ext.parent_meta.clone(), ext.num_parents * 3),
                        BufferArg::from_raw_parts(ext.child_ids.clone(), ext.num_children.max(1)),
                        ext.num_parents as u32,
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

            // Diagonal block Bunch-Kaufman factorization (+ overlapped offdiag_small when possible).
            let bk_w_raw = RawBuf::new(&self.bk_w_buf, self.bk_w_elems);
            let mut offdiag_small_done = false;
            let has_bk_small_med = lvl.bk_small.is_some() || lvl.bk_medium.is_some();
            if lvl.bk_large.is_some() && has_bk_small_med && can_stream {
                streams.wait_worker_on_primary(0);
                let bk_large_client = streams.worker(0);
                if let Some(ref bkl) = lvl.bk_large {
                    let panel_cc = grid_2d_for_blocks(bkl.num_panels, 1);
                    let panel_meta_len = bkl.num_panels * 2;
                    for &(j0, ref trailing) in &bkl.steps {
                        unsafe {
                            batched_bk_lasyf_panel_kernel::launch_unchecked::<F>(
                                bk_large_client,
                                panel_cc.clone(),
                                CubeDim::new_1d(WORKGROUP_SIZE),
                                l_buf.as_arg(),
                                bk_w_raw.as_arg(),
                                BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                                BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                                BufferArg::from_raw_parts(status.handle().clone(), 3),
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
                                bk_panel_nb,
                            );
                        }
                        if let Some((ref tiles, num_tiles)) = *trailing {
                            unsafe {
                                batched_bk_trailing_32_kernel::launch_unchecked::<F>(
                                    bk_large_client,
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
                                    bk_panel_nb,
                                );
                            }
                        }
                    }
                }
                if let Some((ref ids, count)) = lvl.bk_small {
                    unsafe {
                        batched_snode_bk_small_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(count, 1),
                            CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                            BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                            BufferArg::from_raw_parts(status.handle().clone(), 3),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(ids.clone(), count),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(zero_tol, F::elem_type_native()),
                            InputScalar::new(static_reg, F::elem_type_native()),
                            count as u32,
                        );
                    }
                    if let Some((ref oids, ocount)) = lvl.offdiag_small {
                        unsafe {
                            batched_snode_offdiag_small_kernel::launch_unchecked::<F>(
                                client,
                                grid_2d_for_blocks(ocount, 1),
                                CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                                l_buf.as_arg(),
                                w_buf.as_arg(),
                                BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                                BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                                BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                                BufferArg::from_raw_parts(oids.clone(), ocount),
                                ocount as u32,
                            );
                        }
                        offdiag_small_done = true;
                    }
                }
                if let Some((ref ids, count)) = lvl.bk_medium {
                    unsafe {
                        batched_snode_bk_medium_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(count, 1),
                            CubeDim::new_1d(BK_MEDIUM_THREADS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                            BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                            BufferArg::from_raw_parts(status.handle().clone(), 3),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(ids.clone(), count),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(zero_tol, F::elem_type_native()),
                            InputScalar::new(static_reg, F::elem_type_native()),
                            count as u32,
                            use_plane,
                            bk_red_len,
                        );
                    }
                }
                streams.wait_primary_on_worker(0);
            } else if lvl.bk_large.is_none()
                && lvl.bk_small.is_some()
                && lvl.bk_medium.is_some()
                && can_stream
            {
                streams.wait_worker_on_primary(0);
                let small_client = streams.worker(0);
                if let Some((ref ids, count)) = lvl.bk_small {
                    unsafe {
                        batched_snode_bk_small_kernel::launch_unchecked::<F>(
                            small_client,
                            grid_2d_for_blocks(count, 1),
                            CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                            BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                            BufferArg::from_raw_parts(status.handle().clone(), 3),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(ids.clone(), count),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(zero_tol, F::elem_type_native()),
                            InputScalar::new(static_reg, F::elem_type_native()),
                            count as u32,
                        );
                    }
                    if let Some((ref oids, ocount)) = lvl.offdiag_small {
                        unsafe {
                            batched_snode_offdiag_small_kernel::launch_unchecked::<F>(
                                small_client,
                                grid_2d_for_blocks(ocount, 1),
                                CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                                l_buf.as_arg(),
                                w_buf.as_arg(),
                                BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                                BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                                BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                                BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                                BufferArg::from_raw_parts(oids.clone(), ocount),
                                ocount as u32,
                            );
                        }
                        offdiag_small_done = true;
                    }
                }
                if let Some((ref ids, count)) = lvl.bk_medium {
                    unsafe {
                        batched_snode_bk_medium_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(count, 1),
                            CubeDim::new_1d(BK_MEDIUM_THREADS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                            BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                            BufferArg::from_raw_parts(status.handle().clone(), 3),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(ids.clone(), count),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(zero_tol, F::elem_type_native()),
                            InputScalar::new(static_reg, F::elem_type_native()),
                            count as u32,
                            use_plane,
                            bk_red_len,
                        );
                    }
                }
                streams.wait_primary_on_worker(0);
            } else {
                if let Some((ref ids, count)) = lvl.bk_small {
                    unsafe {
                        batched_snode_bk_small_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(count, 1),
                            CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                            BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                            BufferArg::from_raw_parts(status.handle().clone(), 3),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(ids.clone(), count),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(zero_tol, F::elem_type_native()),
                            InputScalar::new(static_reg, F::elem_type_native()),
                            count as u32,
                        );
                    }
                }
                if let Some((ref ids, count)) = lvl.bk_medium {
                    unsafe {
                        batched_snode_bk_medium_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(count, 1),
                            CubeDim::new_1d(BK_MEDIUM_THREADS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                            BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                            BufferArg::from_raw_parts(status.handle().clone(), 3),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                            BufferArg::from_raw_parts(ids.clone(), count),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(zero_tol, F::elem_type_native()),
                            InputScalar::new(static_reg, F::elem_type_native()),
                            count as u32,
                            use_plane,
                            bk_red_len,
                        );
                    }
                }
                if let Some(ref bkl) = lvl.bk_large {
                    let panel_cc = grid_2d_for_blocks(bkl.num_panels, 1);
                    let panel_meta_len = bkl.num_panels * 2;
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
                                BufferArg::from_raw_parts(status.handle().clone(), 3),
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
                                bk_panel_nb,
                            );
                        }
                        if let Some((ref tiles, num_tiles)) = *trailing {
                            unsafe {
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
                                    bk_panel_nb,
                                );
                            }
                        }
                    }
                }
            }

            // Off-diagonal panel: W_10 <- (F_10 * P_s^T) * L_s^{-T}, L_10 <- W_10 * D_s^{-1}.
            if !offdiag_small_done && let Some((ref ids, count)) = lvl.offdiag_small {
                unsafe {
                    batched_snode_offdiag_small_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(count, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        w_buf.as_arg(),
                        BufferArg::from_raw_parts(self.d_data.clone(), n * 2),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                        BufferArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                    );
                }
            }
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
                    );
                }
            }

            // Schur complement update: U <- U - L_10 * W_10^T.
            let has_schur_batched = lvl.schur_batched.is_some();
            if !lvl.schur_large.is_empty()
                && (lvl.schur_large.len() >= 2 || has_schur_batched)
                && can_stream
            {
                let total_jobs = lvl.schur_large.len() + usize::from(has_schur_batched);
                streams.fork_join_indexed(total_jobs, |c, idx| {
                    if has_schur_batched && idx == lvl.schur_large.len() {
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
                    } else {
                        let (s, w_off) = lvl.schur_large[idx];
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
                            );
                        }
                    }
                });
            } else {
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
                for &(s, w_off) in &lvl.schur_large {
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
        self.solve_forward_interior(client);
        self.solve_diag_interior(client, self.symbolic.n);
        self.solve_backward_interior(client);
    }

    fn solve_forward_interior(&self, client: &Client) {
        let n = self.symbolic.n;
        let l_len = self.symbolic.l_total_elems.max(1);
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let fwd_len = self.symbolic.max_fwd_work_len.max(1);
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let trsv_sred_len: usize = if use_plane { 1 } else { 256 };

        let l_raw = RawBuf::new(&self.l_values, l_len);
        let z_raw = RawBuf::new(&self.z_buf, n);

        // 2. Forward solve L z = P b (bottom-up by level).
        for lvl in &self.levels {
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
                        BufferArg::from_raw_parts(small_ids.clone(), cnt),
                        cnt as u32,
                        use_plane,
                    );
                }
            }
            if let Some((ref ids, cnt)) = lvl.solve_med_trsv {
                unsafe {
                    batched_ldlt_trsv_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.z_buf.clone(), n),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(ids.clone(), cnt),
                        cnt as u32,
                        false,
                        use_plane,
                        trsv_sred_len,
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
                        BufferArg::from_raw_parts(lvl.fwd_src_indices.clone(), fwd_len),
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

        // 4. Backward solve L^T x_perm = w (top-down by level), storing x_perm into y_work.
        for lvl in self.levels.iter().rev() {
            if let Some((ref small_ids, cnt)) = lvl.solve_small_snodes {
                unsafe {
                    ldlt_bwd_snode_small_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                        BufferArg::from_raw_parts(self.w_buf.clone(), n),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(small_ids.clone(), cnt),
                        cnt as u32,
                        use_plane,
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
                    batched_ldlt_trsv_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                        BufferArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        BufferArg::from_raw_parts(self.w_buf.clone(), n),
                        BufferArg::from_raw_parts(self.y_work.clone(), n),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        BufferArg::from_raw_parts(ids.clone(), cnt),
                        cnt as u32,
                        true,
                        use_plane,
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
