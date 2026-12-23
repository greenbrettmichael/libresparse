//! GPU supernodal / multifrontal sparse direct unsymmetric LU solver (`SparseLu`).
//!
//! Computes a static-envelope multifrontal supernodal LU factorization
//! $P Q_r A P^T = \tilde{L} \tilde{U}$ (with Hopcroft–Karp maximum-cardinality diagonal matching
//! $Q_r$, fill-reducing ordering $P$, and full partial pivoting inside every supernode diagonal
//! block) and solves $A x = b$, $A^T x = b$, $A X = B$, or $A^T X = B$ entirely on the GPU:
//! - **Zero GPU workspace allocations** and **zero host synchronization** during
//!   [`SparseLu::factorize_device_status`] and [`SparseLu::solve`] / [`SparseLu::solve_op`].
//! - **Zero float atomics** anywhere in factorization or solve (conflict-free child-rank
//!   extend-add batches + deterministic CSR forward-solve gather tables).
//! - **Hybrid batched SMEM + Tier-2 BLAS-3 execution**:
//!   - Small supernodes (`ncols <= 32`) factor $F_{11}$, solve $U_{12}$ and $L_{21}$, and compute
//!     small Schur complements in parallel batched shared-memory kernels.
//!   - Large supernodes (`ncols > 32` or large fronts) dispatch directly to blocked GPU submatrix
//!     LU, [`trsm_submatrix`](crate::blas3::trsm_submatrix), and
//!     [`gemm_submatrix`](crate::blas3::gemm_submatrix), using [`StreamPool`] across concurrent
//!     sibling supernodes.
//! - Implements [`DirectSolver`] for seamless polymorphic use alongside [`SparseCholesky`],
//!   [`SparseLdlt`], [`DenseCholesky`], and [`DenseLu`].

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::inf_norm;
use crate::blas2::trsv_submatrix;
use crate::blas3::{gemm_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::equilibration::{
    EquilibrationConfig, EquilibrationMethod, Mc64Result, equilibrate_csr, mc64_matching,
    mc64_matching_csr, scale_csr_values_into_handle, scale_raw_mat_rows,
};
use crate::error::{LibreSparseError, Result};
use crate::lu::LuStatus;
use crate::ordering::{Ordering, colamd_order, maximum_matching_row_perm};
use crate::stream::StreamPool;
use crate::symbolic::{
    SupernodeConfig, SymbolicCholesky, invert_permutation, validate_csr_pattern,
    validate_permutation,
};
use crate::tensor_core::{LowPrecision, gemm_submatrix_lowp};
use crate::traits::DirectSolver;
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d};

const LU_SMALL_SNODE_COLS: usize = 32;
const LU_SMALL_SMEM_STRIDE: usize = LU_SMALL_SNODE_COLS + 1;
const LU_BATCHED_SCHUR_MAX_MOFF: usize = 128;
const LU_PANEL_NB: usize = 32;
const LU_ZERO_CHUNK_ELEMS: usize = 4096;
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
// Configuration & Symbolic Plan
// ============================================================================

/// Configuration options for [`SparseLu`] symbolic analysis and numeric factorization.
#[derive(Debug, Clone)]
pub struct SparseLuConfig {
    /// Fill-reducing permutation strategy (default: [`Ordering::Amd`]).
    ///
    /// Supports [`Ordering::Amd`], [`Ordering::NestedDissection`], [`Ordering::Colamd`],
    /// [`Ordering::Rcm`], [`Ordering::Natural`], and [`Ordering::Custom`].
    pub ordering: Ordering,
    /// Relaxed supernode amalgamation settings.
    pub supernode_config: SupernodeConfig,
    /// Apply diagonal-first Hopcroft–Karp maximum-cardinality bipartite matching $Q_r$ before
    /// symbolic analysis to guarantee a structurally nonzero diagonal (default: `true`).
    /// Overridden by weighted MC64 matching when `equilibration` is [`EquilibrationMethod::Mc64`]
    /// or [`EquilibrationMethod::Mc64Ruiz`].
    pub use_matching: bool,
    /// Optional SuperLU_DIST / cuDSS-style static pivot perturbation relative to
    /// $\max_{i,j} |A_{ij}|$. When `0.0` (default), exact zero pivots are flagged as
    /// [`LibreSparseError::SingularMatrix`]. When `> 0.0` (e.g. `1e-12`), pivots with
    /// $|u_{kk}| < \epsilon \max |A|$ are shifted to $\pm \epsilon \max |A|$.
    pub pivot_perturbation: f64,
    /// Optional static equilibration & weighted MC64 matching strategy (default:
    /// [`EquilibrationMethod::None`]).
    ///
    /// When set to [`EquilibrationMethod::Mc64`] or [`EquilibrationMethod::Mc64Ruiz`],
    /// [`SparseLu::analyze_csr_with_config`] uses Duff–Koster maximum-product weighted bipartite
    /// matching for $Q_r$ and automatically scales/unscales during [`SparseLu::factorize`] and
    /// [`SparseLu::solve`].
    pub equilibration: EquilibrationMethod,
}

impl Default for SparseLuConfig {
    fn default() -> Self {
        Self {
            ordering: Ordering::Amd,
            supernode_config: SupernodeConfig::default(),
            use_matching: true,
            pivot_perturbation: 0.0,
            equilibration: EquilibrationMethod::None,
        }
    }
}

/// Complete CPU symbolic plan for unsymmetric supernodal multifrontal [`SparseLu`].
///
/// Built once for a nonsymmetric sparsity pattern and reused across arbitrarily many numeric
/// factorizations with zero GPU workspace allocations.
#[derive(Debug, Clone)]
pub struct SymbolicLu {
    pub(crate) sym: SymbolicCholesky,
    pub(crate) row_perm: Vec<usize>,
    pub(crate) inv_row_perm: Vec<usize>,
    pub(crate) col_perm: Vec<usize>,
    pub(crate) inv_col_perm: Vec<usize>,
    pub(crate) u_offsets: Vec<usize>,
    pub(crate) u_total_elems: usize,
    pub(crate) a_to_l_src: Vec<u32>,
    pub(crate) a_to_l_dst: Vec<u32>,
    pub(crate) a_to_u_src: Vec<u32>,
    pub(crate) a_to_u_dst: Vec<u32>,
    pub(crate) matched_count: usize,
}

impl SymbolicLu {
    /// Run symbolic analysis on a square 0-based nonsymmetric CSR pattern `(n, row_ptr, col_ind)`.
    pub fn analyze(
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        Self::analyze_with_config(
            n,
            row_ptr,
            col_ind,
            &SparseLuConfig {
                ordering,
                ..Default::default()
            },
        )
    }

    /// Run symbolic analysis with full [`SparseLuConfig`] control.
    pub fn analyze_with_config(
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        config: &SparseLuConfig,
    ) -> Result<Self> {
        validate_csr_pattern(n, row_ptr, col_ind)?;
        let (q_row, matched_count) = if n == 0 {
            (Vec::new(), 0)
        } else if config.use_matching {
            maximum_matching_row_perm(n, row_ptr, col_ind)
        } else {
            ((0..n).collect(), n)
        };
        Self::analyze_with_row_perm(n, row_ptr, col_ind, q_row, matched_count, config)
    }

    /// Run symbolic analysis using HSL MC64 maximum-product weighted bipartite matching on the
    /// numeric values `(n, row_ptr, col_ind, values)` to determine the row permutation $Q_r$.
    pub fn analyze_mc64(
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[f64],
        config: &SparseLuConfig,
    ) -> Result<(Self, Mc64Result)> {
        let mc = mc64_matching(n, row_ptr, col_ind, values)?;
        let sym = Self::analyze_with_row_perm(
            n,
            row_ptr,
            col_ind,
            mc.row_perm.clone(),
            mc.matched_count,
            config,
        )?;
        Ok((sym, mc))
    }

    pub(crate) fn analyze_with_row_perm(
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        q_row: Vec<usize>,
        matched_count: usize,
        config: &SparseLuConfig,
    ) -> Result<Self> {
        validate_csr_pattern(n, row_ptr, col_ind)?;
        if n == 0 {
            let sym = SymbolicCholesky::analyze_with_config(
                0,
                row_ptr,
                col_ind,
                Ordering::Natural,
                config.supernode_config,
            )?;
            return Ok(Self {
                sym,
                row_perm: Vec::new(),
                inv_row_perm: Vec::new(),
                col_perm: Vec::new(),
                inv_col_perm: Vec::new(),
                u_offsets: Vec::new(),
                u_total_elems: 0,
                a_to_l_src: Vec::new(),
                a_to_l_dst: Vec::new(),
                a_to_u_src: Vec::new(),
                a_to_u_dst: Vec::new(),
                matched_count: 0,
            });
        }
        validate_permutation(n, &q_row)?;

        // Build permuted pattern M = Q_r * A (row i of M is original row q_row[i]).
        let nnz = row_ptr[n] as usize;
        let mut m_row_ptr = Vec::with_capacity(n + 1);
        let mut m_col_ind = Vec::with_capacity(nnz);
        m_row_ptr.push(0i32);
        for &orig_r in &q_row {
            let start = row_ptr[orig_r] as usize;
            let end = row_ptr[orig_r + 1] as usize;
            m_col_ind.extend_from_slice(&col_ind[start..end]);
            m_row_ptr.push(m_col_ind.len() as i32);
        }

        // 2. Resolve ordering for symmetric envelope S = M + M^T (with COLAMD operating directly on
        //    M without forming M^T M).
        let envelope_ordering = match &config.ordering {
            Ordering::Colamd => {
                let p = colamd_order(n, n, &m_row_ptr, &m_col_ind);
                Ordering::Custom(p)
            }
            Ordering::Custom(p) => {
                validate_permutation(n, p)?;
                Ordering::Custom(p.clone())
            }
            other => other.clone(),
        };

        // 3. Build supernodal elimination tree, liveness workspace, and gather schedules on the
        //    symmetric envelope S = M + M^T.
        let sym = SymbolicCholesky::analyze_with_config(
            n,
            &m_row_ptr,
            &m_col_ind,
            envelope_ordering,
            config.supernode_config,
        )?;

        // 4. Compose global row/column permutations:
        //    ordered row i <- original row q_row[sym.perm[i]]
        //    ordered col j <- original col sym.perm[j]
        let col_perm = sym.perm.clone();
        let inv_col_perm = sym.inv_perm.clone();
        let mut row_perm = vec![0usize; n];
        for i in 0..n {
            row_perm[i] = q_row[col_perm[i]];
        }
        let inv_row_perm = invert_permutation(&row_perm);

        // 5. Assign contiguous storage offsets for each supernode's upper panel U_12 (k_s x m_off).
        let num_snodes = sym.snodes.len();
        let mut u_offsets = Vec::with_capacity(num_snodes);
        let mut u_total_elems = 0usize;
        let mut col_to_snode = vec![0usize; n];
        for (s, meta) in sym.snodes.iter().enumerate() {
            u_offsets.push(u_total_elems);
            let m_off = meta.nrows - meta.ncols;
            u_total_elems += meta.ncols * m_off;
            col_to_snode[meta.col_start..meta.col_start + meta.ncols].fill(s);
        }

        // 6. Build deterministic scatter maps from original CSR entries of A into L and U panels.
        let mut a_to_l_src = Vec::with_capacity(nnz);
        let mut a_to_l_dst = Vec::with_capacity(nnz);
        let mut a_to_u_src = Vec::with_capacity(nnz / 2 + 1);
        let mut a_to_u_dst = Vec::with_capacity(nnz / 2 + 1);

        for orig_r in 0..n {
            let r = inv_row_perm[orig_r];
            let s_r = col_to_snode[r];
            let start = row_ptr[orig_r] as usize;
            let end = row_ptr[orig_r + 1] as usize;
            for (k, &orig_c_i32) in col_ind.iter().enumerate().take(end).skip(start) {
                let orig_c = orig_c_i32 as usize;
                let c = inv_col_perm[orig_c];
                let s_c = col_to_snode[c];
                if s_r >= s_c {
                    // Entry lands in L panel [F_11; F_21] of supernode s_c.
                    let meta = &sym.snodes[s_c];
                    let local_col = c - meta.col_start;
                    let rows = &sym.snode_rows_flat[meta.row_offset..meta.row_offset + meta.nrows];
                    let local_row = rows
                        .binary_search(&(r as u32))
                        .expect("LU envelope invariant: row must be in supernode row set");
                    let dst = meta.val_offset + local_row + local_col * meta.nrows;
                    a_to_l_src.push(k as u32);
                    a_to_l_dst.push(dst as u32);
                } else {
                    // s_r < s_c: entry lands in U panel F_12 of supernode s_r.
                    let meta = &sym.snodes[s_r];
                    let local_row = r - meta.col_start;
                    let off_rows = &sym.snode_rows_flat
                        [meta.row_offset + meta.ncols..meta.row_offset + meta.nrows];
                    let local_col_off = off_rows
                        .binary_search(&(c as u32))
                        .expect("LU envelope invariant: col must be in supernode off-diag set");
                    let dst = u_offsets[s_r] + local_row + local_col_off * meta.ncols;
                    a_to_u_src.push(k as u32);
                    a_to_u_dst.push(dst as u32);
                }
            }
        }

        Ok(Self {
            sym,
            row_perm,
            inv_row_perm,
            col_perm,
            inv_col_perm,
            u_offsets,
            u_total_elems,
            a_to_l_src,
            a_to_l_dst,
            a_to_u_src,
            a_to_u_dst,
            matched_count,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.sym.dim()
    }

    /// Number of nonzeros in the analyzed CSR pattern.
    #[inline]
    pub fn nnz_a(&self) -> usize {
        self.sym.nnz_a()
    }

    /// Total stored elements across both supernodal `L` and `U` panels.
    #[inline]
    pub fn nnz_lu(&self) -> usize {
        self.sym.l_total_elems + self.u_total_elems
    }

    /// Number of amalgamated supernodes.
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.sym.num_supernodes()
    }

    /// Largest frontal matrix dimension across the elimination tree.
    #[inline]
    pub fn max_front_size(&self) -> usize {
        self.sym.max_front_size()
    }

    /// Row permutation (`ordered row i` maps to `original row row_perm[i]`).
    #[inline]
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm
    }

    /// Inverse row permutation (`original row r` maps to `ordered row inv_row_perm[r]`).
    #[inline]
    pub fn inv_row_perm(&self) -> &[usize] {
        &self.inv_row_perm
    }

    /// Column permutation (`ordered col j` maps to `original col col_perm[j]`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Inverse column permutation (`original col c` maps to `ordered col inv_col_perm[c]`).
    #[inline]
    pub fn inv_col_perm(&self) -> &[usize] {
        &self.inv_col_perm
    }

    /// Number of rows matched onto the structural diagonal by Hopcroft–Karp (`n` if structurally
    /// nonsingular).
    #[inline]
    pub fn matched_count(&self) -> usize {
        self.matched_count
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
fn zero_f_buf_kernel<F: Float>(buf: &mut Array<F>, len: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = len as usize;
    while i < limit {
        buf[i] = F::new(0.0);
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn scatter_indexed_kernel<F: Float>(
    src: &Array<F>,
    src_idx: &Array<u32>,
    dst_idx: &Array<u32>,
    dst: &mut Array<F>,
    count: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = count as usize;
    while i < limit {
        let d = dst_idx[i] as usize;
        let s = src_idx[i] as usize;
        dst[d] = src[s];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn batched_zero_chunks_kernel<F: Float>(cb: &mut Array<F>, chunks: &Array<u32>, num_chunks: u32) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_chunks as usize {
        terminate!();
    }
    let base = chunks[bidx * 2] as usize;
    let len = chunks[bidx * 2 + 1] as usize;
    let mut i = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while i < len {
        cb[base + i] = F::new(0.0);
        i += stride;
    }
}

/// Conflict-free extend-add of unsymmetric child contribution blocks `C_child` (`m_off_c x m_off_c`)
/// into parent supernode `(L_P, U_P, C_P)`. Every `(child, parent)` pair in the batch has a
/// distinct parent, so zero atomics are needed.
///
/// `snode_meta` stride = 8: `[col_start, ncols, nrows, l_offset, u_offset, cb_offset, row_offset, rel_map_offset]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_extend_add_kernel<F: Float>(
    cb: &mut Array<F>,
    l_values: &mut Array<F>,
    u_values: &mut Array<F>,
    snode_meta: &Array<u32>,
    rel_maps: &Array<u32>,
    pairs: &Array<u32>,
    num_pairs: u32,
) {
    let pair_idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if pair_idx >= num_pairs as usize {
        terminate!();
    }
    let child = pairs[pair_idx * 2] as usize;
    let parent = pairs[pair_idx * 2 + 1] as usize;

    let c_ncols = snode_meta[child * 8 + 1] as usize;
    let c_nrows = snode_meta[child * 8 + 2] as usize;
    let c_cb_off = snode_meta[child * 8 + 5] as usize;
    let c_rel_off = snode_meta[child * 8 + 7] as usize;
    let m_off_c = c_nrows - c_ncols;

    let p_ncols = snode_meta[parent * 8 + 1] as usize;
    let p_nrows = snode_meta[parent * 8 + 2] as usize;
    let p_l_off = snode_meta[parent * 8 + 3] as usize;
    let p_u_off = snode_meta[parent * 8 + 4] as usize;
    let p_cb_off = snode_meta[parent * 8 + 5] as usize;
    let p_m_off = p_nrows - p_ncols;

    let total = m_off_c * m_off_c;
    let mut idx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while idx < total {
        let p = idx % m_off_c;
        let q = idx / m_off_c;
        let val = cb[c_cb_off + p + q * m_off_c];
        let r_p = rel_maps[c_rel_off + p] as usize;
        let c_p = rel_maps[c_rel_off + q] as usize;
        if c_p < p_ncols {
            l_values[p_l_off + r_p + c_p * p_nrows] += val;
        } else if r_p < p_ncols {
            u_values[p_u_off + r_p + (c_p - p_ncols) * p_ncols] += val;
        } else {
            cb[p_cb_off + (r_p - p_ncols) + (c_p - p_ncols) * p_m_off] += val;
        }
        idx += stride;
    }
}

/// Fused shared-memory batched LU panel kernel for small supernodes (`ncols <= 32`):
/// 1. Factors $P_s F_{11} = L_{11} U_{11}$ in SMEM (`32 x 33`) with full partial pivoting.
/// 2. Solves $L_{11} U_{12} = P_s F_{12}$ in-place in `u_values` (if `m_off > 0`).
/// 3. Solves $L_{21} U_{11} = F_{21}$ in-place in `l_values` (if `m_off > 0`).
///
/// One 32-thread CTA per supernode; all `sync_cube()` calls are unconditionally reached.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_lu_small_panel_kernel<F: Float + CubeElement>(
    l_values: &mut Array<F>,
    u_values: &mut Array<F>,
    pivots: &mut Array<u32>,
    status: &mut Array<i32>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
    pivot_eps: F,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tid = UNIT_POS_X as usize;
    let valid = idx < num_snodes as usize;

    let mut c0 = 0usize;
    let mut k_s = 0usize;
    let mut m_s = 0usize;
    let mut l_off = 0usize;
    let mut u_off = 0usize;
    if valid {
        let s = snode_ids[idx] as usize;
        c0 = snode_meta[s * 8] as usize;
        k_s = snode_meta[s * 8 + 1] as usize;
        m_s = snode_meta[s * 8 + 2] as usize;
        l_off = snode_meta[s * 8 + 3] as usize;
        u_off = snode_meta[s * 8 + 4] as usize;
    }
    let m_off = m_s - k_s;

    let mut s_f11 = SharedMemory::<F>::new(comptime!(LU_SMALL_SNODE_COLS * LU_SMALL_SMEM_STRIDE));
    let mut s_piv = SharedMemory::<u32>::new(comptime!(LU_SMALL_SNODE_COLS));
    let mut s_meta_p = SharedMemory::<u32>::new(1usize);
    let mut s_meta_inv = SharedMemory::<F>::new(1usize);
    let mut s_failed = SharedMemory::<u32>::new(1usize);

    // Load F_11 (k_s x k_s) into SMEM.
    if valid && tid < k_s {
        let mut c = 0usize;
        while c < k_s {
            s_f11[c * LU_SMALL_SMEM_STRIDE + tid] = l_values[l_off + tid + c * m_s];
            c += 1;
        }
    }
    if tid == 0 {
        s_failed[0] = 0u32;
    }
    sync_cube();

    // 1. Partial-pivoting LU of F_11 in SMEM.
    let mut k = 0usize;
    while k < k_s {
        if tid == 0 {
            let mut piv = k;
            let mut best = F::new(-1.0);
            if valid {
                let mut r = k;
                while r < k_s {
                    let v = F::abs(s_f11[k * LU_SMALL_SMEM_STRIDE + r]);
                    if v > best {
                        best = v;
                        piv = r;
                    }
                    r += 1;
                }
                s_piv[k] = piv as u32;
                pivots[c0 + k] = piv as u32;
            }
            s_meta_p[0] = piv as u32;
            if valid {
                let mut diag = s_f11[k * LU_SMALL_SMEM_STRIDE + piv];
                if pivot_eps > F::new(0.0) && best < pivot_eps {
                    diag = if diag >= F::new(0.0) {
                        pivot_eps
                    } else {
                        -pivot_eps
                    };
                    s_f11[k * LU_SMALL_SMEM_STRIDE + piv] = diag;
                    s_meta_inv[0] = F::new(1.0) / diag;
                } else if best == F::new(0.0) {
                    s_meta_inv[0] = F::new(0.0);
                    s_failed[0] = 1u32;
                    status[0] = (c0 + k + 1) as i32;
                } else {
                    s_meta_inv[0] = F::new(1.0) / diag;
                }
            } else {
                s_meta_inv[0] = F::new(0.0);
            }
        }
        sync_cube();

        let piv = s_meta_p[0] as usize;
        let inv_d = s_meta_inv[0];
        if valid && piv != k && tid < k_s {
            let tmp = s_f11[tid * LU_SMALL_SMEM_STRIDE + k];
            s_f11[tid * LU_SMALL_SMEM_STRIDE + k] = s_f11[tid * LU_SMALL_SMEM_STRIDE + piv];
            s_f11[tid * LU_SMALL_SMEM_STRIDE + piv] = tmp;
        }
        sync_cube();

        if valid && inv_d != F::new(0.0) && tid > k && tid < k_s {
            let l_ik = s_f11[k * LU_SMALL_SMEM_STRIDE + tid] * inv_d;
            s_f11[k * LU_SMALL_SMEM_STRIDE + tid] = l_ik;
            let mut c = k + 1;
            while c < k_s {
                let u_kc = s_f11[c * LU_SMALL_SMEM_STRIDE + k];
                s_f11[c * LU_SMALL_SMEM_STRIDE + tid] -= l_ik * u_kc;
                c += 1;
            }
        }
        sync_cube();
        k += 1;
    }

    // Store factored F_11 back to global memory.
    if valid && tid < k_s {
        let mut c = 0usize;
        while c < k_s {
            l_values[l_off + tid + c * m_s] = s_f11[c * LU_SMALL_SMEM_STRIDE + tid];
            c += 1;
        }
    }
    // Pre-invert U_11 diagonal in SMEM for fast L_21 solve below.
    if valid && s_failed[0] == 0u32 && tid < k_s {
        s_f11[tid * LU_SMALL_SMEM_STRIDE + tid] =
            F::new(1.0) / s_f11[tid * LU_SMALL_SMEM_STRIDE + tid];
    }
    sync_cube();

    if valid && s_failed[0] == 0u32 && m_off > 0 {
        // 2. Solve L_11 * U_12 = P_s * F_12 (1 thread per column of U_12).
        let mut col = tid;
        while col < m_off {
            let base = u_off + col * k_s;
            // Apply row swaps P_s to column `col` of F_12.
            let mut step = 0usize;
            while step < k_s {
                let p = s_piv[step] as usize;
                if p != step {
                    let tmp = u_values[base + step];
                    u_values[base + step] = u_values[base + p];
                    u_values[base + p] = tmp;
                }
                step += 1;
            }
            // Unit lower forward substitution.
            let mut r = 0usize;
            while r < k_s {
                let mut sum = u_values[base + r];
                let mut j = 0usize;
                while j < r {
                    sum -= s_f11[j * LU_SMALL_SMEM_STRIDE + r] * u_values[base + j];
                    j += 1;
                }
                u_values[base + r] = sum;
                r += 1;
            }
            col += LU_SMALL_SNODE_COLS;
        }

        // 3. Solve L_21 * U_11 = F_21 (1 thread per off-diagonal row of L_21).
        let mut r = tid;
        while r < m_off {
            let row_idx = k_s + r;
            let mut c = 0usize;
            while c < k_s {
                let mut sum = l_values[l_off + row_idx + c * m_s];
                let mut j = 0usize;
                while j < c {
                    sum -= l_values[l_off + row_idx + j * m_s] * s_f11[c * LU_SMALL_SMEM_STRIDE + j];
                    j += 1;
                }
                l_values[l_off + row_idx + c * m_s] =
                    sum * s_f11[c * LU_SMALL_SMEM_STRIDE + c];
                c += 1;
            }
            r += LU_SMALL_SNODE_COLS;
        }
    }
}

/// Batched tiled `16 x 16` Schur-complement update `C_s -= L_21 * U_12` for small/medium fronts
/// (`m_off <= 128`). Each CTA computes one `16 x 16` tile of `C_s` for one supernode.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_lu_schur_kernel<F: Float>(
    l_values: &Array<F>,
    u_values: &Array<F>,
    cb: &mut Array<F>,
    snode_meta: &Array<u32>,
    tasks: &Array<u32>,
    num_tasks: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let valid = tidx < num_tasks as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;

    let mut r0 = 0usize;
    let mut c0 = 0usize;
    let mut k_s = 0usize;
    let mut m_s = 0usize;
    let mut l_off = 0usize;
    let mut u_off = 0usize;
    let mut cb_off = 0usize;
    if valid {
        let s = tasks[tidx * 3] as usize;
        r0 = (tasks[tidx * 3 + 1] as usize) * 16;
        c0 = (tasks[tidx * 3 + 2] as usize) * 16;
        k_s = snode_meta[s * 8 + 1] as usize;
        m_s = snode_meta[s * 8 + 2] as usize;
        l_off = snode_meta[s * 8 + 3] as usize;
        u_off = snode_meta[s * 8 + 4] as usize;
        cb_off = snode_meta[s * 8 + 5] as usize;
    }
    let m_off = m_s - k_s;

    let mut s_l = SharedMemory::<F>::new(comptime!(16usize * 17usize));
    let mut s_u = SharedMemory::<F>::new(comptime!(16usize * 17usize));

    let r = r0 + tx;
    let c = c0 + ty;
    let mut acc = F::new(0.0);

    let mut kk = 0usize;
    while kk < k_s {
        let l_val = if valid && r < m_off && kk + ty < k_s {
            l_values[l_off + (k_s + r) + (kk + ty) * m_s]
        } else {
            F::new(0.0)
        };
        let u_val = if valid && c < m_off && kk + tx < k_s {
            u_values[u_off + (kk + tx) + c * k_s]
        } else {
            F::new(0.0)
        };
        s_l[ty * 17 + tx] = l_val;
        s_u[ty * 17 + tx] = u_val;
        sync_cube();

        let mut step_k = k_s - kk;
        if step_k > 16usize {
            step_k = 16usize;
        }
        let mut p = 0usize;
        while p < step_k {
            acc += s_l[p * 17 + tx] * s_u[ty * 17 + p];
            p += 1;
        }
        sync_cube();
        kk += 16;
    }

    if valid && r < m_off && c < m_off {
        cb[cb_off + r + c * m_off] -= acc;
    }
}

/// Factor one rectangular panel `A[j0..k_s, j0..j0+jb]` (`jb <= 32`) inside a large supernode's
/// diagonal block `F_11` (`k_s x k_s`, `ld = m_s`), recording 0-based local pivots in `pivots[c0 + j0..]`
/// (relative to `0..k_s`). Single cooperative CTA of `128` threads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn large_lu_panel_kernel<F: Float + CubeElement>(
    l_values: &mut Array<F>,
    pivots: &mut Array<u32>,
    status: &mut Array<i32>,
    l_off_u32: u32,
    m_s_u32: u32,
    c0_u32: u32,
    k_s_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    pivot_eps: F,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X as usize;
    let l_off = l_off_u32 as usize;
    let m_s = m_s_u32 as usize;
    let c0 = c0_u32 as usize;
    let k_s = k_s_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_val = SharedMemory::<F>::new(block_size);
    let mut s_idx = SharedMemory::<u32>::new(block_size);
    let mut s_piv = SharedMemory::<u32>::new(1usize);
    let mut s_inv = SharedMemory::<F>::new(1usize);

    let mut jj = 0usize;
    while jj < jb {
        let k = j0 + jj;
        // Parallel argmax over rows k..k_s in column k.
        let mut local_best = F::new(-1.0);
        let mut local_idx = k as u32;
        let mut r = k + tid;
        while r < k_s {
            let v = F::abs(l_values[l_off + r + k * m_s]);
            if v > local_best {
                local_best = v;
                local_idx = r as u32;
            }
            r += block_size;
        }
        s_val[tid] = local_best;
        s_idx[tid] = local_idx;
        sync_cube();

        let mut step = (CUBE_DIM_X as usize) / 2;
        while step > 0 {
            if tid < step {
                let vo = s_val[tid + step];
                let io = s_idx[tid + step];
                let vs = s_val[tid];
                let is = s_idx[tid];
                if vo > vs || (vo == vs && io < is) {
                    s_val[tid] = vo;
                    s_idx[tid] = io;
                }
            }
            sync_cube();
            step /= 2;
        }

        if tid == 0 {
            let piv = s_idx[0] as usize;
            let best = s_val[0];
            s_piv[0] = piv as u32;
            pivots[c0 + k] = piv as u32;
            let mut diag = l_values[l_off + piv + k * m_s];
            if pivot_eps > F::new(0.0) && best < pivot_eps {
                diag = if diag >= F::new(0.0) {
                    pivot_eps
                } else {
                    -pivot_eps
                };
                l_values[l_off + piv + k * m_s] = diag;
                s_inv[0] = F::new(1.0) / diag;
            } else if best == F::new(0.0) {
                s_inv[0] = F::new(0.0);
                status[0] = (c0 + k + 1) as i32;
            } else {
                s_inv[0] = F::new(1.0) / diag;
            }
        }
        sync_cube();

        let piv = s_piv[0] as usize;
        let inv_d = s_inv[0];

        // Swap rows k and piv across columns j0..j0+jb.
        if piv != k && tid < jb {
            let c = j0 + tid;
            let tmp = l_values[l_off + k + c * m_s];
            l_values[l_off + k + c * m_s] = l_values[l_off + piv + c * m_s];
            l_values[l_off + piv + c * m_s] = tmp;
        }
        sync_cube();

        // Scale sub-diagonal column k.
        if inv_d != F::new(0.0) {
            let mut r = k + 1 + tid;
            while r < k_s {
                l_values[l_off + r + k * m_s] *= inv_d;
                r += block_size;
            }
        }
        sync_cube();

        // Update remaining columns in this panel: cols (k+1)..(j0+jb), rows (k+1)..k_s.
        let rem_c = j0 + jb - (k + 1);
        let rem_r = k_s - (k + 1);
        if inv_d != F::new(0.0) && rem_c > 0 && rem_r > 0 {
            let total = rem_r * rem_c;
            let mut idx = tid;
            while idx < total {
                let r = k + 1 + (idx % rem_r);
                let c = k + 1 + (idx / rem_r);
                let l_rk = l_values[l_off + r + k * m_s];
                let u_kc = l_values[l_off + k + c * m_s];
                l_values[l_off + r + c * m_s] -= l_rk * u_kc;
                idx += block_size;
            }
        }
        sync_cube();
        jj += 1;
    }
}

/// Apply row swaps `pivots[piv_off + k_start .. piv_off + k_end]` to columns
/// `col_start .. col_start + ncols` of a submatrix at `(buf, base_off, ld)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn laswp_submatrix_kernel<F: Float>(
    buf: &mut Array<F>,
    pivots: &Array<u32>,
    base_off_u32: u32,
    ld_u32: u32,
    piv_off_u32: u32,
    col_start_u32: u32,
    ncols_u32: u32,
    k_start_u32: u32,
    k_end_u32: u32,
    #[comptime] reverse: bool,
) {
    let lc = ABSOLUTE_POS;
    let ncols = ncols_u32 as usize;
    if lc >= ncols {
        terminate!();
    }
    let col = (col_start_u32 as usize) + lc;
    let col_base = (base_off_u32 as usize) + col * (ld_u32 as usize);
    let piv_off = piv_off_u32 as usize;
    let k_start = k_start_u32 as usize;
    let k_end = k_end_u32 as usize;
    let count = k_end - k_start;

    let mut step = 0usize;
    while step < count {
        let k = if comptime!(reverse) {
            k_end - 1 - step
        } else {
            k_start + step
        };
        let p = pivots[piv_off + k] as usize;
        if p != k {
            let tmp = buf[col_base + k];
            buf[col_base + k] = buf[col_base + p];
            buf[col_base + p] = tmp;
        }
        step += 1;
    }
}

// ============================================================================
// Solve Kernels (NoTrans & Trans, arbitrary nrhs >= 1)
// ============================================================================

/// Permute RHS: `y[i + col * n] = b[perm[i] + col * ldb]`.
#[cube(launch_unchecked)]
fn permute_rhs_mat_kernel<F: Float>(
    b: &Array<F>,
    perm: &Array<u32>,
    y: &mut Array<F>,
    n_u32: u32,
    ldb_u32: u32,
    nrhs_u32: u32,
) {
    let n = n_u32 as usize;
    let ldb = ldb_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let total = n * nrhs;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let i = idx % n;
        let col = idx / n;
        let src_row = perm[i] as usize;
        y[i + col * n] = b[src_row + col * ldb];
        idx += stride;
    }
}

/// Unpermute solution: `x[perm[i] + col * ldx] = y[i + col * n]`.
#[cube(launch_unchecked)]
fn unpermute_sol_mat_kernel<F: Float>(
    y: &Array<F>,
    perm: &Array<u32>,
    x: &mut Array<F>,
    n_u32: u32,
    ldx_u32: u32,
    nrhs_u32: u32,
) {
    let n = n_u32 as usize;
    let ldx = ldx_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let total = n * nrhs;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let i = idx % n;
        let col = idx / n;
        let dst_row = perm[i] as usize;
        x[dst_row + col * ldx] = y[i + col * n];
        idx += stride;
    }
}

/// Batched supernodal forward-solve diagonal step across all supernodes at a level:
/// - `NoTrans`: applies `P_s` to `Y_1` and solves `L_11 * Y_1 = P_s * Y_1` (unit lower).
/// - `Trans`: solves `U_11^T * Y_1 = Y_1` (non-unit upper transpose).
/// One thread per `(supernode, rhs_col)` pair.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_fwd_diag_kernel<F: Float>(
    l_values: &Array<F>,
    pivots: &Array<u32>,
    y: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
    n_u32: u32,
    nrhs_u32: u32,
    #[comptime] is_trans: bool,
) {
    let idx = ABSOLUTE_POS;
    let nrhs = nrhs_u32 as usize;
    let total = (num_snodes as usize) * nrhs;
    if idx >= total {
        terminate!();
    }
    let s_idx = idx / nrhs;
    let rhs = idx % nrhs;
    let s = snode_ids[s_idx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let y_base = c0 + rhs * (n_u32 as usize);

    if comptime!(!is_trans) {
        // Apply P_s row swaps.
        let mut k = 0usize;
        while k < k_s {
            let p = pivots[c0 + k] as usize;
            if p != k {
                let tmp = y[y_base + k];
                y[y_base + k] = y[y_base + p];
                y[y_base + p] = tmp;
            }
            k += 1;
        }
        // Unit lower forward substitution: L_11 * y_1 = P_s * y_1.
        let mut i = 0usize;
        while i < k_s {
            let mut sum = y[y_base + i];
            let mut j = 0usize;
            while j < i {
                sum -= l_values[l_off + i + j * m_s] * y[y_base + j];
                j += 1;
            }
            y[y_base + i] = sum;
            i += 1;
        }
    } else {
        // Non-unit upper-transpose forward substitution: U_11^T * y_1 = y_1.
        let mut i = 0usize;
        while i < k_s {
            let mut sum = y[y_base + i];
            let mut j = 0usize;
            while j < i {
                sum -= l_values[l_off + j + i * m_s] * y[y_base + j];
                j += 1;
            }
            y[y_base + i] = sum / l_values[l_off + i + i * m_s];
            i += 1;
        }
    }
}

/// Batched supernodal forward off-diagonal update into `fwd_work`:
/// - `NoTrans`: `W_s[r, rhs] = (L_21 * Y_1)[r, rhs]`
/// - `Trans`: `W_s[r, rhs] = (U_12^T * Y_1)[r, rhs]`
/// One CTA per `(supernode, rhs_col)` pair (`256` threads striding over `r in 0..m_off`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_fwd_off_kernel<F: Float>(
    l_values: &Array<F>,
    u_values: &Array<F>,
    y: &Array<F>,
    fwd_work: &mut Array<F>,
    snode_meta: &Array<u32>,
    fwd_offsets: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
    n_u32: u32,
    max_fwd_len_u32: u32,
    nrhs_u32: u32,
    #[comptime] is_trans: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let nrhs = nrhs_u32 as usize;
    if bidx >= (num_snodes as usize) * nrhs {
        terminate!();
    }
    let s_idx = bidx / nrhs;
    let rhs = bidx % nrhs;
    let s = snode_ids[s_idx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let u_off = snode_meta[s * 8 + 4] as usize;
    let m_off = m_s - k_s;
    let y_base = c0 + rhs * (n_u32 as usize);
    let w_base = (fwd_offsets[s] as usize) + rhs * (max_fwd_len_u32 as usize);

    let mut r = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while r < m_off {
        let mut sum = F::new(0.0);
        let mut j = 0usize;
        while j < k_s {
            let a_rj = if comptime!(!is_trans) {
                l_values[l_off + (k_s + r) + j * m_s]
            } else {
                u_values[u_off + j + r * k_s]
            };
            sum += a_rj * y[y_base + j];
            j += 1;
        }
        fwd_work[w_base + r] = sum;
        r += stride;
    }
}

/// Deterministic zero-atomic CSR gather subtracting off-diagonal updates from `y` for all
/// `nrhs` columns simultaneously.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lu_fwd_gather_subtract_kernel<F: Float>(
    fwd_work: &Array<F>,
    target_rows: &Array<u32>,
    row_ptr: &Array<u32>,
    src_indices: &Array<u32>,
    y: &mut Array<F>,
    num_targets_u32: u32,
    n_u32: u32,
    max_fwd_len_u32: u32,
    nrhs_u32: u32,
) {
    let num_targets = num_targets_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let total = num_targets * nrhs;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let max_fwd_len = max_fwd_len_u32 as usize;
    while idx < total {
        let t = idx % num_targets;
        let rhs = idx / num_targets;
        let row = target_rows[t] as usize;
        let start = row_ptr[t] as usize;
        let end = row_ptr[t + 1] as usize;
        let w_col = rhs * max_fwd_len;
        let mut acc = F::new(0.0);
        let mut p = start;
        while p < end {
            acc += fwd_work[w_col + (src_indices[p] as usize)];
            p += 1;
        }
        y[row + rhs * n] -= acc;
        idx += stride;
    }
}

/// Batched supernodal backward-solve off-diagonal subtract + diagonal solve at a level:
/// - `NoTrans`: `Y_1 -= U_12 * Y_off`, then solve `U_11 * Y_1 = Y_1` (non-unit upper).
/// - `Trans`: `Y_1 -= L_21^T * Y_off`, solve `L_11^T * Y_1 = Y_1` (unit lower transpose), then
///   apply inverse swaps `P_s^T` to `Y_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_bwd_off_kernel<F: Float>(
    l_values: &Array<F>,
    u_values: &Array<F>,
    snode_rows: &Array<u32>,
    y: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
    n_u32: u32,
    nrhs_u32: u32,
    #[comptime] is_trans: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let nrhs = nrhs_u32 as usize;
    if bidx >= (num_snodes as usize) * nrhs {
        terminate!();
    }
    let s_idx = bidx / nrhs;
    let rhs = bidx % nrhs;
    let s = snode_ids[s_idx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let u_off = snode_meta[s * 8 + 4] as usize;
    let row_off = snode_meta[s * 8 + 6] as usize;
    let m_off = m_s - k_s;
    let y_col = rhs * (n_u32 as usize);

    let mut i = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while i < k_s {
        let mut sum = F::new(0.0);
        let mut r = 0usize;
        while r < m_off {
            let g_row = snode_rows[row_off + k_s + r] as usize;
            let a_ir = if comptime!(!is_trans) {
                u_values[u_off + i + r * k_s]
            } else {
                l_values[l_off + (k_s + r) + i * m_s]
            };
            sum += a_ir * y[y_col + g_row];
            r += 1;
        }
        y[y_col + c0 + i] -= sum;
        i += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_bwd_diag_kernel<F: Float>(
    l_values: &Array<F>,
    pivots: &Array<u32>,
    y: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
    n_u32: u32,
    nrhs_u32: u32,
    #[comptime] is_trans: bool,
) {
    let idx = ABSOLUTE_POS;
    let nrhs = nrhs_u32 as usize;
    let total = (num_snodes as usize) * nrhs;
    if idx >= total {
        terminate!();
    }
    let s_idx = idx / nrhs;
    let rhs = idx % nrhs;
    let s = snode_ids[s_idx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let y_base = c0 + rhs * (n_u32 as usize);

    if comptime!(!is_trans) {
        // Non-unit upper backward substitution: U_11 * y_1 = y_1.
        let mut step = 0usize;
        while step < k_s {
            let i = k_s - 1 - step;
            let mut sum = y[y_base + i];
            let mut j = i + 1;
            while j < k_s {
                sum -= l_values[l_off + i + j * m_s] * y[y_base + j];
                j += 1;
            }
            y[y_base + i] = sum / l_values[l_off + i + i * m_s];
            step += 1;
        }
    } else {
        // Unit lower-transpose backward substitution: L_11^T * y_1 = y_1.
        let mut step = 0usize;
        while step < k_s {
            let i = k_s - 1 - step;
            let mut sum = y[y_base + i];
            let mut j = i + 1;
            while j < k_s {
                sum -= l_values[l_off + j + i * m_s] * y[y_base + j];
                j += 1;
            }
            y[y_base + i] = sum;
            step += 1;
        }
        // Apply inverse swaps P_s^T.
        let mut step = 0usize;
        while step < k_s {
            let k = k_s - 1 - step;
            let p = pivots[c0 + k] as usize;
            if p != k {
                let tmp = y[y_base + k];
                y[y_base + k] = y[y_base + p];
                y[y_base + p] = tmp;
            }
            step += 1;
        }
    }
}

// ============================================================================
// Precomputed Level Schedules & Solver Struct
// ============================================================================

struct LuExtendBatchDev {
    pairs: Handle,
    num_pairs: usize,
}

struct LuFwdGatherDev {
    target_rows: Handle,
    row_ptr: Handle,
    src_indices: Handle,
    num_targets: usize,
    total_srcs: usize,
}

struct LuLevelDev {
    zero_chunks: Handle,
    num_zero_chunks: usize,
    extend_batches: Vec<LuExtendBatchDev>,
    small_snodes: Handle,
    num_small_snodes: usize,
    large_snodes: Vec<usize>,
    batched_schur_tasks: Handle,
    num_batched_schur_tasks: usize,
    large_schur_snodes: Vec<usize>,
    off_snodes: Handle,
    num_off_snodes: usize,
    fwd_gather: LuFwdGatherDev,
}

/// GPU supernodal / multifrontal sparse direct unsymmetric LU solver.
///
/// Factorizes general nonsymmetric square sparse matrices $P Q_r A P^T = \tilde{L} \tilde{U}$
/// and solves $A x = b$ or $A^T x = b$ (single or multiple right-hand sides) on GPU with zero
/// allocations during refactorization and solve.
pub struct SparseLu<R: Runtime, F: Float> {
    pub(crate) symbolic: SymbolicLu,
    pub(crate) pivot_perturbation: f64,
    equilibration: EquilibrationMethod,
    pub(crate) pattern_id: Option<u64>,
    pub(crate) factorized: bool,

    // Optional GPU equilibration state (allocated lazily only when equilibration != None).
    pub(crate) eq_row_scale: Option<DeviceVec<R, F>>,
    pub(crate) eq_col_scale: Option<DeviceVec<R, F>>,
    eq_scaled_vals: Option<Handle>,
    eq_rhs_work: Option<Handle>,
    eq_rhs_cap: usize,

    // Numeric factor & workspace buffers (allocated once).
    pub(crate) l_values: Handle,
    pub(crate) u_values: Handle,
    cb_workspace: Handle,
    pub(crate) pivots: Handle,
    status_buf: Handle,
    y_work: Handle,
    fwd_work: Handle,
    work_nrhs_cap: usize,

    // Static symbolic device tables.
    snode_meta_dev: Handle,
    fwd_offsets_dev: Handle,
    snode_rows_dev: Handle,
    rel_maps_dev: Handle,
    row_perm_dev: Handle,
    col_perm_dev: Handle,
    a_to_l_src_dev: Handle,
    a_to_l_dst_dev: Handle,
    a_to_u_src_dev: Handle,
    a_to_u_dst_dev: Handle,
    levels: Vec<LuLevelDev>,

    streams: StreamPool<R>,
    lowp: Option<LowPrecision>,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> SparseLu<R, F> {
    /// Perform symbolic analysis on a host CSR sparsity pattern and allocate GPU workspaces.
    pub fn analyze(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        let cfg = SparseLuConfig {
            ordering,
            ..Default::default()
        };
        Self::analyze_with_config(client, n, row_ptr, col_ind, &cfg)
    }

    /// Perform symbolic analysis on a device [`CsrMatrix`] (reads `row_ptr` and `col_ind` once)
    /// and allocate GPU workspaces.
    pub fn analyze_csr(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        let cfg = SparseLuConfig {
            ordering,
            ..Default::default()
        };
        Self::analyze_csr_with_config(client, a, &cfg)
    }

    /// Perform symbolic analysis on a device [`CsrMatrix`] with full [`SparseLuConfig`] control.
    ///
    /// When `config.equilibration` is [`EquilibrationMethod::Mc64`] or
    /// [`EquilibrationMethod::Mc64Ruiz`], runs Duff–Koster MC64 maximum-product weighted bipartite
    /// matching on `a` to select the row permutation $Q_r$ before fill-reducing ordering.
    pub fn analyze_csr_with_config(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: &SparseLuConfig,
    ) -> Result<Self> {
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "SparseLu requires a square matrix, got {}x{}",
                a.nrows(),
                a.ncols()
            )));
        }
        let mut solver = if matches!(
            config.equilibration,
            EquilibrationMethod::Mc64 | EquilibrationMethod::Mc64Ruiz
        ) {
            let (row_ptr, col_ind) = a.pattern_to_host(client)?;
            let mc = mc64_matching_csr(client, a)?;
            let symbolic = SymbolicLu::analyze_with_row_perm(
                a.nrows(),
                &row_ptr,
                &col_ind,
                mc.row_perm,
                mc.matched_count,
                config,
            )?;
            Self::from_symbolic_with_options(
                client,
                symbolic,
                config.pivot_perturbation,
                config.equilibration,
            )
        } else {
            let (row_ptr, col_ind) = a.pattern_to_host(client)?;
            Self::analyze_with_config(client, a.nrows(), &row_ptr, &col_ind, config)?
        };
        solver.pattern_id = Some(a.pattern_id());
        Ok(solver)
    }

    /// Perform symbolic analysis on a host CSR sparsity pattern with custom [`SparseLuConfig`].
    pub fn analyze_with_config(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        config: &SparseLuConfig,
    ) -> Result<Self> {
        let symbolic = SymbolicLu::analyze_with_config(n, row_ptr, col_ind, config)?;
        Ok(Self::from_symbolic_with_options(
            client,
            symbolic,
            config.pivot_perturbation,
            config.equilibration,
        ))
    }

    /// Upload a precomputed [`SymbolicLu`] plan to the GPU and allocate numeric workspaces.
    pub fn from_symbolic(client: &ComputeClient<R>, symbolic: SymbolicLu) -> Self {
        Self::from_symbolic_with_options(client, symbolic, 0.0, EquilibrationMethod::None)
    }

    fn from_symbolic_with_options(
        client: &ComputeClient<R>,
        symbolic: SymbolicLu,
        pivot_perturbation: f64,
        equilibration: EquilibrationMethod,
    ) -> Self {
        let n = symbolic.dim();
        let sym = &symbolic.sym;
        let num_snodes = sym.snodes.len();

        let l_bytes = sym.l_total_elems.max(1) * size_of::<F>();
        let u_bytes = symbolic.u_total_elems.max(1) * size_of::<F>();
        let cb_bytes = sym.cb_workspace_elems.max(1) * size_of::<F>();
        let piv_bytes = n.max(1) * size_of::<u32>();
        let y_bytes = n.max(1) * size_of::<F>();
        let fwd_bytes = sym.max_fwd_work_len.max(1) * size_of::<F>();

        let l_values = client.empty(l_bytes);
        let u_values = client.empty(u_bytes);
        let cb_workspace = client.empty(cb_bytes);
        let pivots = client.empty(piv_bytes);
        let status_buf = client.create_from_slice(i32::as_bytes(&[0i32]));
        let y_work = client.empty(y_bytes);
        let fwd_work = client.empty(fwd_bytes);

        let mut snode_meta_host = Vec::with_capacity(num_snodes * 8);
        let mut fwd_offsets_host = Vec::with_capacity(num_snodes);
        for (s, m) in sym.snodes.iter().enumerate() {
            snode_meta_host.push(m.col_start as u32);
            snode_meta_host.push(m.ncols as u32);
            snode_meta_host.push(m.nrows as u32);
            snode_meta_host.push(m.val_offset as u32);
            snode_meta_host.push(symbolic.u_offsets[s] as u32);
            snode_meta_host.push(m.cb_offset as u32);
            snode_meta_host.push(m.row_offset as u32);
            snode_meta_host.push(m.rel_map_offset as u32);
            fwd_offsets_host.push(m.fwd_work_offset as u32);
        }

        let row_perm_u32: Vec<u32> = symbolic.row_perm.iter().map(|&p| p as u32).collect();
        let col_perm_u32: Vec<u32> = symbolic.col_perm.iter().map(|&p| p as u32).collect();

        let snode_meta_dev = upload_u32_slice(client, &snode_meta_host);
        let fwd_offsets_dev = upload_u32_slice(client, &fwd_offsets_host);
        let snode_rows_dev = upload_u32_slice(client, &sym.snode_rows_flat);
        let rel_maps_dev = upload_u32_slice(client, &sym.child_rel_maps_flat);
        let row_perm_dev = upload_u32_slice(client, &row_perm_u32);
        let col_perm_dev = upload_u32_slice(client, &col_perm_u32);
        let a_to_l_src_dev = upload_u32_slice(client, &symbolic.a_to_l_src);
        let a_to_l_dst_dev = upload_u32_slice(client, &symbolic.a_to_l_dst);
        let a_to_u_src_dev = upload_u32_slice(client, &symbolic.a_to_u_src);
        let a_to_u_dst_dev = upload_u32_slice(client, &symbolic.a_to_u_dst);

        let mut levels = Vec::with_capacity(sym.level_snodes.len());
        for lvl in 0..sym.level_snodes.len() {
            let lvl_snodes = &sym.level_snodes[lvl];

            // Build chunked zero list for contribution blocks at this level.
            let mut zero_chunks_host = Vec::<u32>::new();
            let mut small_snodes_host = Vec::<u32>::new();
            let mut large_snodes = Vec::<usize>::new();
            let mut schur_tasks_host = Vec::<u32>::new();
            let mut large_schur_snodes = Vec::<usize>::new();
            let mut off_snodes_host = Vec::<u32>::new();

            for &s in lvl_snodes {
                let m = &sym.snodes[s];
                let m_off = m.nrows - m.ncols;
                if m_off > 0 {
                    off_snodes_host.push(s as u32);
                    let mut off = m.cb_offset;
                    let mut rem = m_off * m_off;
                    while rem > 0 {
                        let chunk = rem.min(LU_ZERO_CHUNK_ELEMS);
                        zero_chunks_host.push(off as u32);
                        zero_chunks_host.push(chunk as u32);
                        off += chunk;
                        rem -= chunk;
                    }
                }
                if m.ncols <= LU_SMALL_SNODE_COLS {
                    small_snodes_host.push(s as u32);
                    if m_off > 0 {
                        if m_off <= LU_BATCHED_SCHUR_MAX_MOFF {
                            let tiles = m_off.div_ceil(16);
                            for tr in 0..tiles {
                                for tc in 0..tiles {
                                    schur_tasks_host.push(s as u32);
                                    schur_tasks_host.push(tr as u32);
                                    schur_tasks_host.push(tc as u32);
                                }
                            }
                        } else {
                            large_schur_snodes.push(s);
                        }
                    }
                } else {
                    large_snodes.push(s);
                }
            }

            let mut extend_batches = Vec::with_capacity(sym.level_extend_batches[lvl].len());
            for batch in &sym.level_extend_batches[lvl] {
                let mut pairs_host = Vec::with_capacity(batch.children.len() * 2);
                for (&c, &p) in batch.children.iter().zip(batch.parents.iter()) {
                    pairs_host.push(c);
                    pairs_host.push(p);
                }
                extend_batches.push(LuExtendBatchDev {
                    pairs: upload_u32_slice(client, &pairs_host),
                    num_pairs: batch.children.len(),
                });
            }

            let fg = &sym.level_fwd_gathers[lvl];
            let fwd_gather = LuFwdGatherDev {
                target_rows: upload_u32_slice(client, &fg.target_rows),
                row_ptr: upload_u32_slice(client, &fg.row_ptr),
                src_indices: upload_u32_slice(client, &fg.src_indices),
                num_targets: fg.target_rows.len(),
                total_srcs: fg.src_indices.len(),
            };

            levels.push(LuLevelDev {
                num_zero_chunks: zero_chunks_host.len() / 2,
                zero_chunks: upload_u32_slice(client, &zero_chunks_host),
                extend_batches,
                num_small_snodes: small_snodes_host.len(),
                small_snodes: upload_u32_slice(client, &small_snodes_host),
                large_snodes,
                num_batched_schur_tasks: schur_tasks_host.len() / 3,
                batched_schur_tasks: upload_u32_slice(client, &schur_tasks_host),
                large_schur_snodes,
                num_off_snodes: off_snodes_host.len(),
                off_snodes: upload_u32_slice(client, &off_snodes_host),
                fwd_gather,
            });
        }

        let streams = StreamPool::new(client, 2);

        Self {
            symbolic,
            pivot_perturbation,
            equilibration,
            pattern_id: None,
            factorized: false,
            eq_row_scale: None,
            eq_col_scale: None,
            eq_scaled_vals: None,
            eq_rhs_work: None,
            eq_rhs_cap: 0,
            l_values,
            u_values,
            cb_workspace,
            pivots,
            status_buf,
            y_work,
            fwd_work,
            work_nrhs_cap: 1,
            snode_meta_dev,
            fwd_offsets_dev,
            snode_rows_dev,
            rel_maps_dev,
            row_perm_dev,
            col_perm_dev,
            a_to_l_src_dev,
            a_to_l_dst_dev,
            a_to_u_src_dev,
            a_to_u_dst_dev,
            levels,
            streams,
            lowp: None,
            _marker: PhantomData,
        }
    }

    /// Enable or disable low-precision Tensor Core acceleration (`f16` / `bf16` / `tf32` inputs,
    /// `f32` accumulation) for large supernode Schur updates during `f32` factorization.
    ///
    /// Has no effect when `F = f64`. Pair with [`mixed_precision_sparse_lu_lowp_solve`](crate::mixed_precision_sparse_lu_lowp_solve)
    /// to refine the resulting approximate factor back to full `f32` or `f64` accuracy.
    pub fn set_low_precision(&mut self, lowp: Option<LowPrecision>) {
        self.lowp = lowp;
    }

    /// Currently configured low-precision Tensor Core mode for `f32` Schur updates, if any.
    #[inline]
    pub fn low_precision(&self) -> Option<LowPrecision> {
        self.lowp
    }

    /// Borrow the underlying [`SymbolicLu`] analysis plan.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicLu {
        &self.symbolic
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    /// Returns `true` if [`factorize`](Self::factorize) or
    /// [`factorize_device_status`](Self::factorize_device_status) has populated numeric factors.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Factorize a large supernode (`ncols > 32`) on `c`:
    /// blocked LU of `F_11` (`NB = 32`), row-swap + `TRSM` for `U_12`, `TRSM` for `L_21`, and
    /// `GEMM` Schur complement update `C_s -= L_21 * U_12`.
    fn factorize_large_snode(&self, c: &ComputeClient<R>, s: usize, pivot_eps: F) {
        let meta = &self.symbolic.sym.snodes[s];
        let c0 = meta.col_start;
        let k_s = meta.ncols;
        let m_s = meta.nrows;
        let m_off = m_s - k_s;
        let l_off = meta.val_offset;
        let u_off = self.symbolic.u_offsets[s];
        let cb_off = meta.cb_offset;
        let n = self.symbolic.dim();

        let l_buf = RawBuf::new(&self.l_values, self.symbolic.sym.l_total_elems.max(1));
        let u_buf = RawBuf::new(&self.u_values, self.symbolic.u_total_elems.max(1));
        let cb_buf = RawBuf::new(&self.cb_workspace, self.symbolic.sym.cb_workspace_elems.max(1));

        // 1. Blocked right-looking LU on F_11 (k_s x k_s, ld = m_s).
        let mut j0 = 0usize;
        while j0 < k_s {
            let jb = (k_s - j0).min(LU_PANEL_NB);
            let block_size = 128usize;
            unsafe {
                large_lu_panel_kernel::launch_unchecked::<F, R>(
                    c,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(block_size as u32),
                    l_buf.as_arg(),
                    ArrayArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                    ArrayArg::from_raw_parts(self.status_buf.clone(), 1),
                    l_off as u32,
                    m_s as u32,
                    c0 as u32,
                    k_s as u32,
                    j0 as u32,
                    jb as u32,
                    pivot_eps,
                    block_size,
                );
            }
            // Apply row swaps from panel [j0..j0+jb) to columns left of j0 (0..j0).
            if j0 > 0 {
                let (cc, cd) = launch_config_1d(j0);
                unsafe {
                    laswp_submatrix_kernel::launch_unchecked::<F, R>(
                        c,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        l_off as u32,
                        m_s as u32,
                        c0 as u32,
                        0u32,
                        j0 as u32,
                        j0 as u32,
                        (j0 + jb) as u32,
                        false,
                    );
                }
            }
            // Update trailing columns right of panel within F_11: [j0+jb..k_s).
            let right_cols = k_s - (j0 + jb);
            if right_cols > 0 {
                let (cc, cd) = launch_config_1d(right_cols);
                unsafe {
                    laswp_submatrix_kernel::launch_unchecked::<F, R>(
                        c,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        l_off as u32,
                        m_s as u32,
                        c0 as u32,
                        (j0 + jb) as u32,
                        right_cols as u32,
                        j0 as u32,
                        (j0 + jb) as u32,
                        false,
                    );
                }
                let a11_off = l_off + j0 + j0 * m_s;
                let a12_off = l_off + j0 + (j0 + jb) * m_s;
                trsm_submatrix(
                    c,
                    Side::Left,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    Diag::Unit,
                    jb,
                    right_cols,
                    F::new(1.0),
                    l_buf,
                    a11_off,
                    m_s,
                    l_buf,
                    a12_off,
                    m_s,
                );
                let rem_rows = k_s - (j0 + jb);
                if rem_rows > 0 {
                    let a21_off = l_off + (j0 + jb) + j0 * m_s;
                    let a22_off = l_off + (j0 + jb) + (j0 + jb) * m_s;
                    let active_lowp =
                        if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
                            self.lowp
                        } else {
                            None
                        };
                    if let Some(prec) = active_lowp {
                        gemm_submatrix_lowp(
                            c,
                            prec,
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            rem_rows,
                            right_cols,
                            jb,
                            -1.0f32,
                            l_buf,
                            a21_off,
                            m_s,
                            l_buf,
                            a12_off,
                            m_s,
                            1.0f32,
                            l_buf,
                            a22_off,
                            m_s,
                        );
                    } else {
                        gemm_submatrix(
                            c,
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            rem_rows,
                            right_cols,
                            jb,
                            F::new(-1.0),
                            l_buf,
                            a21_off,
                            m_s,
                            l_buf,
                            a12_off,
                            m_s,
                            F::new(1.0),
                            l_buf,
                            a22_off,
                            m_s,
                        );
                    }
                }
            }
            j0 += jb;
        }

        if m_off > 0 {
            // 2. U_12 = L_11^{-1} (P_s * F_12).
            let (cc, cd) = launch_config_1d(m_off);
            unsafe {
                laswp_submatrix_kernel::launch_unchecked::<F, R>(
                    c,
                    cc,
                    cd,
                    u_buf.as_arg(),
                    ArrayArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                    u_off as u32,
                    k_s as u32,
                    c0 as u32,
                    0u32,
                    m_off as u32,
                    0u32,
                    k_s as u32,
                    false,
                );
            }
            trsm_submatrix(
                c,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::Unit,
                k_s,
                m_off,
                F::new(1.0),
                l_buf,
                l_off,
                m_s,
                u_buf,
                u_off,
                k_s,
            );

            // 3. L_21 = F_21 * U_11^{-1}.
            trsm_submatrix(
                c,
                Side::Right,
                Uplo::Upper,
                Transpose::NoTrans,
                Diag::NonUnit,
                m_off,
                k_s,
                F::new(1.0),
                l_buf,
                l_off,
                m_s,
                l_buf,
                l_off + k_s,
                m_s,
            );

            // 4. Schur complement C_s -= L_21 * U_12.
            let active_lowp = if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
                self.lowp
            } else {
                None
            };
            if let Some(prec) = active_lowp {
                gemm_submatrix_lowp(
                    c,
                    prec,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    m_off,
                    m_off,
                    k_s,
                    -1.0f32,
                    l_buf,
                    l_off + k_s,
                    m_s,
                    u_buf,
                    u_off,
                    k_s,
                    1.0f32,
                    cb_buf,
                    cb_off,
                    m_off,
                );
            } else {
                gemm_submatrix(
                    c,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    m_off,
                    m_off,
                    k_s,
                    F::new(-1.0),
                    l_buf,
                    l_off + k_s,
                    m_s,
                    u_buf,
                    u_off,
                    k_s,
                    F::new(1.0),
                    cb_buf,
                    cb_off,
                    m_off,
                );
            }
        }
    }

    /// Perform GPU numeric LU factorization without host synchronization, returning a
    /// device-resident [`LuStatus`] handle (`0` = nonsingular, `k >= 1` = first singular column).
    ///
    /// Performs zero GPU workspace allocations when `pivot_perturbation == 0.0`.
    pub fn factorize_device_status(
        &mut self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
    ) -> Result<LuStatus<R>> {
        let n = self.symbolic.dim();
        if a.nrows() != n || a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLu::factorize matrix dimension",
                expected: n,
                actual: if a.nrows() != n { a.nrows() } else { a.ncols() },
            });
        }
        if a.nnz() != self.symbolic.nnz_a() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLu::factorize (matrix A nnz vs analyzed pattern)",
                expected: self.symbolic.nnz_a(),
                actual: a.nnz(),
            });
        }
        if let Some(expected_pid) = self.pattern_id
            && a.pattern_id() != expected_pid
        {
            return Err(LibreSparseError::InvalidCsr(
                "SparseLu::factorize: CSR sparsity pattern does not match analyzed pattern".into(),
            ));
        }
        if n == 0 {
            self.factorized = true;
            return Ok(LuStatus::from_handle(self.status_buf.clone()));
        }

        // Optional static equilibration (MC64 / Ruiz / Sinkhorn): compute/update scaling factors
        // and scale A into `eq_scaled_vals` on GPU before scattering into L/U panels.
        let scatter_vals_handle: Handle = if self.equilibration != EquilibrationMethod::None {
            let eq = equilibrate_csr(
                client,
                a,
                &EquilibrationConfig {
                    method: self.equilibration,
                    symmetric: false,
                    ..Default::default()
                },
            )?;
            let nnz = a.nnz().max(1);
            let dst = self
                .eq_scaled_vals
                .get_or_insert_with(|| client.empty(nnz * size_of::<F>()))
                .clone();
            scale_csr_values_into_handle(client, a, &eq.row_scale, &eq.col_scale, &dst);
            self.eq_row_scale = Some(eq.row_scale);
            self.eq_col_scale = Some(eq.col_scale);
            dst
        } else {
            self.eq_row_scale = None;
            self.eq_col_scale = None;
            a.values_handle().clone()
        };

        let pivot_eps: F = if self.pivot_perturbation > 0.0 {
            let vals_vec = DeviceVec::<R, F>::from_handle(scatter_vals_handle.clone(), a.nnz());
            let max_a = inf_norm(client, &vals_vec)?.to_host(client)?;
            let max_a_f64 = num_traits::ToPrimitive::to_f64(&max_a).unwrap_or(1.0);
            num_traits::NumCast::from(self.pivot_perturbation * max_a_f64.max(1.0)).unwrap()
        } else {
            F::new(0.0)
        };

        let sym = &self.symbolic.sym;
        let l_len = sym.l_total_elems;
        let u_len = self.symbolic.u_total_elems;
        let cb_len = sym.cb_workspace_elems;
        let num_snodes = sym.snodes.len();

        // Reset status scalar and zero L/U factor buffers.
        unsafe {
            zero_i32_scalar_kernel::launch_unchecked::<R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                ArrayArg::from_raw_parts(self.status_buf.clone(), 1),
            );
        }
        if l_len > 0 {
            let (cc, cd) = launch_config_1d(l_len);
            unsafe {
                zero_f_buf_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(self.l_values.clone(), l_len),
                    l_len as u32,
                );
            }
        }
        if u_len > 0 {
            let (cc, cd) = launch_config_1d(u_len);
            unsafe {
                zero_f_buf_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(self.u_values.clone(), u_len),
                    u_len as u32,
                );
            }
        }

        // Scatter A (or equilibrated D_r * A * D_c) entries into L and U panels (zero atomics).
        let n_l = self.symbolic.a_to_l_src.len();
        if n_l > 0 {
            let (cc, cd) = launch_config_1d(n_l);
            unsafe {
                scatter_indexed_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(scatter_vals_handle.clone(), a.nnz().max(1)),
                    ArrayArg::from_raw_parts(self.a_to_l_src_dev.clone(), n_l),
                    ArrayArg::from_raw_parts(self.a_to_l_dst_dev.clone(), n_l),
                    ArrayArg::from_raw_parts(self.l_values.clone(), l_len.max(1)),
                    n_l as u32,
                );
            }
        }
        let n_u = self.symbolic.a_to_u_src.len();
        if n_u > 0 {
            let (cc, cd) = launch_config_1d(n_u);
            unsafe {
                scatter_indexed_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(scatter_vals_handle, a.nnz().max(1)),
                    ArrayArg::from_raw_parts(self.a_to_u_src_dev.clone(), n_u),
                    ArrayArg::from_raw_parts(self.a_to_u_dst_dev.clone(), n_u),
                    ArrayArg::from_raw_parts(self.u_values.clone(), u_len.max(1)),
                    n_u as u32,
                );
            }
        }

        // Bottom-up multifrontal elimination tree traversal.
        let l_buf = RawBuf::new(&self.l_values, l_len.max(1));
        let u_buf = RawBuf::new(&self.u_values, u_len.max(1));
        let cb_buf = RawBuf::new(&self.cb_workspace, cb_len.max(1));

        for lvl in &self.levels {
            // 1. Zero contribution blocks for this level.
            if lvl.num_zero_chunks > 0 {
                let cc = grid_2d_for_blocks(lvl.num_zero_chunks, 1);
                unsafe {
                    batched_zero_chunks_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        cb_buf.as_arg(),
                        ArrayArg::from_raw_parts(lvl.zero_chunks.clone(), lvl.num_zero_chunks * 2),
                        lvl.num_zero_chunks as u32,
                    );
                }
            }

            // 2. Conflict-free child-rank extend-add batches.
            for batch in &lvl.extend_batches {
                if batch.num_pairs == 0 {
                    continue;
                }
                let cc = grid_2d_for_blocks(batch.num_pairs, 1);
                unsafe {
                    batched_lu_extend_add_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        cb_buf.as_arg(),
                        l_buf.as_arg(),
                        u_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        ArrayArg::from_raw_parts(
                            self.rel_maps_dev.clone(),
                            sym.child_rel_maps_flat.len().max(1),
                        ),
                        ArrayArg::from_raw_parts(batch.pairs.clone(), batch.num_pairs * 2),
                        batch.num_pairs as u32,
                    );
                }
            }

            // 3. Small supernodes (`ncols <= 32`): fused SMEM panel + U_12 + L_21 + batched Schur.
            if lvl.num_small_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_small_snodes, 1);
                unsafe {
                    batched_snode_lu_small_panel_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(LU_SMALL_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        u_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        ArrayArg::from_raw_parts(self.status_buf.clone(), 1),
                        ArrayArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        ArrayArg::from_raw_parts(lvl.small_snodes.clone(), lvl.num_small_snodes),
                        lvl.num_small_snodes as u32,
                        pivot_eps,
                    );
                }

                if lvl.num_batched_schur_tasks > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_batched_schur_tasks, 1);
                    unsafe {
                        batched_snode_lu_schur_kernel::launch_unchecked::<F, R>(
                            client,
                            cc,
                            CubeDim::new_2d(16, 16),
                            l_buf.as_arg(),
                            u_buf.as_arg(),
                            cb_buf.as_arg(),
                            ArrayArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            ArrayArg::from_raw_parts(
                                lvl.batched_schur_tasks.clone(),
                                lvl.num_batched_schur_tasks * 3,
                            ),
                            lvl.num_batched_schur_tasks as u32,
                        );
                    }
                }

                let active_lowp = if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>()
                {
                    self.lowp
                } else {
                    None
                };
                for &s in &lvl.large_schur_snodes {
                    let m = &sym.snodes[s];
                    let m_off = m.nrows - m.ncols;
                    if let Some(prec) = active_lowp {
                        gemm_submatrix_lowp(
                            client,
                            prec,
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            m_off,
                            m_off,
                            m.ncols,
                            -1.0f32,
                            l_buf,
                            m.val_offset + m.ncols,
                            m.nrows,
                            u_buf,
                            self.symbolic.u_offsets[s],
                            m.ncols,
                            1.0f32,
                            cb_buf,
                            m.cb_offset,
                            m_off,
                        );
                    } else {
                        gemm_submatrix(
                            client,
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            m_off,
                            m_off,
                            m.ncols,
                            F::new(-1.0),
                            l_buf,
                            m.val_offset + m.ncols,
                            m.nrows,
                            u_buf,
                            self.symbolic.u_offsets[s],
                            m.ncols,
                            F::new(1.0),
                            cb_buf,
                            m.cb_offset,
                            m_off,
                        );
                    }
                }
            }

            // 4. Large supernodes (`ncols > 32`), optionally overlapped via StreamPool.
            if lvl.large_snodes.len() >= 2 && self.streams.is_multi_stream() {
                let n_workers = self.streams.num_workers().min(lvl.large_snodes.len());
                for w in 0..n_workers {
                    self.streams.wait_worker_on_primary(w);
                }
                for (i, &s) in lvl.large_snodes.iter().enumerate() {
                    let wc = self.streams.worker(i % n_workers);
                    self.factorize_large_snode(wc, s, pivot_eps);
                }
                for w in 0..n_workers {
                    self.streams.wait_primary_on_worker(w);
                }
            } else {
                for &s in &lvl.large_snodes {
                    self.factorize_large_snode(client, s, pivot_eps);
                }
            }
        }

        self.factorized = true;
        Ok(LuStatus::from_handle(self.status_buf.clone()))
    }

    /// Perform GPU numeric LU factorization and validate non-singularity on the host.
    ///
    /// On failure, resets `is_factorized()` to `false` so stale factors cannot be accidentally
    /// solved against.
    pub fn factorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
        let status = self.factorize_device_status(client, a)?;
        if let Err(err) = status.check(client) {
            self.factorized = false;
            return Err(err);
        }
        Ok(())
    }

    fn ensure_solve_workspace(&mut self, client: &ComputeClient<R>, nrhs: usize) {
        if nrhs > self.work_nrhs_cap {
            let n = self.symbolic.dim();
            let max_fwd = self.symbolic.sym.max_fwd_work_len;
            self.y_work = client.empty((n * nrhs).max(1) * size_of::<F>());
            self.fwd_work = client.empty((max_fwd * nrhs).max(1) * size_of::<F>());
            self.work_nrhs_cap = nrhs;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_raw_mat(
        &mut self,
        client: &ComputeClient<R>,
        trans: Transpose,
        b_handle: &Handle,
        ldb: usize,
        x_handle: &Handle,
        ldx: usize,
        nrhs: usize,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseLu"));
        }
        let n = self.symbolic.dim();
        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        self.ensure_solve_workspace(client, nrhs);

        let is_trans = trans == Transpose::Trans;
        let sym = &self.symbolic.sym;
        let num_snodes = sym.snodes.len();
        let l_len = sym.l_total_elems.max(1);
        let u_len = self.symbolic.u_total_elems.max(1);
        let max_fwd = sym.max_fwd_work_len.max(1);
        let y_len = n * nrhs;
        let fwd_len = max_fwd * nrhs;

        let rhs_perm = if is_trans {
            &self.col_perm_dev
        } else {
            &self.row_perm_dev
        };
        let sol_perm = if is_trans {
            &self.row_perm_dev
        } else {
            &self.col_perm_dev
        };

        // 1. Optional RHS equilibration scaling + permute into contiguous n x nrhs `y_work`.
        let (eff_b_handle, eff_ldb) = if let (Some(dr), Some(dc)) =
            (self.eq_row_scale.as_ref(), self.eq_col_scale.as_ref())
        {
            if self.eq_rhs_work.is_none() || self.eq_rhs_cap < y_len {
                self.eq_rhs_work = Some(client.empty(y_len.max(1) * size_of::<F>()));
                self.eq_rhs_cap = y_len;
            }
            let rhs_buf = self.eq_rhs_work.as_ref().unwrap().clone();
            let rhs_factors = if is_trans { dc } else { dr };
            scale_raw_mat_rows(client, rhs_factors, b_handle, ldb, &rhs_buf, n, n, nrhs);
            (rhs_buf, n)
        } else {
            (b_handle.clone(), ldb)
        };
        {
            let (cc, cd) = launch_config_1d(y_len);
            unsafe {
                permute_rhs_mat_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(eff_b_handle, (eff_ldb * nrhs).max(1)),
                    ArrayArg::from_raw_parts(rhs_perm.clone(), n),
                    ArrayArg::from_raw_parts(self.y_work.clone(), y_len),
                    n as u32,
                    eff_ldb as u32,
                    nrhs as u32,
                );
            }
        }

        let l_buf = RawBuf::new(&self.l_values, l_len);
        let y_buf = RawBuf::new(&self.y_work, y_len.max(1));

        // 2. Forward sweep (bottom-up over elimination tree levels).
        for lvl in &self.levels {
            if lvl.num_small_snodes > 0 {
                let (cc, cd) = launch_config_1d(lvl.num_small_snodes * nrhs);
                unsafe {
                    batched_lu_fwd_diag_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.pivots.clone(), n),
                        y_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        ArrayArg::from_raw_parts(lvl.small_snodes.clone(), lvl.num_small_snodes),
                        lvl.num_small_snodes as u32,
                        n as u32,
                        nrhs as u32,
                        is_trans,
                    );
                }
            }
            for &s in &lvl.large_snodes {
                let m = &sym.snodes[s];
                let c0 = m.col_start;
                let k_s = m.ncols;
                let m_s = m.nrows;
                let l_off = m.val_offset;
                if !is_trans {
                    let (cc, cd) = launch_config_1d(nrhs);
                    unsafe {
                        laswp_submatrix_kernel::launch_unchecked::<F, R>(
                            client,
                            cc,
                            cd,
                            y_buf.as_arg(),
                            ArrayArg::from_raw_parts(self.pivots.clone(), n),
                            c0 as u32,
                            n as u32,
                            c0 as u32,
                            0u32,
                            nrhs as u32,
                            0u32,
                            k_s as u32,
                            false,
                        );
                    }
                    if nrhs == 1 {
                        trsv_submatrix::<R, F>(
                            client,
                            Uplo::Lower,
                            Transpose::NoTrans,
                            Diag::Unit,
                            k_s,
                            l_buf,
                            l_off,
                            m_s,
                            y_buf,
                            c0,
                        );
                    } else {
                        trsm_submatrix(
                            client,
                            Side::Left,
                            Uplo::Lower,
                            Transpose::NoTrans,
                            Diag::Unit,
                            k_s,
                            nrhs,
                            F::new(1.0),
                            l_buf,
                            l_off,
                            m_s,
                            y_buf,
                            c0,
                            n,
                        );
                    }
                } else if nrhs == 1 {
                    trsv_submatrix::<R, F>(
                        client,
                        Uplo::Upper,
                        Transpose::Trans,
                        Diag::NonUnit,
                        k_s,
                        l_buf,
                        l_off,
                        m_s,
                        y_buf,
                        c0,
                    );
                } else {
                    trsm_submatrix(
                        client,
                        Side::Left,
                        Uplo::Upper,
                        Transpose::Trans,
                        Diag::NonUnit,
                        k_s,
                        nrhs,
                        F::new(1.0),
                        l_buf,
                        l_off,
                        m_s,
                        y_buf,
                        c0,
                        n,
                    );
                }
            }
            if lvl.num_off_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_off_snodes * nrhs, 1);
                unsafe {
                    batched_lu_fwd_off_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        l_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.u_values.clone(), u_len),
                        y_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        ArrayArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        ArrayArg::from_raw_parts(self.fwd_offsets_dev.clone(), num_snodes),
                        ArrayArg::from_raw_parts(lvl.off_snodes.clone(), lvl.num_off_snodes),
                        lvl.num_off_snodes as u32,
                        n as u32,
                        max_fwd as u32,
                        nrhs as u32,
                        is_trans,
                    );
                }
            }
            if lvl.fwd_gather.num_targets > 0 {
                let (cc, cd) = launch_config_1d(lvl.fwd_gather.num_targets * nrhs);
                unsafe {
                    lu_fwd_gather_subtract_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        ArrayArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        ArrayArg::from_raw_parts(
                            lvl.fwd_gather.target_rows.clone(),
                            lvl.fwd_gather.num_targets,
                        ),
                        ArrayArg::from_raw_parts(
                            lvl.fwd_gather.row_ptr.clone(),
                            lvl.fwd_gather.num_targets + 1,
                        ),
                        ArrayArg::from_raw_parts(
                            lvl.fwd_gather.src_indices.clone(),
                            lvl.fwd_gather.total_srcs.max(1),
                        ),
                        y_buf.as_arg(),
                        lvl.fwd_gather.num_targets as u32,
                        n as u32,
                        max_fwd as u32,
                        nrhs as u32,
                    );
                }
            }
        }

        // 3. Backward sweep (top-down over elimination tree levels).
        for lvl in self.levels.iter().rev() {
            if lvl.num_off_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_off_snodes * nrhs, 1);
                unsafe {
                    batched_lu_bwd_off_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        l_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.u_values.clone(), u_len),
                        ArrayArg::from_raw_parts(
                            self.snode_rows_dev.clone(),
                            sym.snode_rows_flat.len().max(1),
                        ),
                        y_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        ArrayArg::from_raw_parts(lvl.off_snodes.clone(), lvl.num_off_snodes),
                        lvl.num_off_snodes as u32,
                        n as u32,
                        nrhs as u32,
                        is_trans,
                    );
                }
            }
            if lvl.num_small_snodes > 0 {
                let (cc, cd) = launch_config_1d(lvl.num_small_snodes * nrhs);
                unsafe {
                    batched_lu_bwd_diag_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.pivots.clone(), n),
                        y_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        ArrayArg::from_raw_parts(lvl.small_snodes.clone(), lvl.num_small_snodes),
                        lvl.num_small_snodes as u32,
                        n as u32,
                        nrhs as u32,
                        is_trans,
                    );
                }
            }
            for &s in &lvl.large_snodes {
                let m = &sym.snodes[s];
                let c0 = m.col_start;
                let k_s = m.ncols;
                let m_s = m.nrows;
                let l_off = m.val_offset;
                if !is_trans {
                    if nrhs == 1 {
                        trsv_submatrix::<R, F>(
                            client,
                            Uplo::Upper,
                            Transpose::NoTrans,
                            Diag::NonUnit,
                            k_s,
                            l_buf,
                            l_off,
                            m_s,
                            y_buf,
                            c0,
                        );
                    } else {
                        trsm_submatrix(
                            client,
                            Side::Left,
                            Uplo::Upper,
                            Transpose::NoTrans,
                            Diag::NonUnit,
                            k_s,
                            nrhs,
                            F::new(1.0),
                            l_buf,
                            l_off,
                            m_s,
                            y_buf,
                            c0,
                            n,
                        );
                    }
                } else {
                    if nrhs == 1 {
                        trsv_submatrix::<R, F>(
                            client,
                            Uplo::Lower,
                            Transpose::Trans,
                            Diag::Unit,
                            k_s,
                            l_buf,
                            l_off,
                            m_s,
                            y_buf,
                            c0,
                        );
                    } else {
                        trsm_submatrix(
                            client,
                            Side::Left,
                            Uplo::Lower,
                            Transpose::Trans,
                            Diag::Unit,
                            k_s,
                            nrhs,
                            F::new(1.0),
                            l_buf,
                            l_off,
                            m_s,
                            y_buf,
                            c0,
                            n,
                        );
                    }
                    let (cc, cd) = launch_config_1d(nrhs);
                    unsafe {
                        laswp_submatrix_kernel::launch_unchecked::<F, R>(
                            client,
                            cc,
                            cd,
                            y_buf.as_arg(),
                            ArrayArg::from_raw_parts(self.pivots.clone(), n),
                            c0 as u32,
                            n as u32,
                            c0 as u32,
                            0u32,
                            nrhs as u32,
                            0u32,
                            k_s as u32,
                            true,
                        );
                    }
                }
            }
        }

        // 4. Unpermute solution into X and optionally unscale by D_c (or D_r for Trans).
        {
            let (cc, cd) = launch_config_1d(y_len);
            unsafe {
                unpermute_sol_mat_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(self.y_work.clone(), y_len),
                    ArrayArg::from_raw_parts(sol_perm.clone(), n),
                    ArrayArg::from_raw_parts(x_handle.clone(), (ldx * nrhs).max(1)),
                    n as u32,
                    ldx as u32,
                    nrhs as u32,
                );
            }
        }
        if let (Some(dr), Some(dc)) = (self.eq_row_scale.as_ref(), self.eq_col_scale.as_ref()) {
            let sol_factors = if is_trans { dr } else { dc };
            scale_raw_mat_rows(client, sol_factors, x_handle, ldx, x_handle, ldx, n, nrhs);
        }

        Ok(())
    }

    /// Solve `A * x = b` for a single right-hand side `b`, writing the solution into `x`.
    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.solve_op(client, Transpose::NoTrans, b, x)
    }

    /// Solve `op(A) * x = b` (`Transpose::NoTrans` or `Transpose::Trans`) for a single RHS.
    pub fn solve_op(
        &mut self,
        client: &ComputeClient<R>,
        trans: Transpose,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let n = self.symbolic.dim();
        if b.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLu::solve_op vector length",
                expected: n,
                actual: if b.len() != n { b.len() } else { x.len() },
            });
        }
        self.solve_raw_mat(client, trans, b.handle(), n, x.handle(), n, 1)
    }

    /// Solve `A * X = B` for multiple column-major right-hand sides `B`, writing into `X`.
    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.solve_mat_op(client, Transpose::NoTrans, b, x)
    }

    /// Solve `op(A) * X = B` (`Transpose::NoTrans` or `Transpose::Trans`) for multiple RHS.
    pub fn solve_mat_op(
        &mut self,
        client: &ComputeClient<R>,
        trans: Transpose,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        let n = self.symbolic.dim();
        if b.nrows() != n || x.nrows() != n || b.ncols() != x.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLu::solve_mat_op matrix dimensions",
                expected: n,
                actual: if b.nrows() != n {
                    b.nrows()
                } else if x.nrows() != n {
                    x.nrows()
                } else {
                    x.ncols()
                },
            });
        }
        self.solve_raw_mat(
            client,
            trans,
            b.handle(),
            b.ld(),
            x.handle(),
            x.ld(),
            b.ncols(),
        )
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DirectSolver<R, F> for SparseLu<R, F> {
    fn dim(&self) -> usize {
        self.dim()
    }

    fn is_factorized(&self) -> bool {
        self.is_factorized()
    }

    fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        SparseLu::solve(self, client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        SparseLu::solve_mat(self, client, b, x)
    }
}
