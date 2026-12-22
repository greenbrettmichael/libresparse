//! GPU multifrontal supernodal sparse direct Householder QR solver (`SparseQr`).
//!
//! Computes a sparse multifrontal Householder QR factorization $A P_c = Q R$ for general
//! rectangular ($m \ge n$) or square sparse matrices $A \in \mathbb{R}^{m \times n}$ directly on
//! the GPU without forming the normal equations $A^T A$:
//! - **Fill-reducing column ordering**: supports [`Ordering::Colamd`] (default, Davis–Gilbert–
//!   Larimore–Ng COLAMD without forming $A^T A$), [`Ordering::Amd`], [`Ordering::NestedDissection`],
//!   [`Ordering::Natural`], and [`Ordering::Custom`].
//! - **Conflict-free multifrontal assembly**: every child contribution block writes to a disjoint
//!   row slice of its parent frontal matrix, so an entire elimination-tree level assembles in **one
//!   parallel GPU launch** with zero atomics.
//! - **Hybrid batched SMEM + Tier-2 BLAS-3 execution**:
//!   - Small frontal matrices (`h <= 32 && w <= 32`) are factored in parallel batched shared-memory
//!     kernels (1 CTA per front).
//!   - Large frontal matrices dispatch to Tier-2 blocked compact-WY [`geqrf`](crate::qr::geqrf)
//!     and [`ormqr_submatrix`](crate::qr::ormqr_submatrix).
//! - **Full thin-QR operations**:
//!   - [`SparseQr::solve_ls`] & [`SparseQr::solve_ls_mat`]: overdetermined / square linear least
//!     squares $\min_X \|A X - B\|_F$.
//!   - [`SparseQr::apply_qt`] & [`SparseQr::apply_qt_mat`]: thin orthogonal projection $Q_1^T B$.
//!   - [`SparseQr::apply_q`] & [`SparseQr::apply_q_mat`]: thin orthogonal application $Q_1 Y$.
//!   - [`SparseQr::solve_r`] & [`SparseQr::solve_r_mat`]: upper-triangular back-substitution
//!     $R P_c^T X = C$.
//! - Implements [`DirectSolver`] for square ($m = n$) nonsingular sparse systems.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::ordering::{Ordering, amd_order, colamd_order, nested_dissection_order};
use crate::qr::{geqrf, ormqr_submatrix};
use crate::symbolic::{
    SupernodeConfig, SymbolicCholesky, invert_permutation, validate_permutation,
    validate_rect_csr_pattern,
};
use crate::traits::DirectSolver;
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d};

const QR_SMALL_FRONT_DIM: usize = 32;
const QR_SMALL_SMEM_STRIDE: usize = QR_SMALL_FRONT_DIM + 1;
const QR_BATCHED_ORMQR_MAX_DIM: usize = 64;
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

/// Build a bounded symmetric column adjacency graph of $A^T A$ for `Ordering::Amd` /
/// `Ordering::NestedDissection` on rectangular matrices (skipping very dense rows to keep
/// construction fast).
fn build_ata_adjacency(
    nrows: usize,
    ncols: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
) -> Vec<Vec<usize>> {
    let dense_row_thresh = ((10.0 * (ncols as f64).sqrt()) as usize).max(32);
    let mut adj = vec![Vec::<usize>::new(); ncols];
    let mut mark = vec![0usize; ncols];
    let mut stamp = 0usize;
    let mut cols = Vec::new();
    for r in 0..nrows {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        if end - start <= 1 {
            continue;
        }
        stamp += 1;
        cols.clear();
        for &c_i32 in &col_ind[start..end] {
            let c = c_i32 as usize;
            if c < ncols && mark[c] != stamp {
                mark[c] = stamp;
                cols.push(c);
            }
        }
        if cols.len() <= 1 || cols.len() > dense_row_thresh {
            continue;
        }
        for i in 0..cols.len() {
            let u = cols[i];
            for &v in &cols[i + 1..] {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    adj
}

// ============================================================================
// Symbolic Analysis (`SymbolicQr`)
// ============================================================================

#[derive(Debug, Clone)]
pub(crate) struct QrFrontMeta {
    pub col_start: usize,
    pub ncols: usize,         // k_s
    pub front_width: usize,   // w_s = k_s + m_off
    pub front_height: usize,  // h_s = r_orig + sum(r_cb(children))
    pub num_reflectors: usize, // p_s = min(h_s, w_s)
    pub r_orig: usize,
    pub r_cb: usize,          // contribution rows passed to parent
    pub front_offset: usize,  // offset in flat front_values (h_s * w_s)
    pub tau_offset: usize,    // offset in flat tau_values (p_s)
    pub rhs_row_offset: usize, // offset in sum_s h_s
    pub row_offset: usize,    // offset in snode_cols_flat (length w_s)
    pub rel_map_offset: usize, // offset in child_rel_maps_flat (length m_off)
    pub parent: usize,        // usize::MAX if root
    pub child_row_start: usize, // row start inside parent front
}

/// Complete CPU symbolic factorization plan for multifrontal supernodal [`SparseQr`].
#[derive(Debug, Clone)]
pub struct SymbolicQr {
    pub(crate) nrows: usize,
    pub(crate) ncols: usize,
    pub(crate) nnz_a: usize,
    pub(crate) col_perm: Vec<usize>,
    pub(crate) inv_col_perm: Vec<usize>,
    pub(crate) fronts: Vec<QrFrontMeta>,
    pub(crate) snode_cols_flat: Vec<u32>,
    pub(crate) child_rel_maps_flat: Vec<u32>,
    pub(crate) level_snodes: Vec<Vec<usize>>,
    pub(crate) orig_rows_per_front: Vec<Vec<u32>>,
    pub(crate) a_to_front_src: Vec<u32>,
    pub(crate) a_to_front_dst: Vec<u32>,
    pub(crate) total_front_elems: usize,
    pub(crate) total_tau_elems: usize,
    pub(crate) total_rhs_rows: usize,
    pub(crate) max_front_height: usize,
    pub(crate) max_front_width: usize,
    pub(crate) nnz_r: usize,
}

impl SymbolicQr {
    /// Run symbolic QR analysis on a rectangular (`nrows >= ncols`) 0-based CSR sparsity pattern.
    pub fn analyze(
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        Self::analyze_with_config(
            nrows,
            ncols,
            row_ptr,
            col_ind,
            ordering,
            SupernodeConfig::default(),
        )
    }

    /// Run symbolic QR analysis with custom [`SupernodeConfig`] amalgamation parameters.
    pub fn analyze_with_config(
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        if nrows < ncols {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "SparseQr requires nrows >= ncols, got {}x{}",
                nrows, ncols
            )));
        }
        validate_rect_csr_pattern(nrows, ncols, row_ptr, col_ind)?;
        let nnz_a = row_ptr[nrows] as usize;
        if ncols == 0 {
            return Ok(Self {
                nrows,
                ncols: 0,
                nnz_a,
                col_perm: Vec::new(),
                inv_col_perm: Vec::new(),
                fronts: Vec::new(),
                snode_cols_flat: Vec::new(),
                child_rel_maps_flat: Vec::new(),
                level_snodes: Vec::new(),
                orig_rows_per_front: Vec::new(),
                a_to_front_src: Vec::new(),
                a_to_front_dst: Vec::new(),
                total_front_elems: 0,
                total_tau_elems: 0,
                total_rhs_rows: 0,
                max_front_height: 0,
                max_front_width: 0,
                nnz_r: 0,
            });
        }

        // 1. Compute fill-reducing column permutation.
        let perm_initial = match ordering {
            Ordering::Natural => (0..ncols).collect(),
            Ordering::Colamd => colamd_order(nrows, ncols, row_ptr, col_ind),
            Ordering::Amd => {
                let adj = build_ata_adjacency(nrows, ncols, row_ptr, col_ind);
                amd_order(ncols, &adj)
            }
            Ordering::NestedDissection => {
                let adj = build_ata_adjacency(nrows, ncols, row_ptr, col_ind);
                nested_dissection_order(ncols, &adj)
            }
            Ordering::Rcm => {
                let adj = build_ata_adjacency(nrows, ncols, row_ptr, col_ind);
                crate::ordering::rcm_order(ncols, &adj)
            }
            Ordering::Custom(p) => {
                validate_permutation(ncols, &p)?;
                p
            }
        };
        let inv_init = invert_permutation(&perm_initial);

        // 2. Build the O(nnz(A)) row-star graph G_star whose filled graph is identical to A^T A
        //    under `perm_initial` (and any post-ordering of its elimination tree).
        let mut star_adj = vec![Vec::<usize>::new(); ncols];
        let mut mark = vec![0usize; ncols];
        let mut stamp = 0usize;
        let mut row_cols = Vec::new();
        for r in 0..nrows {
            let start = row_ptr[r] as usize;
            let end = row_ptr[r + 1] as usize;
            if end <= start {
                continue;
            }
            stamp += 1;
            row_cols.clear();
            let mut min_pos = usize::MAX;
            let mut c_min = 0usize;
            for &c_i32 in &col_ind[start..end] {
                let c = c_i32 as usize;
                if mark[c] != stamp {
                    mark[c] = stamp;
                    row_cols.push(c);
                    let pos = inv_init[c];
                    if pos < min_pos {
                        min_pos = pos;
                        c_min = c;
                    }
                }
            }
            for &c in &row_cols {
                if c != c_min {
                    star_adj[c_min].push(c);
                    star_adj[c].push(c_min);
                }
            }
        }
        let mut star_rp = Vec::with_capacity(ncols + 1);
        let mut star_ci = Vec::new();
        star_rp.push(0i32);
        for (u, nbrs) in star_adj.iter_mut().enumerate() {
            nbrs.push(u);
            nbrs.sort_unstable();
            nbrs.dedup();
            for &v in nbrs.iter() {
                star_ci.push(v as i32);
            }
            star_rp.push(star_ci.len() as i32);
        }

        // 3. Reuse SymbolicCholesky on G_star to get the exact post-ordered column etree,
        //    supernodes of R, off-diagonal column structures, child rel_maps, and level schedule.
        let sym = SymbolicCholesky::analyze_with_config(
            ncols,
            &star_rp,
            &star_ci,
            Ordering::Custom(perm_initial),
            config,
        )?;

        let col_perm = sym.perm.clone();
        let inv_col_perm = sym.inv_perm.clone();
        let num_snodes = sym.snodes.len();

        let mut col_to_snode = vec![0usize; ncols];
        for (s, m) in sym.snodes.iter().enumerate() {
            col_to_snode[m.col_start..m.col_start + m.ncols].fill(s);
        }

        // 4. Identify supernode tree parents and children.
        let mut snode_parent = vec![usize::MAX; num_snodes];
        let mut snode_children = vec![Vec::<usize>::new(); num_snodes];
        for (s, m) in sym.snodes.iter().enumerate() {
            let m_off = m.nrows - m.ncols;
            if m_off > 0 {
                let first_off_col = sym.snode_rows_flat[m.row_offset + m.ncols] as usize;
                let p = col_to_snode[first_off_col];
                snode_parent[s] = p;
                snode_children[p].push(s);
            }
        }

        // 5. Assign each non-empty original row of A to the supernode owning its smallest ordered
        //    column.
        let mut orig_rows_per_front = vec![Vec::<u32>::new(); num_snodes];
        for r in 0..nrows {
            let start = row_ptr[r] as usize;
            let end = row_ptr[r + 1] as usize;
            if end <= start {
                continue;
            }
            let mut min_col = usize::MAX;
            for &c_i32 in &col_ind[start..end] {
                let oc = inv_col_perm[c_i32 as usize];
                if oc < min_col {
                    min_col = oc;
                }
            }
            let s = col_to_snode[min_col];
            orig_rows_per_front[s].push(r as u32);
        }

        // 6. Compute exact frontal dimensions & static device offsets bottom-up (post-order:
        //    every child index c < parent index s).
        let mut fronts = Vec::with_capacity(num_snodes);
        let mut child_row_starts = vec![0usize; num_snodes];
        let mut r_cb_vec = vec![0usize; num_snodes];
        let mut total_front_elems = 0usize;
        let mut total_tau_elems = 0usize;
        let mut total_rhs_rows = 0usize;
        let mut max_front_height = 0usize;
        let mut max_front_width = 0usize;

        for s in 0..num_snodes {
            let m = &sym.snodes[s];
            let k_s = m.ncols;
            let w_s = m.nrows;
            let m_off = w_s - k_s;
            let r_orig = orig_rows_per_front[s].len();
            let mut h_s = r_orig;
            for &c in &snode_children[s] {
                child_row_starts[c] = h_s;
                h_s += r_cb_vec[c];
            }
            let p_s = h_s.min(w_s);
            let r_cb = if m_off == 0 {
                0
            } else {
                p_s.saturating_sub(k_s)
            };
            r_cb_vec[s] = r_cb;

            let front_offset = total_front_elems;
            total_front_elems += h_s * w_s;
            let tau_offset = total_tau_elems;
            total_tau_elems += p_s;
            let rhs_row_offset = total_rhs_rows;
            total_rhs_rows += h_s;

            max_front_height = max_front_height.max(h_s);
            max_front_width = max_front_width.max(w_s);

            fronts.push(QrFrontMeta {
                col_start: m.col_start,
                ncols: k_s,
                front_width: w_s,
                front_height: h_s,
                num_reflectors: p_s,
                r_orig,
                r_cb,
                front_offset,
                tau_offset,
                rhs_row_offset,
                row_offset: m.row_offset,
                rel_map_offset: m.rel_map_offset,
                parent: snode_parent[s],
                child_row_start: 0, // filled below once parent is visited
            });
        }
        for s in 0..num_snodes {
            fronts[s].child_row_start = child_row_starts[s];
        }

        // 7. Build deterministic scatter map from original CSR entries of A into front_values.
        let mut a_to_front_src = Vec::with_capacity(nnz_a);
        let mut a_to_front_dst = Vec::with_capacity(nnz_a);
        for (s, orig_rows) in orig_rows_per_front.iter().enumerate() {
            let f = &fronts[s];
            let cols = &sym.snode_cols_slice(s);
            for (local_r, &orig_r_u32) in orig_rows.iter().enumerate() {
                let orig_r = orig_r_u32 as usize;
                let start = row_ptr[orig_r] as usize;
                let end = row_ptr[orig_r + 1] as usize;
                for k in start..end {
                    let oc = inv_col_perm[col_ind[k] as usize] as u32;
                    let local_c = cols
                        .binary_search(&oc)
                        .expect("QR supernode invariant: column must be in front column set");
                    let dst = f.front_offset + local_r + local_c * f.front_height;
                    a_to_front_src.push(k as u32);
                    a_to_front_dst.push(dst as u32);
                }
            }
        }

        Ok(Self {
            nrows,
            ncols,
            nnz_a,
            col_perm,
            inv_col_perm,
            fronts,
            snode_cols_flat: sym.snode_rows_flat,
            child_rel_maps_flat: sym.child_rel_maps_flat,
            level_snodes: sym.level_snodes,
            orig_rows_per_front,
            a_to_front_src,
            a_to_front_dst,
            total_front_elems,
            total_tau_elems,
            total_rhs_rows,
            max_front_height,
            max_front_width,
            nnz_r: sym.nnz_l_true,
        })
    }

    /// Number of rows `m` of $A$.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `n` of $A$.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of nonzeros in the analyzed CSR pattern.
    #[inline]
    pub fn nnz_a(&self) -> usize {
        self.nnz_a
    }

    /// Number of structural nonzeros in the upper-triangular factor $R$.
    #[inline]
    pub fn nnz_r(&self) -> usize {
        self.nnz_r
    }

    /// Number of amalgamated supernodes.
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.fronts.len()
    }

    /// Column permutation `col_perm` (`ordered col j` maps to `original col col_perm[j]`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Inverse column permutation (`original col c` maps to `ordered col inv_col_perm[c]`).
    #[inline]
    pub fn inv_col_perm(&self) -> &[usize] {
        &self.inv_col_perm
    }

    /// Largest frontal matrix height across the elimination tree.
    #[inline]
    pub fn max_front_height(&self) -> usize {
        self.max_front_height
    }

    /// Largest frontal matrix width across the elimination tree.
    #[inline]
    pub fn max_front_width(&self) -> usize {
        self.max_front_width
    }
}

trait SymColsHelper {
    fn snode_cols_slice(&self, s: usize) -> &[u32];
}

impl SymColsHelper for SymbolicCholesky {
    #[inline]
    fn snode_cols_slice(&self, s: usize) -> &[u32] {
        let m = &self.snodes[s];
        &self.snode_rows_flat[m.row_offset..m.row_offset + m.nrows]
    }
}

// ============================================================================
// GPU Kernels
// ============================================================================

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
fn zero_i32_scalar_kernel(buf: &mut Array<i32>) {
    if ABSOLUTE_POS == 0 {
        buf[0] = 0i32;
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
fn copy_range_kernel<F: Float>(
    src: &Array<F>,
    src_off: u32,
    dst: &mut Array<F>,
    dst_off: u32,
    len: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = len as usize;
    let s0 = src_off as usize;
    let d0 = dst_off as usize;
    while i < limit {
        dst[d0 + i] = src[s0 + i];
        i += stride;
    }
}

/// Assemble all upper-trapezoidal child contribution blocks `C_c` (`r_cb x m_off_c`) into their
/// parents' disjoint row slices in one conflict-free parallel GPU launch.
///
/// `front_meta` stride = 12:
/// `[col_start, k_s, w_s, h_s, p_s, r_orig, r_cb, front_off, tau_off, rhs_off, row_off, rel_off]`.
/// `child_pairs` stride = 3: `[child_s, parent_s, child_row_start]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qr_assemble_children_kernel<F: Float>(
    front_values: &mut Array<F>,
    front_meta: &Array<u32>,
    rel_maps: &Array<u32>,
    child_pairs: &Array<u32>,
    num_children: u32,
) {
    let pidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if pidx >= num_children as usize {
        terminate!();
    }
    let child = child_pairs[pidx * 3] as usize;
    let parent = child_pairs[pidx * 3 + 1] as usize;
    let dst_row_start = child_pairs[pidx * 3 + 2] as usize;

    let c_k = front_meta[child * 12 + 1] as usize;
    let c_w = front_meta[child * 12 + 2] as usize;
    let c_h = front_meta[child * 12 + 3] as usize;
    let c_r_cb = front_meta[child * 12 + 6] as usize;
    let c_off = front_meta[child * 12 + 7] as usize;
    let c_rel = front_meta[child * 12 + 11] as usize;
    let c_m_off = c_w - c_k;

    let p_h = front_meta[parent * 12 + 3] as usize;
    let p_off = front_meta[parent * 12 + 7] as usize;

    let total = c_r_cb * c_m_off;
    let mut idx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while idx < total {
        let r = idx % c_r_cb;
        let q = idx / c_r_cb;
        if r <= q {
            let val = front_values[c_off + (c_k + r) + (c_k + q) * c_h];
            let p_col = rel_maps[c_rel + q] as usize;
            front_values[p_off + (dst_row_start + r) + p_col * p_h] = val;
        }
        idx += stride;
    }
}

/// Batched SMEM Householder QR factorization for all small fronts (`h_s <= 32 && w_s <= 32`) at
/// one elimination-tree level (1 CTA of `32` threads per front).
#[cube(launch_unchecked)]
fn batched_qr_small_fronts_kernel<F: Float>(
    front_values: &mut Array<F>,
    tau_values: &mut Array<F>,
    front_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_fronts: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tid = UNIT_POS_X as usize;
    let valid = idx < num_fronts as usize;

    let mut w_s = 0usize;
    let mut h_s = 0usize;
    let mut p_s = 0usize;
    let mut f_off = 0usize;
    let mut t_off = 0usize;
    if valid {
        let s = snode_ids[idx] as usize;
        w_s = front_meta[s * 12 + 2] as usize;
        h_s = front_meta[s * 12 + 3] as usize;
        p_s = front_meta[s * 12 + 4] as usize;
        f_off = front_meta[s * 12 + 7] as usize;
        t_off = front_meta[s * 12 + 8] as usize;
    }

    let mut s_a = SharedMemory::<F>::new(comptime!(QR_SMALL_FRONT_DIM * QR_SMALL_SMEM_STRIDE));
    let mut s_tau = SharedMemory::<F>::new(1usize);
    let mut s_scale = SharedMemory::<F>::new(1usize);

    if valid && tid < h_s {
        let mut c = 0usize;
        while c < w_s {
            s_a[c * QR_SMALL_SMEM_STRIDE + tid] = front_values[f_off + tid + c * h_s];
            c += 1;
        }
    }
    sync_cube();

    let mut j = 0usize;
    while j < p_s {
        if tid == 0 {
            if valid {
                let alpha = s_a[j * QR_SMALL_SMEM_STRIDE + j];
                let mut sigma = F::new(0.0);
                let mut i = j + 1;
                while i < h_s {
                    let v = s_a[j * QR_SMALL_SMEM_STRIDE + i];
                    sigma += v * v;
                    i += 1;
                }
                if sigma == F::new(0.0) {
                    s_tau[0] = F::new(0.0);
                    s_scale[0] = F::new(0.0);
                    tau_values[t_off + j] = F::new(0.0);
                } else {
                    let norm = F::sqrt(alpha * alpha + sigma);
                    let beta = if alpha >= F::new(0.0) { -norm } else { norm };
                    let tau_j = (beta - alpha) / beta;
                    let scale = F::new(1.0) / (alpha - beta);
                    s_a[j * QR_SMALL_SMEM_STRIDE + j] = beta;
                    s_tau[0] = tau_j;
                    s_scale[0] = scale;
                    tau_values[t_off + j] = tau_j;
                }
            } else {
                s_tau[0] = F::new(0.0);
                s_scale[0] = F::new(0.0);
            }
        }
        sync_cube();

        let tau_j = s_tau[0];
        let scale = s_scale[0];

        if valid && tau_j != F::new(0.0) && tid > j && tid < h_s {
            s_a[j * QR_SMALL_SMEM_STRIDE + tid] *= scale;
        }
        sync_cube();

        // Update trailing columns c = tid (j < c < w_s) in parallel.
        if valid && tau_j != F::new(0.0) && tid > j && tid < w_s {
            let mut dot = s_a[tid * QR_SMALL_SMEM_STRIDE + j];
            let mut i = j + 1;
            while i < h_s {
                dot += s_a[j * QR_SMALL_SMEM_STRIDE + i] * s_a[tid * QR_SMALL_SMEM_STRIDE + i];
                i += 1;
            }
            let w = tau_j * dot;
            s_a[tid * QR_SMALL_SMEM_STRIDE + j] -= w;
            let mut i = j + 1;
            while i < h_s {
                let vj = s_a[j * QR_SMALL_SMEM_STRIDE + i];
                s_a[tid * QR_SMALL_SMEM_STRIDE + i] -= w * vj;
                i += 1;
            }
        }
        sync_cube();
        j += 1;
    }

    if valid && tid < h_s {
        let mut c = 0usize;
        while c < w_s {
            front_values[f_off + tid + c * h_s] = s_a[c * QR_SMALL_SMEM_STRIDE + tid];
            c += 1;
        }
    }
}

/// Gather original RHS rows for all fronts at a level into `rhs_front`.
/// `orig_gather` stride = 3: `[orig_row, snode_id, local_row]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qr_gather_orig_rhs_kernel<F: Float>(
    b: &Array<F>,
    rhs_front: &mut Array<F>,
    front_meta: &Array<u32>,
    orig_gather: &Array<u32>,
    num_entries_u32: u32,
    ldb_u32: u32,
    nrhs_u32: u32,
) {
    let num_entries = num_entries_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let ldb = ldb_u32 as usize;
    let total = num_entries * nrhs;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let e = idx % num_entries;
        let col = idx / num_entries;
        let orig_r = orig_gather[e * 3] as usize;
        let s = orig_gather[e * 3 + 1] as usize;
        let lr = orig_gather[e * 3 + 2] as usize;
        let h_s = front_meta[s * 12 + 3] as usize;
        let rhs_off = front_meta[s * 12 + 9] as usize;
        let front_pos = rhs_off * nrhs + lr + col * h_s;
        rhs_front[front_pos] = b[orig_r + col * ldb];
        idx += stride;
    }
}

/// Scatter original rows from `rhs_front` back into output `x` (`m x nrhs`) for `apply_q`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qr_scatter_orig_sol_kernel<F: Float>(
    rhs_front: &Array<F>,
    x: &mut Array<F>,
    front_meta: &Array<u32>,
    orig_gather: &Array<u32>,
    num_entries_u32: u32,
    ldx_u32: u32,
    nrhs_u32: u32,
) {
    let num_entries = num_entries_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let ldx = ldx_u32 as usize;
    let total = num_entries * nrhs;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let e = idx % num_entries;
        let col = idx / num_entries;
        let orig_r = orig_gather[e * 3] as usize;
        let s = orig_gather[e * 3 + 1] as usize;
        let lr = orig_gather[e * 3 + 2] as usize;
        let h_s = front_meta[s * 12 + 3] as usize;
        let rhs_off = front_meta[s * 12 + 9] as usize;
        x[orig_r + col * ldx] = rhs_front[rhs_off * nrhs + lr + col * h_s];
        idx += stride;
    }
}

/// Transfer child trailing RHS rows between child fronts and parent fronts:
/// - `to_parent = true` (`apply_qt`): copies `child[k_c..k_c+r_cb]` -> `parent[dst_row_start..]`.
/// - `to_parent = false` (`apply_q`): copies `parent[dst_row_start..]` -> `child[k_c..k_c+r_cb]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qr_transfer_child_rhs_kernel<F: Float>(
    rhs_front: &mut Array<F>,
    front_meta: &Array<u32>,
    child_pairs: &Array<u32>,
    num_children: u32,
    nrhs_u32: u32,
    #[comptime] to_parent: bool,
) {
    let pidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if pidx >= num_children as usize {
        terminate!();
    }
    let child = child_pairs[pidx * 3] as usize;
    let parent = child_pairs[pidx * 3 + 1] as usize;
    let dst_row_start = child_pairs[pidx * 3 + 2] as usize;

    let c_k = front_meta[child * 12 + 1] as usize;
    let c_h = front_meta[child * 12 + 3] as usize;
    let c_r_cb = front_meta[child * 12 + 6] as usize;
    let c_rhs_off = front_meta[child * 12 + 9] as usize;

    let p_h = front_meta[parent * 12 + 3] as usize;
    let p_rhs_off = front_meta[parent * 12 + 9] as usize;

    let nrhs = nrhs_u32 as usize;
    let total = c_r_cb * nrhs;
    let mut idx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while idx < total {
        let r = idx % c_r_cb;
        let col = idx / c_r_cb;
        let c_pos = c_rhs_off * nrhs + (c_k + r) + col * c_h;
        let p_pos = p_rhs_off * nrhs + (dst_row_start + r) + col * p_h;
        if comptime!(to_parent) {
            rhs_front[p_pos] = rhs_front[c_pos];
        } else {
            rhs_front[c_pos] = rhs_front[p_pos];
        }
        idx += stride;
    }
}

/// Apply $Q_s^T$ (`forward = true`) or $Q_s$ (`forward = false`) across all small/medium fronts
/// (`h_s <= 64`) at one level in parallel (1 thread per `(front, rhs_col)`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_qr_apply_q_kernel<F: Float>(
    front_values: &Array<F>,
    tau_values: &Array<F>,
    rhs_front: &mut Array<F>,
    front_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_fronts: u32,
    nrhs_u32: u32,
    #[comptime] forward: bool,
) {
    let idx = ABSOLUTE_POS;
    let nrhs = nrhs_u32 as usize;
    let total = (num_fronts as usize) * nrhs;
    if idx >= total {
        terminate!();
    }
    let f_idx = idx / nrhs;
    let col = idx % nrhs;
    let s = snode_ids[f_idx] as usize;
    let h_s = front_meta[s * 12 + 3] as usize;
    let p_s = front_meta[s * 12 + 4] as usize;
    let f_off = front_meta[s * 12 + 7] as usize;
    let t_off = front_meta[s * 12 + 8] as usize;
    let rhs_off = front_meta[s * 12 + 9] as usize;
    let c_col = rhs_off * nrhs + col * h_s;

    let mut step = 0usize;
    while step < p_s {
        let j = if comptime!(forward) {
            step
        } else {
            p_s - 1 - step
        };
        let tau_j = tau_values[t_off + j];
        if tau_j != F::new(0.0) {
            let mut dot = rhs_front[c_col + j];
            let mut i = j + 1;
            while i < h_s {
                dot += front_values[f_off + i + j * h_s] * rhs_front[c_col + i];
                i += 1;
            }
            let w = tau_j * dot;
            rhs_front[c_col + j] -= w;
            let mut i = j + 1;
            while i < h_s {
                rhs_front[c_col + i] -= w * front_values[f_off + i + j * h_s];
                i += 1;
            }
        }
        step += 1;
    }
}

/// Copy top `k_s` rows between `rhs_front` and global `c_vec` (`n x nrhs`):
/// - `to_global = true` (`apply_qt`): `c_vec[c0..c0+k_s] = rhs_front[0..k_s]` (zero-padded if `h_s < k_s`).
/// - `to_global = false` (`apply_q`): `rhs_front[0..min(k_s, h_s)] = c_vec[c0..c0+min(k_s, h_s)]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qr_copy_top_rows_kernel<F: Float>(
    rhs_front: &mut Array<F>,
    c_global: &mut Array<F>,
    front_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_fronts: u32,
    ldc_u32: u32,
    nrhs_u32: u32,
    #[comptime] to_global: bool,
) {
    let pidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if pidx >= num_fronts as usize {
        terminate!();
    }
    let s = snode_ids[pidx] as usize;
    let c0 = front_meta[s * 12] as usize;
    let k_s = front_meta[s * 12 + 1] as usize;
    let h_s = front_meta[s * 12 + 3] as usize;
    let rhs_off = front_meta[s * 12 + 9] as usize;
    let ldc = ldc_u32 as usize;
    let nrhs = nrhs_u32 as usize;

    let total = k_s * nrhs;
    let mut idx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while idx < total {
        let r = idx % k_s;
        let col = idx / k_s;
        if comptime!(to_global) {
            let val = if r < h_s {
                rhs_front[rhs_off * nrhs + r + col * h_s]
            } else {
                F::new(0.0)
            };
            c_global[c0 + r + col * ldc] = val;
        } else if r < h_s {
            rhs_front[rhs_off * nrhs + r + col * h_s] = c_global[c0 + r + col * ldc];
        }
        idx += stride;
    }
}

/// Backward off-diagonal update for `R`: `y[c0..c0+k_s, col] -= R_12 * y[cols[k_s..w_s], col]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qr_bwd_off_kernel<F: Float>(
    front_values: &Array<F>,
    snode_cols: &Array<u32>,
    y: &mut Array<F>,
    front_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
    n_u32: u32,
    nrhs_u32: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let nrhs = nrhs_u32 as usize;
    if bidx >= (num_snodes as usize) * nrhs {
        terminate!();
    }
    let s_idx = bidx / nrhs;
    let rhs = bidx % nrhs;
    let s = snode_ids[s_idx] as usize;
    let c0 = front_meta[s * 12] as usize;
    let k_s = front_meta[s * 12 + 1] as usize;
    let w_s = front_meta[s * 12 + 2] as usize;
    let h_s = front_meta[s * 12 + 3] as usize;
    let f_off = front_meta[s * 12 + 7] as usize;
    let row_off = front_meta[s * 12 + 10] as usize;
    let m_off = w_s - k_s;
    let y_col = rhs * (n_u32 as usize);

    let r_rows = if k_s < h_s { k_s } else { h_s };
    let mut i = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while i < r_rows {
        let mut sum = F::new(0.0);
        let mut q = 0usize;
        while q < m_off {
            let g_col = snode_cols[row_off + k_s + q] as usize;
            let r_iq = front_values[f_off + i + (k_s + q) * h_s];
            sum += r_iq * y[y_col + g_col];
            q += 1;
        }
        y[y_col + c0 + i] -= sum;
        i += stride;
    }
}

/// Backward diagonal solve for `R_11 * y_1 = y_1` across all supernodes at one level (1 thread
/// per `(supernode, rhs_col)`). Records 1-based global column in `status[0]` if any diagonal of
/// `R_11` is zero.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qr_bwd_diag_kernel<F: Float>(
    front_values: &Array<F>,
    y: &mut Array<F>,
    status: &mut Array<i32>,
    front_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    num_snodes: u32,
    n_u32: u32,
    nrhs_u32: u32,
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
    let c0 = front_meta[s * 12] as usize;
    let k_s = front_meta[s * 12 + 1] as usize;
    let h_s = front_meta[s * 12 + 3] as usize;
    let f_off = front_meta[s * 12 + 7] as usize;
    let y_base = c0 + rhs * (n_u32 as usize);

    let mut step = 0usize;
    while step < k_s {
        let i = k_s - 1 - step;
        if i >= h_s {
            status[0] = (c0 + i + 1) as i32;
            y[y_base + i] = F::new(0.0);
        } else {
            let mut sum = y[y_base + i];
            let mut j = i + 1;
            while j < k_s {
                sum -= front_values[f_off + i + j * h_s] * y[y_base + j];
                j += 1;
            }
            let diag = front_values[f_off + i + i * h_s];
            if diag == F::new(0.0) {
                status[0] = (c0 + i + 1) as i32;
                y[y_base + i] = F::new(0.0);
            } else {
                y[y_base + i] = sum / diag;
            }
        }
        step += 1;
    }
}

/// Copy `src` (`n x nrhs`, `ld = lds`) into contiguous `dst` (`n x nrhs`, `ld = n`).
#[cube(launch_unchecked)]
fn copy_mat_to_contig_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
    n_u32: u32,
    lds_u32: u32,
    nrhs_u32: u32,
) {
    let n = n_u32 as usize;
    let lds = lds_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let total = n * nrhs;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let i = idx % n;
        let col = idx / n;
        dst[i + col * n] = src[i + col * lds];
        idx += stride;
    }
}

/// Unpermute solution: `x[col_perm[i] + col * ldx] = y[i + col * n]`.
#[cube(launch_unchecked)]
fn unpermute_col_mat_kernel<F: Float>(
    y: &Array<F>,
    col_perm: &Array<u32>,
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
        let dst_row = col_perm[i] as usize;
        x[dst_row + col * ldx] = y[i + col * n];
        idx += stride;
    }
}

// ============================================================================
// Level Schedule & Solver Struct
// ============================================================================

struct QrLevelDev {
    child_pairs: Handle,
    num_children: usize,
    orig_gather: Handle,
    num_orig_entries: usize,
    small_factor_snodes: Handle,
    num_small_factor_snodes: usize,
    large_factor_snodes: Vec<usize>,
    batched_ormqr_snodes: Handle,
    num_batched_ormqr_snodes: usize,
    large_ormqr_snodes: Vec<usize>,
    all_snodes: Handle,
    num_all_snodes: usize,
    off_snodes: Handle,
    num_off_snodes: usize,
}

/// GPU multifrontal supernodal sparse direct Householder QR solver.
///
/// Factorizes general rectangular ($m \ge n$) or square sparse matrices $A P_c = Q R$ and solves
/// linear least-squares problems $\min_x \|A x - b\|_2$, orthogonal projections $Q_1^T b$ /
/// $Q_1 y$, and upper-triangular solves $R P_c^T x = c$ entirely on the GPU.
pub struct SparseQr<R: Runtime, F: Float> {
    symbolic: SymbolicQr,
    pattern_id: Option<u64>,
    factorized: bool,

    // Persistent factor & scratch buffers.
    front_values: Handle,
    tau_values: Handle,
    rhs_front: Handle,
    rhs_nrhs_cap: usize,
    y_work: Handle,
    y_nrhs_cap: usize,
    status_buf: Handle,

    // Static symbolic device tables.
    front_meta_dev: Handle,
    snode_cols_dev: Handle,
    rel_maps_dev: Handle,
    col_perm_dev: Handle,
    a_to_front_src_dev: Handle,
    a_to_front_dst_dev: Handle,
    levels: Vec<QrLevelDev>,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> SparseQr<R, F> {
    /// Run symbolic QR analysis on a host CSR sparsity pattern (`nrows >= ncols`) and allocate
    /// GPU workspaces.
    pub fn analyze(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        let symbolic = SymbolicQr::analyze(nrows, ncols, row_ptr, col_ind, ordering)?;
        Ok(Self::from_symbolic(client, symbolic))
    }

    /// Run symbolic QR analysis on a host CSR sparsity pattern with custom [`SupernodeConfig`].
    pub fn analyze_with_config(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        let symbolic =
            SymbolicQr::analyze_with_config(nrows, ncols, row_ptr, col_ind, ordering, config)?;
        Ok(Self::from_symbolic(client, symbolic))
    }

    /// Run symbolic QR analysis on a device [`CsrMatrix`] (`nrows >= ncols`).
    pub fn analyze_csr(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;
        let mut solver = Self::analyze(client, a.nrows(), a.ncols(), &row_ptr, &col_ind, ordering)?;
        solver.pattern_id = Some(a.pattern_id());
        Ok(solver)
    }

    /// Upload a precomputed [`SymbolicQr`] plan to GPU and allocate workspaces.
    pub fn from_symbolic(client: &ComputeClient<R>, symbolic: SymbolicQr) -> Self {
        let num_snodes = symbolic.fronts.len();
        let front_bytes = symbolic.total_front_elems.max(1) * size_of::<F>();
        let tau_bytes = symbolic.total_tau_elems.max(1) * size_of::<F>();
        let rhs_bytes = symbolic.total_rhs_rows.max(1) * size_of::<F>();
        let y_bytes = symbolic.ncols.max(1) * size_of::<F>();

        let front_values = client.empty(front_bytes);
        let tau_values = client.empty(tau_bytes);
        let rhs_front = client.empty(rhs_bytes);
        let y_work = client.empty(y_bytes);
        let status_buf = client.create_from_slice(i32::as_bytes(&[0i32]));

        let mut meta_host = Vec::with_capacity(num_snodes * 12);
        for f in &symbolic.fronts {
            meta_host.push(f.col_start as u32);
            meta_host.push(f.ncols as u32);
            meta_host.push(f.front_width as u32);
            meta_host.push(f.front_height as u32);
            meta_host.push(f.num_reflectors as u32);
            meta_host.push(f.r_orig as u32);
            meta_host.push(f.r_cb as u32);
            meta_host.push(f.front_offset as u32);
            meta_host.push(f.tau_offset as u32);
            meta_host.push(f.rhs_row_offset as u32);
            meta_host.push(f.row_offset as u32);
            meta_host.push(f.rel_map_offset as u32);
        }

        let col_perm_u32: Vec<u32> = symbolic.col_perm.iter().map(|&p| p as u32).collect();

        let front_meta_dev = upload_u32_slice(client, &meta_host);
        let snode_cols_dev = upload_u32_slice(client, &symbolic.snode_cols_flat);
        let rel_maps_dev = upload_u32_slice(client, &symbolic.child_rel_maps_flat);
        let col_perm_dev = upload_u32_slice(client, &col_perm_u32);
        let a_to_front_src_dev = upload_u32_slice(client, &symbolic.a_to_front_src);
        let a_to_front_dst_dev = upload_u32_slice(client, &symbolic.a_to_front_dst);

        // Precompute children list per parent for O(num_snodes) level construction.
        let mut children_of = vec![Vec::<usize>::new(); num_snodes];
        for (s, f) in symbolic.fronts.iter().enumerate() {
            if f.parent != usize::MAX && f.r_cb > 0 {
                children_of[f.parent].push(s);
            }
        }

        let mut levels = Vec::with_capacity(symbolic.level_snodes.len());
        for lvl_snodes in &symbolic.level_snodes {
            let mut child_pairs_host = Vec::<u32>::new();
            let mut orig_gather_host = Vec::<u32>::new();
            let mut small_factor_host = Vec::<u32>::new();
            let mut large_factor_snodes = Vec::<usize>::new();
            let mut batched_ormqr_host = Vec::<u32>::new();
            let mut large_ormqr_snodes = Vec::<usize>::new();
            let mut all_snodes_host = Vec::<u32>::with_capacity(lvl_snodes.len());
            let mut off_snodes_host = Vec::<u32>::new();

            for &s in lvl_snodes {
                let f = &symbolic.fronts[s];
                all_snodes_host.push(s as u32);
                if f.front_width > f.ncols {
                    off_snodes_host.push(s as u32);
                }
                for (lr, &orig_r) in symbolic.orig_rows_per_front[s].iter().enumerate() {
                    orig_gather_host.push(orig_r);
                    orig_gather_host.push(s as u32);
                    orig_gather_host.push(lr as u32);
                }
                for &c in &children_of[s] {
                    child_pairs_host.push(c as u32);
                    child_pairs_host.push(s as u32);
                    child_pairs_host.push(symbolic.fronts[c].child_row_start as u32);
                }
                if f.num_reflectors > 0 {
                    if f.front_height <= QR_SMALL_FRONT_DIM && f.front_width <= QR_SMALL_FRONT_DIM {
                        small_factor_host.push(s as u32);
                    } else {
                        large_factor_snodes.push(s);
                    }
                    if f.front_height <= QR_BATCHED_ORMQR_MAX_DIM
                        && f.front_width <= QR_BATCHED_ORMQR_MAX_DIM
                    {
                        batched_ormqr_host.push(s as u32);
                    } else {
                        large_ormqr_snodes.push(s);
                    }
                }
            }

            levels.push(QrLevelDev {
                num_children: child_pairs_host.len() / 3,
                child_pairs: upload_u32_slice(client, &child_pairs_host),
                num_orig_entries: orig_gather_host.len() / 3,
                orig_gather: upload_u32_slice(client, &orig_gather_host),
                num_small_factor_snodes: small_factor_host.len(),
                small_factor_snodes: upload_u32_slice(client, &small_factor_host),
                large_factor_snodes,
                num_batched_ormqr_snodes: batched_ormqr_host.len(),
                batched_ormqr_snodes: upload_u32_slice(client, &batched_ormqr_host),
                large_ormqr_snodes,
                num_all_snodes: all_snodes_host.len(),
                all_snodes: upload_u32_slice(client, &all_snodes_host),
                num_off_snodes: off_snodes_host.len(),
                off_snodes: upload_u32_slice(client, &off_snodes_host),
            });
        }

        Self {
            symbolic,
            pattern_id: None,
            factorized: false,
            front_values,
            tau_values,
            rhs_front,
            rhs_nrhs_cap: 1,
            y_work,
            y_nrhs_cap: 1,
            status_buf,
            front_meta_dev,
            snode_cols_dev,
            rel_maps_dev,
            col_perm_dev,
            a_to_front_src_dev,
            a_to_front_dst_dev,
            levels,
            _marker: PhantomData,
        }
    }

    /// Borrow the underlying [`SymbolicQr`] analysis plan.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicQr {
        &self.symbolic
    }

    /// Number of rows `m` of $A$.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.symbolic.nrows
    }

    /// Number of columns `n` of $A$.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.symbolic.ncols
    }

    /// Returns `true` if [`factorize`](Self::factorize) has populated numeric QR factors.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Perform GPU multifrontal supernodal Householder QR factorization of `a`.
    pub fn factorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
        if a.nrows() != self.symbolic.nrows || a.ncols() != self.symbolic.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::factorize matrix dimensions",
                expected: self.symbolic.nrows,
                actual: if a.nrows() != self.symbolic.nrows {
                    a.nrows()
                } else {
                    a.ncols()
                },
            });
        }
        if a.nnz() != self.symbolic.nnz_a {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::factorize (matrix A nnz vs analyzed pattern)",
                expected: self.symbolic.nnz_a,
                actual: a.nnz(),
            });
        }
        if let Some(expected_pid) = self.pattern_id
            && a.pattern_id() != expected_pid
        {
            return Err(LibreSparseError::InvalidCsr(
                "SparseQr::factorize: CSR sparsity pattern does not match analyzed pattern".into(),
            ));
        }
        if self.symbolic.ncols == 0 {
            self.factorized = true;
            return Ok(());
        }

        let num_snodes = self.symbolic.fronts.len();
        let f_len = self.symbolic.total_front_elems;
        let t_len = self.symbolic.total_tau_elems;

        // Zero front_values & tau_values.
        if f_len > 0 {
            let (cc, cd) = launch_config_1d(f_len);
            unsafe {
                zero_f_buf_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(self.front_values.clone(), f_len),
                    f_len as u32,
                );
            }
        }
        if t_len > 0 {
            let (cc, cd) = launch_config_1d(t_len);
            unsafe {
                zero_f_buf_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(self.tau_values.clone(), t_len),
                    t_len as u32,
                );
            }
        }

        // Scatter A entries into front_values.
        let n_nz = self.symbolic.a_to_front_src.len();
        if n_nz > 0 {
            let (cc, cd) = launch_config_1d(n_nz);
            unsafe {
                scatter_indexed_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    a.values_arg(),
                    ArrayArg::from_raw_parts(self.a_to_front_src_dev.clone(), n_nz),
                    ArrayArg::from_raw_parts(self.a_to_front_dst_dev.clone(), n_nz),
                    ArrayArg::from_raw_parts(self.front_values.clone(), f_len.max(1)),
                    n_nz as u32,
                );
            }
        }

        // Bottom-up multifrontal QR traversal.
        for lvl in &self.levels {
            // 1. Assemble all children of this level in ONE conflict-free launch.
            if lvl.num_children > 0 {
                let cc = grid_2d_for_blocks(lvl.num_children, 1);
                unsafe {
                    qr_assemble_children_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        ArrayArg::from_raw_parts(self.front_values.clone(), f_len.max(1)),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(
                            self.rel_maps_dev.clone(),
                            self.symbolic.child_rel_maps_flat.len().max(1),
                        ),
                        ArrayArg::from_raw_parts(lvl.child_pairs.clone(), lvl.num_children * 3),
                        lvl.num_children as u32,
                    );
                }
            }

            // 2. Small fronts (`h_s <= 32 && w_s <= 32`): single batched SMEM QR launch.
            if lvl.num_small_factor_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_small_factor_snodes, 1);
                unsafe {
                    batched_qr_small_fronts_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(QR_SMALL_FRONT_DIM as u32),
                        ArrayArg::from_raw_parts(self.front_values.clone(), f_len.max(1)),
                        ArrayArg::from_raw_parts(self.tau_values.clone(), t_len.max(1)),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(
                            lvl.small_factor_snodes.clone(),
                            lvl.num_small_factor_snodes,
                        ),
                        lvl.num_small_factor_snodes as u32,
                    );
                }
            }

            // 3. Large fronts (`h_s > 32 || w_s > 32`): delegate to Tier-2 blocked GPU `geqrf`.
            for &s in &lvl.large_factor_snodes {
                let f = &self.symbolic.fronts[s];
                let elems = f.front_height * f.front_width;
                let mut front_mat =
                    DenseMatrix::<R, F>::uninit(client, f.front_height, f.front_width);
                let (cc, cd) = launch_config_1d(elems);
                unsafe {
                    copy_range_kernel::launch_unchecked::<F, R>(
                        client,
                        cc.clone(),
                        cd,
                        ArrayArg::from_raw_parts(self.front_values.clone(), f_len.max(1)),
                        f.front_offset as u32,
                        front_mat.as_array_arg(),
                        0u32,
                        elems as u32,
                    );
                }
                let tau_s = geqrf(client, &mut front_mat)?;
                unsafe {
                    copy_range_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        front_mat.as_array_arg(),
                        0u32,
                        ArrayArg::from_raw_parts(self.front_values.clone(), f_len.max(1)),
                        f.front_offset as u32,
                        elems as u32,
                    );
                }
                let (tc, td) = launch_config_1d(f.num_reflectors);
                unsafe {
                    copy_range_kernel::launch_unchecked::<F, R>(
                        client,
                        tc,
                        td,
                        tau_s.as_array_arg(),
                        0u32,
                        ArrayArg::from_raw_parts(self.tau_values.clone(), t_len.max(1)),
                        f.tau_offset as u32,
                        f.num_reflectors as u32,
                    );
                }
            }
        }

        self.factorized = true;
        Ok(())
    }

    fn ensure_rhs_workspace(&mut self, client: &ComputeClient<R>, nrhs: usize) {
        if nrhs > self.rhs_nrhs_cap {
            self.rhs_front =
                client.empty((self.symbolic.total_rhs_rows * nrhs).max(1) * size_of::<F>());
            self.rhs_nrhs_cap = nrhs;
        }
    }

    fn ensure_y_workspace(&mut self, client: &ComputeClient<R>, nrhs: usize) {
        if nrhs > self.y_nrhs_cap {
            self.y_work = client.empty((self.symbolic.ncols * nrhs).max(1) * size_of::<F>());
            self.y_nrhs_cap = nrhs;
        }
    }

    fn apply_qt_raw(
        &mut self,
        client: &ComputeClient<R>,
        b_handle: &Handle,
        ldb: usize,
        c_handle: &Handle,
        ldc: usize,
        nrhs: usize,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseQr"));
        }
        let n = self.symbolic.ncols;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        self.ensure_rhs_workspace(client, nrhs);

        let num_snodes = self.symbolic.fronts.len();
        let f_len = self.symbolic.total_front_elems.max(1);
        let t_len = self.symbolic.total_tau_elems.max(1);
        let rhs_len = (self.symbolic.total_rhs_rows * nrhs).max(1);
        let front_buf = RawBuf::new(&self.front_values, f_len);
        let rhs_buf = RawBuf::new(&self.rhs_front, rhs_len);

        for lvl in &self.levels {
            // 1. Gather original RHS rows for this level.
            if lvl.num_orig_entries > 0 {
                let (cc, cd) = launch_config_1d(lvl.num_orig_entries * nrhs);
                unsafe {
                    qr_gather_orig_rhs_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        ArrayArg::from_raw_parts(b_handle.clone(), (ldb * nrhs).max(1)),
                        ArrayArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(lvl.orig_gather.clone(), lvl.num_orig_entries * 3),
                        lvl.num_orig_entries as u32,
                        ldb as u32,
                        nrhs as u32,
                    );
                }
            }

            // 2. Copy child trailing RHS rows into parent slices.
            if lvl.num_children > 0 {
                let cc = grid_2d_for_blocks(lvl.num_children, 1);
                unsafe {
                    qr_transfer_child_rhs_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        ArrayArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(lvl.child_pairs.clone(), lvl.num_children * 3),
                        lvl.num_children as u32,
                        nrhs as u32,
                        true,
                    );
                }
            }

            // 3. Apply Q_s^T to small/medium fronts in one batched launch.
            if lvl.num_batched_ormqr_snodes > 0 {
                let (cc, cd) = launch_config_1d(lvl.num_batched_ormqr_snodes * nrhs);
                unsafe {
                    batched_qr_apply_q_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        ArrayArg::from_raw_parts(self.front_values.clone(), f_len),
                        ArrayArg::from_raw_parts(self.tau_values.clone(), t_len),
                        ArrayArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(
                            lvl.batched_ormqr_snodes.clone(),
                            lvl.num_batched_ormqr_snodes,
                        ),
                        lvl.num_batched_ormqr_snodes as u32,
                        nrhs as u32,
                        true,
                    );
                }
            }

            // 4. Apply Q_s^T to large fronts via Tier-2 `ormqr_submatrix`.
            for &s in &lvl.large_ormqr_snodes {
                let f = &self.symbolic.fronts[s];
                let tau_s = DeviceVec::<R, F>::uninit(client, f.num_reflectors);
                let (tc, td) = launch_config_1d(f.num_reflectors);
                unsafe {
                    copy_range_kernel::launch_unchecked::<F, R>(
                        client,
                        tc,
                        td,
                        ArrayArg::from_raw_parts(self.tau_values.clone(), t_len),
                        f.tau_offset as u32,
                        tau_s.as_array_arg(),
                        0u32,
                        f.num_reflectors as u32,
                    );
                }
                let tau_buf = RawBuf::new(tau_s.handle(), tau_s.len());
                ormqr_submatrix::<R, F>(
                    client,
                    Transpose::Trans,
                    f.front_height,
                    f.num_reflectors,
                    nrhs,
                    front_buf,
                    f.front_offset,
                    f.front_height,
                    tau_buf,
                    rhs_buf,
                    f.rhs_row_offset * nrhs,
                    f.front_height,
                );
            }

            // 5. Copy top k_s rows into output c_handle.
            if lvl.num_all_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_all_snodes, 1);
                unsafe {
                    qr_copy_top_rows_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        ArrayArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        ArrayArg::from_raw_parts(c_handle.clone(), (ldc * nrhs).max(1)),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(lvl.all_snodes.clone(), lvl.num_all_snodes),
                        lvl.num_all_snodes as u32,
                        ldc as u32,
                        nrhs as u32,
                        true,
                    );
                }
            }
        }

        Ok(())
    }

    fn apply_q_raw(
        &mut self,
        client: &ComputeClient<R>,
        y_handle: &Handle,
        ldy: usize,
        x_handle: &Handle,
        ldx: usize,
        nrhs: usize,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseQr"));
        }
        let m = self.symbolic.nrows;
        let n = self.symbolic.ncols;
        if m == 0 || nrhs == 0 {
            return Ok(());
        }
        self.ensure_rhs_workspace(client, nrhs);

        let num_snodes = self.symbolic.fronts.len();
        let f_len = self.symbolic.total_front_elems.max(1);
        let t_len = self.symbolic.total_tau_elems.max(1);
        let rhs_len = (self.symbolic.total_rhs_rows * nrhs).max(1);
        let front_buf = RawBuf::new(&self.front_values, f_len);
        let rhs_buf = RawBuf::new(&self.rhs_front, rhs_len);

        // Zero output x and frontal RHS buffer (empty rows of A and nullspace rows stay 0).
        {
            let x_total = ldx * nrhs;
            let (cc, cd) = launch_config_1d(x_total);
            unsafe {
                zero_f_buf_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(x_handle.clone(), x_total.max(1)),
                    x_total as u32,
                );
            }
        }
        {
            let (cc, cd) = launch_config_1d(rhs_len);
            unsafe {
                zero_f_buf_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                    rhs_len as u32,
                );
            }
        }
        if n == 0 {
            return Ok(());
        }

        // Top-down reverse sweep.
        for lvl in self.levels.iter().rev() {
            // 1. Copy top k_s rows from y_handle into rhs_front.
            if lvl.num_all_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_all_snodes, 1);
                unsafe {
                    qr_copy_top_rows_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        ArrayArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        ArrayArg::from_raw_parts(y_handle.clone(), (ldy * nrhs).max(1)),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(lvl.all_snodes.clone(), lvl.num_all_snodes),
                        lvl.num_all_snodes as u32,
                        ldy as u32,
                        nrhs as u32,
                        false,
                    );
                }
            }

            // 2. Apply Q_s (reverse reflector order) to small/medium fronts.
            if lvl.num_batched_ormqr_snodes > 0 {
                let (cc, cd) = launch_config_1d(lvl.num_batched_ormqr_snodes * nrhs);
                unsafe {
                    batched_qr_apply_q_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        ArrayArg::from_raw_parts(self.front_values.clone(), f_len),
                        ArrayArg::from_raw_parts(self.tau_values.clone(), t_len),
                        ArrayArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(
                            lvl.batched_ormqr_snodes.clone(),
                            lvl.num_batched_ormqr_snodes,
                        ),
                        lvl.num_batched_ormqr_snodes as u32,
                        nrhs as u32,
                        false,
                    );
                }
            }

            // 3. Apply Q_s to large fronts via Tier-2 `ormqr_submatrix`.
            for &s in &lvl.large_ormqr_snodes {
                let f = &self.symbolic.fronts[s];
                let tau_s = DeviceVec::<R, F>::uninit(client, f.num_reflectors);
                let (tc, td) = launch_config_1d(f.num_reflectors);
                unsafe {
                    copy_range_kernel::launch_unchecked::<F, R>(
                        client,
                        tc,
                        td,
                        ArrayArg::from_raw_parts(self.tau_values.clone(), t_len),
                        f.tau_offset as u32,
                        tau_s.as_array_arg(),
                        0u32,
                        f.num_reflectors as u32,
                    );
                }
                let tau_buf = RawBuf::new(tau_s.handle(), tau_s.len());
                ormqr_submatrix::<R, F>(
                    client,
                    Transpose::NoTrans,
                    f.front_height,
                    f.num_reflectors,
                    nrhs,
                    front_buf,
                    f.front_offset,
                    f.front_height,
                    tau_buf,
                    rhs_buf,
                    f.rhs_row_offset * nrhs,
                    f.front_height,
                );
            }

            // 4. Scatter original rows into output x.
            if lvl.num_orig_entries > 0 {
                let (cc, cd) = launch_config_1d(lvl.num_orig_entries * nrhs);
                unsafe {
                    qr_scatter_orig_sol_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        ArrayArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        ArrayArg::from_raw_parts(x_handle.clone(), (ldx * nrhs).max(1)),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(lvl.orig_gather.clone(), lvl.num_orig_entries * 3),
                        lvl.num_orig_entries as u32,
                        ldx as u32,
                        nrhs as u32,
                    );
                }
            }

            // 5. Pass parent's child slices down into each child's trailing rows.
            if lvl.num_children > 0 {
                let cc = grid_2d_for_blocks(lvl.num_children, 1);
                unsafe {
                    qr_transfer_child_rhs_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        ArrayArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(lvl.child_pairs.clone(), lvl.num_children * 3),
                        lvl.num_children as u32,
                        nrhs as u32,
                        false,
                    );
                }
            }
        }

        Ok(())
    }

    fn solve_r_raw(
        &mut self,
        client: &ComputeClient<R>,
        rhs_handle: &Handle,
        ldrhs: usize,
        x_handle: &Handle,
        ldx: usize,
        nrhs: usize,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseQr"));
        }
        let n = self.symbolic.ncols;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        self.ensure_y_workspace(client, nrhs);

        let num_snodes = self.symbolic.fronts.len();
        let f_len = self.symbolic.total_front_elems.max(1);
        let y_len = n * nrhs;

        unsafe {
            zero_i32_scalar_kernel::launch_unchecked::<R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                ArrayArg::from_raw_parts(self.status_buf.clone(), 1),
            );
        }

        // Copy rhs into contiguous y_work (n x nrhs).
        {
            let (cc, cd) = launch_config_1d(y_len);
            unsafe {
                copy_mat_to_contig_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(rhs_handle.clone(), (ldrhs * nrhs).max(1)),
                    ArrayArg::from_raw_parts(self.y_work.clone(), y_len),
                    n as u32,
                    ldrhs as u32,
                    nrhs as u32,
                );
            }
        }

        // Top-down upper-triangular back-substitution.
        for lvl in self.levels.iter().rev() {
            if lvl.num_off_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_off_snodes * nrhs, 1);
                unsafe {
                    qr_bwd_off_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        ArrayArg::from_raw_parts(self.front_values.clone(), f_len),
                        ArrayArg::from_raw_parts(
                            self.snode_cols_dev.clone(),
                            self.symbolic.snode_cols_flat.len().max(1),
                        ),
                        ArrayArg::from_raw_parts(self.y_work.clone(), y_len),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(lvl.off_snodes.clone(), lvl.num_off_snodes),
                        lvl.num_off_snodes as u32,
                        n as u32,
                        nrhs as u32,
                    );
                }
            }
            if lvl.num_all_snodes > 0 {
                let (cc, cd) = launch_config_1d(lvl.num_all_snodes * nrhs);
                unsafe {
                    qr_bwd_diag_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        ArrayArg::from_raw_parts(self.front_values.clone(), f_len),
                        ArrayArg::from_raw_parts(self.y_work.clone(), y_len),
                        ArrayArg::from_raw_parts(self.status_buf.clone(), 1),
                        ArrayArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        ArrayArg::from_raw_parts(lvl.all_snodes.clone(), lvl.num_all_snodes),
                        lvl.num_all_snodes as u32,
                        n as u32,
                        nrhs as u32,
                    );
                }
            }
        }

        // Unpermute columns into x_handle.
        {
            let (cc, cd) = launch_config_1d(y_len);
            unsafe {
                unpermute_col_mat_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(self.y_work.clone(), y_len),
                    ArrayArg::from_raw_parts(self.col_perm_dev.clone(), n),
                    ArrayArg::from_raw_parts(x_handle.clone(), (ldx * nrhs).max(1)),
                    n as u32,
                    ldx as u32,
                    nrhs as u32,
                );
            }
        }

        // Check singularity status.
        let bytes = client
            .read_one(self.status_buf.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let info = i32::from_bytes(&bytes).first().copied().unwrap_or(0);
        if info != 0 {
            return Err(LibreSparseError::SingularMatrix {
                pivot: info as usize,
            });
        }

        Ok(())
    }

    /// Compute the thin orthogonal projection $c = Q_1^T b \in \mathbb{R}^n$ from $b \in \mathbb{R}^m$.
    pub fn apply_qt(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
    ) -> Result<DeviceVec<R, F>> {
        if b.len() != self.symbolic.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::apply_qt vector length",
                expected: self.symbolic.nrows,
                actual: b.len(),
            });
        }
        let c = DeviceVec::<R, F>::zeros(client, self.symbolic.ncols);
        self.apply_qt_raw(
            client,
            b.handle(),
            self.symbolic.nrows,
            c.handle(),
            self.symbolic.ncols,
            1,
        )?;
        Ok(c)
    }

    /// Compute the thin orthogonal projection $C = Q_1^T B \in \mathbb{R}^{n \times \text{nrhs}}$.
    pub fn apply_qt_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
    ) -> Result<DenseMatrix<R, F>> {
        if b.nrows() != self.symbolic.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::apply_qt_mat row count",
                expected: self.symbolic.nrows,
                actual: b.nrows(),
            });
        }
        let c = DenseMatrix::<R, F>::zeros(client, self.symbolic.ncols, b.ncols());
        self.apply_qt_raw(client, b.handle(), b.ld(), c.handle(), c.ld(), b.ncols())?;
        Ok(c)
    }

    /// Apply thin $Q_1$: compute $x = Q_1 y \in \mathbb{R}^m$ from $y \in \mathbb{R}^n$.
    pub fn apply_q(
        &mut self,
        client: &ComputeClient<R>,
        y: &DeviceVec<R, F>,
    ) -> Result<DeviceVec<R, F>> {
        if y.len() != self.symbolic.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::apply_q vector length",
                expected: self.symbolic.ncols,
                actual: y.len(),
            });
        }
        let x = DeviceVec::<R, F>::zeros(client, self.symbolic.nrows);
        self.apply_q_raw(
            client,
            y.handle(),
            self.symbolic.ncols,
            x.handle(),
            self.symbolic.nrows,
            1,
        )?;
        Ok(x)
    }

    /// Apply thin $Q_1$: compute $X = Q_1 Y \in \mathbb{R}^{m \times \text{nrhs}}$.
    pub fn apply_q_mat(
        &mut self,
        client: &ComputeClient<R>,
        y: &DenseMatrix<R, F>,
    ) -> Result<DenseMatrix<R, F>> {
        if y.nrows() != self.symbolic.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::apply_q_mat row count",
                expected: self.symbolic.ncols,
                actual: y.nrows(),
            });
        }
        let x = DenseMatrix::<R, F>::zeros(client, self.symbolic.nrows, y.ncols());
        self.apply_q_raw(client, y.handle(), y.ld(), x.handle(), x.ld(), y.ncols())?;
        Ok(x)
    }

    /// Solve the upper-triangular system $R P_c^T x = c$ for a single RHS vector `c` (length `n`).
    pub fn solve_r(
        &mut self,
        client: &ComputeClient<R>,
        c: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let n = self.symbolic.ncols;
        if c.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::solve_r vector length",
                expected: n,
                actual: if c.len() != n { c.len() } else { x.len() },
            });
        }
        self.solve_r_raw(client, c.handle(), n, x.handle(), n, 1)
    }

    /// Solve the upper-triangular system $R P_c^T X = C$ for multiple column-major RHS `C`.
    pub fn solve_r_mat(
        &mut self,
        client: &ComputeClient<R>,
        c: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        let n = self.symbolic.ncols;
        if c.nrows() != n || x.nrows() != n || c.ncols() != x.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::solve_r_mat dimensions",
                expected: n,
                actual: if c.nrows() != n {
                    c.nrows()
                } else if x.nrows() != n {
                    x.nrows()
                } else {
                    x.ncols()
                },
            });
        }
        self.solve_r_raw(client, c.handle(), c.ld(), x.handle(), x.ld(), c.ncols())
    }

    /// Solve the sparse linear least-squares problem $\min_x \|A x - b\|_2$ (`b.len() == m`,
    /// `x.len() == n`).
    pub fn solve_ls(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if b.len() != self.symbolic.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::solve_ls RHS length",
                expected: self.symbolic.nrows,
                actual: b.len(),
            });
        }
        if x.len() != self.symbolic.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::solve_ls solution length",
                expected: self.symbolic.ncols,
                actual: x.len(),
            });
        }
        let c = self.apply_qt(client, b)?;
        self.solve_r(client, &c, x)
    }

    /// Solve the multi-RHS sparse linear least-squares problem $\min_X \|A X - B\|_F$
    /// (`b` is `m x nrhs`, `x` is `n x nrhs`).
    pub fn solve_ls_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        if b.nrows() != self.symbolic.nrows
            || x.nrows() != self.symbolic.ncols
            || b.ncols() != x.ncols()
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::solve_ls_mat matrix dimensions",
                expected: self.symbolic.nrows,
                actual: b.nrows(),
            });
        }
        let c = self.apply_qt_mat(client, b)?;
        self.solve_r_mat(client, &c, x)
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DirectSolver<R, F> for SparseQr<R, F> {
    fn dim(&self) -> usize {
        self.ncols()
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
        if self.nrows() != self.ncols() {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "DirectSolver::solve on SparseQr requires a square matrix, got {}x{} (use solve_ls)",
                self.nrows(),
                self.ncols()
            )));
        }
        self.solve_ls(client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        if self.nrows() != self.ncols() {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "DirectSolver::solve_mat on SparseQr requires a square matrix, got {}x{} (use solve_ls_mat)",
                self.nrows(),
                self.ncols()
            )));
        }
        self.solve_ls_mat(client, b, x)
    }
}
