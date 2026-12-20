//! CPU symbolic analysis for sparse direct SPD Cholesky factorization.
//!
//! Computes:
//! - Fill-reducing orderings: [`Ordering::Amd`] (Approximate Minimum Degree, Amestoy–Davis–Duff),
//!   [`Ordering::Natural`], and [`Ordering::Custom`].
//! - Elimination tree (`etree`) via Liu's path-compressed algorithm and iterative DFS post-ordering.
//! - Exact column counts (Gilbert–Ng–Peyton) and supernodal row structures.
//! - Relaxed supernode amalgamation preserving the multifrontal subset property
//!   ($U_c \subseteq R_{\text{parent}(c)}$).
//! - Elimination-tree level schedules, static contribution-block liveness workspace packing,
//!   conflict-free child-rank extend-add batches, CSR-to-`L` scatter maps, and deterministic
//!   forward-solve gather tables.

use std::collections::{HashMap, HashSet};

use crate::error::{LibreSparseError, Result};

const NONE: usize = usize::MAX;

/// Fill-reducing permutation strategy for [`SymbolicCholesky`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ordering {
    /// Identity permutation ($P = I$).
    Natural,
    /// Approximate Minimum Degree (AMD) fill-reducing ordering (Amestoy, Davis, Duff).
    Amd,
    /// Pure-Rust Multilevel Nested Dissection ordering (Heavy-Edge coarsening + FM refinement +
    /// exact König vertex separator + AMD leaves), minimizing fill on 3D meshes and large graphs.
    NestedDissection,
    /// User-supplied permutation `perm` of `0..n` where ordered index `i` maps to original index
    /// `perm[i]` (e.g., from external METIS / nested dissection / RCM).
    Custom(Vec<usize>),
}

/// Tuning knobs for relaxed supernode amalgamation.
#[derive(Debug, Clone, Copy)]
pub struct SupernodeConfig {
    /// Always merge adjacent supernode `s` into its parent `s + 1` if extra explicit zeros are
    /// at most this threshold.
    pub max_amalg_zeros: usize,
    /// Target minimum supernode column width (encourages GPU BLAS-3 panel utilization).
    pub relax_cols: usize,
    /// Maximum columns in a single amalgamated supernode (keeps panels cache-resident and
    /// preserves inter-supernode level parallelism).
    pub max_snode_cols: usize,
    /// Maximum allowed ratio of newly introduced explicit zeros to total merged panel entries.
    pub max_fill_ratio: f64,
}

impl Default for SupernodeConfig {
    fn default() -> Self {
        Self {
            max_amalg_zeros: 32,
            relax_cols: 16,
            max_snode_cols: 256,
            max_fill_ratio: 0.25,
        }
    }
}

/// Metadata for one supernode in the post-ordered elimination tree.
#[derive(Debug, Clone)]
pub(crate) struct SupernodeMeta {
    /// First post-ordered column owned by this supernode.
    pub col_start: usize,
    /// Number of pivot columns (`ncols >= 1`).
    pub ncols: usize,
    /// Total rows in this supernode panel (`nrows >= ncols`; first `ncols` are pivot rows).
    pub nrows: usize,
    /// Start offset of this supernode's column-major panel (`nrows * ncols`, `ld = nrows`) inside
    /// the flat device `l_values` buffer.
    pub val_offset: usize,
    /// Start offset of this supernode's `m_off * m_off` contribution block inside the reusable
    /// device workspace (`0` when `m_off == 0`).
    pub cb_offset: usize,
    /// Start offset of this supernode's `nrows` global row indices inside `snode_rows_flat`.
    pub row_offset: usize,
    /// Start offset of `rel_map` (length `m_off = nrows - ncols`, mapping off-diagonal rows to
    /// parent local row indices) inside `child_rel_maps_flat`.
    pub rel_map_offset: usize,
    /// Start offset inside the per-level forward-solve workspace vector `fwd_work`.
    pub fwd_work_offset: usize,
}

/// One conflict-free extend-add batch at a tree level: every `(child, parent)` pair in a batch
/// targets a **distinct** parent supernode, so the entire batch executes in one parallel GPU
/// kernel launch with zero atomics and bit-reproducible accumulation.
#[derive(Debug, Clone)]
pub(crate) struct ExtendAddBatch {
    pub children: Vec<u32>,
    pub parents: Vec<u32>,
}

/// Deterministic CSR gather table for subtracting off-diagonal updates `L_21 * y_1` during
/// supernodal forward solve at one elimination-tree level (zero atomics).
#[derive(Debug, Clone)]
pub(crate) struct LevelForwardGather {
    /// Distinct target rows updated at this level (sorted ascending).
    pub target_rows: Vec<u32>,
    /// CSR offsets into `src_indices` (length `target_rows.len() + 1`).
    pub row_ptr: Vec<u32>,
    /// Indices into the level's `fwd_work` buffer to sum for each target row.
    pub src_indices: Vec<u32>,
}

/// Complete CPU symbolic factorization plan for a sparse symmetric positive definite (SPD) matrix.
///
/// Built once for a sparsity pattern and reused across arbitrarily many numeric factorizations
/// (e.g., every iteration of Levenberg-Marquardt or an interior-point solver).
#[derive(Debug, Clone)]
pub struct SymbolicCholesky {
    pub(crate) n: usize,
    pub(crate) nnz_a: usize,
    pub(crate) perm: Vec<usize>,
    pub(crate) inv_perm: Vec<usize>,
    pub(crate) snodes: Vec<SupernodeMeta>,
    pub(crate) snode_rows_flat: Vec<u32>,
    pub(crate) child_rel_maps_flat: Vec<u32>,
    pub(crate) level_snodes: Vec<Vec<usize>>,
    pub(crate) level_extend_batches: Vec<Vec<ExtendAddBatch>>,
    pub(crate) level_fwd_gathers: Vec<LevelForwardGather>,
    /// Mapping from original CSR entry index `k` to its target offset in `l_values` (`u32::MAX`
    /// for entries ignored because their symmetric mirror was already mapped).
    pub(crate) a_to_l_src: Vec<u32>,
    pub(crate) a_to_l_dst: Vec<u32>,
    pub(crate) l_total_elems: usize,
    pub(crate) cb_workspace_elems: usize,
    pub(crate) max_fwd_work_len: usize,
    pub(crate) max_front_size: usize,
    pub(crate) nnz_l_true: usize,
}

impl SymbolicCholesky {
    /// Run symbolic analysis on a square 0-based CSR sparsity pattern `(n, row_ptr, col_ind)`.
    ///
    /// Accepts full symmetric CSR, lower-triangular CSR, or upper-triangular CSR; the symmetric
    /// adjacency graph is constructed automatically and every entry of the lower triangle of
    /// $P A P^T$ is mapped exactly once.
    pub fn analyze(
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        Self::analyze_with_config(n, row_ptr, col_ind, ordering, SupernodeConfig::default())
    }

    /// Run symbolic analysis with custom [`SupernodeConfig`] amalgamation parameters.
    pub fn analyze_with_config(
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        validate_csr_pattern(n, row_ptr, col_ind)?;
        let nnz_a = row_ptr[n] as usize;

        if n == 0 {
            return Ok(Self {
                n: 0,
                nnz_a: 0,
                perm: Vec::new(),
                inv_perm: Vec::new(),
                snodes: Vec::new(),
                snode_rows_flat: Vec::new(),
                child_rel_maps_flat: Vec::new(),
                level_snodes: Vec::new(),
                level_extend_batches: Vec::new(),
                level_fwd_gathers: Vec::new(),
                a_to_l_src: Vec::new(),
                a_to_l_dst: Vec::new(),
                l_total_elems: 0,
                cb_workspace_elems: 0,
                max_fwd_work_len: 0,
                max_front_size: 0,
                nnz_l_true: 0,
            });
        }

        // 1. Build symmetric undirected adjacency list (no self-loops, sorted & deduplicated).
        let adj = build_symmetric_adjacency(n, row_ptr, col_ind);

        // 2. Compute fill-reducing ordering.
        let perm_initial = match ordering {
            Ordering::Natural => (0..n).collect(),
            Ordering::Amd => amd_order(n, &adj),
            Ordering::NestedDissection => crate::ordering::nested_dissection_order(n, &adj),
            Ordering::Custom(p) => {
                validate_permutation(n, &p)?;
                p
            }
        };

        // 3. Build elimination tree in initial ordering, post-order it, and compose permutation.
        let inv_initial = invert_permutation(&perm_initial);
        let parent_initial = elimination_tree(n, &adj, &perm_initial, &inv_initial);
        let post = postorder_etree(n, &parent_initial);

        let mut perm = vec![0usize; n];
        for i in 0..n {
            perm[i] = perm_initial[post[i]];
        }
        let inv_perm = invert_permutation(&perm);

        // Recompute elimination tree & lower adjacency in exact post-ordered coordinates.
        let parent = elimination_tree(n, &adj, &perm, &inv_perm);
        let lower_adj = build_ordered_lower_adjacency(n, &adj, &perm, &inv_perm);

        // 4. Exact column counts (Gilbert–Ng–Peyton) and fundamental supernodes.
        let col_cnt = column_counts(n, &parent, &lower_adj);
        let nnz_l_true: usize = col_cnt.iter().sum();

        // Fundamental supernode grouping: merge j with j+1 when parent[j] == j+1 and
        // col_cnt[j] == col_cnt[j+1] + 1 (zero extra fill).
        let mut snode_of_col = vec![0usize; n];
        let mut raw_starts = Vec::new();
        let mut raw_ncols = Vec::new();
        {
            let mut j = 0usize;
            while j < n {
                let s = raw_starts.len();
                let start = j;
                snode_of_col[j] = s;
                while j + 1 < n && parent[j] == j + 1 && col_cnt[j] == col_cnt[j + 1] + 1 {
                    j += 1;
                    snode_of_col[j] = s;
                }
                raw_starts.push(start);
                raw_ncols.push(j - start + 1);
                j += 1;
            }
        }
        let num_raw = raw_starts.len();

        // Supernode parent & children lists.
        let mut raw_parent = vec![NONE; num_raw];
        let mut raw_children = vec![Vec::<usize>::new(); num_raw];
        for s in 0..num_raw {
            let last_col = raw_starts[s] + raw_ncols[s] - 1;
            let p_col = parent[last_col];
            if p_col != NONE {
                let ps = snode_of_col[p_col];
                raw_parent[s] = ps;
                raw_children[ps].push(s);
            }
        }

        // 5. Compute exact row sets R_s for each fundamental supernode bottom-up.
        let mut raw_rows: Vec<Vec<usize>> = vec![Vec::new(); num_raw];
        let mut mark = vec![NONE; n];
        for s in 0..num_raw {
            let c0 = raw_starts[s];
            let c1 = c0 + raw_ncols[s];
            let mut rows = Vec::with_capacity(col_cnt[c0]);
            for (col, m) in mark.iter_mut().enumerate().take(c1).skip(c0) {
                rows.push(col);
                *m = s;
            }
            for adj_col in &lower_adj[c0..c1] {
                for &r in adj_col {
                    if r >= c1 && mark[r] != s {
                        mark[r] = s;
                        rows.push(r);
                    }
                }
            }
            for &ch in &raw_children[s] {
                let ch_ncols = raw_ncols[ch];
                for &r in &raw_rows[ch][ch_ncols..] {
                    if r >= c1 && mark[r] != s {
                        mark[r] = s;
                        rows.push(r);
                    }
                }
            }
            // Pivot columns are already sorted at the front; sort off-diagonal rows ascending.
            rows[raw_ncols[s]..].sort_unstable();
            raw_rows[s] = rows;
        }

        // 6. Relaxed supernode amalgamation (preserves contiguous post-ordered columns and
        //    multifrontal subset property U_c ⊆ R_parent).
        let (final_starts, final_ncols, final_parent, final_rows) =
            amalgamate_supernodes(raw_starts, raw_ncols, raw_parent, raw_rows, config);
        let ns = final_starts.len();

        // Rebuild column -> final supernode map and children lists.
        let mut col_to_snode = vec![0usize; n];
        let mut children = vec![Vec::<usize>::new(); ns];
        for s in 0..ns {
            let start = final_starts[s];
            let end = start + final_ncols[s];
            col_to_snode[start..end].fill(s);
            if final_parent[s] != NONE {
                children[final_parent[s]].push(s);
            }
        }

        // 7. Compute elimination-tree levels (bottom-up).
        let mut snode_level = vec![0usize; ns];
        let mut num_levels = 0usize;
        for s in 0..ns {
            let mut lvl = 0usize;
            for &ch in &children[s] {
                lvl = lvl.max(snode_level[ch] + 1);
            }
            snode_level[s] = lvl;
            num_levels = num_levels.max(lvl + 1);
        }
        let mut level_snodes = vec![Vec::<usize>::new(); num_levels];
        for (s, &lvl) in snode_level.iter().enumerate() {
            level_snodes[lvl].push(s);
        }

        // 8. Static contribution-block liveness workspace packing (zero GPU allocs during factorize).
        let (cb_offsets, cb_workspace_elems) =
            pack_contribution_blocks(ns, &final_ncols, &final_rows, &final_parent, &snode_level, &level_snodes);

        // 9. Pack flat supernode rows, L value offsets, and child -> parent relative row maps.
        let mut snode_rows_flat = Vec::<u32>::new();
        let mut child_rel_maps_flat = Vec::<u32>::new();
        let mut snodes = Vec::<SupernodeMeta>::with_capacity(ns);
        let mut l_total_elems = 0usize;
        let mut max_front_size = 0usize;

        for s in 0..ns {
            let nrows = final_rows[s].len();
            let ncols = final_ncols[s];
            let m_off = nrows - ncols;
            max_front_size = max_front_size.max(nrows);

            let row_offset = snode_rows_flat.len();
            for &r in &final_rows[s] {
                snode_rows_flat.push(r as u32);
            }

            let rel_map_offset = child_rel_maps_flat.len();
            let p = final_parent[s];
            if p != NONE && m_off > 0 {
                let parent_rows = &final_rows[p];
                let mut pi = 0usize;
                for &u in &final_rows[s][ncols..] {
                    while parent_rows[pi] < u {
                        pi += 1;
                    }
                    debug_assert_eq!(parent_rows[pi], u);
                    child_rel_maps_flat.push(pi as u32);
                }
            }

            let val_offset = l_total_elems;
            l_total_elems += nrows * ncols;

            snodes.push(SupernodeMeta {
                col_start: final_starts[s],
                ncols,
                nrows,
                val_offset,
                cb_offset: cb_offsets[s],
                row_offset,
                rel_map_offset,
                fwd_work_offset: 0,
            });
        }

        // 10. Build conflict-free child-rank extend-add batches per level.
        let mut level_extend_batches = Vec::with_capacity(num_levels);
        for lvl_nodes in &level_snodes {
            let max_deg = lvl_nodes
                .iter()
                .map(|&p| children[p].len())
                .max()
                .unwrap_or(0);
            let mut batches = Vec::with_capacity(max_deg);
            for rank in 0..max_deg {
                let mut batch_children = Vec::new();
                let mut batch_parents = Vec::new();
                for &p in lvl_nodes {
                    if rank < children[p].len() {
                        let c = children[p][rank];
                        let m_off_c = snodes[c].nrows - snodes[c].ncols;
                        if m_off_c > 0 {
                            batch_children.push(c as u32);
                            batch_parents.push(p as u32);
                        }
                    }
                }
                if !batch_children.is_empty() {
                    batches.push(ExtendAddBatch {
                        children: batch_children,
                        parents: batch_parents,
                    });
                }
            }
            level_extend_batches.push(batches);
        }

        // 11. Build deterministic per-level forward-solve gather tables.
        let mut level_fwd_gathers = Vec::with_capacity(num_levels);
        let mut max_fwd_work_len = 0usize;
        for lvl_nodes in &level_snodes {
            let mut work_cursor = 0usize;
            let mut row_map: HashMap<usize, Vec<u32>> = HashMap::new();
            for &s in lvl_nodes {
                let ncols = snodes[s].ncols;
                let nrows = snodes[s].nrows;
                let m_off = nrows - ncols;
                snodes[s].fwd_work_offset = work_cursor;
                for i in 0..m_off {
                    let target_row = final_rows[s][ncols + i];
                    row_map
                        .entry(target_row)
                        .or_default()
                        .push((work_cursor + i) as u32);
                }
                work_cursor += m_off;
            }
            max_fwd_work_len = max_fwd_work_len.max(work_cursor);

            let mut target_rows_usize: Vec<usize> = row_map.keys().copied().collect();
            target_rows_usize.sort_unstable();
            let mut target_rows = Vec::with_capacity(target_rows_usize.len());
            let mut row_ptr_g = Vec::with_capacity(target_rows_usize.len() + 1);
            let mut src_indices = Vec::with_capacity(work_cursor);
            row_ptr_g.push(0u32);
            for r in target_rows_usize {
                target_rows.push(r as u32);
                let srcs = &row_map[&r];
                src_indices.extend_from_slice(srcs);
                row_ptr_g.push(src_indices.len() as u32);
            }
            level_fwd_gathers.push(LevelForwardGather {
                target_rows,
                row_ptr: row_ptr_g,
                src_indices,
            });
        }

        // 12. Precompute CSR A -> supernodal L scatter map (handles full symmetric, lower-only,
        //     and upper-only CSR without double-counting).
        let (a_to_l_src, a_to_l_dst) = build_a_to_l_scatter_map(
            n,
            row_ptr,
            col_ind,
            &inv_perm,
            &col_to_snode,
            &snodes,
            &final_rows,
        );

        Ok(Self {
            n,
            nnz_a,
            perm,
            inv_perm,
            snodes,
            snode_rows_flat,
            child_rel_maps_flat,
            level_snodes,
            level_extend_batches,
            level_fwd_gathers,
            a_to_l_src,
            a_to_l_dst,
            l_total_elems,
            cb_workspace_elems,
            max_fwd_work_len,
            max_front_size,
            nnz_l_true,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Number of stored non-zeros in the analyzed CSR matrix `A`.
    #[inline]
    pub fn nnz_a(&self) -> usize {
        self.nnz_a
    }

    /// Exact number of structural non-zeros in the Cholesky factor $L$ (prior to amalgamation).
    #[inline]
    pub fn nnz_l(&self) -> usize {
        self.nnz_l_true
    }

    /// Total dense elements stored across all amalgamated supernode panels of $L$.
    #[inline]
    pub fn supernodal_l_elems(&self) -> usize {
        self.l_total_elems
    }

    /// Number of amalgamated supernodes.
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.snodes.len()
    }

    /// Number of parallel elimination-tree levels.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.level_snodes.len()
    }

    /// Maximum frontal matrix dimension across all supernodes.
    #[inline]
    pub fn max_front_size(&self) -> usize {
        self.max_front_size
    }

    /// Peak contribution-block workspace size (in elements of `F`).
    #[inline]
    pub fn workspace_elems(&self) -> usize {
        self.cb_workspace_elems
    }

    /// Fill-reducing + post-ordered permutation `perm` (`ordered_idx -> original_idx`).
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Inverse permutation `inv_perm` (`original_idx -> ordered_idx`).
    #[inline]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }
}

// ============================================================================
// Validation & Graph Helpers
// ============================================================================

fn validate_csr_pattern(n: usize, row_ptr: &[i32], col_ind: &[i32]) -> Result<()> {
    if row_ptr.len() != n + 1 {
        return Err(LibreSparseError::InvalidCsr(format!(
            "SymbolicCholesky: row_ptr length {} != n + 1 ({})",
            row_ptr.len(),
            n + 1
        )));
    }
    if row_ptr[0] != 0 {
        return Err(LibreSparseError::InvalidCsr(format!(
            "SymbolicCholesky: row_ptr[0] must be 0, got {}",
            row_ptr[0]
        )));
    }
    for i in 0..n {
        if row_ptr[i + 1] < row_ptr[i] {
            return Err(LibreSparseError::InvalidCsr(format!(
                "SymbolicCholesky: row_ptr not non-decreasing at row {}",
                i
            )));
        }
    }
    let nnz = row_ptr[n] as usize;
    if col_ind.len() != nnz {
        return Err(LibreSparseError::InvalidCsr(format!(
            "SymbolicCholesky: col_ind length {} != row_ptr[n] ({})",
            col_ind.len(),
            nnz
        )));
    }
    for (k, &c) in col_ind.iter().enumerate() {
        if c < 0 || (c as usize) >= n {
            return Err(LibreSparseError::InvalidCsr(format!(
                "SymbolicCholesky: col_ind[{k}] = {c} out of bounds for n = {n}"
            )));
        }
    }
    Ok(())
}

fn validate_permutation(n: usize, perm: &[usize]) -> Result<()> {
    if perm.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "Ordering::Custom permutation length",
            expected: n,
            actual: perm.len(),
        });
    }
    let mut seen = vec![false; n];
    for &p in perm {
        if p >= n || seen[p] {
            return Err(LibreSparseError::InvalidConfig(
                "Ordering::Custom is not a valid permutation of 0..n".to_string(),
            ));
        }
        seen[p] = true;
    }
    Ok(())
}

fn invert_permutation(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; perm.len()];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        inv[old_idx] = new_idx;
    }
    inv
}

fn build_symmetric_adjacency(n: usize, row_ptr: &[i32], col_ind: &[i32]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::<usize>::new(); n];
    for i in 0..n {
        let start = row_ptr[i] as usize;
        let end = row_ptr[i + 1] as usize;
        for &c in &col_ind[start..end] {
            let j = c as usize;
            if i != j {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    adj
}

fn build_ordered_lower_adjacency(
    n: usize,
    adj: &[Vec<usize>],
    perm: &[usize],
    inv_perm: &[usize],
) -> Vec<Vec<usize>> {
    let mut lower = vec![Vec::<usize>::new(); n];
    for new_col in 0..n {
        let old_col = perm[new_col];
        for &old_nbr in &adj[old_col] {
            let new_row = inv_perm[old_nbr];
            if new_row > new_col {
                lower[new_col].push(new_row);
            }
        }
        lower[new_col].sort_unstable();
    }
    lower
}

// ============================================================================
// Approximate Minimum Degree (AMD) — Amestoy, Davis, Duff (1996/2004)
// ============================================================================

/// Compute an Approximate Minimum Degree (AMD) fill-reducing ordering for an undirected graph
/// `adj` on `n` vertices.
pub fn amd_order(n: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    amd_order_halo(n, n, adj)
}

/// Halo-aware Approximate Minimum Degree (HAMD / CAMD) ordering.
///
/// Orders vertices `0..n_active` while treating vertices `n_active..total_n` as fixed, uneliminated
/// external halo vertices (e.g., ancestor separator nodes in Nested Dissection). Halo vertices
/// contribute exact external degree and fill-in tracking without ever being eliminated themselves.
pub(crate) fn amd_order_halo(n_active: usize, total_n: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    if n_active <= 1 {
        return (0..n_active).collect();
    }
    if n_active == 2 && total_n == 2 {
        return vec![0, 1];
    }
    let n = total_n;
    let num_halo = total_n - n_active;

    // Dense row threshold: defer very dense internal nodes to the end (standard SuiteSparse AMD
    // heuristic). Disable deferral for small subgraphs (e.g. ND leaves) where exact AMD is fast.
    let dense_thresh = if n_active <= 256 {
        usize::MAX
    } else {
        ((10.0 * (n_active as f64).sqrt()) as usize)
            .max(16)
            .min(n_active)
    };

    // Quotient graph state.
    // Variable i is active iff nv[i] > 0.
    // Element e is active iff elem_alive[e] == true (formed when principal variable e is eliminated).
    let mut nv = vec![1usize; n]; // supervariable size (0 if absorbed into another supervariable)
    let mut deg = vec![0usize; n]; // approximate external degree
    let mut var_vars: Vec<Vec<usize>> = Vec::with_capacity(n); // adjacent active variables
    let mut var_elems: Vec<Vec<usize>> = vec![Vec::new(); n]; // adjacent active elements
    let mut elem_vars: Vec<Vec<usize>> = vec![Vec::new(); n]; // variables belonging to element e
    let mut elem_alive = vec![false; n];
    let mut is_eliminated = vec![false; n];

    // Assembly tree for unpacking supervariables into final ordering.
    let mut absorbed_into = vec![NONE; n];
    let mut absorbed_members: Vec<Vec<usize>> = vec![Vec::new(); n];

    // Degree doubly-linked bucket lists (`0..=n`).
    let mut head = vec![NONE; n + 1];
    let mut next = vec![NONE; n];
    let mut prev = vec![NONE; n];

    let bucket_insert = |v: usize, d: usize, head: &mut [usize], next: &mut [usize], prev: &mut [usize]| {
        let d = d.min(n);
        let h = head[d];
        next[v] = h;
        prev[v] = NONE;
        if h != NONE {
            prev[h] = v;
        }
        head[d] = v;
    };

    let bucket_remove = |v: usize, d: usize, head: &mut [usize], next: &mut [usize], prev: &mut [usize]| {
        let d = d.min(n);
        let p = prev[v];
        let nx = next[v];
        if p != NONE {
            next[p] = nx;
        } else {
            head[d] = nx;
        }
        if nx != NONE {
            prev[nx] = p;
        }
        next[v] = NONE;
        prev[v] = NONE;
    };

    // Identify dense nodes among active vertices `0..n_active`.
    let mut dense_nodes = Vec::new();
    let mut is_dense = vec![false; n];
    for i in 0..n_active {
        if adj[i].len() >= dense_thresh {
            is_dense[i] = true;
            dense_nodes.push(i);
        }
    }

    let mut remaining = 0usize;
    let mut min_deg = n;
    for i in 0..n_active {
        if is_dense[i] {
            var_vars.push(Vec::new());
            is_eliminated[i] = true;
            nv[i] = 0;
        } else {
            let nbrs: Vec<usize> = adj[i].iter().copied().filter(|&v| !is_dense[v]).collect();
            let d = nbrs.len();
            deg[i] = d;
            var_vars.push(nbrs);
            bucket_insert(i, d, &mut head, &mut next, &mut prev);
            min_deg = min_deg.min(d);
            remaining += 1;
        }
    }
    // Halo vertices `n_active..total_n` are never placed in buckets and never eliminated.
    for _ in n_active..n {
        var_vars.push(Vec::new());
    }

    let mut perm = Vec::with_capacity(n_active);
    let mut w = vec![0usize; n]; // element external-degree workspace (Amestoy-Davis-Duff w[e])
    let mut w_mark = vec![0usize; n];
    let mut mark_stamp = 1usize;
    let mut in_pivot_elem = vec![0usize; n];
    let mut pivot_stamp = 1usize;
    let mut elem_size = vec![0usize; n]; // sum of nv[v] for v in elem_vars[e]

    let mut nel = 0usize; // total active scalar columns eliminated (excluding dense nodes)
    let total_non_dense = remaining;

    while nel < total_non_dense {
        while min_deg <= n && head[min_deg] == NONE {
            min_deg += 1;
        }
        if min_deg > n {
            break;
        }
        let p = head[min_deg];
        bucket_remove(p, deg[p], &mut head, &mut next, &mut prev);

        // Record p and all variables absorbed into p in the elimination order.
        let mut stack = vec![p];
        while let Some(u) = stack.pop() {
            perm.push(u);
            nel += 1;
            for &m in absorbed_members[u].iter().rev() {
                stack.push(m);
            }
        }
        is_eliminated[p] = true;

        // Build new element L_p = (var_vars[p] ∪ ⋃_{e ∈ var_elems[p]} elem_vars[e]) \ {p}.
        pivot_stamp += 1;
        let pstamp = pivot_stamp;
        in_pivot_elem[p] = pstamp;

        let mut lp = Vec::<usize>::new();
        let mut lp_size = 0usize;
        let mut lp_has_active = false;

        for &v in &var_vars[p] {
            if !is_eliminated[v] && nv[v] > 0 && in_pivot_elem[v] != pstamp {
                in_pivot_elem[v] = pstamp;
                lp.push(v);
                lp_size += nv[v];
                if v < n_active {
                    lp_has_active = true;
                }
            }
        }
        let p_elems = core::mem::take(&mut var_elems[p]);
        for &e in &p_elems {
            if !elem_alive[e] {
                continue;
            }
            elem_alive[e] = false;
            for &v in &elem_vars[e] {
                if !is_eliminated[v] && nv[v] > 0 && in_pivot_elem[v] != pstamp {
                    in_pivot_elem[v] = pstamp;
                    lp.push(v);
                    lp_size += nv[v];
                    if v < n_active {
                        lp_has_active = true;
                    }
                }
            }
            elem_vars[e].clear();
        }
        var_vars[p].clear();

        if lp.is_empty() || !lp_has_active {
            continue;
        }

        // Register p as a new active element with variable list lp.
        elem_alive[p] = true;
        elem_size[p] = lp_size;

        // Pass 1 (Amestoy-Davis-Duff): compute w[e] = |L_e \ L_p| for all active elements e
        // adjacent to variables (both active and halo) in L_p.
        mark_stamp += 1;
        let mstamp = mark_stamp;
        for &i in &lp {
            let nvi = nv[i];
            var_elems[i].retain(|&e| elem_alive[e]);
            for &e in &var_elems[i] {
                if w_mark[e] != mstamp {
                    w_mark[e] = mstamp;
                    w[e] = elem_size[e];
                }
                w[e] = w[e].saturating_sub(nvi);
            }
        }

        // Pass 2: update approximate external degree for active i ∈ L_p, aggressively absorb
        // elements with w[e] == 0, prune var_vars[i], and hash active nodes for supervariables.
        let mut hash_buckets: HashMap<usize, Vec<usize>> = HashMap::with_capacity(lp.len());
        let rem_total = (total_non_dense - nel) + num_halo;

        for &i in &lp {
            if i >= n_active {
                // Halo vertex: prune dead/absorbed elements and attach element p so future
                // w[e] calculations avoid double-counting shared halo nodes.
                var_elems[i].retain(|&e| {
                    if !elem_alive[e] {
                        return false;
                    }
                    if w_mark[e] == mstamp && w[e] == 0 {
                        elem_alive[e] = false;
                        elem_vars[e].clear();
                        return false;
                    }
                    true
                });
                var_elems[i].push(p);
                continue;
            }

            // Remove active i from its old degree bucket before updating deg[i].
            bucket_remove(i, deg[i], &mut head, &mut next, &mut prev);

            // Prune var_vars[i]: keep only active/halo variables NOT in L_p.
            let mut ext_var_deg = 0usize;
            var_vars[i].retain(|&v| {
                if !is_eliminated[v] && nv[v] > 0 && in_pivot_elem[v] != pstamp {
                    ext_var_deg += nv[v];
                    true
                } else {
                    false
                }
            });

            // Sum external element degrees w[e], aggressively absorbing elements with w[e] == 0.
            let mut ext_elem_deg = 0usize;
            var_elems[i].retain(|&e| {
                if !elem_alive[e] {
                    return false;
                }
                if w_mark[e] == mstamp && w[e] == 0 {
                    elem_alive[e] = false;
                    elem_vars[e].clear();
                    return false;
                }
                ext_elem_deg += if w_mark[e] == mstamp {
                    w[e]
                } else {
                    elem_size[e]
                };
                true
            });
            var_elems[i].push(p);

            // Approximate external degree (Amestoy-Davis-Duff Eq. 1).
            let d_new = if var_elems[i].len() == 1 && var_vars[i].is_empty() {
                lp_size - nv[i]
            } else {
                let d1 = deg[i] + lp_size - nv[i];
                let d2 = ext_var_deg + ext_elem_deg + lp_size - nv[i];
                d1.min(d2).min(rem_total.saturating_sub(nv[i]))
            };
            deg[i] = d_new;

            // Compute structural hash of (var_vars[i], var_elems[i]) for supervariable merging.
            let mut h = var_vars[i].len().wrapping_mul(31)
                ^ var_elems[i].len().wrapping_mul(131);
            for &v in &var_vars[i] {
                h = h.wrapping_add(v.wrapping_mul(2654435761));
            }
            for &e in &var_elems[i] {
                h = h.wrapping_add(e.wrapping_mul(2246822519));
            }
            hash_buckets.entry(h).or_default().push(i);
        }

        // Supervariable detection (active vertices only).
        for group in hash_buckets.values() {
            if group.len() < 2 {
                continue;
            }
            for idx_a in 0..group.len() {
                let i = group[idx_a];
                if nv[i] == 0 {
                    continue;
                }
                var_vars[i].sort_unstable();
                var_elems[i].sort_unstable();
                for &j in &group[idx_a + 1..] {
                    if nv[j] == 0 {
                        continue;
                    }
                    if var_vars[i].len() != var_vars[j].len()
                        || var_elems[i].len() != var_elems[j].len()
                    {
                        continue;
                    }
                    var_vars[j].sort_unstable();
                    var_elems[j].sort_unstable();
                    if var_vars[i] == var_vars[j] && var_elems[i] == var_elems[j] {
                        nv[i] += nv[j];
                        nv[j] = 0;
                        absorbed_into[j] = i;
                        absorbed_members[i].push(j);
                        var_vars[j].clear();
                        var_elems[j].clear();
                        deg[i] = deg[i].saturating_sub(1);
                    }
                }
            }
        }

        // Finalize element p's variable list and re-insert surviving active supervariables.
        lp.retain(|&i| nv[i] > 0);
        for &i in &lp {
            if i < n_active {
                let d = deg[i].min(rem_total.saturating_sub(nv[i]));
                deg[i] = d;
                bucket_insert(i, d, &mut head, &mut next, &mut prev);
                min_deg = min_deg.min(d);
            }
        }
        elem_vars[p] = lp;
    }

    // Append deferred dense nodes at the end (minimizes fill-in).
    perm.extend(dense_nodes);
    debug_assert_eq!(perm.len(), n_active);
    let _ = absorbed_into;
    perm
}

// ============================================================================
// Elimination Tree, Post-Ordering, Column Counts & Supernode Amalgamation
// ============================================================================

/// Liu's path-compressed elimination tree algorithm ($O(\text{nnz} \cdot \alpha(n))$).
pub fn elimination_tree(
    n: usize,
    adj: &[Vec<usize>],
    perm: &[usize],
    inv_perm: &[usize],
) -> Vec<usize> {
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];

    for (j, &old_j) in perm.iter().enumerate().take(n) {
        for &old_i in &adj[old_j] {
            let mut i = inv_perm[old_i];
            if i >= j {
                continue;
            }
            while i != NONE && i < j {
                let next = ancestor[i];
                ancestor[i] = j;
                if next == NONE {
                    parent[i] = j;
                    break;
                }
                i = next;
            }
        }
    }
    parent
}

/// Iterative DFS post-ordering of an elimination tree `parent[0..n]` (`NONE` = root).
pub fn postorder_etree(n: usize, parent: &[usize]) -> Vec<usize> {
    let mut first_child = vec![NONE; n];
    let mut next_sibling = vec![NONE; n];
    for j in (0..n).rev() {
        let p = parent[j];
        if p != NONE {
            next_sibling[j] = first_child[p];
            first_child[p] = j;
        }
    }

    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::<usize>::with_capacity(n);
    for (root, &p) in parent.iter().enumerate().take(n) {
        if p != NONE {
            continue;
        }
        stack.push(root);
        while let Some(&top) = stack.last() {
            let child = first_child[top];
            if child != NONE {
                first_child[top] = next_sibling[child];
                stack.push(child);
            } else {
                stack.pop();
                post.push(top);
            }
        }
    }
    debug_assert_eq!(post.len(), n);
    post
}

/// Exact column counts of the Cholesky factor $L$ using Gilbert–Ng–Peyton ($O(\text{nnz} \cdot \alpha(n))$).
/// `parent` and `lower_adj` must be in post-ordered coordinates.
pub fn column_counts(n: usize, parent: &[usize], lower_adj: &[Vec<usize>]) -> Vec<usize> {
    // First descendant of each column in post-order.
    let mut first = vec![NONE; n];
    for j in 0..n {
        let mut r = j;
        while r != NONE && first[r] == NONE {
            first[r] = j;
            r = parent[r];
        }
    }

    // Disjoint-set union (path-compressed) for LCA queries.
    let mut uf_parent: Vec<usize> = (0..n).collect();
    let mut uf_ancestor: Vec<usize> = (0..n).collect();

    fn find(x: usize, uf_parent: &mut [usize]) -> usize {
        let mut r = x;
        while uf_parent[r] != r {
            r = uf_parent[r];
        }
        let mut cur = x;
        while uf_parent[cur] != r {
            let nxt = uf_parent[cur];
            uf_parent[cur] = r;
            cur = nxt;
        }
        r
    }

    // Gilbert–Ng–Peyton weight array (Davis Algorithm 4.10):
    // delta[j] starts at 1 for leaves and 0 for internal nodes; each skeleton leaf of row i
    // increments delta[j] and decrements delta[lca(prev_leaf[i], j)].
    let mut delta = vec![0isize; n];
    for j in 0..n {
        delta[j] = if first[j] == j { 1 } else { 0 };
    }
    let mut max_first = vec![NONE; n];
    let mut prev_leaf = vec![NONE; n];

    for j in 0..n {
        for &i in &lower_adj[j] {
            if max_first[i] == NONE || first[j] > max_first[i] {
                max_first[i] = first[j];
                let qprev = prev_leaf[i];
                prev_leaf[i] = j;
                delta[j] += 1;
                if qprev != NONE {
                    let root = find(qprev, &mut uf_parent);
                    let lca = uf_ancestor[root];
                    delta[lca] -= 1;
                }
            }
        }
        if parent[j] != NONE {
            let p = parent[j];
            let rj = find(j, &mut uf_parent);
            let rp = find(p, &mut uf_parent);
            uf_parent[rj] = rp;
            uf_ancestor[rp] = p;
        }
    }

    // Propagate weights bottom-up in post-order:
    // col_cnt[j] = delta[j] + sum_{c: parent[c] == j} (col_cnt[c] - 1).
    let mut col_cnt = vec![0usize; n];
    for j in 0..n {
        let cnt = delta[j];
        debug_assert!(cnt >= 1, "column count must be >= 1 at col {j}, got {cnt}");
        col_cnt[j] = cnt as usize;
        if parent[j] != NONE {
            delta[parent[j]] += cnt - 1;
        }
    }
    col_cnt
}

/// Relaxed supernode amalgamation preserving contiguous post-ordered columns and the
/// multifrontal subset invariant $U_c \subseteq R_{\text{parent}(c)}$.
#[allow(clippy::type_complexity)]
fn amalgamate_supernodes(
    raw_starts: Vec<usize>,
    raw_ncols: Vec<usize>,
    raw_parent: Vec<usize>,
    raw_rows: Vec<Vec<usize>>,
    config: SupernodeConfig,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<Vec<usize>>) {
    let num_raw = raw_starts.len();
    if num_raw <= 1 {
        return (raw_starts, raw_ncols, raw_parent, raw_rows);
    }

    // Track active (unmerged) supernodes; merging s into s_next (where raw_parent[s] == s_next and
    // s's columns immediately precede s_next's columns) updates s_next in-place.
    let mut alive = vec![true; num_raw];
    let mut starts = raw_starts;
    let mut ncols = raw_ncols;
    let mut parent = raw_parent;
    let mut rows = raw_rows;

    // Union-find / redirect so children of a merged supernode point to its new host.
    let mut host: Vec<usize> = (0..num_raw).collect();
    fn find_host(mut x: usize, host: &mut [usize]) -> usize {
        while host[x] != x {
            host[x] = host[host[x]];
            x = host[x];
        }
        x
    }

    for s in 0..num_raw {
        if !alive[s] {
            continue;
        }
        let p_raw = parent[s];
        if p_raw == NONE {
            continue;
        }
        let p = find_host(p_raw, &mut host);
        parent[s] = p;

        // Columns must be strictly contiguous: s ends right where p starts.
        if starts[s] + ncols[s] != starts[p] {
            continue;
        }

        let merged_cols = ncols[s] + ncols[p];
        if merged_cols > config.max_snode_cols {
            continue;
        }

        // Since U_s = rows[s][ncols[s]..] ⊆ rows[p], merged row set is simply
        // pivots(s) ++ rows[p], with size ncols[s] + rows[p].len().
        let merged_rows_len = ncols[s] + rows[p].len();
        let extra_zeros = ncols[s] * (rows[p].len() - (rows[s].len() - ncols[s]));
        let merged_entries = merged_cols * merged_rows_len;

        let should_merge = extra_zeros <= config.max_amalg_zeros
            || merged_cols <= config.relax_cols
            || (extra_zeros as f64) <= config.max_fill_ratio * (merged_entries as f64);

        if should_merge {
            // Merge s into p.
            let mut new_rows = Vec::with_capacity(merged_rows_len);
            new_rows.extend_from_slice(&rows[s][..ncols[s]]);
            new_rows.extend_from_slice(&rows[p]);
            rows[p] = new_rows;
            starts[p] = starts[s];
            ncols[p] = merged_cols;

            alive[s] = false;
            rows[s].clear();
            host[s] = p;
        }
    }

    // Compact surviving supernodes and remap parent indices.
    let mut old_to_new = vec![NONE; num_raw];
    let mut out_starts = Vec::new();
    let mut out_ncols = Vec::new();
    let mut out_rows = Vec::new();
    let mut old_parents = Vec::new();

    for s in 0..num_raw {
        if alive[s] {
            old_to_new[s] = out_starts.len();
            out_starts.push(starts[s]);
            out_ncols.push(ncols[s]);
            out_rows.push(core::mem::take(&mut rows[s]));
            old_parents.push(parent[s]);
        }
    }

    let mut out_parent = Vec::with_capacity(out_starts.len());
    for p_old in old_parents {
        if p_old == NONE {
            out_parent.push(NONE);
        } else {
            let p_host = find_host(p_old, &mut host);
            out_parent.push(old_to_new[p_host]);
        }
    }

    (out_starts, out_ncols, out_parent, out_rows)
}

/// Static liveness-based interval allocator for multifrontal contribution blocks `C_s`.
/// `C_s` is live from `level[s]` until `level[parent[s]]` (inclusive), and freed right after
/// `level[parent[s]]` finishes assembling its parents.
fn pack_contribution_blocks(
    ns: usize,
    ncols: &[usize],
    rows: &[Vec<usize>],
    parent: &[usize],
    snode_level: &[usize],
    level_snodes: &[Vec<usize>],
) -> (Vec<usize>, usize) {
    let num_levels = level_snodes.len();
    let mut offsets = vec![0usize; ns];
    let mut sizes = vec![0usize; ns];
    let mut free_at_level = vec![Vec::<usize>::new(); num_levels];

    for s in 0..ns {
        let m_off = rows[s].len() - ncols[s];
        if m_off > 0 && parent[s] != NONE {
            sizes[s] = m_off * m_off;
            free_at_level[snode_level[parent[s]]].push(s);
        }
    }

    // Free intervals `(start, len)` kept sorted by start and coalesced on free.
    let mut free_list: Vec<(usize, usize)> = Vec::new();
    let mut peak = 0usize;

    for lvl in 0..num_levels {
        // Allocate contribution blocks created at this level (largest first for tighter packing).
        let mut alloc_order: Vec<usize> = level_snodes[lvl]
            .iter()
            .copied()
            .filter(|&s| sizes[s] > 0)
            .collect();
        alloc_order.sort_unstable_by(|&a, &b| sizes[b].cmp(&sizes[a]));

        for s in alloc_order {
            let sz = sizes[s];
            // First-fit search in free_list.
            let mut placed = None;
            for (idx, &(f_start, f_len)) in free_list.iter().enumerate() {
                if f_len >= sz {
                    placed = Some((idx, f_start, f_len));
                    break;
                }
            }
            if let Some((idx, f_start, f_len)) = placed {
                offsets[s] = f_start;
                if f_len == sz {
                    free_list.remove(idx);
                } else {
                    free_list[idx] = (f_start + sz, f_len - sz);
                }
            } else {
                offsets[s] = peak;
                peak += sz;
            }
        }

        // Free contribution blocks whose parents were just assembled at this level.
        for &c in &free_at_level[lvl] {
            let start = offsets[c];
            let sz = sizes[c];
            let pos = free_list.partition_point(|&(fs, _)| fs < start);
            free_list.insert(pos, (start, sz));
            // Coalesce with next.
            if pos + 1 < free_list.len()
                && free_list[pos].0 + free_list[pos].1 == free_list[pos + 1].0
            {
                free_list[pos].1 += free_list[pos + 1].1;
                free_list.remove(pos + 1);
            }
            // Coalesce with previous.
            if pos > 0 && free_list[pos - 1].0 + free_list[pos - 1].1 == free_list[pos].0 {
                free_list[pos - 1].1 += free_list[pos].1;
                free_list.remove(pos);
            }
        }
    }

    (offsets, peak)
}

/// Build the scatter mapping `(src_csr_idx -> dst_l_val_idx)` from original CSR `A` into the
/// lower triangle of supernodal `L`. Handles full symmetric, lower-only, and upper-only CSR
/// without double-counting symmetric mirrors.
fn build_a_to_l_scatter_map(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    inv_perm: &[usize],
    col_to_snode: &[usize],
    snodes: &[SupernodeMeta],
    final_rows: &[Vec<usize>],
) -> (Vec<u32>, Vec<u32>) {
    // Build fast lookup of which original (row, col) pairs exist in CSR A.
    let nnz_a = row_ptr[n] as usize;
    let mut present: HashSet<(usize, usize)> = HashSet::with_capacity(nnz_a);
    for r in 0..n {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        for &c in &col_ind[start..end] {
            present.insert((r, c as usize));
        }
    }

    let mut src = Vec::with_capacity(nnz_a);
    let mut dst = Vec::with_capacity(nnz_a);

    for r_orig in 0..n {
        let start = row_ptr[r_orig] as usize;
        let end = row_ptr[r_orig + 1] as usize;
        let r_ord = inv_perm[r_orig];
        for (offset, &c_i32) in col_ind[start..end].iter().enumerate() {
            let csr_idx = start + offset;
            let c_orig = c_i32 as usize;
            let c_ord = inv_perm[c_orig];

            // Map each unordered pair {r_orig, c_orig} exactly once into the lower triangle
            // (r_lo >= c_lo) of P A P^T.
            let (r_lo, c_lo) = if r_ord >= c_ord {
                (r_ord, c_ord)
            } else if !present.contains(&(c_orig, r_orig)) {
                (c_ord, r_ord)
            } else {
                // Symmetric mirror (c_orig, r_orig) is present and has r_ord >= c_ord -> skip.
                continue;
            };

            let s = col_to_snode[c_lo];
            let local_col = c_lo - snodes[s].col_start;
            let local_row = final_rows[s]
                .binary_search(&r_lo)
                .expect("lower entry of P A P^T must lie in supernode row set");
            let l_idx = snodes[s].val_offset + local_row + local_col * snodes[s].nrows;
            src.push(csr_idx as u32);
            dst.push(l_idx as u32);
        }
    }

    (src, dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poisson_2d_csr(nx: usize, ny: usize) -> (usize, Vec<i32>, Vec<i32>) {
        let n = nx * ny;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_ind = Vec::new();
        row_ptr.push(0);
        for y in 0..ny {
            for x in 0..nx {
                let u = y * nx + x;
                if y > 0 {
                    col_ind.push((u - nx) as i32);
                }
                if x > 0 {
                    col_ind.push((u - 1) as i32);
                }
                col_ind.push(u as i32);
                if x + 1 < nx {
                    col_ind.push((u + 1) as i32);
                }
                if y + 1 < ny {
                    col_ind.push((u + nx) as i32);
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
        (n, row_ptr, col_ind)
    }

    #[test]
    fn amd_reduces_fill_on_2d_grid() {
        let (n, rp, ci) = poisson_2d_csr(20, 20);
        let nat = SymbolicCholesky::analyze(n, &rp, &ci, Ordering::Natural).unwrap();
        let amd = SymbolicCholesky::analyze(n, &rp, &ci, Ordering::Amd).unwrap();
        assert_eq!(amd.dim(), n);
        assert!(
            amd.nnz_l() < nat.nnz_l(),
            "AMD nnz(L) = {} should be strictly less than Natural nnz(L) = {}",
            amd.nnz_l(),
            nat.nnz_l()
        );
    }

    #[test]
    fn arrow_matrix_amd_avoids_catastrophic_fill() {
        // Dense row/col 0 connected to all nodes 1..n-1: Natural ordering produces O(n^2) fill,
        // while AMD puts node 0 last for O(n) fill!
        let n = 64usize;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_ind = Vec::new();
        row_ptr.push(0);
        for i in 0..n {
            if i == 0 {
                for j in 0..n {
                    col_ind.push(j as i32);
                }
            } else {
                col_ind.push(0);
                col_ind.push(i as i32);
            }
            row_ptr.push(col_ind.len() as i32);
        }
        let nat = SymbolicCholesky::analyze(n, &row_ptr, &col_ind, Ordering::Natural).unwrap();
        let amd = SymbolicCholesky::analyze(n, &row_ptr, &col_ind, Ordering::Amd).unwrap();
        assert_eq!(nat.nnz_l(), n * (n + 1) / 2);
        assert_eq!(amd.nnz_l(), 2 * n - 1);
    }

    #[test]
    fn lower_only_and_full_csr_produce_identical_symbolic_factor() {
        let (n, rp_full, ci_full) = poisson_2d_csr(10, 10);
        let mut rp_lo = vec![0i32];
        let mut ci_lo = Vec::new();
        for r in 0..n {
            for &c in &ci_full[rp_full[r] as usize..rp_full[r + 1] as usize] {
                if c as usize <= r {
                    ci_lo.push(c);
                }
            }
            rp_lo.push(ci_lo.len() as i32);
        }
        let s_full = SymbolicCholesky::analyze(n, &rp_full, &ci_full, Ordering::Amd).unwrap();
        let s_lo = SymbolicCholesky::analyze(n, &rp_lo, &ci_lo, Ordering::Amd).unwrap();
        assert_eq!(s_full.nnz_l(), s_lo.nnz_l());
        assert_eq!(s_full.num_supernodes(), s_lo.num_supernodes());
        assert_eq!(s_full.a_to_l_dst.len(), s_lo.a_to_l_dst.len());
    }
}
