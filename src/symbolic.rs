//! CPU symbolic analysis for supernodal/multifrontal sparse symmetric factorization.
//!
//! Performs the sparsity-pattern-only analysis phase shared by [`crate::SparseCholesky`],
//! [`crate::SparseLdlt`], and related solvers, enabling an **analyze-once, refactorize-many**
//! workflow for nonlinear PDEs, Levenberg–Marquardt optimization, interior-point methods, and
//! implicit time-stepping where the sparsity pattern remains fixed while numeric values change:
//!
//! 1. **Fill-reducing ordering**: computes `P` via [`Ordering::Amd`],
//!    [`Ordering::NestedDissection`], [`Ordering::Rcm`], [`Ordering::Natural`], or
//!    [`Ordering::Custom`] (with [`Ordering::Colamd`] falling back to AMD for symmetric patterns).
//! 2. **Elimination tree & post-ordering**: builds the elimination tree (`etree`) via Liu's
//!    path-compressed algorithm ([`elimination_tree`]) and computes an iterative DFS post-ordering
//!    ([`postorder_etree`]) so that every subtree occupies a contiguous column range.
//! 3. **Exact column counts**: computes the exact structural non-zero count per column of the
//!    Cholesky factor `L` in near-linear time using the Gilbert–Ng–Peyton algorithm
//!    ([`column_counts`]).
//! 4. **Fundamental supernodes & relaxed amalgamation**: groups consecutive columns with identical
//!    sparsity structure into fundamental supernodes and merges adjacent child-parent supernodes
//!    according to [`SupernodeConfig`] (Ashcraft & Grimes 1989) while preserving the multifrontal
//!    subset invariant `U_c ⊆ R_{parent(c)}`.
//! 5. **GPU execution schedule**: precomputes elimination-tree level schedules, static
//!    liveness-packed contribution-block offsets (zero GPU allocations during numeric
//!    factorization), conflict-free child-rank extend-add batches, CSR-to-`L` scatter maps, and
//!    atomic-free forward-solve gather tables.

use std::collections::{HashMap, HashSet};

use crate::error::{LibreSparseError, Result};
use crate::ordering::{Ordering, amd_order};

const NONE: usize = usize::MAX;

/// Tuning parameters for relaxed supernode amalgamation during [`SymbolicCholesky`] analysis.
///
/// Fundamental supernodes capture columns with strictly identical lower-triangular sparsity
/// patterns, but near the leaves of an elimination tree these supernodes are often only 1–4
/// columns wide. Relaxed amalgamation (Ashcraft & Grimes 1989) merges a contiguous child
/// supernode `s` into its parent `p` when doing so introduces only a small number of explicit
/// zeros, increasing panel width for GPU BLAS-3 (`TRSM`/`SYRK`/`GEMM`) utilization at the cost of
/// modest extra floating-point work.
#[derive(Debug, Clone, Copy)]
pub struct SupernodeConfig {
    /// Unconditionally merge contiguous child supernode `s` into its parent `p` if the merge
    /// introduces at most this many new explicit zeros (default: `8`).
    pub max_amalg_zeros: usize,
    /// Target minimum supernode column width (default: `8`). Contiguous child-parent pairs whose
    /// combined column count is at most `relax_cols` are merged to improve GPU BLAS-3 panel
    /// efficiency.
    pub relax_cols: usize,
    /// Hard upper bound on the number of pivot columns in any amalgamated supernode (default:
    /// `256`). Keeps frontal panels cache-resident and preserves inter-supernode parallelism.
    pub max_snode_cols: usize,
    /// Maximum allowed cumulative ratio of explicit zeros to total lower-triangular panel entries
    /// after merging (default: `0.05`). Bounds cumulative zero bloat across chained merges.
    pub max_fill_ratio: f64,
}

impl Default for SupernodeConfig {
    fn default() -> Self {
        Self {
            max_amalg_zeros: 8,
            relax_cols: 8,
            max_snode_cols: 256,
            max_fill_ratio: 0.05,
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

/// Precomputed CPU symbolic factorization plan for sparse symmetric direct solvers
/// (`P A Pᵀ = L Lᵀ` or `P A Pᵀ = L D Lᵀ`).
///
/// Encapsulates the fill-reducing + post-ordered permutation, supernodal row structure,
/// elimination-tree level schedule, static contribution-block workspace layout, extend-add
/// batches, and CSR-to-factor scatter tables. Built once per sparsity pattern and reused across
/// arbitrarily many numeric factorizations in [`crate::SparseCholesky`] or [`crate::SparseLdlt`]
/// (e.g., across Newton/Levenberg–Marquardt steps, interior-point iterations, or implicit time
/// steps).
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
    /// `1` if the mapped CSR entry came from the strict upper triangle of `P A Pᵀ` and was
    /// reflected across the diagonal into the lower triangle (requiring complex conjugation for
    /// Hermitian matrices); `0` otherwise.
    pub(crate) a_to_l_conj: Vec<u32>,
    pub(crate) l_total_elems: usize,
    pub(crate) cb_workspace_elems: usize,
    pub(crate) max_fwd_work_len: usize,
    pub(crate) max_front_size: usize,
    pub(crate) nnz_l_true: usize,
    /// Number of trailing uneliminated Schur-complement columns (`0` for standard full Cholesky/LDLᵀ).
    /// When `> 0`, the final supernode `snodes[ns - 1]` covers `[n - schur_dim .. n)` on its own
    /// dedicated top level `level_snodes[num_levels - 1]` and receives child extend-add updates
    /// without being factorized.
    pub(crate) schur_dim: usize,
}

impl SymbolicCholesky {
    /// Run symbolic analysis on a square 0-based CSR sparsity pattern with default
    /// [`SupernodeConfig`] amalgamation settings.
    ///
    /// Computes the fill-reducing permutation `P`, elimination tree, DFS post-ordering, exact
    /// Gilbert–Ng–Peyton column counts, fundamental supernodes, relaxed supernode amalgamation,
    /// static contribution-block workspace packing, and GPU level schedules.
    ///
    /// Accepts full symmetric CSR, lower-triangular CSR, or upper-triangular CSR; the undirected
    /// adjacency graph of `A + Aᵀ` is constructed automatically and every unordered entry of the
    /// lower triangle of `P A Pᵀ` is mapped exactly once without double-counting.
    ///
    /// # References
    /// - J. W. H. Liu (1990), *The Role of Elimination Trees in Sparse Factorization*, SIAM J.
    ///   Matrix Anal. Appl. 11(1), pp. 134–172.
    /// - J. R. Gilbert, E. G. Ng & B. W. Peyton (1994), *An Efficient Algorithm to Compute Row
    ///   and Column Counts for Sparse Cholesky Factorization*, SIAM J. Matrix Anal. Appl. 15(4),
    ///   pp. 1075–1091.
    /// - C. Ashcraft & R. Grimes (1989), *The Influence of Relaxed Supernode Partitions on the
    ///   Multifrontal Method*, ACM Trans. Math. Softw. 15(4), pp. 291–309.
    ///
    /// # Parameters
    /// - `n`: Matrix dimension (`A` is `n × n`).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1` (non-decreasing, starting at
    ///   `0`).
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]`, with entries in `0..n`.
    ///   May store full symmetric, lower-triangular, or upper-triangular structure.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]). [`Ordering::Colamd`]
    ///   falls back to [`Ordering::Amd`] for symmetric patterns.
    ///
    /// # Returns
    /// A [`SymbolicCholesky`] factorization plan ready to instantiate [`crate::SparseCholesky`] or
    /// [`crate::SparseLdlt`].
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr` or `col_ind` violates 0-based CSR structure
    ///   or contains out-of-bounds indices.
    /// - [`LibreSparseError::DimensionMismatch`] if `ordering` is [`Ordering::Custom`] with length
    ///   `!= n`.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is [`Ordering::Custom`] and is not a
    ///   valid bijection of `0..n`.
    pub fn analyze(n: usize, row_ptr: &[i32], col_ind: &[i32], ordering: Ordering) -> Result<Self> {
        Self::analyze_with_config(n, row_ptr, col_ind, ordering, SupernodeConfig::default())
    }

    /// Run symbolic analysis on a square 0-based CSR sparsity pattern with custom
    /// [`SupernodeConfig`] supernode amalgamation parameters.
    ///
    /// Identical to [`Self::analyze`], except callers can tune relaxed amalgamation thresholds
    /// (`max_amalg_zeros`, `relax_cols`, `max_snode_cols`, `max_fill_ratio`) to trade off explicit
    /// zero storage against wider BLAS-3 supernodal panels on the target GPU.
    ///
    /// # References
    /// - J. W. H. Liu (1990), *The Role of Elimination Trees in Sparse Factorization*, SIAM J.
    ///   Matrix Anal. Appl. 11(1), pp. 134–172.
    /// - J. R. Gilbert, E. G. Ng & B. W. Peyton (1994), *An Efficient Algorithm to Compute Row
    ///   and Column Counts for Sparse Cholesky Factorization*, SIAM J. Matrix Anal. Appl. 15(4),
    ///   pp. 1075–1091.
    /// - C. Ashcraft & R. Grimes (1989), *The Influence of Relaxed Supernode Partitions on the
    ///   Multifrontal Method*, ACM Trans. Math. Softw. 15(4), pp. 291–309.
    ///
    /// # Parameters
    /// - `n`: Matrix dimension (`A` is `n × n`).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1` (non-decreasing, starting at
    ///   `0`).
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]`, with entries in `0..n`.
    ///   May store full symmetric, lower-triangular, or upper-triangular structure.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]). [`Ordering::Colamd`]
    ///   falls back to [`Ordering::Amd`] for symmetric patterns.
    /// - `config`: Relaxed supernode amalgamation tuning parameters ([`SupernodeConfig`]).
    ///
    /// # Returns
    /// A [`SymbolicCholesky`] factorization plan ready to instantiate [`crate::SparseCholesky`] or
    /// [`crate::SparseLdlt`].
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr` or `col_ind` violates 0-based CSR structure
    ///   or contains out-of-bounds indices.
    /// - [`LibreSparseError::DimensionMismatch`] if `ordering` is [`Ordering::Custom`] with length
    ///   `!= n`.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is [`Ordering::Custom`] and is not a
    ///   valid bijection of `0..n`.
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
                a_to_l_conj: Vec::new(),
                l_total_elems: 0,
                cb_workspace_elems: 0,
                max_fwd_work_len: 0,
                max_front_size: 0,
                nnz_l_true: 0,
                schur_dim: 0,
            });
        }

        // 1. Build symmetric undirected adjacency list (no self-loops, sorted & deduplicated).
        let adj = build_symmetric_adjacency(n, row_ptr, col_ind);

        // 2. Compute fill-reducing ordering.
        let perm_initial = match ordering {
            Ordering::Auto => crate::ordering::auto_symmetric_order(n, &adj),
            Ordering::Natural => (0..n).collect(),
            Ordering::Amd | Ordering::Colamd => amd_order(n, &adj),
            Ordering::NestedDissection => crate::ordering::nested_dissection_order(n, &adj),
            Ordering::Rcm => crate::ordering::rcm_order(n, &adj),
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

        // Fundamental supernode grouping (Liu–Ng–Peyton): merge j with j+1 when parent[j] == j+1,
        // col_cnt[j] == col_cnt[j+1] + 1 (zero extra fill), and j+1 has only one elimination-tree
        // child (so a branching separator is never merged into its rightmost subtree).
        let mut etree_nchild = vec![0usize; n];
        for &p in &parent {
            if p != NONE {
                etree_nchild[p] += 1;
            }
        }
        let mut snode_of_col = vec![0usize; n];
        let mut raw_starts = Vec::new();
        let mut raw_ncols = Vec::new();
        {
            let mut j = 0usize;
            while j < n {
                let s = raw_starts.len();
                let start = j;
                snode_of_col[j] = s;
                while j + 1 < n
                    && parent[j] == j + 1
                    && col_cnt[j] == col_cnt[j + 1] + 1
                    && etree_nchild[j + 1] == 1
                {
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
            amalgamate_supernodes(raw_starts, raw_ncols, raw_parent, raw_rows, config, NONE);
        let ns = final_starts.len();

        // Rebuild children lists & compute elimination-tree levels (bottom-up).
        let mut children = vec![Vec::<usize>::new(); ns];
        for s in 0..ns {
            if final_parent[s] != NONE {
                children[final_parent[s]].push(s);
            }
        }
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

        Ok(Self::finalize_symbolic(
            n,
            nnz_a,
            row_ptr,
            col_ind,
            perm,
            inv_perm,
            final_starts,
            final_ncols,
            final_parent,
            final_rows,
            children,
            snode_level,
            num_levels,
            nnz_l_true,
            0,
        ))
    }

    /// Constrained-ordering multifrontal symbolic analysis for symmetric Schur complement mode.
    ///
    /// Orders interior DOFs `interior_indices` (`0..n1`) first using `ordering` on the induced
    /// `A_11` subgraph (post-ordered strictly within `0..n1`), and pins `schur_indices` (`n1..n`)
    /// last in exact caller order as a single uneliminated root supernode `s_root = ns - 1` on its
    /// own dedicated top level `num_levels - 1`. All interior supernodes connected to `I_2`
    /// extend-add their contribution blocks directly into `s_root`, yielding the exact lower
    /// triangle of `S = A_22 - A_21 A_11^{-1} A_12` without materializing a dense `n1 × n2` RHS.
    pub(crate) fn analyze_schur_with_config(
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        interior_indices: &[usize],
        schur_indices: &[usize],
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        validate_csr_pattern(n, row_ptr, col_ind)?;
        let nnz_a = row_ptr[n] as usize;
        let n1 = interior_indices.len();
        let n2 = schur_indices.len();
        debug_assert_eq!(n1 + n2, n);
        debug_assert!(n1 > 0 && n2 > 0);

        // 1. Build full symmetric undirected adjacency and induced A_11 adjacency.
        let adj = build_symmetric_adjacency(n, row_ptr, col_ind);
        let mut orig_to_i1 = vec![NONE; n];
        for (idx1, &orig) in interior_indices.iter().enumerate() {
            orig_to_i1[orig] = idx1;
        }
        let mut adj_11 = vec![Vec::<usize>::new(); n1];
        for (u1, &orig_u) in interior_indices.iter().enumerate() {
            for &orig_v in &adj[orig_u] {
                let v1 = orig_to_i1[orig_v];
                if v1 != NONE {
                    adj_11[u1].push(v1);
                }
            }
            adj_11[u1].sort_unstable();
        }

        // 2. Compute halo-aware constrained fill-reducing ordering strictly on interior block A_11,
        //    retaining Schur boundary neighbors `I_2` as uneliminated halo vertices so interior
        //    vertices adjacent to `I_2` preserve their true external degree and are eliminated after
        //    strictly interior vertices. For `Ordering::Auto`, also evaluate the ND heuristic on the
        //    full graph `A` so removing `n2` Schur DOFs does not push a mesh just below the ND
        //    threshold into a taller AMD tree.
        let perm_11_init: Vec<usize> = match ordering {
            Ordering::Auto => {
                let use_nd = (n1 >= 4_096
                    && crate::ordering::should_use_nested_dissection(n, &adj))
                    || crate::ordering::should_use_nested_dissection(n1, &adj_11);
                let orig_perm = if use_nd {
                    crate::ordering::nested_dissection_order_subset(n, &adj, interior_indices)
                } else {
                    crate::ordering::amd_order_subset_with_halo(n, &adj, interior_indices)
                };
                orig_perm.into_iter().map(|u| orig_to_i1[u]).collect()
            }
            Ordering::Natural => (0..n1).collect(),
            Ordering::Amd | Ordering::Colamd => {
                crate::ordering::amd_order_subset_with_halo(n, &adj, interior_indices)
                    .into_iter()
                    .map(|u| orig_to_i1[u])
                    .collect()
            }
            Ordering::NestedDissection => {
                crate::ordering::nested_dissection_order_subset(n, &adj, interior_indices)
                    .into_iter()
                    .map(|u| orig_to_i1[u])
                    .collect()
            }
            Ordering::Rcm => crate::ordering::rcm_order(n1, &adj_11),
            Ordering::Custom(p) => {
                validate_permutation(n1, &p)?;
                p
            }
        };

        // 3. Post-order A_11's elimination tree strictly within 0..n1 so interior and Schur
        //    columns never interleave, then append schur_indices verbatim at [n1..n).
        let inv_11_init = invert_permutation(&perm_11_init);
        let parent_11_init = elimination_tree(n1, &adj_11, &perm_11_init, &inv_11_init);
        let post_11 = postorder_etree(n1, &parent_11_init);

        let mut perm_11 = vec![0usize; n1];
        for i in 0..n1 {
            perm_11[i] = perm_11_init[post_11[i]];
        }
        let inv_11 = invert_permutation(&perm_11);
        let parent_11 = elimination_tree(n1, &adj_11, &perm_11, &inv_11);

        let mut perm = Vec::with_capacity(n);
        for &u1 in &perm_11 {
            perm.push(interior_indices[u1]);
        }
        perm.extend_from_slice(schur_indices);
        let inv_perm = invert_permutation(&perm);

        // Full lower adjacency under constrained perm (interior cols include both interior & Schur rows).
        let lower_adj = build_ordered_lower_adjacency(n, &adj, &perm, &inv_perm);

        // Propagate which interior subtrees connect to any Schur vertex (>= n1).
        let mut touches_schur = vec![false; n1];
        for j in 0..n1 {
            if lower_adj[j].iter().any(|&r| r >= n1) {
                touches_schur[j] = true;
            }
            if touches_schur[j] && parent_11[j] != NONE {
                touches_schur[parent_11[j]] = true;
            }
        }

        // Constrained elimination tree: interior non-roots keep parent_11[j]; interior roots that
        // connect to I_2 attach to column n1 (the forced Schur root supernode); disconnected
        // interior roots remain NONE.
        let mut parent = vec![NONE; n1];
        for j in 0..n1 {
            if parent_11[j] != NONE {
                parent[j] = parent_11[j];
            } else if touches_schur[j] {
                parent[j] = n1;
            }
        }

        // 4. Exact Gilbert–Ng–Peyton column counts on interior columns 0..n1 (O(nnz) time & O(n) space).
        let col_cnt = column_counts_prefix(n, n1, &parent, &lower_adj);
        let nnz_l_true: usize = col_cnt.iter().sum::<usize>() + n2 * (n2 + 1) / 2;

        // Fundamental supernodes strictly within 0..n1 (Liu–Ng–Peyton), plus one forced
        // uneliminated root supernode covering [n1..n).
        let mut etree_nchild = vec![0usize; n1];
        for &p in &parent[..n1] {
            if p < n1 {
                etree_nchild[p] += 1;
            }
        }
        let mut snode_of_col = vec![0usize; n];
        let mut raw_starts = Vec::new();
        let mut raw_ncols = Vec::new();
        {
            let mut j = 0usize;
            while j < n1 {
                let s = raw_starts.len();
                let start = j;
                snode_of_col[j] = s;
                while j + 1 < n1
                    && parent[j] == j + 1
                    && col_cnt[j] == col_cnt[j + 1] + 1
                    && etree_nchild[j + 1] == 1
                {
                    j += 1;
                    snode_of_col[j] = s;
                }
                raw_starts.push(start);
                raw_ncols.push(j - start + 1);
                j += 1;
            }
        }
        let raw_schur_snode = raw_starts.len();
        snode_of_col[n1..n].fill(raw_schur_snode);
        raw_starts.push(n1);
        raw_ncols.push(n2);
        let num_raw = raw_starts.len();

        let mut raw_parent = vec![NONE; num_raw];
        let mut raw_children = vec![Vec::<usize>::new(); num_raw];
        for s in 0..raw_schur_snode {
            let last_col = raw_starts[s] + raw_ncols[s] - 1;
            let p_col = parent[last_col];
            if p_col != NONE {
                let ps = snode_of_col[p_col];
                raw_parent[s] = ps;
                raw_children[ps].push(s);
            }
        }

        // 5. Exact row sets bottom-up for interior supernodes; full [n1..n) for Schur root.
        let mut raw_rows: Vec<Vec<usize>> = vec![Vec::new(); num_raw];
        let mut mark = vec![NONE; n];
        for s in 0..raw_schur_snode {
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
            rows[raw_ncols[s]..].sort_unstable();
            raw_rows[s] = rows;
        }
        raw_rows[raw_schur_snode] = (n1..n).collect();

        // 6. Relaxed amalgamation strictly within interior supernodes (never merges into [n1..n)).
        let (final_starts, final_ncols, final_parent, final_rows) =
            amalgamate_supernodes(raw_starts, raw_ncols, raw_parent, raw_rows, config, n1);
        let ns = final_starts.len();
        let schur_snode = ns - 1;
        debug_assert_eq!(final_starts[schur_snode], n1);
        debug_assert_eq!(final_ncols[schur_snode], n2);
        debug_assert_eq!(final_rows[schur_snode].len(), n2);
        debug_assert_eq!(final_parent[schur_snode], NONE);

        // 7. Assign levels to interior supernodes, then place s_root on its own dedicated final level.
        let mut children = vec![Vec::<usize>::new(); ns];
        for s in 0..ns {
            if final_parent[s] != NONE {
                children[final_parent[s]].push(s);
            }
        }
        let mut snode_level = vec![0usize; ns];
        let mut num_interior_levels = 0usize;
        for s in 0..schur_snode {
            let mut lvl = 0usize;
            for &ch in &children[s] {
                lvl = lvl.max(snode_level[ch] + 1);
            }
            snode_level[s] = lvl;
            num_interior_levels = num_interior_levels.max(lvl + 1);
        }
        snode_level[schur_snode] = num_interior_levels;
        let num_levels = num_interior_levels + 1;

        Ok(Self::finalize_symbolic(
            n,
            nnz_a,
            row_ptr,
            col_ind,
            perm,
            inv_perm,
            final_starts,
            final_ncols,
            final_parent,
            final_rows,
            children,
            snode_level,
            num_levels,
            nnz_l_true,
            n2,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_symbolic(
        n: usize,
        nnz_a: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        perm: Vec<usize>,
        inv_perm: Vec<usize>,
        final_starts: Vec<usize>,
        final_ncols: Vec<usize>,
        final_parent: Vec<usize>,
        final_rows: Vec<Vec<usize>>,
        children: Vec<Vec<usize>>,
        snode_level: Vec<usize>,
        num_levels: usize,
        nnz_l_true: usize,
        schur_dim: usize,
    ) -> Self {
        let ns = final_starts.len();

        let mut col_to_snode = vec![0usize; n];
        for s in 0..ns {
            let start = final_starts[s];
            let end = start + final_ncols[s];
            col_to_snode[start..end].fill(s);
        }

        let mut level_snodes = vec![Vec::<usize>::new(); num_levels];
        for (s, &lvl) in snode_level.iter().enumerate() {
            level_snodes[lvl].push(s);
        }

        // 8. Static contribution-block liveness workspace packing (zero GPU allocs during factorize).
        let (cb_offsets, cb_workspace_elems) = pack_contribution_blocks(
            ns,
            &final_ncols,
            &final_rows,
            &final_parent,
            &snode_level,
            &level_snodes,
        );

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
        let (a_to_l_src, a_to_l_dst, a_to_l_conj) = build_a_to_l_scatter_map(
            n,
            row_ptr,
            col_ind,
            &inv_perm,
            &col_to_snode,
            &snodes,
            &final_rows,
        );

        Self {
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
            a_to_l_conj,
            l_total_elems,
            cb_workspace_elems,
            max_fwd_work_len,
            max_front_size,
            nnz_l_true,
            schur_dim,
        }
    }

    /// Return the matrix dimension `n` of the analyzed `n × n` symmetric matrix `A`.
    ///
    /// # Parameters
    /// - `&self`: The precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Returns
    /// The number of rows/columns `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Return the number of stored non-zeros in the analyzed CSR matrix `A`.
    ///
    /// # Parameters
    /// - `&self`: The precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Returns
    /// The input CSR entry count `nnz(A)` (`row_ptr[n]`).
    #[inline]
    pub fn nnz_a(&self) -> usize {
        self.nnz_a
    }

    /// Return the exact structural non-zero count in the lower-triangular Cholesky factor `L`
    /// prior to relaxed supernode amalgamation.
    ///
    /// Computed via the Gilbert–Ng–Peyton [`column_counts`] algorithm as the sum of exact column
    /// counts across all `n` columns.
    ///
    /// # Parameters
    /// - `&self`: The precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Returns
    /// Exact number of structural non-zeros in `L` (including the diagonal).
    #[inline]
    pub fn nnz_l(&self) -> usize {
        self.nnz_l_true
    }

    /// Return the total number of dense scalar elements stored across all amalgamated supernode
    /// panels of `L` on the GPU.
    ///
    /// Always satisfies `supernodal_l_elems() >= nnz_l()` because amalgamated panels store dense
    /// rectangles (including upper-triangle padding within diagonal blocks and any explicit zeros
    /// introduced by relaxed supernode amalgamation).
    ///
    /// # Parameters
    /// - `&self`: The precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Returns
    /// Total element count of the flat GPU supernodal factor buffer `l_values`.
    #[inline]
    pub fn supernodal_l_elems(&self) -> usize {
        self.l_total_elems
    }

    /// Return the number of amalgamated supernodes in the elimination tree.
    ///
    /// # Parameters
    /// - `&self`: The precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Returns
    /// Count of supernodes after relaxed amalgamation (`<= dim()`).
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.snodes.len()
    }

    /// Return the number of parallel elimination-tree levels.
    ///
    /// Supernodes within the same level are mutually independent and can be factored concurrently
    /// on the GPU. Shallower trees (e.g., from [`Ordering::NestedDissection`]) expose higher
    /// inter-supernode parallelism.
    ///
    /// # Parameters
    /// - `&self`: The precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Returns
    /// Depth (level count) of the supernodal elimination tree.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.level_snodes.len()
    }

    /// Return the maximum frontal matrix dimension across all supernodes.
    ///
    /// # Parameters
    /// - `&self`: The precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Returns
    /// Maximum `nrows` of any supernode panel in the elimination tree.
    #[inline]
    pub fn max_front_size(&self) -> usize {
        self.max_front_size
    }

    /// Return the peak static contribution-block workspace size in scalar elements.
    ///
    /// Computed by liveness-based interval packing across elimination-tree levels so numeric
    /// factorization performs zero dynamic GPU allocations.
    ///
    /// # Parameters
    /// - `&self`: The precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Returns
    /// Required element capacity of the reusable GPU contribution-block workspace buffer.
    #[inline]
    pub fn workspace_elems(&self) -> usize {
        self.cb_workspace_elems
    }

    /// Return the composed fill-reducing and post-ordered permutation `perm`.
    ///
    /// Maps each ordered (post-ordered elimination) index `i` to its original matrix index
    /// `perm[i]`, defining `P` in `P A Pᵀ = L Lᵀ` or `P A Pᵀ = L D Lᵀ`.
    ///
    /// # Parameters
    /// - `&self`: The precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Returns
    /// Slice of length `dim()` containing a permutation of `0..dim()`.
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Return the inverse of [`Self::perm`].
    ///
    /// Maps each original matrix index `orig` to its ordered elimination index `inv_perm[orig]`,
    /// satisfying `inv_perm[perm[i]] == i`.
    ///
    /// # Parameters
    /// - `&self`: The precomputed [`SymbolicCholesky`] plan.
    ///
    /// # Returns
    /// Slice of length `dim()` containing the inverse permutation of `0..dim()`.
    #[inline]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }
}

// ============================================================================
// Validation & Graph Helpers
// ============================================================================

pub(crate) fn validate_csr_pattern(n: usize, row_ptr: &[i32], col_ind: &[i32]) -> Result<()> {
    validate_rect_csr_pattern(n, n, row_ptr, col_ind)
}

pub(crate) fn validate_rect_csr_pattern(
    nrows: usize,
    ncols: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
) -> Result<()> {
    if row_ptr.len() != nrows + 1 {
        return Err(LibreSparseError::InvalidCsr(format!(
            "Symbolic analysis: row_ptr length {} != nrows + 1 ({})",
            row_ptr.len(),
            nrows + 1
        )));
    }
    if row_ptr[0] != 0 {
        return Err(LibreSparseError::InvalidCsr(format!(
            "Symbolic analysis: row_ptr[0] must be 0, got {}",
            row_ptr[0]
        )));
    }
    for i in 0..nrows {
        if row_ptr[i + 1] < row_ptr[i] {
            return Err(LibreSparseError::InvalidCsr(format!(
                "Symbolic analysis: row_ptr not non-decreasing at row {}",
                i
            )));
        }
    }
    let nnz = row_ptr[nrows] as usize;
    if col_ind.len() != nnz {
        return Err(LibreSparseError::InvalidCsr(format!(
            "Symbolic analysis: col_ind length {} != row_ptr[nrows] ({})",
            col_ind.len(),
            nnz
        )));
    }
    for (k, &c) in col_ind.iter().enumerate() {
        if c < 0 || (c as usize) >= ncols {
            return Err(LibreSparseError::InvalidCsr(format!(
                "Symbolic analysis: col_ind[{k}] = {c} out of bounds for ncols = {ncols}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_permutation(n: usize, perm: &[usize]) -> Result<()> {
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

pub(crate) fn invert_permutation(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; perm.len()];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        inv[old_idx] = new_idx;
    }
    inv
}

pub(crate) fn build_symmetric_adjacency(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
) -> Vec<Vec<usize>> {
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
// Elimination Tree, Post-Ordering, Column Counts & Supernode Amalgamation
// ============================================================================

/// Compute the elimination tree (`etree`) of a permuted symmetric matrix `P A Pᵀ` using Liu's
/// path-compressed algorithm in `O(nnz · α(n))` time.
///
/// The elimination tree encodes column dependencies during Cholesky and `L D Lᵀ` factorization:
/// `parent[j]` is the smallest row index `i > j` with a structural non-zero in column `j` of the
/// factor `L` (or `usize::MAX` if column `j` is a root of a tree in the elimination forest).
///
/// # References
/// - J. W. H. Liu (1990), *The Role of Elimination Trees in Sparse Factorization*, SIAM J. Matrix
///   Anal. Appl. 11(1), pp. 134–172.
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM, Chapter 4.
///
/// # Parameters
/// - `n`: Matrix dimension (`A` is `n × n`).
/// - `adj`: Symmetric, self-loop-free undirected adjacency list of `A` in original coordinates
///   (length `n`).
/// - `perm`: Fill-reducing permutation slice of length `n` (`ordered_idx -> original_idx`).
/// - `inv_perm`: Inverse permutation slice of length `n` (`original_idx -> ordered_idx`).
///
/// # Returns
/// A vector `parent` of length `n` in ordered coordinates, where `parent[j]` is the elimination
/// tree parent of column `j` (`parent[j] > j`), or `usize::MAX` when `j` is a root.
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

/// Compute an iterative depth-first post-ordering of an elimination tree (or forest).
///
/// Reorders the nodes of the elimination tree without changing fill-in so that the descendants of
/// every node `j` form a contiguous index interval ending at `j`. This contiguity is required for
/// fundamental supernode detection, relaxed supernode amalgamation, and compact multifrontal
/// contribution-block stacks.
///
/// # References
/// - J. W. H. Liu (1990), *The Role of Elimination Trees in Sparse Factorization*, SIAM J. Matrix
///   Anal. Appl. 11(1), pp. 134–172.
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM, Section 4.4.
///
/// # Parameters
/// - `n`: Number of nodes in the elimination forest.
/// - `parent`: Elimination tree parent array of length `n` (as returned by [`elimination_tree`]),
///   with `usize::MAX` denoting tree roots.
///
/// # Returns
/// A permutation `post` of `0..n` where post-ordered position `k` corresponds to previous tree
/// node `post[k]`.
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

/// Compute exact structural column non-zero counts of the Cholesky factor `L` in `O(nnz · α(n))`
/// time using the Gilbert–Ng–Peyton skeleton-graph algorithm.
///
/// Evaluates the number of structural non-zeros in every column `j` of `L` (including the
/// diagonal) without forming the factor's nonzero pattern. Uses path-compressed disjoint-set
/// least-common-ancestor (LCA) queries to identify skeleton-graph leaves and propagates column
/// weights bottom-up in post-order.
///
/// # References
/// - J. R. Gilbert, E. G. Ng & B. W. Peyton (1994), *An Efficient Algorithm to Compute Row and
///   Column Counts for Sparse Cholesky Factorization*, SIAM J. Matrix Anal. Appl. 15(4),
///   pp. 1075–1091.
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM, Algorithm 4.10.
///
/// # Parameters
/// - `n`: Matrix dimension (`A` is `n × n`).
/// - `parent`: Post-ordered elimination tree parent array of length `n` (`usize::MAX` = root).
/// - `lower_adj`: Strictly lower-triangular adjacency lists of `P A Pᵀ` in **post-ordered**
///   coordinates (`lower_adj[j]` holds row indices `i > j` in column `j`).
///
/// # Returns
/// A vector `col_cnt` of length `n` where `col_cnt[j] >= 1` is the exact number of structural
/// non-zeros in column `j` of `L` (including the diagonal entry `(j, j)`).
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

/// Exact Gilbert–Ng–Peyton column counts on the interior prefix `0..n1` of a constrained Schur
/// factorization where interior roots connected to `[n1..n)` attach to virtual root `n1`.
///
/// Runs in `O(nnz(A) · α(n1) + n)` time and `O(n)` memory without materializing a dense clique on
/// `[n1..n)`.
fn column_counts_prefix(
    n: usize,
    n1: usize,
    parent: &[usize],
    lower_adj: &[Vec<usize>],
) -> Vec<usize> {
    let mut first = vec![NONE; n1];
    for j in 0..n1 {
        let mut r = j;
        while r < n1 && first[r] == NONE {
            first[r] = j;
            r = parent[r];
        }
    }

    let mut uf_parent: Vec<usize> = (0..=n1).collect();
    let mut uf_ancestor: Vec<usize> = (0..=n1).collect();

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

    let mut delta = vec![0isize; n1 + 1];
    for j in 0..n1 {
        delta[j] = if first[j] == j { 1 } else { 0 };
    }
    let mut max_first = vec![NONE; n];
    let mut prev_leaf = vec![NONE; n];

    for j in 0..n1 {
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
        let p = parent[j];
        if p != NONE {
            debug_assert!(p <= n1);
            let rj = find(j, &mut uf_parent);
            let rp = find(p, &mut uf_parent);
            uf_parent[rj] = rp;
            uf_ancestor[rp] = p;
        }
    }

    let mut col_cnt = vec![0usize; n1];
    for j in 0..n1 {
        let cnt = delta[j];
        debug_assert!(cnt >= 1, "column count must be >= 1 at col {j}, got {cnt}");
        col_cnt[j] = cnt as usize;
        let p = parent[j];
        if p < n1 {
            delta[p] += cnt - 1;
        }
    }
    col_cnt
}

/// Relaxed supernode amalgamation preserving contiguous post-ordered columns and the
/// multifrontal subset invariant `U_c ⊆ R_{parent(c)}`.
///
/// Any supernode with `starts[p] >= protected_col_start` (used for the forced uneliminated Schur
/// root supernode) is never merged with its children.
fn amalgamate_supernodes(
    raw_starts: Vec<usize>,
    raw_ncols: Vec<usize>,
    raw_parent: Vec<usize>,
    raw_rows: Vec<Vec<usize>>,
    config: SupernodeConfig,
    protected_col_start: usize,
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
    let mut child_cnt = vec![0usize; num_raw];
    for &p in &parent {
        if p != NONE {
            child_cnt[p] += 1;
        }
    }
    // Cap relaxed amalgamation into branching parents (num_children > 1): small leaf-level merges
    // still coalesce tiny panels, while large sub-separators stay separate instead of serializing
    // into their parent separator and inflating root-panel FLOPs / blowing SMEM limits.
    let branch_amalg_cap = (config.relax_cols.saturating_mul(4)).max(32);
    // Exact lower-triangular nonzeros per supernode (used to bound cumulative explicit-zero
    // bloat across chained merges instead of only checking the last incremental step).
    let mut true_nz: Vec<usize> = (0..num_raw)
        .map(|s| {
            let nc = ncols[s];
            let nr = rows[s].len();
            nc * nr - nc * (nc - 1) / 2
        })
        .collect();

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

        // Never merge an interior supernode into a protected Schur root supernode.
        if starts[p] >= protected_col_start {
            continue;
        }

        // Columns must be strictly contiguous: s ends right where p starts.
        if starts[s] + ncols[s] != starts[p] {
            continue;
        }

        let merged_cols = ncols[s] + ncols[p];
        if merged_cols > config.max_snode_cols {
            continue;
        }
        if child_cnt[p] > 1 && merged_cols > branch_amalg_cap {
            continue;
        }

        // Since U_s = rows[s][ncols[s]..] ⊆ rows[p], merged row set is simply
        // pivots(s) ++ rows[p], with size ncols[s] + rows[p].len().
        let merged_rows_len = ncols[s] + rows[p].len();
        let extra_zeros = ncols[s] * (rows[p].len() - (rows[s].len() - ncols[s]));
        let merged_lower = merged_cols * merged_rows_len - merged_cols * (merged_cols - 1) / 2;
        let merged_true_nz = true_nz[s] + true_nz[p];
        let cum_zeros = merged_lower.saturating_sub(merged_true_nz);

        let should_merge = extra_zeros <= config.max_amalg_zeros
            || merged_cols <= config.relax_cols
            || (cum_zeros as f64) <= config.max_fill_ratio * (merged_lower as f64);

        if should_merge {
            // Merge s into p.
            let mut new_rows = Vec::with_capacity(merged_rows_len);
            new_rows.extend_from_slice(&rows[s][..ncols[s]]);
            new_rows.extend_from_slice(&rows[p]);
            rows[p] = new_rows;
            starts[p] = starts[s];
            ncols[p] = merged_cols;
            true_nz[p] = merged_true_nz;
            child_cnt[p] = child_cnt[p] - 1 + child_cnt[s];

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
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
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
    let mut conj = Vec::with_capacity(nnz_a);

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
            let (r_lo, c_lo, needs_conj) = if r_ord >= c_ord {
                (r_ord, c_ord, 0u32)
            } else if !present.contains(&(c_orig, r_orig)) {
                (c_ord, r_ord, 1u32)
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
            conj.push(needs_conj);
        }
    }

    (src, dst, conj)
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
