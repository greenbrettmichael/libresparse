//! Sparse matrix equilibration and HSL MC64 maximum-product weighted bipartite matching.
//!
//! Diagonal scaling and row permutation preprocessing for hardening sparse direct solvers
//! ([`crate::SparseLu`], [`crate::SparseLdlt`]) and incomplete-factorization preconditioners on
//! severely ill-scaled, zero-diagonal, saddle-point / KKT, interior-point, and circuit-simulation
//! linear systems.
//!
//! # Provided Algorithms
//! - **[`mc64_matching`] / [`mc64_matching_csr`]**: Duff–Koster (1999, 2001) maximum-product
//!   weighted bipartite matching (HSL MC64 `job = 5`) solved in log-space via Dijkstra shortest
//!   augmenting paths with `O(|visited|)` sparse resets. Produces a row permutation `Q_r` and
//!   positive diagonal scalings `D_r`, `D_c` such that `|(Q_r D_r A D_c)_ii| = 1` on every matched
//!   diagonal and `|(Q_r D_r A D_c)_ij| ≤ 1` everywhere, plus Duff–Pralet symmetric scaling
//!   `D_s = sqrt(D_r D_c)` preserving matrix symmetry and Sylvester inertia.
//! - **[`equilibrate_csr`]**: GPU-native iterative equilibration with zero floating-point atomics
//!   across CUDA, Vulkan SPIR-V, and WebGPU/WGSL backends:
//!   - [`EquilibrationMethod::RuizInf`]: Ruiz l∞ equilibration (quadratically convergent).
//!   - [`EquilibrationMethod::RuizL2`]: Ruiz l₂ equilibration.
//!   - [`EquilibrationMethod::SinkhornL1`]: Sinkhorn–Knopp l₁ doubly-stochastic scaling.
//!   - [`EquilibrationMethod::Mc64`] and [`EquilibrationMethod::Mc64Ruiz`]: MC64 bipartite
//!     matching and dual scaling, optionally polished with GPU Ruiz l∞ sweeps.

use core::cmp::Ordering as CmpOrdering;
use core::mem::size_of;
use std::collections::BinaryHeap;

use cubecl::prelude::*;

use crate::blas1::inf_norm;
use crate::error::{LibreSparseError, Result};
use crate::ordering::build_permuted_csr_pattern;
use crate::spmm::csr_transpose;
use crate::symbolic::validate_csr_pattern;
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

const NONE: usize = usize::MAX;

/// Sparse matrix equilibration and diagonal-scaling strategy for [`equilibrate_csr`],
/// [`crate::SparseLu`], and [`crate::SparseLdlt`].
///
/// Equilibration computes positive diagonal matrices `D_r` and `D_c` (and optionally a row
/// permutation `Q_r` for MC64 variants) to transform `A` into a better-conditioned matrix
/// `Ã = D_r A D_c` or `Ã = Q_r D_r A D_c` before factorization or preconditioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EquilibrationMethod {
    /// No equilibration (`D_r = I`, `D_c = I`, `Q_r = I`).
    #[default]
    None,
    /// Ruiz l∞ iterative equilibration on GPU (Ruiz 2001).
    ///
    /// Iteratively divides rows and columns by the square roots of their current ∞-norms until
    /// `max_j |Ã_ij| ≈ 1` and `max_i |Ã_ij| ≈ 1` with quadratic convergence. Fast, robust default
    /// for poorly scaled PDE, optimization, and multiphysics matrices.
    RuizInf,
    /// Ruiz l₂ iterative equilibration on GPU (Ruiz 2001).
    ///
    /// Iteratively equilibrates Euclidean row and column 2-norms toward `1`, reducing the
    /// condition number in the 2-norm for least-squares and normal-equation problems.
    RuizL2,
    /// Sinkhorn–Knopp l₁ iterative equilibration on GPU.
    ///
    /// Iteratively scales rows and columns by their 1-norms toward doubly-stochastic row/column
    /// sums of `1` (uses square-root damping when `symmetric = true` to preserve symmetry).
    SinkhornL1,
    /// HSL MC64 maximum-product weighted bipartite matching and optimal dual scaling
    /// (Duff & Koster 1999, 2001; Olschowka & Neumaier 1996).
    ///
    /// Moves large entries onto the diagonal via row permutation `Q_r` and enforces `|Ã_ii| = 1`,
    /// `|Ã_ij| ≤ 1`. Essential for nonsymmetric systems with zeros on the diagonal (e.g., circuit
    /// simulation, Navier–Stokes). When `symmetric = true`, omits `Q_r` and applies Duff–Pralet
    /// symmetric scaling `D_s = sqrt(D_r D_c)` to preserve symmetry and Sylvester inertia.
    Mc64,
    /// MC64 maximum-product matching and dual scaling followed by GPU Ruiz l∞ polishing sweeps.
    ///
    /// Combines MC64's structural zero-free diagonal placement with Ruiz's norm balancing on any
    /// unmatched or weakly coupled subblocks.
    Mc64Ruiz,
}

/// Configuration for [`equilibrate_csr`].
///
/// Controls the equilibration algorithm, iterative stopping criteria, and whether symmetric
/// congruence scaling (`D_r = D_c = D_s`) must be preserved.
#[derive(Debug, Clone, Copy)]
pub struct EquilibrationConfig {
    /// Equilibration algorithm to apply (default: [`EquilibrationMethod::RuizInf`]).
    pub method: EquilibrationMethod,
    /// Maximum number of iterative GPU equilibration sweeps (default: `20`).
    ///
    /// Ignored for [`EquilibrationMethod::None`] and standalone [`EquilibrationMethod::Mc64`].
    pub max_iters: usize,
    /// Convergence tolerance on `max_i |1 - ||Ã_{i,:}||_p|` and `max_j |1 - ||Ã_{:,j}||_p|`
    /// across non-empty rows and columns (default: `1e-3`).
    pub tol: f64,
    /// If `true`, enforce symmetric congruence scaling `D_r = D_c = D_s` so `D_s A D_s` remains
    /// symmetric, preserving SPD / symmetric-indefinite structure and exact Sylvester inertia.
    /// Requires a square matrix (`nrows == ncols`). Default: `false`.
    pub symmetric: bool,
}

impl Default for EquilibrationConfig {
    fn default() -> Self {
        Self {
            method: EquilibrationMethod::RuizInf,
            max_iters: 20,
            tol: 1.0e-3,
            symmetric: false,
        }
    }
}

/// Result of HSL MC64 maximum-product weighted bipartite matching on a square `n × n` matrix.
///
/// Returned by [`mc64_matching`] and [`mc64_matching_csr`]. The scaled and row-permuted matrix
/// `Ã = Q_r (D_r A D_c)` — where row `j` of `Q_r M` comes from original row `row_perm[j]` —
/// satisfies:
/// - `|Ã_jj| = 1` for every matched index `j`, and
/// - `|Ã_ij| ≤ 1` for every entry `(i, j)`.
///
/// For symmetric indefinite systems (such as KKT / saddle-point matrices in [`crate::SparseLdlt`]),
/// [`Self::sym_scale`] provides Duff–Pralet symmetric scaling `d_s[i] = sqrt(d_r[i] * d_c[i])` so
/// that `D_s A D_s` preserves symmetry and exact Sylvester inertia.
#[derive(Debug, Clone)]
pub struct Mc64Result {
    /// Row permutation `row_perm[j] = orig_row` placing the maximum-product matching on the main
    /// diagonal of `Q_r A` (length `n`). Unmatched columns receive remaining unmatched rows in
    /// ascending order.
    pub row_perm: Vec<usize>,
    /// Number of matched entries (`matched_count == n` whenever `A` is structurally nonsingular).
    pub matched_count: usize,
    /// Left (row) scaling factors `D_r` indexed by **original** row index (`len == n`, strictly
    /// positive and clamped away from overflow/underflow).
    pub row_scale: Vec<f64>,
    /// Right (column) scaling factors `D_c` indexed by **original** column index (`len == n`,
    /// strictly positive and clamped away from overflow/underflow).
    pub col_scale: Vec<f64>,
    /// Duff–Pralet symmetric scaling factors `d_s[i] = sqrt(d_r[i] * d_c[i])` (`len == n`,
    /// strictly positive), preserving symmetry and Sylvester inertia under `D_s A D_s`.
    pub sym_scale: Vec<f64>,
    /// Sum of `ln |A_{row_perm[j], j}|` over all matched columns `j`, measuring the log-product of
    /// matched diagonal magnitudes.
    pub log_diag_product: f64,
}

#[derive(Copy, Clone, Debug)]
struct MinHeapEntry {
    dist: f64,
    row: usize,
}

impl PartialEq for MinHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.row == other.row
    }
}

impl Eq for MinHeapEntry {}

impl PartialOrd for MinHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinHeapEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Reverse order so `BinaryHeap` acts as a min-heap on `dist` (tie-break by `row`).
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.row.cmp(&self.row))
    }
}

/// Compute HSL MC64 (`job = 5`) maximum-product weighted bipartite matching and optimal dual
/// diagonal scaling on a square 0-based host CSR matrix.
///
/// Solves the linear assignment problem maximizing `∏_j |A_{row_perm[j], j}|` in `f64` log-space
/// using non-negative transformed edge costs `w_{rc} = ln(max_i |A_{ic}|) - ln |A_{rc}| ≥ 0`:
/// 1. Initializes feasible dual potentials `u[r]` and `v[c]` such that `u[r] + v[c] ≤ w_{rc}`.
/// 2. Greedily locks tight diagonal entries first (so diagonally dominant matrices preserve the
///    identity permutation whenever optimal), followed by tight off-diagonal edges.
/// 3. Runs Duff–Koster shortest-augmenting-path Dijkstra phases with `O(|visited|)` sparse resets
///    for all remaining unmatched columns, updating dual potentials to maintain complementary
///    slackness.
/// 4. Exponentiates well-centered dual variables to produce positive scaling vectors `D_r`, `D_c`,
///    and the Duff–Pralet symmetric scaling `D_s = sqrt(D_r D_c)`.
///
/// The resulting matrix `Ã = Q_r D_r A D_c` satisfies `|Ã_jj| = 1` on every matched diagonal and
/// `|Ã_ij| ≤ 1` everywhere.
///
/// # References
/// - I. S. Duff & J. Koster (1999), *The Design and Use of Algorithms for Permuting Large Entries
///   to the Diagonal of Sparse Matrices*, SIAM J. Matrix Anal. Appl. 20(4), pp. 889–901.
/// - I. S. Duff & J. Koster (2001), *On Algorithms for Permuting Large Entries to the Diagonal of
///   a Sparse Matrix*, SIAM J. Matrix Anal. Appl. 22(4), pp. 973–996 (HSL MC64).
/// - M. Olschowka & A. Neumaier (1996), *A New Pivoting Strategy for Gaussian Elimination*,
///   Linear Algebra Appl. 240, pp. 131–151.
/// - I. S. Duff & S. Pralet (2005), *Strategies for Scaling and Pivoting for Sparse Symmetric
///   Indefinite Problems*, SIAM J. Matrix Anal. Appl. 27(2), pp. 313–340.
///
/// # Parameters
/// - `n`: Matrix dimension (`A` is `n × n`).
/// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1` (non-decreasing, starting at `0`).
/// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]`, with entries in `0..n`.
/// - `values`: Numeric matrix entries of length `row_ptr[n]` in `f64`. Entries that are zero or
///   non-finite are ignored during matching.
///
/// # Returns
/// An [`Mc64Result`] containing the row permutation `row_perm`, `matched_count`, row/column
/// scalings `row_scale` and `col_scale`, Duff–Pralet symmetric scaling `sym_scale`, and
/// `log_diag_product`.
///
/// # Errors
/// - [`LibreSparseError::InvalidCsr`] if `row_ptr` or `col_ind` violates 0-based CSR structure,
///   contains out-of-bounds indices, or `values.len() != row_ptr[n]`.
pub fn mc64_matching(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[f64],
) -> Result<Mc64Result> {
    validate_csr_pattern(n, row_ptr, col_ind)?;
    let nnz = row_ptr[n] as usize;
    if values.len() != nnz {
        return Err(LibreSparseError::InvalidCsr(format!(
            "mc64_matching: values length {} != nnz ({nnz})",
            values.len()
        )));
    }
    if n == 0 {
        return Ok(Mc64Result {
            row_perm: Vec::new(),
            matched_count: 0,
            row_scale: Vec::new(),
            col_scale: Vec::new(),
            sym_scale: Vec::new(),
            log_diag_product: 0.0,
        });
    }

    // 1. Build CSC of numerically nonzero entries and per-column max |A_{ij}|.
    let mut col_counts = vec![0usize; n];
    let mut col_max = vec![0.0f64; n];
    for r in 0..n {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        for idx in start..end {
            let c = col_ind[idx] as usize;
            let a = values[idx].abs();
            if a > 0.0 && a.is_finite() {
                col_counts[c] += 1;
                if a > col_max[c] {
                    col_max[c] = a;
                }
            }
        }
    }

    let mut col_ptr = Vec::with_capacity(n + 1);
    col_ptr.push(0usize);
    for &cnt in &col_counts {
        col_ptr.push(col_ptr.last().copied().unwrap() + cnt);
    }
    let nz_num = *col_ptr.last().unwrap();
    let mut csc_row = vec![0usize; nz_num];
    let mut csc_cost = vec![0.0f64; nz_num];
    let mut col_log_max = vec![0.0f64; n];
    for j in 0..n {
        col_log_max[j] = if col_max[j] > 0.0 {
            col_max[j].ln()
        } else {
            0.0
        };
    }

    let mut cursor = col_ptr[..n].to_vec();
    for r in 0..n {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        for idx in start..end {
            let c = col_ind[idx] as usize;
            let a = values[idx].abs();
            if a > 0.0 && a.is_finite() {
                let pos = cursor[c];
                csc_row[pos] = r;
                // Non-negative transformed edge cost: w_{rc} = ln(c_max[c]) - ln(|A_{rc}|) >= 0.
                csc_cost[pos] = (col_log_max[c] - a.ln()).max(0.0);
                cursor[c] += 1;
            }
        }
    }

    // 2. Dual initialization:
    //    u[r] = min_c w_{rc}, then v[c] = min_r (w_{rc} - u[r]) >= 0.
    let mut u = vec![f64::INFINITY; n];
    for c in 0..n {
        for p in col_ptr[c]..col_ptr[c + 1] {
            let r = csc_row[p];
            let w = csc_cost[p];
            if w < u[r] {
                u[r] = w;
            }
        }
    }
    for ur in &mut u {
        if !ur.is_finite() {
            *ur = 0.0;
        }
    }

    let mut v = vec![f64::INFINITY; n];
    for c in 0..n {
        let mut best = f64::INFINITY;
        for p in col_ptr[c]..col_ptr[c + 1] {
            let r = csc_row[p];
            let diff = csc_cost[p] - u[r];
            if diff < best {
                best = diff;
            }
        }
        v[c] = if best.is_finite() { best } else { 0.0 };
    }

    // 3. Greedy tight-edge initial matching (preferring existing diagonal entries first so
    //    diagonally dominant matrices keep the identity permutation whenever optimal).
    let mut match_row = vec![NONE; n]; // match_row[r] = matched col
    let mut match_col = vec![NONE; n]; // match_col[c] = matched row
    let mut match_edge_cost = vec![0.0f64; n]; // csc_cost of matched edge for col c
    let mut matched = 0usize;
    let tight_eps = 1.0e-13;

    // Pass 3a: tight diagonal entries.
    for c in 0..n {
        for p in col_ptr[c]..col_ptr[c + 1] {
            let r = csc_row[p];
            if r == c && match_row[r] == NONE {
                let rc = csc_cost[p] - u[r] - v[c];
                if rc <= tight_eps {
                    match_row[r] = c;
                    match_col[c] = r;
                    match_edge_cost[c] = csc_cost[p];
                    matched += 1;
                    break;
                }
            }
        }
    }

    // Pass 3b: any tight unmatched edge.
    for c in 0..n {
        if match_col[c] != NONE {
            continue;
        }
        for p in col_ptr[c]..col_ptr[c + 1] {
            let r = csc_row[p];
            if match_row[r] == NONE {
                let rc = csc_cost[p] - u[r] - v[c];
                if rc <= tight_eps {
                    match_row[r] = c;
                    match_col[c] = r;
                    match_edge_cost[c] = csc_cost[p];
                    matched += 1;
                    break;
                }
            }
        }
    }

    // 4. Duff–Koster shortest-augmenting-path Dijkstra phases for remaining unmatched columns.
    let mut dist = vec![f64::INFINITY; n];
    let mut pred_col = vec![NONE; n];
    let mut pred_cost = vec![0.0f64; n];
    let mut settled = vec![false; n];
    let mut in_b: Vec<usize> = Vec::with_capacity(n.min(256));
    let mut visited: Vec<usize> = Vec::with_capacity(n.min(256));
    let mut heap: BinaryHeap<MinHeapEntry> = BinaryHeap::new();

    for j0 in 0..n {
        if match_col[j0] != NONE || col_ptr[j0] == col_ptr[j0 + 1] {
            continue;
        }

        in_b.clear();
        visited.clear();
        heap.clear();

        let mut lsap = f64::INFINITY;
        let mut best_row = NONE;
        let mut best_row_cost = 0.0f64;

        // Relax edges from starting unmatched column `j0` at distance 0.
        let mut cur_col = j0;
        let mut cur_dist = 0.0f64;

        loop {
            let vj = v[cur_col];
            let mut found_zero_aug = false;
            for p in col_ptr[cur_col]..col_ptr[cur_col + 1] {
                let r = csc_row[p];
                if settled[r] {
                    continue;
                }
                let w = csc_cost[p];
                let rc = (w - u[r] - vj).max(0.0);
                let cand = cur_dist + rc;
                if cand < lsap {
                    if match_row[r] == NONE {
                        lsap = cand;
                        best_row = r;
                        best_row_cost = w;
                        pred_col[r] = cur_col;
                        pred_cost[r] = w;
                        if rc <= 0.0 {
                            found_zero_aug = true;
                            break;
                        }
                    } else if cand < dist[r] {
                        if !dist[r].is_finite() {
                            visited.push(r);
                        }
                        dist[r] = cand;
                        pred_col[r] = cur_col;
                        pred_cost[r] = w;
                        heap.push(MinHeapEntry { dist: cand, row: r });
                    }
                }
            }
            if found_zero_aug {
                break;
            }

            // Advance to next closest unsettled matched row with dist < lsap.
            let mut next = None;
            while let Some(entry) = heap.pop() {
                if entry.dist >= lsap {
                    break;
                }
                let r = entry.row;
                if settled[r] || entry.dist > dist[r] {
                    continue;
                }
                next = Some((r, entry.dist));
                break;
            }
            match next {
                Some((r, d_r)) => {
                    settled[r] = true;
                    in_b.push(r);
                    cur_col = match_row[r];
                    cur_dist = d_r;
                }
                None => break,
            }
        }

        if best_row != NONE && lsap.is_finite() {
            // Dual update for all settled rows in B (with d[r] < lsap):
            //   u[r] <- u[r] + (d[r] - lsap)
            //   v[match_row[r]] <- w_{r, match_row[r]} - u[r]
            for &r in &in_b {
                let d_r = dist[r];
                if d_r < lsap {
                    u[r] += d_r - lsap;
                    let mc = match_row[r];
                    v[mc] = match_edge_cost[mc] - u[r];
                }
            }

            // Augment along alternating path from `best_row` back to `j0`.
            let mut r = best_row;
            let mut w_edge = best_row_cost;
            loop {
                let c = pred_col[r];
                let prev_r = match_col[c];
                match_row[r] = c;
                match_col[c] = r;
                match_edge_cost[c] = w_edge;
                v[c] = w_edge - u[r];
                if c == j0 {
                    break;
                }
                r = prev_r;
                w_edge = pred_cost[r];
            }
            matched += 1;
        }

        // Sparse O(|visited|) reset.
        for &r in &visited {
            dist[r] = f64::INFINITY;
            settled[r] = false;
            pred_col[r] = NONE;
        }
        if best_row != NONE {
            pred_col[best_row] = NONE;
        }
    }

    // 5. Build row_perm[j] = matched original row for col j (fill unmatched slots in order).
    let unmatched_rows: Vec<usize> = (0..n).filter(|&r| match_row[r] == NONE).collect();
    let mut u_idx = 0usize;
    let mut row_perm = vec![0usize; n];
    let mut log_diag_product = 0.0f64;
    for c in 0..n {
        if match_col[c] != NONE {
            row_perm[c] = match_col[c];
            // |A_{r, c}| = exp(col_log_max[c] - match_edge_cost[c]).
            log_diag_product += col_log_max[c] - match_edge_cost[c];
        } else {
            row_perm[c] = unmatched_rows[u_idx];
            u_idx += 1;
        }
    }

    // 6. Compute well-centered exponentiated scaling factors:
    //    log_dr[i] = u[i], log_dc[j] = v[j] - col_log_max[j].
    //    Shifting u -> u - shift and v -> v + shift preserves u[i] + v[j] identically while
    //    balancing the magnitudes of row_scale and col_scale to prevent overflow/underflow.
    let log_dr = u;
    let mut log_dc = vec![0.0f64; n];
    for j in 0..n {
        log_dc[j] = v[j] - col_log_max[j];
    }
    let mut sum_diff = 0.0f64;
    let mut cnt_diff = 0usize;
    for c in 0..n {
        if match_col[c] != NONE {
            let r = match_col[c];
            sum_diff += log_dr[r] - log_dc[c];
            cnt_diff += 1;
        }
    }
    let shift = if cnt_diff > 0 {
        0.5 * sum_diff / (cnt_diff as f64)
    } else {
        0.0
    };
    let mut row_scale = vec![1.0f64; n];
    let mut col_scale = vec![1.0f64; n];
    for i in 0..n {
        let lr = (log_dr[i] - shift).clamp(-300.0, 300.0);
        let lc = (log_dc[i] + shift).clamp(-300.0, 300.0);
        row_scale[i] = lr.exp();
        col_scale[i] = lc.exp();
    }
    let mut sym_scale = vec![1.0f64; n];
    for i in 0..n {
        let ls = (0.5 * (log_dr[i] + log_dc[i])).clamp(-300.0, 300.0);
        sym_scale[i] = ls.exp();
    }

    Ok(Mc64Result {
        row_perm,
        matched_count: matched,
        row_scale,
        col_scale,
        sym_scale,
        log_diag_product,
    })
}

/// Run HSL MC64 (`job = 5`) maximum-product weighted bipartite matching and optimal dual scaling
/// directly on a device-resident square [`CsrMatrix`].
///
/// Downloads the CSR pattern and numeric values (cast to `f64`) to the host and delegates to
/// [`mc64_matching`]. The resulting row permutation `Q_r` and diagonal scalings `D_r`, `D_c` (or
/// Duff–Pralet symmetric scaling `D_s = sqrt(D_r D_c)`) can be used directly or via
/// [`equilibrate_csr`] with [`EquilibrationMethod::Mc64`] / [`EquilibrationMethod::Mc64Ruiz`].
///
/// # References
/// - I. S. Duff & J. Koster (1999), *The Design and Use of Algorithms for Permuting Large Entries
///   to the Diagonal of Sparse Matrices*, SIAM J. Matrix Anal. Appl. 20(4), pp. 889–901.
/// - I. S. Duff & J. Koster (2001), *On Algorithms for Permuting Large Entries to the Diagonal of
///   a Sparse Matrix*, SIAM J. Matrix Anal. Appl. 22(4), pp. 973–996 (HSL MC64).
/// - M. Olschowka & A. Neumaier (1996), *A New Pivoting Strategy for Gaussian Elimination*,
///   Linear Algebra Appl. 240, pp. 131–151.
///
/// # Parameters
/// - `client`: CubeCL compute client associated with the device owning `a`.
/// - `a`: Square (`n × n`) device-resident [`CsrMatrix`] to match and scale.
///
/// # Returns
/// An [`Mc64Result`] containing `row_perm`, `matched_count`, `row_scale`, `col_scale`,
/// `sym_scale`, and `log_diag_product`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::InvalidCsr`] if the downloaded CSR structure fails validation.
/// - [`LibreSparseError::DeviceError`] if reading `a` back from the device fails.
pub fn mc64_matching_csr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> Result<Mc64Result> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mc64_matching_csr (matrix must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    let (rp, ci, vals) = a.to_host(client)?;
    let vals_f64: Vec<f64> = vals
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
        .collect();
    mc64_matching(a.nrows(), &rp, &ci, &vals_f64)
}

// ============================================================================
// GPU Equilibration Kernels (Ruiz Inf, Ruiz L2, Sinkhorn L1, Scaling & Permute)
// ============================================================================

/// Compute scaled CSR row norms (`norm_kind`: `0 = inf`, `1 = L2`, `2 = L1`), update `d_row`
/// in place (`d_row[i] /= factor`), and write `imbalance[i] = |1 - norm_i|`.
///
/// When `use_sqrt == 1` (Ruiz Inf / Ruiz L2 / symmetric Sinkhorn), `factor = sqrt(norm_i)`.
/// When `use_sqrt == 0` (alternating Sinkhorn L1), `factor = norm_i`.
/// Zero float atomics; 100% WebGPU/WGSL portable.
#[cube(launch_unchecked)]
fn equil_row_step_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    d_row: &mut Array<F>,
    d_col: &Array<F>,
    imbalance: &mut Array<F>,
    nrows_u32: u32,
    norm_kind: u32,
    use_sqrt: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let zero = F::new(0.0);
    let one = F::new(1.0);
    let tiny = F::new(1.0e-30);

    while row < nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let dr = d_row[row];
        let mut acc = zero;
        let mut k = start;
        while k < end {
            let c = col_ind[k] as usize;
            let v = F::abs(dr * values[k] * d_col[c]);
            if norm_kind == 0u32 {
                if v > acc {
                    acc = v;
                }
            } else if norm_kind == 1u32 {
                acc += v * v;
            } else {
                acc += v;
            }
            k += 1;
        }
        let nrm = if norm_kind == 1u32 {
            F::sqrt(acc)
        } else {
            acc
        };
        if nrm > tiny {
            imbalance[row] = F::abs(one - nrm);
            let factor = if use_sqrt != 0u32 {
                F::sqrt(nrm)
            } else {
                nrm
            };
            d_row[row] = dr / factor;
        } else {
            imbalance[row] = zero;
        }
        row += stride;
    }
}

/// Symmetric equilibration step (`d_s[i]` updates both row and column simultaneously using a
/// double-buffered `d_in -> d_out` write to stay 100% race-free).
#[cube(launch_unchecked)]
fn equil_sym_step_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    d_in: &Array<F>,
    d_out: &mut Array<F>,
    imbalance: &mut Array<F>,
    nrows_u32: u32,
    norm_kind: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let zero = F::new(0.0);
    let one = F::new(1.0);
    let tiny = F::new(1.0e-30);

    while row < nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let dr = d_in[row];
        let mut acc = zero;
        let mut k = start;
        while k < end {
            let c = col_ind[k] as usize;
            let v = F::abs(dr * values[k] * d_in[c]);
            if norm_kind == 0u32 {
                if v > acc {
                    acc = v;
                }
            } else if norm_kind == 1u32 {
                acc += v * v;
            } else {
                acc += v;
            }
            k += 1;
        }
        let nrm = if norm_kind == 1u32 {
            F::sqrt(acc)
        } else {
            acc
        };
        if nrm > tiny {
            imbalance[row] = F::abs(one - nrm);
            d_out[row] = dr / F::sqrt(nrm);
        } else {
            imbalance[row] = zero;
            d_out[row] = dr;
        }
        row += stride;
    }
}

/// Evaluate final scaled row norms (without modifying `d_row` or `d_col`) to report exact
/// `max_row_imbalance` / `max_col_imbalance`.
#[cube(launch_unchecked)]
fn equil_eval_imbalance_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    d_row: &Array<F>,
    d_col: &Array<F>,
    imbalance: &mut Array<F>,
    nrows_u32: u32,
    norm_kind: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let zero = F::new(0.0);
    let one = F::new(1.0);
    let tiny = F::new(1.0e-30);

    while row < nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let dr = d_row[row];
        let mut acc = zero;
        let mut k = start;
        while k < end {
            let c = col_ind[k] as usize;
            let v = F::abs(dr * values[k] * d_col[c]);
            if norm_kind == 0u32 {
                if v > acc {
                    acc = v;
                }
            } else if norm_kind == 1u32 {
                acc += v * v;
            } else {
                acc += v;
            }
            k += 1;
        }
        let nrm = if norm_kind == 1u32 {
            F::sqrt(acc)
        } else {
            acc
        };
        if nrm > tiny {
            imbalance[row] = F::abs(one - nrm);
        } else {
            imbalance[row] = zero;
        }
        row += stride;
    }
}

/// Fused GPU CSR scaling kernel: `dst[k] = d_row[row] * src[k] * d_col[col_ind[k]]`.
#[cube(launch_unchecked)]
fn scale_csr_values_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    src_vals: &Array<F>,
    d_row: &Array<F>,
    d_col: &Array<F>,
    dst_vals: &mut Array<F>,
    nrows_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    while row < nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let dr = d_row[row];
        let mut k = start;
        while k < end {
            let c = col_ind[k] as usize;
            dst_vals[k] = dr * src_vals[k] * d_col[c];
            k += 1;
        }
        row += stride;
    }
}

/// Elementwise vector product: `out[i] = scale[i] * inp[i]`.
#[cube(launch_unchecked)]
fn vec_hadamard_kernel<F: Float>(
    scale: &Array<F>,
    inp: &Array<F>,
    out: &mut Array<F>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        out[i] = scale[i] * inp[i];
        i += stride;
    }
}

/// Permuted + scaled vector gather: `out[i] = scale[perm[i]] * inp[perm[i]]`.
#[cube(launch_unchecked)]
fn vec_perm_scale_kernel<F: Float>(
    scale: &Array<F>,
    perm: &Array<u32>,
    inp: &Array<F>,
    out: &mut Array<F>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let orig = perm[i] as usize;
        out[i] = scale[orig] * inp[orig];
        i += stride;
    }
}

/// Matrix-columnwise scaling: `out[r + c * ld_out] = scale[r] * inp[r + c * ld_in]`.
#[cube(launch_unchecked)]
fn mat_scale_rows_kernel<F: Float>(
    scale: &Array<F>,
    inp: &Array<F>,
    out: &mut Array<F>,
    nrows_u32: u32,
    ncols_u32: u32,
    ld_in_u32: u32,
    ld_out_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let total = nrows * (ncols_u32 as usize);
    let ld_in = ld_in_u32 as usize;
    let ld_out = ld_out_u32 as usize;
    while idx < total {
        let c = idx / nrows;
        let r = idx - c * nrows;
        out[r + c * ld_out] = scale[r] * inp[r + c * ld_in];
        idx += stride;
    }
}

/// Device-resident scaling vectors, optional MC64 row permutation, and convergence diagnostics
/// produced by [`equilibrate_csr`].
///
/// Represents the equilibrated operator `Ã = D_r A D_c` (or `Ã = Q_r D_r A D_c` when `row_perm`
/// is populated by [`EquilibrationMethod::Mc64`] or [`EquilibrationMethod::Mc64Ruiz`] with
/// `symmetric == false`). To solve `A x = b` via the better-conditioned system `Ã x̃ = b̃`:
/// 1. Scale the right-hand side via [`Self::scale_rhs`] (`b̃ = Q_r D_r b` or `D_r b`).
/// 2. Solve `Ã x̃ = b̃` with a direct or iterative solver on the scaled matrix from
///    [`Self::scale_csr`].
/// 3. Recover the original solution via [`Self::unscale_solution`] (`x = D_c x̃`).
pub struct EquilibrationResult<R: Runtime, F: Float> {
    /// Device row scaling vector `D_r` indexed by original row `0..nrows`.
    pub row_scale: DeviceVec<R, F>,
    /// Device column scaling vector `D_c` indexed by original column `0..ncols`.
    pub col_scale: DeviceVec<R, F>,
    /// Optional MC64 row permutation `row_perm[j] = orig_row` (present for
    /// [`EquilibrationMethod::Mc64`] and [`EquilibrationMethod::Mc64Ruiz`] when
    /// `symmetric == false`; `None` otherwise).
    pub row_perm: Option<Vec<usize>>,
    /// Number of matched diagonals reported by MC64 (`nrows.min(ncols)` for pure iterative
    /// equilibration methods).
    pub matched_count: usize,
    /// Whether symmetric congruence scaling (`D_r = D_c = D_s`) was enforced.
    pub symmetric: bool,
    /// Number of iterative GPU equilibration sweeps executed.
    pub iterations: usize,
    /// Final maximum row-norm imbalance `max_i |1 - ||Ã_{i,:}||_p|` across non-empty rows.
    pub max_row_imbalance: f64,
    /// Final maximum column-norm imbalance `max_j |1 - ||Ã_{:,j}||_p|` across non-empty columns.
    pub max_col_imbalance: f64,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> EquilibrationResult<R, F> {
    /// Scale a device [`CsrMatrix`] into `D_r A D_c` on the GPU without permuting rows.
    ///
    /// Preserves the exact CSR sparsity pattern, sort flag, and pattern identity of `a` with zero
    /// host transfers. Useful when a downstream solver applies `row_perm` internally or when no
    /// row permutation was computed.
    ///
    /// # Parameters
    /// - `&self`: Precomputed [`EquilibrationResult`] holding device scaling vectors `D_r`, `D_c`.
    /// - `client`: CubeCL compute client associated with the device owning `a` and `self`.
    /// - `a`: Device-resident [`CsrMatrix`] of shape `nrows × ncols` matching `self.row_scale` and
    ///   `self.col_scale`.
    ///
    /// # Returns
    /// A newly allocated device [`CsrMatrix`] storing `D_r A D_c` with the same sparsity pattern
    /// as `a`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != self.row_scale.len()` or
    ///   `a.ncols() != self.col_scale.len()`.
    pub fn scale_csr_in_pattern(
        &self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
    ) -> Result<CsrMatrix<R, F>> {
        let nrows = a.nrows();
        let ncols = a.ncols();
        if self.row_scale.len() != nrows || self.col_scale.len() != ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "EquilibrationResult::scale_csr_in_pattern",
                expected: nrows,
                actual: self.row_scale.len(),
            });
        }
        let nnz = a.nnz();
        let dst_vals = client.empty(nnz.max(1) * size_of::<F>());
        if nrows > 0 && nnz > 0 {
            let (cc, cd) = launch_config_1d(nrows);
            unsafe {
                scale_csr_values_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    self.row_scale.as_array_arg(),
                    self.col_scale.as_array_arg(),
                    ArrayArg::from_raw_parts(dst_vals.clone(), nnz),
                    nrows as u32,
                );
            }
        }
        // Build a self-contained scaled CsrMatrix sharing the same pattern identity.
        let rp_copy = client.empty((nrows + 1) * size_of::<i32>());
        let ci_copy = client.empty(nnz.max(1) * size_of::<i32>());
        {
            let rp_src = DeviceVec::<R, i32>::from_handle(a.row_ptr_handle().clone(), nrows + 1);
            let mut rp_dst = DeviceVec::<R, i32>::from_handle(rp_copy.clone(), nrows + 1);
            rp_dst.copy_from(client, &rp_src)?;
            if nnz > 0 {
                let ci_src = DeviceVec::<R, i32>::from_handle(a.col_ind_handle().clone(), nnz);
                let mut ci_dst = DeviceVec::<R, i32>::from_handle(ci_copy.clone(), nnz);
                ci_dst.copy_from(client, &ci_src)?;
            }
        }
        Ok(CsrMatrix::from_raw_parts_with_meta(
            nrows,
            ncols,
            nnz,
            a.pattern_id(),
            a.is_sorted(),
            rp_copy,
            ci_copy,
            dst_vals,
        ))
    }

    /// Transform a device [`CsrMatrix`] into the fully equilibrated operator `Ã = Q_r D_r A D_c`
    /// (when `row_perm` is `Some`) or `Ã = D_r A D_c` (when `row_perm` is `None`).
    ///
    /// First applies diagonal scaling on the GPU via [`Self::scale_csr_in_pattern`]. If an MC64
    /// row permutation `Q_r` is present, reorders rows with sorted column indices per row and
    /// gathers scaled numeric values on the GPU in a single kernel launch.
    ///
    /// # Parameters
    /// - `&self`: Precomputed [`EquilibrationResult`].
    /// - `client`: CubeCL compute client associated with the device owning `a` and `self`.
    /// - `a`: Device-resident [`CsrMatrix`] of shape `nrows × ncols`.
    ///
    /// # Returns
    /// A newly allocated device [`CsrMatrix`] representing `Ã`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a`'s dimensions do not match `self`.
    /// - [`LibreSparseError::InvalidConfig`] if `row_perm` is not a valid permutation.
    /// - [`LibreSparseError::DeviceError`] if reading the CSR pattern to host for row permutation
    ///   fails.
    pub fn scale_csr(
        &self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
    ) -> Result<CsrMatrix<R, F>> {
        let scaled = self.scale_csr_in_pattern(client, a)?;
        if let Some(ref rp) = self.row_perm {
            let id: Vec<usize> = (0..a.ncols()).collect();
            let (old_rp, old_ci) = scaled.pattern_to_host(client)?;
            let (new_rp, new_ci, src_map) =
                build_permuted_csr_pattern(a.nrows(), a.ncols(), &old_rp, &old_ci, rp, &id)?;
            let nnz = new_ci.len();
            let rp_h = client.create_from_slice(i32::as_bytes(&new_rp));
            let ci_h = if nnz == 0 {
                client.empty(size_of::<i32>())
            } else {
                client.create_from_slice(i32::as_bytes(&new_ci))
            };
            let val_h = client.empty(nnz.max(1) * size_of::<F>());
            if nnz > 0 {
                let map_h = client.create_from_slice(i32::as_bytes(&src_map));
                let (cc, cd) = launch_config_1d(nnz);
                unsafe {
                    gather_scaled_values_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        scaled.values_arg(),
                        ArrayArg::from_raw_parts(map_h, nnz),
                        ArrayArg::from_raw_parts(val_h.clone(), nnz),
                        nnz as u32,
                    );
                }
            }
            Ok(CsrMatrix::from_raw_parts_unchecked(
                a.nrows(),
                a.ncols(),
                nnz,
                rp_h,
                ci_h,
                val_h,
            ))
        } else {
            Ok(scaled)
        }
    }

    /// Compute the equilibrated right-hand side `b̃ = Q_r D_r b` (when `row_perm` is `Some`) or
    /// `b̃ = D_r b` (when `row_perm` is `None`) on the GPU.
    ///
    /// Pairs with [`Self::scale_csr`] and [`Self::unscale_solution`] to solve `A x = b` via
    /// `Ã x̃ = b̃`.
    ///
    /// # Parameters
    /// - `&self`: Precomputed [`EquilibrationResult`].
    /// - `client`: CubeCL compute client associated with the device.
    /// - `b`: Input right-hand-side [`DeviceVec`] of length `self.row_scale.len()`.
    /// - `b_scaled`: Output [`DeviceVec`] of length `self.row_scale.len()` receiving `b̃`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len()` or `b_scaled.len()` does not match
    ///   `self.row_scale.len()`.
    pub fn scale_rhs(
        &self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        b_scaled: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let n = self.row_scale.len();
        if b.len() != n || b_scaled.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "EquilibrationResult::scale_rhs",
                expected: n,
                actual: if b.len() != n { b.len() } else { b_scaled.len() },
            });
        }
        if n == 0 {
            return Ok(());
        }
        let (cc, cd) = launch_config_1d(n);
        if let Some(ref rp) = self.row_perm {
            let rp_u32: Vec<u32> = rp.iter().map(|&v| v as u32).collect();
            let rp_h = client.create_from_slice(u32::as_bytes(&rp_u32));
            unsafe {
                vec_perm_scale_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    self.row_scale.as_array_arg(),
                    ArrayArg::from_raw_parts(rp_h, n),
                    b.as_array_arg(),
                    b_scaled.as_array_arg(),
                    n as u32,
                );
            }
        } else {
            unsafe {
                vec_hadamard_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    self.row_scale.as_array_arg(),
                    b.as_array_arg(),
                    b_scaled.as_array_arg(),
                    n as u32,
                );
            }
        }
        Ok(())
    }

    /// Compute the row-scaled right-hand side `b̃ = D_r b` on the GPU without applying `row_perm`.
    ///
    /// Used when the downstream solver already folds `row_perm` into its own symbolic permutation
    /// tables and only needs left diagonal scaling.
    ///
    /// # Parameters
    /// - `&self`: Precomputed [`EquilibrationResult`].
    /// - `client`: CubeCL compute client associated with the device.
    /// - `b`: Input right-hand-side [`DeviceVec`] of length `self.row_scale.len()`.
    /// - `b_scaled`: Output [`DeviceVec`] of length `self.row_scale.len()` receiving `D_r b`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len()` or `b_scaled.len()` does not match
    ///   `self.row_scale.len()`.
    pub fn scale_rhs_no_perm(
        &self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        b_scaled: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        scale_vec_with_device_factors(client, &self.row_scale, b, b_scaled)
    }

    /// Recover the original solution vector `x = D_c x̃` from the equilibrated solution `x̃` on the
    /// GPU.
    ///
    /// # Parameters
    /// - `&self`: Precomputed [`EquilibrationResult`].
    /// - `client`: CubeCL compute client associated with the device.
    /// - `x_scaled`: Equilibrated solution [`DeviceVec`] of length `self.col_scale.len()`.
    /// - `x`: Output [`DeviceVec`] of length `self.col_scale.len()` receiving `D_c x̃`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x_scaled.len()` or `x.len()` does not match
    ///   `self.col_scale.len()`.
    pub fn unscale_solution(
        &self,
        client: &ComputeClient<R>,
        x_scaled: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        scale_vec_with_device_factors(client, &self.col_scale, x_scaled, x)
    }
}

#[cube(launch_unchecked)]
fn gather_scaled_values_kernel<F: Float>(
    src_vals: &Array<F>,
    src_map: &Array<i32>,
    dst_vals: &mut Array<F>,
    nnz_u32: u32,
) {
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    while k < nnz {
        let s = src_map[k] as usize;
        dst_vals[k] = src_vals[s];
        k += stride;
    }
}

/// Helper: elementwise `out[i] = factors[i] * inp[i]` on GPU.
pub(crate) fn scale_vec_with_device_factors<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    factors: &DeviceVec<R, F>,
    inp: &DeviceVec<R, F>,
    out: &mut DeviceVec<R, F>,
) -> Result<()> {
    let n = factors.len();
    if inp.len() != n || out.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "scale_vec_with_device_factors",
            expected: n,
            actual: if inp.len() != n { inp.len() } else { out.len() },
        });
    }
    if n == 0 {
        return Ok(());
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        vec_hadamard_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            factors.as_array_arg(),
            inp.as_array_arg(),
            out.as_array_arg(),
            n as u32,
        );
    }
    Ok(())
}

/// Helper: scale every column of a dense matrix handle by row factors on GPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scale_raw_mat_rows<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    factors: &DeviceVec<R, F>,
    inp: &cubecl::server::Handle,
    ld_in: usize,
    out: &cubecl::server::Handle,
    ld_out: usize,
    nrows: usize,
    ncols: usize,
) {
    let total = nrows * ncols;
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        mat_scale_rows_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            factors.as_array_arg(),
            ArrayArg::from_raw_parts(inp.clone(), (ld_in * ncols).max(1)),
            ArrayArg::from_raw_parts(out.clone(), (ld_out * ncols).max(1)),
            nrows as u32,
            ncols as u32,
            ld_in as u32,
            ld_out as u32,
        );
    }
}

/// Scale `a.values` into a preallocated `dst_vals` handle using `d_row` and `d_col` on GPU
/// (zero allocations, zero host sync).
pub(crate) fn scale_csr_values_into_handle<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    d_row: &DeviceVec<R, F>,
    d_col: &DeviceVec<R, F>,
    dst_vals: &cubecl::server::Handle,
) {
    let nrows = a.nrows();
    let nnz = a.nnz();
    if nrows == 0 || nnz == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(nrows);
    unsafe {
        scale_csr_values_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            d_row.as_array_arg(),
            d_col.as_array_arg(),
            ArrayArg::from_raw_parts(dst_vals.clone(), nnz),
            nrows as u32,
        );
    }
}

/// Compute row and column equilibration scaling factors (and optional MC64 row permutation) for a
/// device-resident [`CsrMatrix`].
///
/// Transforms `A` into a better-conditioned operator `Ã = D_r A D_c` (or `Ã = Q_r D_r A D_c` for
/// nonsymmetric MC64 variants):
/// - **Iterative GPU methods** ([`EquilibrationMethod::RuizInf`], [`EquilibrationMethod::RuizL2`],
///   [`EquilibrationMethod::SinkhornL1`]): execute entirely on the GPU with zero floating-point
///   atomics (portable across CUDA, Vulkan SPIR-V, and WebGPU/WGSL). Nonsymmetric runs alternate
///   row sweeps on `A` and column sweeps on `Aᵀ`; symmetric runs (`config.symmetric == true`) use
///   double-buffered symmetric sweeps `d_out[i] = d_in[i] / sqrt(||Ã_{i,:}||_p)` to preserve
///   symmetry and Sylvester inertia.
/// - **MC64 methods** ([`EquilibrationMethod::Mc64`], [`EquilibrationMethod::Mc64Ruiz`]): run
///   Duff–Koster maximum-product weighted bipartite matching ([`mc64_matching_csr`]) to warm-start
///   `D_r`, `D_c`, and `Q_r` (or Duff–Pralet symmetric scaling `D_s = sqrt(D_r D_c)` when
///   `config.symmetric == true`), optionally polishing with GPU Ruiz l∞ sweeps.
///
/// # References
/// - D. Ruiz (2001), *A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in Matrices*,
///   Tech. Report RAL-TR-2001-034, Rutherford Appleton Laboratory.
/// - R. Sinkhorn & P. Knopp (1967), *Concerning Nonnegative Matrices and Doubly Stochastic
///   Matrices*, Pacific J. Math. 21(2), pp. 343–348.
/// - I. S. Duff & J. Koster (2001), *On Algorithms for Permuting Large Entries to the Diagonal of
///   a Sparse Matrix*, SIAM J. Matrix Anal. Appl. 22(4), pp. 973–996 (HSL MC64).
/// - I. S. Duff & S. Pralet (2005), *Strategies for Scaling and Pivoting for Sparse Symmetric
///   Indefinite Problems*, SIAM J. Matrix Anal. Appl. 27(2), pp. 313–340.
///
/// # Parameters
/// - `client`: CubeCL compute client associated with the device owning `a`.
/// - `a`: Device-resident [`CsrMatrix`] of shape `nrows × ncols` to equilibrate. Must be square
///   when `config.symmetric == true` or when using [`EquilibrationMethod::Mc64`] /
///   [`EquilibrationMethod::Mc64Ruiz`].
/// - `config`: Equilibration strategy, iteration budget, convergence tolerance, and symmetry
///   constraint ([`EquilibrationConfig`]).
///
/// # Returns
/// An [`EquilibrationResult`] holding device scaling vectors `row_scale` and `col_scale`,
/// optional MC64 `row_perm`, `matched_count`, executed `iterations`, and final row/column norm
/// imbalances.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is non-square when `config.symmetric == true`
///   or when `config.method` is [`EquilibrationMethod::Mc64`] or
///   [`EquilibrationMethod::Mc64Ruiz`].
/// - [`LibreSparseError::InvalidCsr`] if MC64 CSR pattern validation fails.
/// - [`LibreSparseError::DeviceError`] if a device-to-host norm or pattern read fails.
pub fn equilibrate_csr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    config: &EquilibrationConfig,
) -> Result<EquilibrationResult<R, F>> {
    let nrows = a.nrows();
    let ncols = a.ncols();
    if config.symmetric && nrows != ncols {
        return Err(LibreSparseError::DimensionMismatch {
            context: "equilibrate_csr (symmetric equilibration requires a square matrix)",
            expected: nrows,
            actual: ncols,
        });
    }

    let one_f = <F as num_traits::NumCast>::from(1.0).unwrap();
    if nrows == 0 || ncols == 0 || matches!(config.method, EquilibrationMethod::None) {
        return Ok(EquilibrationResult {
            row_scale: DeviceVec::from_slice(client, &vec![one_f; nrows]),
            col_scale: DeviceVec::from_slice(client, &vec![one_f; ncols]),
            row_perm: None,
            matched_count: nrows.min(ncols),
            symmetric: config.symmetric,
            iterations: 0,
            max_row_imbalance: 0.0,
            max_col_imbalance: 0.0,
        });
    }

    // Optional MC64 warm-start (or standalone MC64).
    let (mut d_row, mut d_col, row_perm, matched_count, run_iterative) = match config.method {
        EquilibrationMethod::Mc64 | EquilibrationMethod::Mc64Ruiz => {
            if nrows != ncols {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "equilibrate_csr (MC64 requires a square matrix)",
                    expected: nrows,
                    actual: ncols,
                });
            }
            let mc = mc64_matching_csr(client, a)?;
            let (dr_host, dc_host, perm_opt) = if config.symmetric {
                let ds: Vec<F> = mc
                    .sym_scale
                    .iter()
                    .map(|&v| clamp_to_scalar::<F>(v))
                    .collect();
                (ds.clone(), ds, None)
            } else {
                let dr: Vec<F> = mc
                    .row_scale
                    .iter()
                    .map(|&v| clamp_to_scalar::<F>(v))
                    .collect();
                let dc: Vec<F> = mc
                    .col_scale
                    .iter()
                    .map(|&v| clamp_to_scalar::<F>(v))
                    .collect();
                (dr, dc, Some(mc.row_perm))
            };
            (
                DeviceVec::from_slice(client, &dr_host),
                DeviceVec::from_slice(client, &dc_host),
                perm_opt,
                mc.matched_count,
                matches!(config.method, EquilibrationMethod::Mc64Ruiz),
            )
        }
        _ => (
            DeviceVec::from_slice(client, &vec![one_f; nrows]),
            DeviceVec::from_slice(client, &vec![one_f; ncols]),
            None,
            nrows.min(ncols),
            true,
        ),
    };

    let norm_kind: u32 = match config.method {
        EquilibrationMethod::RuizInf
        | EquilibrationMethod::Mc64
        | EquilibrationMethod::Mc64Ruiz => 0,
        EquilibrationMethod::RuizL2 => 1,
        EquilibrationMethod::SinkhornL1 => 2,
        EquilibrationMethod::None => 0,
    };
    let use_sqrt_nonsym: u32 = if matches!(config.method, EquilibrationMethod::SinkhornL1) {
        0
    } else {
        1
    };

    let at_opt = if !config.symmetric {
        Some(csr_transpose(client, a)?)
    } else {
        None
    };

    let imb_r = DeviceVec::<R, F>::zeros(client, nrows);
    let imb_c = DeviceVec::<R, F>::zeros(client, ncols);
    let mut iterations = 0usize;

    if run_iterative && a.nnz() > 0 {
        let max_it = config.max_iters.max(1);
        let tol = config.tol.max(0.0);
        if config.symmetric {
            let mut d_alt = DeviceVec::<R, F>::zeros(client, nrows);
            let (cc, cd) = launch_config_1d(nrows);
            for it in 0..max_it {
                unsafe {
                    equil_sym_step_kernel::launch_unchecked::<F, R>(
                        client,
                        cc.clone(),
                        cd,
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.values_arg(),
                        d_row.as_array_arg(),
                        d_alt.as_array_arg(),
                        imb_r.as_array_arg(),
                        nrows as u32,
                        norm_kind,
                    );
                }
                core::mem::swap(&mut d_row, &mut d_alt);
                iterations = it + 1;
                let err_f = inf_norm(client, &imb_r)?.to_host(client)?;
                let err = num_traits::ToPrimitive::to_f64(&err_f).unwrap_or(0.0);
                if err <= tol {
                    break;
                }
            }
            d_col = d_row.clone_device(client);
        } else {
            let at = at_opt.as_ref().unwrap();
            let (cc_r, cd_r) = launch_config_1d(nrows);
            let (cc_c, cd_c) = launch_config_1d(ncols);
            for it in 0..max_it {
                unsafe {
                    equil_row_step_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_r.clone(),
                        cd_r,
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.values_arg(),
                        d_row.as_array_arg(),
                        d_col.as_array_arg(),
                        imb_r.as_array_arg(),
                        nrows as u32,
                        norm_kind,
                        use_sqrt_nonsym,
                    );
                }
                unsafe {
                    equil_row_step_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_c.clone(),
                        cd_c,
                        at.row_ptr_arg(),
                        at.col_ind_arg(),
                        at.values_arg(),
                        d_col.as_array_arg(),
                        d_row.as_array_arg(),
                        imb_c.as_array_arg(),
                        ncols as u32,
                        norm_kind,
                        use_sqrt_nonsym,
                    );
                }
                iterations = it + 1;
                let er_f = inf_norm(client, &imb_r)?.to_host(client)?;
                let ec_f = inf_norm(client, &imb_c)?.to_host(client)?;
                let er = num_traits::ToPrimitive::to_f64(&er_f).unwrap_or(0.0);
                let ec = num_traits::ToPrimitive::to_f64(&ec_f).unwrap_or(0.0);
                if er.max(ec) <= tol {
                    break;
                }
            }
        }
    }

    // Evaluate final imbalances cleanly.
    let (max_row_imbalance, max_col_imbalance) = if a.nnz() == 0 {
        (0.0, 0.0)
    } else {
        let (cc_r, cd_r) = launch_config_1d(nrows);
        unsafe {
            equil_eval_imbalance_kernel::launch_unchecked::<F, R>(
                client,
                cc_r,
                cd_r,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                d_row.as_array_arg(),
                d_col.as_array_arg(),
                imb_r.as_array_arg(),
                nrows as u32,
                norm_kind,
            );
        }
        let er_f = inf_norm(client, &imb_r)?.to_host(client)?;
        let er = num_traits::ToPrimitive::to_f64(&er_f).unwrap_or(0.0);
        if config.symmetric {
            (er, er)
        } else {
            let at = at_opt.as_ref().unwrap();
            let (cc_c, cd_c) = launch_config_1d(ncols);
            unsafe {
                equil_eval_imbalance_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_c,
                    cd_c,
                    at.row_ptr_arg(),
                    at.col_ind_arg(),
                    at.values_arg(),
                    d_col.as_array_arg(),
                    d_row.as_array_arg(),
                    imb_c.as_array_arg(),
                    ncols as u32,
                    norm_kind,
                );
            }
            let ec_f = inf_norm(client, &imb_c)?.to_host(client)?;
            let ec = num_traits::ToPrimitive::to_f64(&ec_f).unwrap_or(0.0);
            (er, ec)
        }
    };

    Ok(EquilibrationResult {
        row_scale: d_row,
        col_scale: d_col,
        row_perm,
        matched_count,
        symmetric: config.symmetric,
        iterations,
        max_row_imbalance,
        max_col_imbalance,
    })
}

#[inline]
fn clamp_to_scalar<F: Float + num_traits::Float>(v: f64) -> F {
    let clamped = if size_of::<F>() == 4 {
        v.clamp(1.0e-18, 1.0e18)
    } else {
        v.clamp(1.0e-150, 1.0e150)
    };
    <F as num_traits::NumCast>::from(clamped).unwrap()
}
