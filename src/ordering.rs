//! Fill-reducing permutations, bandwidth reduction, multilevel graph partitioning, and matrix
//! permutation utilities for sparse direct and preconditioned iterative solvers.
//!
//! Sparse factorizations (`P A Pᵀ = L Lᵀ`, `P A Pᵀ = L D Lᵀ`, `P_r D_r A D_c P_c = L U`, and
//! `A P = Q R`) depend critically on the elimination order `P` to limit structural fill-in, expose
//! dense supernodes for GPU BLAS-3 kernels, and minimize elimination-tree height. This module
//! provides pure-Rust ordering and partitioning algorithms:
//!
//! - **Approximate Minimum Degree ([`amd_order`])**: local greedy minimum-degree ordering using the
//!   quotient-graph element model, approximate external degrees, and supervariable absorption
//!   (Amestoy, Davis & Duff 1996, 2004). Fast and low-fill on general sparse symmetric graphs.
//! - **Column Approximate Minimum Degree ([`colamd_order`])**: orders columns of a rectangular or
//!   nonsymmetric matrix `A` to minimize fill in the Cholesky factor of `Aᵀ A` without forming
//!   `Aᵀ A` explicitly (Davis, Gilbert, Larimore & Ng 2004). Ideal for [`crate::SparseLu`] and
//!   [`crate::SparseQr`].
//! - **Multilevel Nested Dissection ([`nested_dissection_order`])**: METIS-style multilevel
//!   recursive vertex-separator dissection using connected-component splitting, Heavy-Edge
//!   Matching (HEM) coarsening, multi-start Greedy Graph Growing / BFS initial bisection, exact
//!   König minimum vertex covers (Hopcroft–Karp), Weighted 2-Way Node-FM refinement, and Halo-aware
//!   AMD leaf/separator ordering (George 1973; Karypis & Kumar 1998). Significantly reduces fill
//!   and operation counts over local greedy orderings on large 2D/3D meshes, finite-element
//!   stiffness matrices, and SLAM/bundle-adjustment graphs.
//! - **Multilevel k-Way Graph Partitioning ([`k_way_partition`], [`k_way_partition_csr`])**:
//!   recursive HEM + Fiduccia–Mattheyses edge-cut bisection producing balanced, low-cut subdomains
//!   for domain decomposition (e.g., overlapping Schwarz preconditioners).
//! - **Reverse Cuthill–McKee ([`rcm_order`], [`rcm_order_csr`])**: bandwidth- and profile-reducing
//!   ordering using George–Liu pseudo-peripheral roots and degree-sorted BFS reversal (Cuthill &
//!   McKee 1969; George & Liu 1981), plus [`csr_bandwidth_and_profile`] diagnostics.
//! - **GPU Multi-Color Ordering ([`multicolor_order`])**: parallel graph coloring via
//!   [`crate::gpu_graph_coloring`] to collapse triangular DAG depth for GPU triangular solves and
//!   incomplete factorizations.
//! - **GPU CSR Permutation ([`csr_permute`], [`csr_permute_symmetric`])**: computes `P_r A P_cᵀ`
//!   or `P A Pᵀ` with sorted column indices and single-kernel value gathering on the device.

use std::collections::{BinaryHeap, HashMap, VecDeque};

const NONE: usize = usize::MAX;

/// Fill-reducing or locality-improving permutation strategy for sparse symbolic analysis and
/// preconditioning.
///
/// Passed to sparse direct symbolic analyzers ([`crate::SymbolicCholesky`],
/// [`crate::SparseCholesky`], [`crate::SparseLdlt`], [`crate::SparseLu`], [`crate::SparseQr`]) and
/// incomplete-factorization preconditioners to select the permutation `P` applied prior to
/// factorization.
///
/// # Choosing an Ordering
/// - **[`Ordering::Auto`]** *(default)*: automatically selects [`Ordering::NestedDissection`] on
///   large 2D/general sparse meshes (`n ≥ 16,384`, average off-diagonal degree `≥ 3`) and
///   medium-to-large 3D / high-order FEM graphs (`n ≥ 8,000`, average off-diagonal degree `≥ 5.5`,
///   without a global dense hub), and falls back to [`Ordering::Amd`] (or [`Ordering::Colamd`] for
///   rectangular QR) below those thresholds so small problems avoid multilevel dissection overhead.
/// - **[`Ordering::Amd`]**: fast general-purpose ordering for symmetric positive definite (SPD)
///   and symmetric indefinite systems up to medium scale (fast analysis, low fill on irregular
///   graphs, 1D/banded systems, and small 2D problems).
/// - **[`Ordering::NestedDissection`]**: explicitly forces multilevel nested dissection, preferred
///   for large 2D/3D meshes, finite-element stiffness matrices, and large bundle-adjustment / SLAM
///   graphs where global vertex separators yield asymptotically lower fill and shallower, wider
///   elimination trees for GPU parallelism.
/// - **[`Ordering::Colamd`]**: preferred for nonsymmetric sparse LU (`P_r D_r A D_c P_c = L U`)
///   and rectangular sparse QR (`A P = Q R`) because it bounds fill in `Aᵀ A` directly from the
///   nonsymmetric/rectangular sparsity pattern.
/// - **[`Ordering::Rcm`]**: minimizes matrix bandwidth and envelope profile rather than direct
///   factorization fill; best for improving SpMV/SpTRSV cache locality, banded solvers, and
///   level-scheduled incomplete factorizations (`IC(0)`, `ILU(0)`).
/// - **[`Ordering::Natural`]**: skips reordering (`P = I`), useful when the matrix is already
///   ordered externally or for benchmarking fill reduction.
/// - **[`Ordering::Custom`]**: injects a user-computed permutation (e.g., from [`multicolor_order`]
///   or an external partitioner such as METIS/SCOTCH).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Ordering {
    /// Automatic heuristic selection between [`Ordering::Amd`] / [`Ordering::Colamd`] and
    /// [`Ordering::NestedDissection`] based on graph size and connectivity.
    ///
    /// Uses [`Ordering::NestedDissection`] when `n ≥ 16,384` (with average off-diagonal degree
    /// `≥ 3`) or `n ≥ 8,000` (with average off-diagonal degree `≥ 5.5`, e.g., `20³`+ 3D meshes and
    /// higher-order FEM) and no single vertex acts as a global dense hub (`max_deg < n / 4`).
    /// Otherwise uses [`Ordering::Amd`] for symmetric/envelope factorizations and
    /// [`Ordering::Colamd`] for rectangular QR.
    #[default]
    Auto,
    /// Identity permutation (`P = I`), preserving the caller's original row/column numbering.
    Natural,
    /// Approximate Minimum Degree (AMD) fill-reducing ordering (Amestoy, Davis & Duff 1996, 2004).
    ///
    /// Fast, low-fill local greedy ordering on the symmetrized adjacency graph `A + Aᵀ`.
    Amd,
    /// Pure-Rust Multilevel Nested Dissection ordering (George 1973; Karypis & Kumar 1998).
    ///
    /// Uses Heavy-Edge Matching coarsening, exact König minimum vertex separators, Weighted 2-Way
    /// Node-FM refinement, and Halo-aware AMD on leaves and separators to minimize fill and tree
    /// depth on 2D/3D meshes and large sparse graphs.
    NestedDissection,
    /// Column Approximate Minimum Degree (COLAMD) ordering on `Aᵀ A` without forming `Aᵀ A`
    /// (Davis, Gilbert, Larimore & Ng 2004).
    ///
    /// Ideal for nonsymmetric [`crate::SparseLu`] and rectangular [`crate::SparseQr`]. When passed
    /// to symmetric Cholesky or `L D Lᵀ` analysis, falls back to [`Ordering::Amd`].
    Colamd,
    /// Reverse Cuthill–McKee (RCM) bandwidth- and profile-reducing ordering (Cuthill & McKee 1969;
    /// George & Liu 1981).
    ///
    /// Finds a George–Liu pseudo-peripheral root per connected component, runs degree-sorted BFS,
    /// and reverses the traversal to shrink the lower-triangular envelope and improve cache
    /// locality in SpMV, SpTRSV, and incomplete factorizations.
    Rcm,
    /// User-supplied permutation `perm` of `0..n` where ordered index `i` maps to original index
    /// `perm[i]`.
    ///
    /// Useful for supplying permutations from [`multicolor_order`], external METIS/SCOTCH runs, or
    /// domain-specific geometric orderings. Validated during symbolic analysis.
    Custom(Vec<usize>),
}

const ND_LEAF_THRESHOLD: usize = 128;
const COARSE_STOP_SIZE: usize = 60;

struct WeightedGraph {
    n: usize,
    vwgt: Vec<usize>,
    adj: Vec<Vec<(usize, usize)>>, // (neighbor, edge_weight)
}

impl WeightedGraph {
    fn from_unweighted(adj_u: &[Vec<usize>]) -> Self {
        let n = adj_u.len();
        let vwgt = vec![1usize; n];
        let adj = adj_u
            .iter()
            .map(|nbrs| nbrs.iter().map(|&v| (v, 1usize)).collect())
            .collect();
        Self { n, vwgt, adj }
    }

    fn total_weight(&self) -> usize {
        self.vwgt.iter().sum()
    }
}

/// Coarsen a weighted graph via deterministic Heavy-Edge Matching (HEM) with a maximum coarse
/// vertex weight cap (`max_vwgt`) to keep coarse vertex weights balanced across levels.
/// Returns `(coarse_graph, fine_to_coarse_map)`.
fn coarsen_hem(g: &WeightedGraph, seed: usize, max_vwgt: usize) -> (WeightedGraph, Vec<usize>) {
    let n = g.n;
    let mut matched = vec![false; n];
    let mut map = vec![0usize; n];
    let mut c_vwgt = Vec::with_capacity(n / 2 + 1);
    let mut c_pairs: Vec<(usize, usize)> = Vec::with_capacity(n / 2 + 1);

    let stride = if n > 1 {
        let mut s = (seed * 2 + 1) % n;
        if s == 0 {
            s = 1;
        }
        while gcd(s, n) != 1 {
            s = (s + 1) % n;
            if s == 0 {
                s = 1;
            }
        }
        s
    } else {
        1
    };

    let mut idx = (seed * 17) % n.max(1);
    for _ in 0..n {
        let u = idx;
        idx = (idx + stride) % n;
        if matched[u] {
            continue;
        }
        matched[u] = true;

        let wu = g.vwgt[u];
        let mut best_v = usize::MAX;
        let mut best_w = 0usize;
        let mut best_vw = usize::MAX;
        if wu < max_vwgt {
            for &(v, w) in &g.adj[u] {
                let wv = g.vwgt[v];
                if !matched[v]
                    && wu + wv <= max_vwgt
                    && (w > best_w || (w == best_w && wv < best_vw))
                {
                    best_w = w;
                    best_vw = wv;
                    best_v = v;
                }
            }
        }

        let cid = c_vwgt.len();
        map[u] = cid;
        if best_v != usize::MAX {
            matched[best_v] = true;
            map[best_v] = cid;
            c_vwgt.push(wu + g.vwgt[best_v]);
            c_pairs.push((u, best_v));
        } else {
            c_vwgt.push(wu);
            c_pairs.push((u, NONE));
        }
    }

    let cn = c_vwgt.len();
    let mut stamp = vec![0usize; cn];
    let mut pos_in_row = vec![0usize; cn];
    let mut c_adj: Vec<Vec<(usize, usize)>> = Vec::with_capacity(cn);

    for (cu, &(u1, u2)) in c_pairs.iter().enumerate() {
        let cur_stamp = cu + 1;
        let mut row: Vec<(usize, usize)> = Vec::new();
        for &(v, w) in &g.adj[u1] {
            let cv = map[v];
            if cv != cu {
                if stamp[cv] == cur_stamp {
                    row[pos_in_row[cv]].1 += w;
                } else {
                    stamp[cv] = cur_stamp;
                    pos_in_row[cv] = row.len();
                    row.push((cv, w));
                }
            }
        }
        if u2 != NONE {
            for &(v, w) in &g.adj[u2] {
                let cv = map[v];
                if cv != cu {
                    if stamp[cv] == cur_stamp {
                        row[pos_in_row[cv]].1 += w;
                    } else {
                        stamp[cv] = cur_stamp;
                        pos_in_row[cv] = row.len();
                        row.push((cv, w));
                    }
                }
            }
        }
        row.sort_unstable_by_key(|&(nbr, _)| nbr);
        c_adj.push(row);
    }

    (
        WeightedGraph {
            n: cn,
            vwgt: c_vwgt,
            adj: c_adj,
        },
        map,
    )
}

#[inline]
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Find a pseudo-peripheral vertex starting from `start` via two BFS sweeps.
fn pseudo_peripheral(g: &WeightedGraph, start: usize) -> usize {
    let mut cur = start;
    let mut dist = vec![usize::MAX; g.n];
    let mut q = VecDeque::new();
    for _ in 0..2 {
        dist.fill(usize::MAX);
        dist[cur] = 0;
        q.clear();
        q.push_back(cur);
        let mut far = cur;
        let mut max_d = 0usize;
        while let Some(u) = q.pop_front() {
            let du = dist[u];
            if du > max_d || (du == max_d && g.adj[u].len() < g.adj[far].len()) {
                max_d = du;
                far = u;
            }
            for &(v, _) in &g.adj[u] {
                if dist[v] == usize::MAX {
                    dist[v] = du + 1;
                    q.push_back(v);
                }
            }
        }
        cur = far;
    }
    cur
}

/// Boundary Fiduccia–Mattheyses edge-cut refinement on a 2-way partition (`part[u] in {0, 1}`).
fn refine_bisection_fm(g: &WeightedGraph, part: &mut [u8], max_passes: usize) {
    let n = g.n;
    let total_w = g.total_weight();
    if n <= 2 || total_w <= 2 {
        return;
    }
    let min_w = (total_w * 42) / 100;
    let max_w = total_w - min_w;

    let mut w0: usize = (0..n).filter(|&u| part[u] == 0).map(|u| g.vwgt[u]).sum();

    let mut id = vec![0isize; n];
    let mut ed = vec![0isize; n];
    for u in 0..n {
        let pu = part[u];
        let mut iw = 0isize;
        let mut ew = 0isize;
        for &(v, w) in &g.adj[u] {
            if part[v] == pu {
                iw += w as isize;
            } else {
                ew += w as isize;
            }
        }
        id[u] = iw;
        ed[u] = ew;
    }

    let mut locked = vec![false; n];
    let mut boundary: Vec<usize> = Vec::new();
    let mut in_bnd = vec![false; n];

    for _pass in 0..max_passes {
        locked.fill(false);
        boundary.clear();
        in_bnd.fill(false);
        for u in 0..n {
            if ed[u] > 0 {
                boundary.push(u);
                in_bnd[u] = true;
            }
        }
        if boundary.is_empty() {
            break;
        }

        let max_moves = boundary.len().min(n).min(256);
        let mut moves: Vec<(usize, u8)> = Vec::with_capacity(max_moves);
        let mut cum_gain = 0isize;
        let mut best_cum_gain = 0isize;
        let mut best_step = 0usize;
        let mut stale = 0usize;

        for _step in 0..max_moves {
            let mut best_u = usize::MAX;
            let mut best_gain = isize::MIN;
            for &u in &boundary {
                if locked[u] {
                    continue;
                }
                let pu = part[u];
                let new_w0 = if pu == 0 {
                    w0.saturating_sub(g.vwgt[u])
                } else {
                    w0 + g.vwgt[u]
                };
                let ok_bal = (new_w0 >= min_w && new_w0 <= max_w)
                    || (pu == 0 && w0 > max_w)
                    || (pu == 1 && w0 < min_w);
                if !ok_bal {
                    continue;
                }
                let gain = ed[u] - id[u];
                if gain > best_gain {
                    best_gain = gain;
                    best_u = u;
                }
            }

            if best_u == usize::MAX {
                break;
            }

            let u = best_u;
            let old_p = part[u];
            let new_p = 1 - old_p;
            part[u] = new_p;
            locked[u] = true;
            if old_p == 0 {
                w0 -= g.vwgt[u];
            } else {
                w0 += g.vwgt[u];
            }
            core::mem::swap(&mut id[u], &mut ed[u]);

            for &(v, w) in &g.adj[u] {
                let wi = w as isize;
                if part[v] == new_p {
                    id[v] += wi;
                    ed[v] -= wi;
                } else {
                    id[v] -= wi;
                    ed[v] += wi;
                    if !in_bnd[v] && ed[v] > 0 {
                        in_bnd[v] = true;
                        boundary.push(v);
                    }
                }
            }

            cum_gain += best_gain;
            moves.push((u, old_p));
            if cum_gain > best_cum_gain {
                best_cum_gain = cum_gain;
                best_step = moves.len();
                stale = 0;
            } else {
                stale += 1;
                if stale >= 20 {
                    break;
                }
            }
        }

        while moves.len() > best_step {
            let (u, old_p) = moves.pop().unwrap();
            let cur_p = part[u];
            part[u] = old_p;
            if cur_p == 0 {
                w0 -= g.vwgt[u];
            } else {
                w0 += g.vwgt[u];
            }
            core::mem::swap(&mut id[u], &mut ed[u]);
            for &(v, w) in &g.adj[u] {
                let wi = w as isize;
                if part[v] == old_p {
                    id[v] += wi;
                    ed[v] -= wi;
                } else {
                    id[v] -= wi;
                    ed[v] += wi;
                }
            }
        }

        if best_cum_gain <= 0 {
            break;
        }
    }
}

/// Extract a vertex separator `(0=A, 1=B, 2=S)` from a 2-way edge bisection on a weighted graph
/// via exact König minimum vertex cover (Hopcroft–Karp).
fn konig_separator_weighted(g: &WeightedGraph, part: &[u8]) -> Vec<u8> {
    let n = g.n;
    let mut left_nodes = Vec::new();
    let mut right_nodes = Vec::new();
    let mut left_id = vec![usize::MAX; n];
    let mut right_id = vec![usize::MAX; n];

    for u in 0..n {
        let pu = part[u];
        let mut crosses = false;
        for &(v, _) in &g.adj[u] {
            if part[v] != pu {
                crosses = true;
                break;
            }
        }
        if crosses {
            if pu == 0 {
                left_id[u] = left_nodes.len();
                left_nodes.push(u);
            } else {
                right_id[u] = right_nodes.len();
                right_nodes.push(u);
            }
        }
    }

    let nl = left_nodes.len();
    let nr = right_nodes.len();
    let mut side = part.to_vec();
    if nl == 0 || nr == 0 {
        return side;
    }

    let mut bip_adj: Vec<Vec<usize>> = vec![Vec::new(); nl];
    for (li, &u) in left_nodes.iter().enumerate() {
        for &(v, _) in &g.adj[u] {
            let ri = right_id[v];
            if ri != usize::MAX {
                bip_adj[li].push(ri);
            }
        }
    }

    // Hopcroft–Karp maximum bipartite matching.
    let mut pair_l = vec![usize::MAX; nl];
    let mut pair_r = vec![usize::MAX; nr];
    let mut dist = vec![0usize; nl];
    let mut q = VecDeque::new();

    loop {
        q.clear();
        let mut found_aug = false;
        for li in 0..nl {
            if pair_l[li] == usize::MAX {
                dist[li] = 0;
                q.push_back(li);
            } else {
                dist[li] = usize::MAX;
            }
        }
        while let Some(li) = q.pop_front() {
            for &ri in &bip_adj[li] {
                let next_l = pair_r[ri];
                if next_l == usize::MAX {
                    found_aug = true;
                } else if dist[next_l] == usize::MAX {
                    dist[next_l] = dist[li] + 1;
                    q.push_back(next_l);
                }
            }
        }
        if !found_aug {
            break;
        }
        let mut next_edge = vec![0usize; nl];
        for start_l in 0..nl {
            if pair_l[start_l] != usize::MAX {
                continue;
            }
            let _ = hk_dfs(
                start_l,
                &bip_adj,
                &mut pair_l,
                &mut pair_r,
                &mut dist,
                &mut next_edge,
            );
        }
    }

    let mut vis_l = vec![false; nl];
    let mut vis_r = vec![false; nr];
    q.clear();
    for li in 0..nl {
        if pair_l[li] == usize::MAX {
            vis_l[li] = true;
            q.push_back(li);
        }
    }
    while let Some(li) = q.pop_front() {
        for &ri in &bip_adj[li] {
            if !vis_r[ri] {
                vis_r[ri] = true;
                let next_l = pair_r[ri];
                if next_l != usize::MAX && !vis_l[next_l] {
                    vis_l[next_l] = true;
                    q.push_back(next_l);
                }
            }
        }
    }

    for li in 0..nl {
        if !vis_l[li] {
            side[left_nodes[li]] = 2;
        }
    }
    for ri in 0..nr {
        if vis_r[ri] {
            side[right_nodes[ri]] = 2;
        }
    }

    // Compare König cover weight against pure left/right boundary covers (important for weighted
    // coarse graphs where vertex weights differ significantly).
    let w_konig: usize = (0..n).filter(|&u| side[u] == 2).map(|u| g.vwgt[u]).sum();
    let w_left: usize = left_nodes.iter().map(|&u| g.vwgt[u]).sum();
    let w_right: usize = right_nodes.iter().map(|&u| g.vwgt[u]).sum();

    if w_left < w_konig && w_left <= w_right {
        let mut s = part.to_vec();
        for &u in &left_nodes {
            s[u] = 2;
        }
        return s;
    }
    if w_right < w_konig {
        let mut s = part.to_vec();
        for &u in &right_nodes {
            s[u] = 2;
        }
        return s;
    }

    side
}

fn hk_dfs(
    u: usize,
    bip_adj: &[Vec<usize>],
    pair_l: &mut [usize],
    pair_r: &mut [usize],
    dist: &mut [usize],
    next_edge: &mut [usize],
) -> bool {
    while next_edge[u] < bip_adj[u].len() {
        let v = bip_adj[u][next_edge[u]];
        next_edge[u] += 1;
        let next_u = pair_r[v];
        if next_u == usize::MAX
            || (dist[next_u] == dist[u] + 1
                && hk_dfs(next_u, bip_adj, pair_l, pair_r, dist, next_edge))
        {
            pair_l[u] = v;
            pair_r[v] = u;
            return true;
        }
    }
    dist[u] = usize::MAX;
    false
}

/// METIS-style Weighted 2-Way Node-FM vertex-separator refinement (`FM_2WayNodeRefine2Sided`).
///
/// Directly minimizes separator vertex weight `w_s = sum_{u in S} vwgt[u]` while maintaining the
/// invariant that no edge connects A (`0`) directly to B (`1`) and keeping `w_a` and `w_b` balanced.
/// Uses two max-heaps (`S -> A` and `S -> B`) with lazy invalidation for `O(|S| log |S|)` passes
/// without an artificial move cap, so large projected separators on 2D/3D meshes refine completely.
fn refine_node_separator_fm(g: &WeightedGraph, side: &mut [u8], max_passes: usize) {
    let n = g.n;
    if n <= 3 {
        return;
    }

    let mut w_a = 0usize;
    let mut w_b = 0usize;
    let mut w_s = 0usize;
    for (&s, &w) in side.iter().zip(g.vwgt.iter()) {
        match s {
            0 => w_a += w,
            1 => w_b += w,
            _ => w_s += w,
        }
    }
    if w_s == 0 || w_a == 0 || w_b == 0 {
        return;
    }

    // pull_a[u] = sum of vwgt[v] for neighbors v of u currently in A (0).
    // pull_b[u] = sum of vwgt[v] for neighbors v of u currently in B (1).
    let mut pull_a = vec![0usize; n];
    let mut pull_b = vec![0usize; n];
    for u in 0..n {
        let mut pa = 0usize;
        let mut pb = 0usize;
        for &(v, _) in &g.adj[u] {
            match side[v] {
                0 => pa += g.vwgt[v],
                1 => pb += g.vwgt[v],
                _ => {}
            }
        }
        pull_a[u] = pa;
        pull_b[u] = pb;
    }

    let mut locked = vec![false; n];
    let mut heap_a: BinaryHeap<(isize, usize)> = BinaryHeap::new();
    let mut heap_b: BinaryHeap<(isize, usize)> = BinaryHeap::new();

    struct NodeMove {
        u: usize,
        to_side: u8, // 0 = moved S->A, 1 = moved S->B
        pulled: Vec<usize>,
    }

    let pop_valid = |heap: &mut BinaryHeap<(isize, usize)>,
                     side: &[u8],
                     locked: &[bool],
                     pull_other: &[usize]|
     -> Option<(isize, usize)> {
        while let Some(&(gain, u)) = heap.peek() {
            if locked[u] || side[u] != 2 {
                heap.pop();
                continue;
            }
            let cur_gain = (g.vwgt[u] as isize) - (pull_other[u] as isize);
            if cur_gain != gain {
                heap.pop();
                continue;
            }
            return Some((gain, u));
        }
        None
    };

    for _pass in 0..max_passes {
        locked.fill(false);
        heap_a.clear();
        heap_b.clear();
        let mut sep_count = 0usize;
        for u in 0..n {
            if side[u] == 2 {
                sep_count += 1;
                let wu = g.vwgt[u] as isize;
                heap_a.push((wu - pull_b[u] as isize, u));
                heap_b.push((wu - pull_a[u] as isize, u));
            }
        }
        if sep_count == 0 {
            break;
        }

        let max_vwgt = g.vwgt.iter().copied().max().unwrap_or(1);
        let start_imbal = w_a.abs_diff(w_b);
        let max_moves = (sep_count * 2).min(n);
        let stale_limit = (sep_count / 2).clamp(32, 100);
        let mut moves: Vec<NodeMove> = Vec::with_capacity(max_moves.min(2048));
        let mut cum_gain = 0isize;
        let mut best_cum_gain = 0isize;
        let mut best_imbal = start_imbal;
        let mut best_step = 0usize;
        let mut stale = 0usize;

        for _step in 0..max_moves {
            let cur_imbal = w_a.abs_diff(w_b);
            let cur_ab = w_a + w_b;

            // Evaluate top valid candidate from each direction (`S -> A` and `S -> B`).
            let cand_a = loop {
                match pop_valid(&mut heap_a, side, &locked, &pull_b) {
                    Some((gain, u)) => {
                        let wu = g.vwgt[u];
                        let pb = pull_b[u];
                        let new_wa = w_a + wu;
                        let new_wb = w_b.saturating_sub(pb);
                        if new_wb == 0 {
                            heap_a.pop();
                            continue;
                        }
                        let ab = new_wa + new_wb;
                        let max_side = (ab * 58) / 100 + max_vwgt;
                        let imbal = new_wa.abs_diff(new_wb);
                        let bal_ok =
                            (new_wa <= max_side && new_wb <= max_side) || imbal < cur_imbal;
                        if bal_ok {
                            break Some((gain, imbal, u));
                        }
                        if w_a * 100 <= cur_ab * 58 {
                            heap_a.pop();
                            continue;
                        }
                        break None;
                    }
                    None => break None,
                }
            };
            let cand_b = loop {
                match pop_valid(&mut heap_b, side, &locked, &pull_a) {
                    Some((gain, u)) => {
                        let wu = g.vwgt[u];
                        let pa = pull_a[u];
                        let new_wa = w_a.saturating_sub(pa);
                        let new_wb = w_b + wu;
                        if new_wa == 0 {
                            heap_b.pop();
                            continue;
                        }
                        let ab = new_wa + new_wb;
                        let max_side = (ab * 58) / 100 + max_vwgt;
                        let imbal = new_wa.abs_diff(new_wb);
                        let bal_ok =
                            (new_wa <= max_side && new_wb <= max_side) || imbal < cur_imbal;
                        if bal_ok {
                            break Some((gain, imbal, u));
                        }
                        if w_b * 100 <= cur_ab * 58 {
                            heap_b.pop();
                            continue;
                        }
                        break None;
                    }
                    None => break None,
                }
            };

            let (best_gain, best_u, best_to) = match (cand_a, cand_b) {
                (Some((ga, ia, ua)), Some((gb, ib, ub))) => {
                    if ga > gb || (ga == gb && ia <= ib) {
                        heap_a.pop();
                        (ga, ua, 0u8)
                    } else {
                        heap_b.pop();
                        (gb, ub, 1u8)
                    }
                }
                (Some((ga, _, ua)), None) => {
                    heap_a.pop();
                    (ga, ua, 0u8)
                }
                (None, Some((gb, _, ub))) => {
                    heap_b.pop();
                    (gb, ub, 1u8)
                }
                (None, None) => break,
            };

            let u = best_u;
            let wu = g.vwgt[u];
            locked[u] = true;
            let mut pulled = Vec::new();

            if best_to == 0 {
                // Move u: S (2) -> A (0)
                side[u] = 0;
                w_a += wu;
                for &(v, _) in &g.adj[u] {
                    pull_a[v] += wu;
                }
                for &(v, _) in &g.adj[u] {
                    if side[v] == 1 {
                        let wv = g.vwgt[v];
                        side[v] = 2;
                        w_b -= wv;
                        pulled.push(v);
                        for &(z, _) in &g.adj[v] {
                            pull_b[z] -= wv;
                        }
                    }
                }
                // Push updated gains for affected separator vertices.
                for &(v, _) in &g.adj[u] {
                    if side[v] == 2 && !locked[v] {
                        let wv = g.vwgt[v] as isize;
                        heap_b.push((wv - pull_a[v] as isize, v));
                    }
                }
                for &v in &pulled {
                    if !locked[v] {
                        let wv = g.vwgt[v] as isize;
                        heap_a.push((wv - pull_b[v] as isize, v));
                    }
                    for &(z, _) in &g.adj[v] {
                        if side[z] == 2 && !locked[z] {
                            let wz = g.vwgt[z] as isize;
                            heap_a.push((wz - pull_b[z] as isize, z));
                        }
                    }
                }
            } else {
                // Move u: S (2) -> B (1)
                side[u] = 1;
                w_b += wu;
                for &(v, _) in &g.adj[u] {
                    pull_b[v] += wu;
                }
                for &(v, _) in &g.adj[u] {
                    if side[v] == 0 {
                        let wv = g.vwgt[v];
                        side[v] = 2;
                        w_a -= wv;
                        pulled.push(v);
                        for &(z, _) in &g.adj[v] {
                            pull_a[z] -= wv;
                        }
                    }
                }
                for &(v, _) in &g.adj[u] {
                    if side[v] == 2 && !locked[v] {
                        let wv = g.vwgt[v] as isize;
                        heap_a.push((wv - pull_b[v] as isize, v));
                    }
                }
                for &v in &pulled {
                    if !locked[v] {
                        let wv = g.vwgt[v] as isize;
                        heap_b.push((wv - pull_a[v] as isize, v));
                    }
                    for &(z, _) in &g.adj[v] {
                        if side[z] == 2 && !locked[z] {
                            let wz = g.vwgt[z] as isize;
                            heap_b.push((wz - pull_a[z] as isize, z));
                        }
                    }
                }
            }

            cum_gain += best_gain;
            moves.push(NodeMove {
                u,
                to_side: best_to,
                pulled,
            });

            let new_imbal = w_a.abs_diff(w_b);
            if cum_gain > best_cum_gain || (cum_gain == best_cum_gain && new_imbal < best_imbal) {
                best_cum_gain = cum_gain;
                best_imbal = new_imbal;
                best_step = moves.len();
                stale = 0;
            } else {
                stale += 1;
                if stale >= stale_limit {
                    break;
                }
            }
        }

        // Roll back moves after `best_step`.
        while moves.len() > best_step {
            let m = moves.pop().unwrap();
            let u = m.u;
            let wu = g.vwgt[u];
            if m.to_side == 0 {
                // Undo pulled: S (2) -> B (1)
                for &v in &m.pulled {
                    let wv = g.vwgt[v];
                    side[v] = 1;
                    w_b += wv;
                    for &(z, _) in &g.adj[v] {
                        pull_b[z] += wv;
                    }
                }
                // Undo u: A (0) -> S (2)
                side[u] = 2;
                w_a -= wu;
                for &(v, _) in &g.adj[u] {
                    pull_a[v] -= wu;
                }
            } else {
                // Undo pulled: S (2) -> A (0)
                for &v in &m.pulled {
                    let wv = g.vwgt[v];
                    side[v] = 0;
                    w_a += wv;
                    for &(z, _) in &g.adj[v] {
                        pull_a[z] += wv;
                    }
                }
                // Undo u: B (1) -> S (2)
                side[u] = 2;
                w_b -= wu;
                for &(v, _) in &g.adj[u] {
                    pull_b[v] -= wu;
                }
            }
        }

        if best_cum_gain <= 0 && (best_step == 0 || best_imbal >= start_imbal) {
            break;
        }
    }
}

/// METIS-style 1-Sided Weighted Node-FM vertex-separator refinement (`FM_2WayNodeRefine1Sided`).
///
/// Each pass sweeps separator vertices in a single direction (`S -> A` or `S -> B`, starting with
/// the lighter side and alternating), thinning projected coarse separator bands into clean,
/// straight 1-vertex-wide cuts without the sawtooth artifacts of simultaneous 2-sided moves.
fn refine_node_separator_1sided(g: &WeightedGraph, side: &mut [u8], max_passes: usize) {
    let n = g.n;
    if n <= 3 || max_passes == 0 {
        return;
    }

    let mut w_a = 0usize;
    let mut w_b = 0usize;
    let mut w_s = 0usize;
    for (&s, &w) in side.iter().zip(g.vwgt.iter()) {
        match s {
            0 => w_a += w,
            1 => w_b += w,
            _ => w_s += w,
        }
    }
    if w_s == 0 || w_a == 0 || w_b == 0 {
        return;
    }

    let mut pull_a = vec![0usize; n];
    let mut pull_b = vec![0usize; n];
    for u in 0..n {
        let mut pa = 0usize;
        let mut pb = 0usize;
        for &(v, _) in &g.adj[u] {
            match side[v] {
                0 => pa += g.vwgt[v],
                1 => pb += g.vwgt[v],
                _ => {}
            }
        }
        pull_a[u] = pa;
        pull_b[u] = pb;
    }

    let max_vwgt = g.vwgt.iter().copied().max().unwrap_or(1);
    let mut locked = vec![false; n];
    let mut heap: BinaryHeap<(isize, usize)> = BinaryHeap::new();
    let mut to_side: u8 = if w_a <= w_b { 0 } else { 1 };
    let mut no_improve_streak = 0usize;

    for pass in 0..max_passes {
        if pass > 0 {
            to_side = 1 - to_side;
        }
        let other_side = 1 - to_side;

        locked.fill(false);
        heap.clear();
        let mut sep_count = 0usize;
        for u in 0..n {
            if side[u] == 2 {
                sep_count += 1;
                let pull_other = if to_side == 0 { pull_b[u] } else { pull_a[u] };
                heap.push((g.vwgt[u] as isize - pull_other as isize, u));
            }
        }
        if sep_count == 0 {
            break;
        }

        let start_imbal = w_a.abs_diff(w_b);
        let max_moves = (sep_count * 2).min(n);
        let stale_limit = (sep_count / 2).clamp(32, 100);
        let mut moves: Vec<(usize, Vec<usize>)> = Vec::with_capacity(max_moves.min(2048));
        let mut cum_gain = 0isize;
        let mut best_cum_gain = 0isize;
        let mut best_imbal = start_imbal;
        let mut best_step = 0usize;
        let mut stale = 0usize;

        for _step in 0..max_moves {
            let cur_imbal = w_a.abs_diff(w_b);
            let cur_ab = w_a + w_b;

            let chosen = loop {
                match heap.pop() {
                    Some((gain, u)) => {
                        if locked[u] || side[u] != 2 {
                            continue;
                        }
                        let pull_other = if to_side == 0 { pull_b[u] } else { pull_a[u] };
                        let cur_gain = (g.vwgt[u] as isize) - (pull_other as isize);
                        if cur_gain != gain {
                            continue;
                        }
                        let wu = g.vwgt[u];
                        let (new_w_to, new_w_other) = if to_side == 0 {
                            (w_a + wu, w_b.saturating_sub(pull_other))
                        } else {
                            (w_b + wu, w_a.saturating_sub(pull_other))
                        };
                        if new_w_other == 0 {
                            continue;
                        }
                        let ab = new_w_to + new_w_other;
                        let max_side = (ab * 58) / 100 + max_vwgt;
                        let imbal = new_w_to.abs_diff(new_w_other);
                        if (new_w_to <= max_side && new_w_other <= max_side) || imbal < cur_imbal {
                            break Some((gain, u));
                        }
                        let cur_w_to = if to_side == 0 { w_a } else { w_b };
                        if cur_w_to * 100 <= cur_ab * 58 {
                            continue;
                        }
                        break None;
                    }
                    None => break None,
                }
            };

            let Some((best_gain, u)) = chosen else {
                break;
            };

            let wu = g.vwgt[u];
            locked[u] = true;
            side[u] = to_side;
            let mut pulled = Vec::new();

            if to_side == 0 {
                w_a += wu;
                for &(v, _) in &g.adj[u] {
                    pull_a[v] += wu;
                }
                for &(v, _) in &g.adj[u] {
                    if side[v] == other_side {
                        let wv = g.vwgt[v];
                        side[v] = 2;
                        w_b -= wv;
                        pulled.push(v);
                        for &(z, _) in &g.adj[v] {
                            pull_b[z] -= wv;
                        }
                    }
                }
                for &v in &pulled {
                    if !locked[v] {
                        heap.push((g.vwgt[v] as isize - pull_b[v] as isize, v));
                    }
                    for &(z, _) in &g.adj[v] {
                        if side[z] == 2 && !locked[z] {
                            heap.push((g.vwgt[z] as isize - pull_b[z] as isize, z));
                        }
                    }
                }
            } else {
                w_b += wu;
                for &(v, _) in &g.adj[u] {
                    pull_b[v] += wu;
                }
                for &(v, _) in &g.adj[u] {
                    if side[v] == other_side {
                        let wv = g.vwgt[v];
                        side[v] = 2;
                        w_a -= wv;
                        pulled.push(v);
                        for &(z, _) in &g.adj[v] {
                            pull_a[z] -= wv;
                        }
                    }
                }
                for &v in &pulled {
                    if !locked[v] {
                        heap.push((g.vwgt[v] as isize - pull_a[v] as isize, v));
                    }
                    for &(z, _) in &g.adj[v] {
                        if side[z] == 2 && !locked[z] {
                            heap.push((g.vwgt[z] as isize - pull_a[z] as isize, z));
                        }
                    }
                }
            }

            cum_gain += best_gain;
            moves.push((u, pulled));

            let new_imbal = w_a.abs_diff(w_b);
            if cum_gain > best_cum_gain || (cum_gain == best_cum_gain && new_imbal < best_imbal) {
                best_cum_gain = cum_gain;
                best_imbal = new_imbal;
                best_step = moves.len();
                stale = 0;
            } else {
                stale += 1;
                if stale >= stale_limit {
                    break;
                }
            }
        }

        // Roll back moves after `best_step`.
        while moves.len() > best_step {
            let (u, pulled) = moves.pop().unwrap();
            let wu = g.vwgt[u];
            if to_side == 0 {
                for &v in &pulled {
                    let wv = g.vwgt[v];
                    side[v] = 1;
                    w_b += wv;
                    for &(z, _) in &g.adj[v] {
                        pull_b[z] += wv;
                    }
                }
                side[u] = 2;
                w_a -= wu;
                for &(v, _) in &g.adj[u] {
                    pull_a[v] -= wu;
                }
            } else {
                for &v in &pulled {
                    let wv = g.vwgt[v];
                    side[v] = 0;
                    w_a += wv;
                    for &(z, _) in &g.adj[v] {
                        pull_a[z] += wv;
                    }
                }
                side[u] = 2;
                w_b -= wu;
                for &(v, _) in &g.adj[u] {
                    pull_b[v] -= wu;
                }
            }
        }

        if best_cum_gain > 0 || (best_step > 0 && best_imbal < start_imbal) {
            no_improve_streak = 0;
        } else {
            no_improve_streak += 1;
            if no_improve_streak >= 2 {
                break;
            }
        }
    }
}

/// Evaluate separator quality: balanced cuts beat severely imbalanced cuts, then smaller separator
/// weight wins, breaking ties by better balance.
fn separator_score(g: &WeightedGraph, side: &[u8]) -> (u8, usize, usize) {
    let mut w_a = 0usize;
    let mut w_b = 0usize;
    let mut w_s = 0usize;
    let mut max_vwgt = 1usize;
    for (u, &s) in side.iter().enumerate() {
        let w = g.vwgt[u];
        if w > max_vwgt {
            max_vwgt = w;
        }
        match s {
            0 => w_a += w,
            1 => w_b += w,
            _ => w_s += w,
        }
    }
    if w_a == 0 || w_b == 0 {
        return (2, usize::MAX, usize::MAX);
    }
    let ab = w_a + w_b;
    let max_side = w_a.max(w_b);
    let tier = if max_side <= (ab * 60) / 100 + max_vwgt {
        0
    } else {
        1
    };
    (tier, w_s, w_a.abs_diff(w_b))
}

/// Compute an initial 2-way edge bisection on a small coarsest graph using the Fiedler vector
/// (smallest non-trivial generalized eigenvector of `L x = λ M x`, `M = diag(vwgt)`) via
/// full-reorthogonalized Lanczos + cyclic Jacobi on the tiny projected tridiagonal matrix.
fn spectral_bisection_part(g: &WeightedGraph) -> Option<Vec<u8>> {
    let n = g.n;
    if n < 4 {
        return None;
    }
    let total_w = g.total_weight();
    if total_w == 0 {
        return None;
    }

    let inv_sqrt_m: Vec<f64> = g
        .vwgt
        .iter()
        .map(|&w| 1.0 / (w.max(1) as f64).sqrt())
        .collect();
    let total_wf = total_w as f64;
    let q0: Vec<f64> = g
        .vwgt
        .iter()
        .map(|&w| (w as f64 / total_wf).sqrt())
        .collect();
    let deg_w: Vec<f64> = g
        .adj
        .iter()
        .map(|nbrs| nbrs.iter().map(|&(_, w)| w as f64).sum::<f64>())
        .collect();

    // Deterministic starting vector orthogonal to q0 = M^{1/2} 1 / ||M^{1/2} 1||.
    let mut v: Vec<f64> = (0..n)
        .map(|i| {
            let h = (i.wrapping_mul(2_654_435_761) ^ (i >> 3)) & 0xffff;
            (h as f64) * (2.0 / 65535.0) - 1.0
        })
        .collect();
    let d0: f64 = v.iter().zip(q0.iter()).map(|(&a, &b)| a * b).sum();
    for i in 0..n {
        v[i] -= d0 * q0[i];
    }
    let mut nrm = v.iter().map(|&a| a * a).sum::<f64>().sqrt();
    if nrm < 1e-12 {
        return None;
    }
    for x in &mut v {
        *x /= nrm;
    }

    let max_m = 36usize.min(n - 1);
    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(max_m + 1);
    q_basis.push(v);
    let mut alpha = Vec::with_capacity(max_m);
    let mut beta = Vec::with_capacity(max_m);
    let mut z = vec![0.0f64; n];

    for k in 0..max_m {
        let qk = &q_basis[k];
        // z = M^{-1/2} L M^{-1/2} qk
        for u in 0..n {
            let su = inv_sqrt_m[u];
            let mut acc = deg_w[u] * (su * qk[u]);
            for &(nbr, w) in &g.adj[u] {
                acc -= (w as f64) * (inv_sqrt_m[nbr] * qk[nbr]);
            }
            z[u] = su * acc;
        }
        let ak: f64 = qk.iter().zip(z.iter()).map(|(&a, &b)| a * b).sum();
        alpha.push(ak);

        // Full double Gram-Schmidt against q0 and q_basis[0..=k].
        for _ in 0..2 {
            let h0: f64 = q0.iter().zip(z.iter()).map(|(&a, &b)| a * b).sum();
            for i in 0..n {
                z[i] -= h0 * q0[i];
            }
            for qj in &q_basis {
                let hj: f64 = qj.iter().zip(z.iter()).map(|(&a, &b)| a * b).sum();
                for i in 0..n {
                    z[i] -= hj * qj[i];
                }
            }
        }
        nrm = z.iter().map(|&a| a * a).sum::<f64>().sqrt();
        if nrm < 1e-11 || k + 1 == max_m {
            break;
        }
        beta.push(nrm);
        let mut qnext = vec![0.0f64; n];
        for i in 0..n {
            qnext[i] = z[i] / nrm;
        }
        q_basis.push(qnext);
    }

    let m = alpha.len();
    if m == 0 {
        return None;
    }

    // Build symmetric m x m tridiagonal matrix T and diagonalize via cyclic Jacobi.
    let mut t = vec![0.0f64; m * m];
    let mut eigvec = vec![0.0f64; m * m];
    for i in 0..m {
        t[i * m + i] = alpha[i];
        eigvec[i * m + i] = 1.0;
        if i + 1 < m && i < beta.len() {
            t[i * m + (i + 1)] = beta[i];
            t[(i + 1) * m + i] = beta[i];
        }
    }
    for _sweep in 0..12 {
        let mut max_off = 0.0f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = t[p * m + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-13 {
                    continue;
                }
                let app = t[p * m + p];
                let aqq = t[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let tt = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + tt * tt).sqrt();
                let s = tt * c;

                t[p * m + p] = app - tt * apq;
                t[q * m + q] = aqq + tt * apq;
                t[p * m + q] = 0.0;
                t[q * m + p] = 0.0;
                for r in 0..m {
                    if r != p && r != q {
                        let arp = t[r * m + p];
                        let arq = t[r * m + q];
                        t[r * m + p] = c * arp - s * arq;
                        t[p * m + r] = t[r * m + p];
                        t[r * m + q] = s * arp + c * arq;
                        t[q * m + r] = t[r * m + q];
                    }
                }
                for r in 0..m {
                    let vp = eigvec[r * m + p];
                    let vq = eigvec[r * m + q];
                    eigvec[r * m + p] = c * vp - s * vq;
                    eigvec[r * m + q] = s * vp + c * vq;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }

    // Pick eigenvector corresponding to the smallest Ritz eigenvalue.
    let mut best_col = 0usize;
    let mut best_ev = t[0];
    for j in 1..m {
        if t[j * m + j] < best_ev {
            best_ev = t[j * m + j];
            best_col = j;
        }
    }

    // Reconstruct x = M^{-1/2} sum_k eigvec[k, best_col] * q_basis[k].
    let mut x = vec![0.0f64; n];
    for k in 0..m {
        let ck = eigvec[k * m + best_col];
        let qk = &q_basis[k];
        for i in 0..n {
            x[i] += ck * qk[i];
        }
    }
    for i in 0..n {
        x[i] *= inv_sqrt_m[i];
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| x[a].total_cmp(&x[b]).then_with(|| a.cmp(&b)));

    // Sweep along sorted Fiedler order to find the minimum weighted edge-cut split within [45%, 55%].
    let min_w = (total_w * 45) / 100;
    let max_w = total_w - min_w;
    let mut in_a = vec![false; n];
    let mut w_a = 0usize;
    let mut cut_w = 0usize;
    let mut best_pos = usize::MAX;
    let mut best_key = (usize::MAX, usize::MAX);
    let mut fallback_pos = 0usize;
    let mut fallback_imbal = usize::MAX;

    for (pos, &u) in order.iter().enumerate() {
        if pos + 1 == n {
            break;
        }
        in_a[u] = true;
        w_a += g.vwgt[u];
        for &(nbr, w) in &g.adj[u] {
            if in_a[nbr] {
                cut_w -= w;
            } else {
                cut_w += w;
            }
        }
        let imbal = w_a.abs_diff(total_w - w_a);
        if imbal < fallback_imbal {
            fallback_imbal = imbal;
            fallback_pos = pos;
        }
        if w_a >= min_w && w_a <= max_w {
            let key = (cut_w, imbal);
            if key < best_key {
                best_key = key;
                best_pos = pos;
            }
        }
    }

    let split_pos = if best_pos != usize::MAX {
        best_pos
    } else {
        fallback_pos
    };
    let mut part = vec![1u8; n];
    for &u in &order[..=split_pos] {
        part[u] = 0;
    }
    Some(part)
}

/// Initial 3-way vertex separator on the coarsest graph via Spectral (Fiedler) + multi-start GGGP
/// + BFS + FM + König + Weighted Node-FM.
fn initial_vertex_separator(g: &WeightedGraph, use_spectral: bool) -> Vec<u8> {
    let n = g.n;
    let total_w = g.total_weight();
    let target_w = total_w / 2;

    // 4 diverse seeds (2 pseudo-peripheral + 2 spread-out) complementing the global Fiedler cut.
    let mut seeds = Vec::with_capacity(4);
    for k in 0..2 {
        let s0 = (k * n) / 2;
        seeds.push(pseudo_peripheral(g, s0.min(n - 1)));
    }
    for k in 0..2 {
        let s0 = ((2 * k + 1) * n) / 4;
        seeds.push(s0.min(n - 1));
    }

    let mut best_side = vec![0u8; n];
    let mut best_score = (u8::MAX, usize::MAX, usize::MAX);

    // Strategy 0: Spectral (Fiedler) initial bisection on the coarsest graph.
    if use_spectral && let Some(mut part) = spectral_bisection_part(g) {
        refine_bisection_fm(g, &mut part, 8);
        let mut side = konig_separator_weighted(g, &part);
        refine_node_separator_1sided(g, &mut side, 6);
        refine_node_separator_fm(g, &mut side, 4);
        let sc = separator_score(g, &side);
        if sc < best_score {
            best_score = sc;
            best_side = side;
        }
    }

    let mut gain = vec![0isize; n];
    let mut in_a = vec![false; n];
    let mut q = VecDeque::new();

    for &seed in &seeds {
        // Strategy A: Greedy Graph Growing (GGGP)
        {
            in_a.fill(false);
            for (g_slot, adj_u) in gain.iter_mut().zip(g.adj.iter()) {
                let deg_w: usize = adj_u.iter().map(|&(_, w)| w).sum();
                *g_slot = -(deg_w as isize);
            }
            let mut part = vec![1u8; n];
            let mut w_a = 0usize;
            let mut frontier = vec![seed];

            while w_a < target_w {
                let mut best_pos = usize::MAX;
                let mut best_val = isize::MIN;
                for (pos, &u) in frontier.iter().enumerate() {
                    if !in_a[u] && gain[u] > best_val {
                        best_val = gain[u];
                        best_pos = pos;
                    }
                }
                let chosen = if best_pos != usize::MAX {
                    frontier.swap_remove(best_pos)
                } else {
                    match (0..n).find(|&u| !in_a[u]) {
                        Some(u) => u,
                        None => break,
                    }
                };
                if in_a[chosen] {
                    continue;
                }
                in_a[chosen] = true;
                part[chosen] = 0;
                w_a += g.vwgt[chosen];
                for &(v, w) in &g.adj[chosen] {
                    if !in_a[v] {
                        gain[v] += 2 * (w as isize);
                        frontier.push(v);
                    }
                }
            }

            refine_bisection_fm(g, &mut part, 6);
            let mut side = konig_separator_weighted(g, &part);
            refine_node_separator_1sided(g, &mut side, 6);
            refine_node_separator_fm(g, &mut side, 4);
            let sc = separator_score(g, &side);
            if sc < best_score {
                best_score = sc;
                best_side = side;
            }
        }

        // Strategy B: Pure BFS level-set bisection (produces clean planar cuts on grids/meshes)
        {
            in_a.fill(false);
            let mut part = vec![1u8; n];
            let mut w_a = 0usize;
            q.clear();
            in_a[seed] = true;
            q.push_back(seed);
            while w_a < target_w {
                let u = match q.pop_front() {
                    Some(u) => u,
                    None => match (0..n).find(|&v| !in_a[v]) {
                        Some(v) => {
                            in_a[v] = true;
                            v
                        }
                        None => break,
                    },
                };
                part[u] = 0;
                w_a += g.vwgt[u];
                for &(v, _) in &g.adj[u] {
                    if !in_a[v] {
                        in_a[v] = true;
                        q.push_back(v);
                    }
                }
            }

            refine_bisection_fm(g, &mut part, 6);
            let mut side = konig_separator_weighted(g, &part);
            refine_node_separator_1sided(g, &mut side, 6);
            refine_node_separator_fm(g, &mut side, 4);
            let sc = separator_score(g, &side);
            if sc < best_score {
                best_score = sc;
                best_side = side;
            }
        }
    }

    best_side
}

/// Multilevel 2-way vertex separator (`0 = A, 1 = B, 2 = S`) via HEM coarsening + direct
/// multilevel Weighted Node-FM uncoarsening (METIS `MlevelNodeBisection`).
pub(crate) fn multilevel_vertex_separator(adj: &[Vec<usize>]) -> Vec<u8> {
    let base_graph = WeightedGraph::from_unweighted(adj);
    let coarse_stop = if adj.len() >= 4096 {
        120
    } else {
        COARSE_STOP_SIZE
    };
    let max_vwgt = ((base_graph.n * 3) / (2 * coarse_stop)).max(2);
    let num_trials = if adj.len() >= 16_384 { 2 } else { 1 };
    let use_spectral = adj.len() >= 2048;

    let mut best_side: Vec<u8> = Vec::new();
    let mut best_score = (u8::MAX, usize::MAX, usize::MAX);

    for trial in 0..num_trials {
        let mut graphs: Vec<WeightedGraph> = Vec::new();
        let mut maps: Vec<Vec<usize>> = Vec::new();

        let seed_base = trial * 37 + 1;
        if base_graph.n > coarse_stop {
            let (coarse, map) = coarsen_hem(&base_graph, seed_base, max_vwgt);
            if coarse.n * 10 < base_graph.n * 9 {
                maps.push(map);
                graphs.push(coarse);
                let mut level = 1usize;
                while graphs.last().unwrap().n > coarse_stop {
                    let cur = graphs.last().unwrap();
                    let (c2, m2) = coarsen_hem(cur, seed_base + level * 5, max_vwgt);
                    if c2.n * 10 >= cur.n * 9 {
                        break;
                    }
                    maps.push(m2);
                    graphs.push(c2);
                    level += 1;
                }
            }
        }

        let mut side = if let Some(coarsest) = graphs.last() {
            initial_vertex_separator(coarsest, use_spectral)
        } else {
            initial_vertex_separator(&base_graph, use_spectral)
        };

        while let Some(map) = maps.pop() {
            graphs.pop();
            let fine = graphs.last().unwrap_or(&base_graph);
            let mut fine_side = vec![0u8; fine.n];
            for (u, &cu) in map.iter().enumerate() {
                fine_side[u] = side[cu];
            }
            refine_node_separator_1sided(fine, &mut fine_side, 6);
            side = fine_side;
        }
        refine_node_separator_fm(&base_graph, &mut side, 2);

        let sc = separator_score(&base_graph, &side);
        if sc < best_score {
            best_score = sc;
            best_side = side;
        }
    }

    best_side
}

/// Extract induced subgraph on `nodes` with local indices `0..nodes.len()`.
pub(crate) fn induced_subgraph(
    global_adj: &[Vec<usize>],
    nodes: &[usize],
    global_to_local: &mut [usize],
) -> Vec<Vec<usize>> {
    let k = nodes.len();
    for (li, &u) in nodes.iter().enumerate() {
        global_to_local[u] = li;
    }
    let mut sub_adj = vec![Vec::new(); k];
    for (li, &u) in nodes.iter().enumerate() {
        for &v in &global_adj[u] {
            let lv = global_to_local[v];
            if lv != usize::MAX {
                sub_adj[li].push(lv);
            }
        }
    }
    for &u in nodes {
        global_to_local[u] = usize::MAX;
    }
    sub_adj
}

/// Order `nodes` using Halo-aware AMD (`amd_order_halo`), attaching all uneliminated external
/// neighbors (ancestor separator nodes) as fixed halo vertices so boundary vertices keep their
/// true external degree and are eliminated after strictly interior vertices.
fn order_subset_with_halo(
    global_adj: &[Vec<usize>],
    nodes: &[usize],
    eliminated: &mut [bool],
    global_to_local: &mut [usize],
    out_perm: &mut Vec<usize>,
) {
    let k = nodes.len();
    if k == 0 {
        return;
    }
    if k == 1 {
        let u = nodes[0];
        eliminated[u] = true;
        out_perm.push(u);
        return;
    }

    for (li, &u) in nodes.iter().enumerate() {
        global_to_local[u] = li;
    }

    let mut halo_nodes: Vec<usize> = Vec::new();
    let mut halo_adj: Vec<Vec<usize>> = vec![Vec::new(); k];

    for (li, &u) in nodes.iter().enumerate() {
        for &v in &global_adj[u] {
            let lv = global_to_local[v];
            if lv != usize::MAX {
                halo_adj[li].push(lv);
            } else if !eliminated[v] {
                let hid = k + halo_nodes.len();
                global_to_local[v] = hid;
                halo_nodes.push(v);
                halo_adj[li].push(hid);
            }
        }
    }

    let total_n = k + halo_nodes.len();
    // Clean up global_to_local scratch map.
    for &u in nodes {
        global_to_local[u] = usize::MAX;
    }
    for &h in &halo_nodes {
        global_to_local[h] = usize::MAX;
    }

    // Pad adjacency list with empty entries for halo vertices (never eliminated).
    halo_adj.resize_with(total_n, Vec::new);

    let local_perm = amd_order_halo(k, total_n, &halo_adj);
    for lp in local_perm {
        let u = nodes[lp];
        eliminated[u] = true;
        out_perm.push(u);
    }
}

/// Find connected components of an adjacency list.
fn connected_components(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = adj.len();
    let mut vis = vec![false; n];
    let mut comps = Vec::new();
    let mut q = VecDeque::new();
    for start in 0..n {
        if vis[start] {
            continue;
        }
        vis[start] = true;
        q.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !vis[v] {
                    vis[v] = true;
                    q.push_back(v);
                }
            }
        }
        comps.push(comp);
    }
    comps
}

/// Recursive Nested Dissection ordering of a subgraph, appending original vertex IDs to `out_perm`.
fn nd_order_recursive(
    global_adj: &[Vec<usize>],
    sub_nodes: &[usize],
    eliminated: &mut [bool],
    scratch_map: &mut [usize],
    out_perm: &mut Vec<usize>,
) {
    let n = sub_nodes.len();
    if n == 0 {
        return;
    }
    if n <= ND_LEAF_THRESHOLD {
        order_subset_with_halo(global_adj, sub_nodes, eliminated, scratch_map, out_perm);
        return;
    }

    let sub_adj = induced_subgraph(global_adj, sub_nodes, scratch_map);

    // Split disconnected components first so each bisection runs on a connected graph.
    let comps = connected_components(&sub_adj);
    if comps.len() > 1 {
        for comp in comps {
            let comp_nodes: Vec<usize> = comp.iter().map(|&li| sub_nodes[li]).collect();
            nd_order_recursive(global_adj, &comp_nodes, eliminated, scratch_map, out_perm);
        }
        return;
    }

    // Multilevel HEM coarsening + multi-start initial vertex separator + multilevel Node-FM.
    let side = multilevel_vertex_separator(&sub_adj);

    let mut nodes_a = Vec::new();
    let mut nodes_b = Vec::new();
    let mut nodes_s = Vec::new();
    for (li, &s) in side.iter().enumerate() {
        let orig = sub_nodes[li];
        match s {
            0 => nodes_a.push(orig),
            1 => nodes_b.push(orig),
            _ => nodes_s.push(orig),
        }
    }

    // Guard against degenerate separator consuming almost the entire graph (e.g. dense clique).
    if nodes_a.is_empty() || nodes_b.is_empty() || nodes_s.len() * 10 >= n * 8 {
        order_subset_with_halo(global_adj, sub_nodes, eliminated, scratch_map, out_perm);
        return;
    }

    // Order Part A, then Part B, then Separator S last.
    nd_order_recursive(global_adj, &nodes_a, eliminated, scratch_map, out_perm);
    nd_order_recursive(global_adj, &nodes_b, eliminated, scratch_map, out_perm);

    // Order separator vertices with Halo-aware AMD (or ascending degree if huge).
    if nodes_s.len() <= 2048 {
        order_subset_with_halo(global_adj, &nodes_s, eliminated, scratch_map, out_perm);
    } else {
        nodes_s.sort_unstable_by_key(|&u| (global_adj[u].len(), u));
        for u in nodes_s {
            eliminated[u] = true;
            out_perm.push(u);
        }
    }
}

/// Compute a fill-reducing permutation `perm` of `0..n` using pure-Rust Multilevel Nested
/// Dissection.
///
/// Implements a METIS-style recursive vertex-separator dissection pipeline tailored to 2D/3D
/// meshes, finite-element stiffness matrices, and large SLAM / bundle-adjustment graphs:
/// 1. **Connected-component splitting**: decomposes disconnected subgraphs and orders each
///    component independently.
/// 2. **Heavy-Edge Matching (HEM) coarsening**: repeatedly contracts matched vertex pairs while
///    accumulating vertex and edge weights until the coarse graph reaches `≤ 60` vertices.
/// 3. **Multi-start initial vertex separator**: runs Greedy Graph Growing (GGGP) and BFS
///    bisections from diverse pseudo-peripheral and distributed seeds, refines edge cuts with
///    Fiduccia–Mattheyses (FM), extracts an exact minimum vertex separator via König's theorem
///    (Hopcroft–Karp maximum bipartite matching), and polishes with Weighted 2-Way Node-FM.
/// 4. **Multilevel uncoarsening**: projects the separator back through all coarsening levels,
///    applying Weighted 2-Way Node-FM refinement at every level to minimize separator vertex
///    weight while maintaining partition balance.
/// 5. **Recursive dissection & Halo-aware AMD**: recursively orders both halves before the
///    separator down to leaf size `≤ 128`, ordering leaves and separators with Halo-aware AMD so
///    boundary vertices adjacent to ancestor separators retain their true external degrees.
///
/// # References
/// - A. George (1973), *Nested Dissection of a Regular Finite Element Mesh*, SIAM J. Numer.
///   Anal. 10(2), pp. 345–363.
/// - G. Karypis & V. Kumar (1998), *A Fast and High Quality Multilevel Scheme for Partitioning
///   Irregular Graphs*, SIAM J. Sci. Comput. 20(1), pp. 359–392 (METIS).
/// - P. R. Amestoy, T. A. Davis & I. S. Duff (2004), *Algorithm 837: AMD, An Approximate Minimum
///   Degree Ordering Algorithm*, ACM Trans. Math. Softw. 30(3), pp. 381–388.
///
/// # Parameters
/// - `n`: Number of vertices (matrix dimension).
/// - `adj`: Symmetric, self-loop-free undirected adjacency list of length `n` where `adj[u]` lists
///   the neighbors `v ∈ 0..n` of vertex `u` (same format as [`amd_order`]).
///
/// # Returns
/// A fill-reducing permutation `perm` of `0..n` where ordered index `i` maps to original vertex
/// `perm[i]` (so the reordered matrix is `P A Pᵀ`).
pub fn nested_dissection_order(n: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    let all_nodes: Vec<usize> = (0..n).collect();
    let mut eliminated = vec![false; n];
    let mut scratch_map = vec![usize::MAX; n];
    let mut perm = Vec::with_capacity(n);
    nd_order_recursive(
        adj,
        &all_nodes,
        &mut eliminated,
        &mut scratch_map,
        &mut perm,
    );
    perm
}

/// Compute a constrained Nested Dissection ordering strictly on `subset` within the full
/// symmetric graph `global_adj` (`0..n`), treating all vertices outside `subset` (e.g. pinned
/// Schur-complement boundary DOFs) as fixed uneliminated halo vertices during leaf and separator
/// Halo-AMD ordering.
///
/// Returns a permutation of `subset` containing original vertex IDs in `[0, n)`.
pub(crate) fn nested_dissection_order_subset(
    n: usize,
    global_adj: &[Vec<usize>],
    subset: &[usize],
) -> Vec<usize> {
    if subset.is_empty() {
        return Vec::new();
    }
    let mut eliminated = vec![false; n];
    let mut scratch_map = vec![usize::MAX; n];
    let mut perm = Vec::with_capacity(subset.len());
    nd_order_recursive(
        global_adj,
        subset,
        &mut eliminated,
        &mut scratch_map,
        &mut perm,
    );
    perm
}

/// Compute a constrained Halo-aware AMD ordering strictly on `subset` within the full symmetric
/// graph `global_adj` (`0..n`), attaching all adjacent vertices outside `subset` (e.g. pinned
/// Schur-complement boundary DOFs) as non-eliminable halo vertices so boundary-adjacent interior
/// nodes retain their true external degree and fill tracking.
///
/// Returns a permutation of `subset` containing original vertex IDs in `[0, n)`.
pub(crate) fn amd_order_subset_with_halo(
    n: usize,
    global_adj: &[Vec<usize>],
    subset: &[usize],
) -> Vec<usize> {
    if subset.is_empty() {
        return Vec::new();
    }
    let mut eliminated = vec![false; n];
    let mut scratch_map = vec![usize::MAX; n];
    let mut perm = Vec::with_capacity(subset.len());
    order_subset_with_halo(
        global_adj,
        subset,
        &mut eliminated,
        &mut scratch_map,
        &mut perm,
    );
    perm
}

/// Multilevel 2-way edge-cut bisection (`0` or `1`) via HEM coarsening, multi-start BFS initial
/// bisection, and FM refinement during uncoarsening.
fn multilevel_edge_bisection(adj: &[Vec<usize>]) -> Vec<u8> {
    let n = adj.len();
    if n <= 1 {
        return vec![0u8; n];
    }

    let mut graphs: Vec<WeightedGraph> = Vec::new();
    let mut maps: Vec<Vec<usize>> = Vec::new();
    graphs.push(WeightedGraph::from_unweighted(adj));

    let max_vwgt = ((n * 3) / (2 * COARSE_STOP_SIZE)).max(2);
    let mut level = 0usize;
    while graphs.last().unwrap().n > COARSE_STOP_SIZE {
        let cur = graphs.last().unwrap();
        let (coarse, map) = coarsen_hem(cur, level + 1, max_vwgt);
        if coarse.n * 10 >= cur.n * 9 {
            break;
        }
        maps.push(map);
        graphs.push(coarse);
        level += 1;
    }

    let g = graphs.last().unwrap();
    let gn = g.n;
    let total_w = g.total_weight();
    let target_w = total_w / 2;

    let mut best_part = vec![0u8; gn];
    let mut best_cut = usize::MAX;
    let starts = [0usize, gn / 3, (2 * gn) / 3, gn.saturating_sub(1)];
    for &raw_start in &starts {
        let root = pseudo_peripheral(g, raw_start % gn);
        let mut part = vec![1u8; gn];
        let mut visited = vec![false; gn];
        let mut q = VecDeque::new();
        let mut w_a = 0usize;
        q.push_back(root);
        visited[root] = true;
        while let Some(u) = q.pop_front() {
            if w_a >= target_w && w_a > 0 {
                break;
            }
            part[u] = 0;
            w_a += g.vwgt[u];
            for &(v, _) in &g.adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        if w_a == 0 {
            part[0] = 0;
        } else if w_a == total_w && gn > 1 {
            part[gn - 1] = 1;
        }
        refine_bisection_fm(g, &mut part, 8);
        let mut cut = 0usize;
        for u in 0..gn {
            for &(v, w) in &g.adj[u] {
                if u < v && part[u] != part[v] {
                    cut += w;
                }
            }
        }
        if cut < best_cut {
            best_cut = cut;
            best_part = part;
        }
    }

    let mut part = best_part;
    while let Some(map) = maps.pop() {
        graphs.pop();
        let fine = graphs.last().unwrap();
        let mut fine_part = vec![0u8; fine.n];
        for (u, &cu) in map.iter().enumerate() {
            fine_part[u] = part[cu];
        }
        refine_bisection_fm(fine, &mut fine_part, 6);
        part = fine_part;
    }

    part
}

/// Partition an undirected graph into `num_parts` balanced, low-cut subdomains via recursive
/// multilevel bisection.
///
/// Repeatedly splits the largest current subdomain using multilevel Heavy-Edge Matching (HEM)
/// coarsening, multi-start pseudo-peripheral BFS initial bisection, and boundary
/// Fiduccia–Mattheyses (FM) edge-cut refinement during uncoarsening. Subdomain IDs are sorted
/// deterministically by their minimum original vertex index.
///
/// Primarily used to build balanced subdomains for overlapping Schwarz domain-decomposition
/// preconditioners and parallel block solvers.
///
/// # References
/// - G. Karypis & V. Kumar (1998), *A Fast and High Quality Multilevel Scheme for Partitioning
///   Irregular Graphs*, SIAM J. Sci. Comput. 20(1), pp. 359–392 (METIS).
/// - C. M. Fiduccia & R. M. Mattheyses (1982), *A Linear-Time Heuristic for Improving Network
///   Partitions*, Proc. 19th Design Automation Conference, pp. 175–181.
///
/// # Parameters
/// - `n`: Number of vertices in the graph.
/// - `adj`: Symmetric, self-loop-free undirected adjacency list of length `n`.
/// - `num_parts`: Requested number of subdomains (clamped internally to `1..=n.max(1)`).
///
/// # Returns
/// A partition assignment vector `part` of length `n` with `part[v] ∈ 0..actual_parts`, where
/// `actual_parts = num_parts.clamp(1, n.max(1))` (or empty when `n == 0`).
pub fn k_way_partition(n: usize, adj: &[Vec<usize>], num_parts: usize) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    let k_target = num_parts.clamp(1, n);
    if k_target == 1 {
        return vec![0usize; n];
    }

    let mut groups: Vec<Vec<usize>> = vec![(0..n).collect()];
    let mut global_to_local = vec![usize::MAX; n];

    while groups.len() < k_target {
        let Some((best_idx, _)) = groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.len() > 1)
            .max_by_key(|(_, g)| g.len())
        else {
            break;
        };
        let nodes = groups.swap_remove(best_idx);
        let sub_adj = induced_subgraph(adj, &nodes, &mut global_to_local);
        let side = multilevel_edge_bisection(&sub_adj);

        let mut g0 = Vec::with_capacity(nodes.len() / 2 + 1);
        let mut g1 = Vec::with_capacity(nodes.len() / 2 + 1);
        for (li, &u) in nodes.iter().enumerate() {
            if side[li] == 0 {
                g0.push(u);
            } else {
                g1.push(u);
            }
        }
        if g0.is_empty() || g1.is_empty() {
            let mid = nodes.len() / 2;
            g0 = nodes[..mid].to_vec();
            g1 = nodes[mid..].to_vec();
        }
        groups.push(g0);
        groups.push(g1);
    }

    groups.sort_by_key(|g| g.iter().copied().min().unwrap_or(usize::MAX));
    let mut part = vec![0usize; n];
    for (pid, g) in groups.iter().enumerate() {
        for &u in g {
            part[u] = pid;
        }
    }
    part
}

/// Partition the symmetrized adjacency graph of a square 0-based CSR matrix into `num_parts`
/// balanced, low-cut subdomains via [`k_way_partition`].
///
/// Symmetrizes the pattern (`A + Aᵀ`, dropping self-loops and duplicate edges) and runs recursive
/// multilevel HEM + Fiduccia–Mattheyses bisection.
///
/// # References
/// - G. Karypis & V. Kumar (1998), *A Fast and High Quality Multilevel Scheme for Partitioning
///   Irregular Graphs*, SIAM J. Sci. Comput. 20(1), pp. 359–392 (METIS).
///
/// # Parameters
/// - `n`: Matrix dimension (`A` is `n × n`).
/// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
/// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]` with entries in `0..n`.
/// - `num_parts`: Requested number of subdomains (clamped to `1..=n.max(1)`).
///
/// # Returns
/// A partition assignment vector `part` of length `n` with `part[v] ∈ 0..actual_parts`.
///
/// # Errors
/// Returns `Result` for consistency with other CSR ordering APIs; valid 0-based CSR inputs always
/// succeed with `Ok(part)`.
pub fn k_way_partition_csr(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    num_parts: usize,
) -> crate::error::Result<Vec<usize>> {
    let adj = symmetric_adj_from_csr(n, row_ptr, col_ind);
    Ok(k_way_partition(n, &adj, num_parts))
}

// ============================================================================
// Approximate Minimum Degree (AMD) — Amestoy, Davis, Duff (1996/2004)
// ============================================================================

/// Compute an Approximate Minimum Degree (AMD) fill-reducing permutation `perm` of `0..n` for an
/// undirected adjacency graph.
///
/// Implements the quotient-graph elimination algorithm of Amestoy, Davis & Duff:
/// - Represents eliminated cliques implicitly as elements, avoiding explicit fill-edge storage.
/// - Computes tight upper bounds on external degrees in time proportional to element sizes.
/// - Performs aggressive element absorption and hash-based indistinguishable supervariable
///   detection so cliques with identical adjacency are eliminated together.
/// - Defers dense rows/columns (degree `≥ max(16, 10 sqrt(n))` for `n > 256`) to the end of the
///   ordering to prevent quadratic blow-up on arrowhead and constraint-coupled matrices.
///
/// # References
/// - P. R. Amestoy, T. A. Davis & I. S. Duff (1996), *An Approximate Minimum Degree Ordering
///   Algorithm*, SIAM J. Matrix Anal. Appl. 17(4), pp. 886–905.
/// - P. R. Amestoy, T. A. Davis & I. S. Duff (2004), *Algorithm 837: AMD, An Approximate Minimum
///   Degree Ordering Algorithm*, ACM Trans. Math. Softw. 30(3), pp. 381–388.
///
/// # Parameters
/// - `n`: Number of vertices (matrix dimension).
/// - `adj`: Symmetric, self-loop-free undirected adjacency list of length `n` where `adj[u]`
///   contains the neighbors of vertex `u` in `0..n`.
///
/// # Returns
/// A fill-reducing permutation `perm` of `0..n` where ordered index `i` maps to original vertex
/// `perm[i]` (producing the reordered matrix `P A Pᵀ`).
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

    let dense_thresh = if n_active <= 256 {
        usize::MAX
    } else {
        ((10.0 * (n_active as f64).sqrt()) as usize)
            .max(16)
            .min(n_active)
    };

    let mut nv = vec![1usize; n];
    let mut deg = vec![0usize; n];
    let mut var_vars: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut var_elems: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut elem_vars: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut elem_alive = vec![false; n];
    let mut is_eliminated = vec![false; n];

    let mut absorbed_into = vec![NONE; n];
    let mut absorbed_members: Vec<Vec<usize>> = vec![Vec::new(); n];

    let mut head = vec![NONE; n + 1];
    let mut next = vec![NONE; n];
    let mut prev = vec![NONE; n];

    let bucket_insert =
        |v: usize, d: usize, head: &mut [usize], next: &mut [usize], prev: &mut [usize]| {
            let d = d.min(n);
            let h = head[d];
            next[v] = h;
            prev[v] = NONE;
            if h != NONE {
                prev[h] = v;
            }
            head[d] = v;
        };

    let bucket_remove =
        |v: usize, d: usize, head: &mut [usize], next: &mut [usize], prev: &mut [usize]| {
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
    for _ in n_active..n {
        var_vars.push(Vec::new());
    }

    let mut perm = Vec::with_capacity(n_active);
    let mut w = vec![0usize; n];
    let mut w_mark = vec![0usize; n];
    let mut mark_stamp = 1usize;
    let mut in_pivot_elem = vec![0usize; n];
    let mut pivot_stamp = 1usize;
    let mut elem_size = vec![0usize; n];

    let mut nel = 0usize;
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

        let mut stack = vec![p];
        while let Some(u) = stack.pop() {
            perm.push(u);
            nel += 1;
            for &m in absorbed_members[u].iter().rev() {
                stack.push(m);
            }
        }
        is_eliminated[p] = true;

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

        elem_alive[p] = true;
        elem_size[p] = lp_size;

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

        let mut hash_buckets: HashMap<usize, Vec<usize>> = HashMap::with_capacity(lp.len());
        let rem_total = (total_non_dense - nel) + num_halo;

        for &i in &lp {
            if i >= n_active {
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

            bucket_remove(i, deg[i], &mut head, &mut next, &mut prev);

            let mut ext_var_deg = 0usize;
            var_vars[i].retain(|&v| {
                if !is_eliminated[v] && nv[v] > 0 && in_pivot_elem[v] != pstamp {
                    ext_var_deg += nv[v];
                    true
                } else {
                    false
                }
            });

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

            let d_new = if var_elems[i].len() == 1 && var_vars[i].is_empty() {
                lp_size - nv[i]
            } else {
                let d1 = deg[i] + lp_size - nv[i];
                let d2 = ext_var_deg + ext_elem_deg + lp_size - nv[i];
                d1.min(d2).min(rem_total.saturating_sub(nv[i]))
            };
            deg[i] = d_new;

            let mut h = var_vars[i].len().wrapping_mul(31) ^ var_elems[i].len().wrapping_mul(131);
            for &v in &var_vars[i] {
                h = h.wrapping_add(v.wrapping_mul(2654435761));
            }
            for &e in &var_elems[i] {
                h = h.wrapping_add(e.wrapping_mul(2246822519));
            }
            hash_buckets.entry(h).or_default().push(i);
        }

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

    perm.extend(dense_nodes);
    debug_assert_eq!(perm.len(), n_active);
    let _ = absorbed_into;
    perm
}

/// Compute a pure-Rust Column Approximate Minimum Degree (COLAMD) ordering on a rectangular
/// `nrows × ncols` 0-based CSR sparsity pattern without explicitly forming `Aᵀ A`.
///
/// Treats each non-dense row of `A` as an initial quotient-graph clique (element) over its column
/// indices, defers dense rows (length `> max(16, 10 sqrt(ncols))`) and dense columns (incidence
/// `> max(16, 10 sqrt(max(nrows, ncols)))`) to avoid quadratic blow-up, and iteratively eliminates
/// the column with minimum approximate external degree in `Aᵀ A` while applying element absorption
/// and hash-based indistinguishable supercolumn merging.
///
/// Recommended column ordering for nonsymmetric sparse LU (`P_r D_r A D_c P_c = L U` in
/// [`crate::SparseLu`]) and overdetermined/rectangular sparse QR (`A P = Q R` in
/// [`crate::SparseQr`]), where the Cholesky factor of `Pᵀ Aᵀ A P` bounds the structural fill of
/// `R` and the column upper bound of `L` and `U` under partial pivoting.
///
/// # References
/// - T. A. Davis, J. R. Gilbert, S. I. Larimore & E. G. Ng (2004), *A Column Approximate Minimum
///   Degree Ordering Algorithm*, ACM Trans. Math. Softw. 30(3), pp. 353–376.
/// - T. A. Davis, J. R. Gilbert, S. I. Larimore & E. G. Ng (2004), *Algorithm 836: COLAMD, a
///   Column Approximate Minimum Degree Ordering Algorithm*, ACM Trans. Math. Softw. 30(3),
///   pp. 377–380.
///
/// # Parameters
/// - `nrows`: Number of rows of `A`.
/// - `ncols`: Number of columns of `A`.
/// - `row_ptr`: 0-based CSR row pointer slice of length `nrows + 1`.
/// - `col_ind`: 0-based CSR column index slice of length `row_ptr[nrows]`, with column indices in
///   `0..ncols`.
///
/// # Returns
/// A column permutation `perm` of `0..ncols` where ordered column `j` maps to original column
/// `perm[j]` (forming the column-permuted matrix `A P`).
pub fn colamd_order(nrows: usize, ncols: usize, row_ptr: &[i32], col_ind: &[i32]) -> Vec<usize> {
    if ncols <= 2 || nrows == 0 {
        return (0..ncols).collect();
    }

    // Standard COLAMD dense-row and dense-column thresholds.
    let dense_row_thresh = ((10.0 * (ncols as f64).sqrt()) as usize).max(16);
    let dense_col_thresh = ((10.0 * (nrows.max(ncols) as f64).sqrt()) as usize).max(16);

    // 1. Collect deduplicated column sets per row (initial elements) and column incidence counts.
    let mut col_row_counts = vec![0usize; ncols];
    let mut raw_rows: Vec<Vec<usize>> = Vec::new();
    let mut mark = vec![0usize; ncols];
    let mut stamp = 0usize;

    for r in 0..nrows {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        if end <= start {
            continue;
        }
        stamp += 1;
        let mut cols = Vec::with_capacity(end - start);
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
        for &c in &cols {
            col_row_counts[c] += 1;
        }
        raw_rows.push(cols);
    }

    // 2. Defer dense columns to the end of the ordering.
    let mut is_dense_col = vec![false; ncols];
    let mut dense_cols = Vec::new();
    for c in 0..ncols {
        if col_row_counts[c] > dense_col_thresh {
            is_dense_col[c] = true;
            dense_cols.push(c);
        }
    }

    // 3. Build initial quotient graph: variables = non-dense columns, elements = initial rows
    //    plus pivot elements created during elimination (indexed `num_init_elems..`).
    let mut elem_vars: Vec<Vec<usize>> = Vec::with_capacity(raw_rows.len() + ncols);
    let mut elem_alive: Vec<bool> = Vec::with_capacity(raw_rows.len() + ncols);
    let mut elem_size: Vec<usize> = Vec::with_capacity(raw_rows.len() + ncols);
    let mut var_elems: Vec<Vec<usize>> = vec![Vec::new(); ncols];

    for mut cols in raw_rows {
        cols.retain(|&c| !is_dense_col[c]);
        if cols.len() < 2 {
            continue;
        }
        let eid = elem_vars.len();
        let sz = cols.len();
        for &c in &cols {
            var_elems[c].push(eid);
        }
        elem_vars.push(cols);
        elem_alive.push(true);
        elem_size.push(sz);
    }

    // Pre-reserve space for at most `ncols` pivot elements.
    let total_non_dense = ncols - dense_cols.len();
    let mut nv = vec![1usize; ncols];
    let mut is_eliminated = vec![false; ncols];
    let mut absorbed_members: Vec<Vec<usize>> = vec![Vec::new(); ncols];

    // Degree buckets (`0..ncols`).
    let mut deg = vec![0usize; ncols];
    let mut head = vec![NONE; ncols + 1];
    let mut next = vec![NONE; ncols];
    let mut prev = vec![NONE; ncols];

    let bucket_insert =
        |v: usize, d: usize, head: &mut [usize], next: &mut [usize], prev: &mut [usize]| {
            let d = d.min(ncols);
            let h = head[d];
            next[v] = h;
            prev[v] = NONE;
            if h != NONE {
                prev[h] = v;
            }
            head[d] = v;
        };

    let bucket_remove =
        |v: usize, d: usize, head: &mut [usize], next: &mut [usize], prev: &mut [usize]| {
            let d = d.min(ncols);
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

    let mut min_deg = ncols;
    for c in 0..ncols {
        if is_dense_col[c] {
            is_eliminated[c] = true;
            nv[c] = 0;
            continue;
        }
        let mut d = 0usize;
        for &e in &var_elems[c] {
            d += elem_size[e].saturating_sub(1);
        }
        d = d.min(total_non_dense.saturating_sub(1));
        deg[c] = d;
        bucket_insert(c, d, &mut head, &mut next, &mut prev);
        min_deg = min_deg.min(d);
    }

    let mut in_pivot_elem = vec![0usize; ncols];
    let mut pstamp = 0usize;
    let mut w: Vec<usize> = vec![0; elem_vars.len() + ncols];
    let mut w_mark: Vec<usize> = vec![0; elem_vars.len() + ncols];
    let mut mstamp = 0usize;

    let mut perm = Vec::with_capacity(ncols);
    let mut nel = 0usize;

    while nel < total_non_dense {
        while min_deg <= ncols && head[min_deg] == NONE {
            min_deg += 1;
        }
        if min_deg > ncols {
            break;
        }
        let p = head[min_deg];
        bucket_remove(p, min_deg, &mut head, &mut next, &mut prev);

        let nvp = nv[p];
        is_eliminated[p] = true;

        // Emit principal column and any absorbed supercolumns (iterative DFS).
        let mut stack = vec![p];
        while let Some(node) = stack.pop() {
            perm.push(node);
            for &m in absorbed_members[node].iter().rev() {
                stack.push(m);
            }
        }
        nel += nvp;
        if nel >= total_non_dense {
            break;
        }

        // Form new pivot element `peid` = union of live columns in all elements incident to `p`.
        pstamp += 1;
        let mut lp: Vec<usize> = Vec::new();
        let mut lp_size = 0usize;

        let p_elems = std::mem::take(&mut var_elems[p]);
        for e in p_elems {
            if !elem_alive[e] {
                continue;
            }
            elem_alive[e] = false;
            let ev = std::mem::take(&mut elem_vars[e]);
            for u in ev {
                if !is_eliminated[u] && nv[u] > 0 && in_pivot_elem[u] != pstamp {
                    in_pivot_elem[u] = pstamp;
                    lp.push(u);
                    lp_size += nv[u];
                }
            }
        }

        let peid = elem_vars.len();
        elem_vars.push(Vec::new());
        elem_alive.push(true);
        elem_size.push(lp_size);
        if peid >= w.len() {
            w.resize(peid + 1, 0);
            w_mark.resize(peid + 1, 0);
        }

        // External element size scan (`w[e] = |L_e \ L_p|`).
        mstamp += 1;
        for &i in &lp {
            let nvi = nv[i];
            for &e in &var_elems[i] {
                if !elem_alive[e] {
                    continue;
                }
                if w_mark[e] != mstamp {
                    w_mark[e] = mstamp;
                    w[e] = elem_size[e];
                }
                w[e] = w[e].saturating_sub(nvi);
            }
        }

        let mut hash_buckets: HashMap<usize, Vec<usize>> = HashMap::with_capacity(lp.len());
        let rem_total = total_non_dense - nel;

        for &i in &lp {
            bucket_remove(i, deg[i], &mut head, &mut next, &mut prev);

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
            var_elems[i].push(peid);

            let d_new = if var_elems[i].len() == 1 {
                lp_size.saturating_sub(nv[i])
            } else {
                let d1 = deg[i] + lp_size.saturating_sub(nv[i]);
                let d2 = ext_elem_deg + lp_size.saturating_sub(nv[i]);
                d1.min(d2).min(rem_total.saturating_sub(nv[i]))
            };
            deg[i] = d_new;

            let mut h = var_elems[i].len().wrapping_mul(131);
            for &e in &var_elems[i] {
                h = h.wrapping_add(e.wrapping_mul(2246822519));
            }
            hash_buckets.entry(h).or_default().push(i);
        }

        // Supercolumn absorption for columns with identical element lists.
        for group in hash_buckets.values() {
            if group.len() < 2 {
                continue;
            }
            for idx_a in 0..group.len() {
                let i = group[idx_a];
                if nv[i] == 0 {
                    continue;
                }
                var_elems[i].sort_unstable();
                for &j in &group[idx_a + 1..] {
                    if nv[j] == 0 || var_elems[i].len() != var_elems[j].len() {
                        continue;
                    }
                    var_elems[j].sort_unstable();
                    if var_elems[i] == var_elems[j] {
                        nv[i] += nv[j];
                        nv[j] = 0;
                        absorbed_members[i].push(j);
                        var_elems[j].clear();
                        deg[i] = deg[i].saturating_sub(1);
                    }
                }
            }
        }

        lp.retain(|&i| nv[i] > 0);
        for &i in &lp {
            let d = deg[i].min(rem_total.saturating_sub(nv[i]));
            deg[i] = d;
            bucket_insert(i, d, &mut head, &mut next, &mut prev);
            min_deg = min_deg.min(d);
        }
        elem_vars[peid] = lp;
    }

    perm.extend(dense_cols);
    debug_assert_eq!(perm.len(), ncols);
    perm
}

/// Diagonal-first Hopcroft–Karp maximum-cardinality bipartite matching on a square `n × n` CSR
/// pattern.
///
/// Returns `(row_perm, matched_count)` where row `i` of `Q_r * A` comes from original row
/// `row_perm[i]`, guaranteeing a structurally nonzero diagonal whenever `matched_count == n`.
/// If `A` already has a full structural diagonal, finishes in $O(n + \text{nnz})$ and returns
/// the identity permutation `0..n`.
pub(crate) fn maximum_matching_row_perm(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
) -> (Vec<usize>, usize) {
    if n == 0 {
        return (Vec::new(), 0);
    }

    // match_col[c] = matched original row r (or NONE); match_row[r] = matched col c (or NONE).
    let mut match_row = vec![NONE; n];
    let mut match_col = vec![NONE; n];
    let mut matched = 0usize;

    // Pass 1: greedily lock existing diagonal entries first so diagonally populated matrices
    // keep the identity permutation with zero perturbation.
    for r in 0..n {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        for &c_i32 in &col_ind[start..end] {
            let c = c_i32 as usize;
            if c == r && match_row[r] == NONE && match_col[c] == NONE {
                match_row[r] = c;
                match_col[c] = r;
                matched += 1;
                break;
            }
        }
    }
    if matched == n {
        return ((0..n).collect(), n);
    }

    // Pass 2: greedy off-diagonal warm start for remaining unmatched rows.
    for r in 0..n {
        if match_row[r] != NONE {
            continue;
        }
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        for &c_i32 in &col_ind[start..end] {
            let c = c_i32 as usize;
            if c < n && match_col[c] == NONE {
                match_row[r] = c;
                match_col[c] = r;
                matched += 1;
                break;
            }
        }
    }

    // Pass 3: Hopcroft–Karp shortest-augmenting-path phases until maximum matching is reached.
    let mut dist = vec![0usize; n];
    let mut queue = VecDeque::with_capacity(n);
    let mut iter_ptr = vec![0usize; n];

    while matched < n {
        // BFS from all unmatched rows.
        queue.clear();
        let mut found_aug = false;
        for r in 0..n {
            if match_row[r] == NONE {
                dist[r] = 0;
                queue.push_back(r);
            } else {
                dist[r] = NONE;
            }
        }
        while let Some(r) = queue.pop_front() {
            let start = row_ptr[r] as usize;
            let end = row_ptr[r + 1] as usize;
            for &c_i32 in &col_ind[start..end] {
                let c = c_i32 as usize;
                if c >= n {
                    continue;
                }
                let r_next = match_col[c];
                if r_next == NONE {
                    found_aug = true;
                } else if dist[r_next] == NONE {
                    dist[r_next] = dist[r] + 1;
                    queue.push_back(r_next);
                }
            }
        }
        if !found_aug {
            break;
        }

        // Iterative DFS to find vertex-disjoint augmenting paths.
        for r in 0..n {
            iter_ptr[r] = row_ptr[r] as usize;
        }
        let mut added = 0usize;
        for start_r in 0..n {
            if match_row[start_r] != NONE {
                continue;
            }
            // Stack holds (row, chosen_col_leading_out).
            let mut stack: Vec<(usize, usize)> = vec![(start_r, NONE)];
            let mut augmented = false;
            while let Some((r, _)) = stack.last().copied() {
                let end = row_ptr[r + 1] as usize;
                let mut advanced = false;
                while iter_ptr[r] < end {
                    let c = col_ind[iter_ptr[r]] as usize;
                    iter_ptr[r] += 1;
                    if c >= n {
                        continue;
                    }
                    let r_next = match_col[c];
                    if r_next == NONE {
                        // Augment along stack!
                        if let Some(top) = stack.last_mut() {
                            top.1 = c;
                        }
                        for &(sr, sc) in &stack {
                            match_row[sr] = sc;
                            match_col[sc] = sr;
                        }
                        augmented = true;
                        advanced = true;
                        break;
                    } else if dist[r_next] == dist[r] + 1 {
                        if let Some(top) = stack.last_mut() {
                            top.1 = c;
                        }
                        stack.push((r_next, NONE));
                        advanced = true;
                        break;
                    }
                }
                if augmented {
                    break;
                }
                if !advanced {
                    dist[r] = NONE;
                    stack.pop();
                }
            }
            if augmented {
                added += 1;
            }
        }
        if added == 0 {
            break;
        }
        matched += added;
    }

    // Build `row_perm[col] = matched_orig_row`, filling any unmatched slots in order.
    let mut unmatched_rows: Vec<usize> = (0..n).filter(|&r| match_row[r] == NONE).collect();
    let mut u_idx = 0usize;
    let mut row_perm = vec![0usize; n];
    for c in 0..n {
        if match_col[c] != NONE {
            row_perm[c] = match_col[c];
        } else {
            row_perm[c] = unmatched_rows[u_idx];
            u_idx += 1;
        }
    }
    let _ = &mut unmatched_rows;
    (row_perm, matched)
}

// ============================================================================
// Reverse Cuthill–McKee (RCM) Bandwidth/Profile Ordering & CSR Permutation
// ============================================================================

/// Build a symmetric, deduplicated, self-loop-free undirected adjacency list from a square CSR
/// pattern `(n, row_ptr, col_ind)`.
pub(crate) fn symmetric_adj_from_csr(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::<usize>::new(); n];
    for r in 0..n {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        for &c_i32 in &col_ind[start..end] {
            let c = c_i32 as usize;
            if c < n && c != r {
                adj[r].push(c);
                adj[c].push(r);
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    adj
}

/// George–Liu pseudo-peripheral root finder on a connected component of an unweighted undirected
/// graph.
///
/// Starting from `seed`, builds BFS level structures and repeatedly moves to a minimum-degree
/// vertex in the deepest level until the eccentricity (level depth) stops strictly increasing.
fn george_liu_pseudo_peripheral(
    adj: &[Vec<usize>],
    seed: usize,
    visited_stamp: &mut [u32],
    stamp: &mut u32,
    queue: &mut VecDeque<(usize, usize)>,
) -> usize {
    let mut root = seed;
    let mut best_depth = 0usize;
    let mut last_level: Vec<usize> = Vec::new();

    for _iter in 0..16 {
        *stamp = stamp.wrapping_add(1);
        if *stamp == 0 {
            visited_stamp.fill(0);
            *stamp = 1;
        }
        let s = *stamp;
        queue.clear();
        last_level.clear();
        visited_stamp[root] = s;
        queue.push_back((root, 0));
        let mut max_depth = 0usize;

        while let Some((u, d)) = queue.pop_front() {
            if d > max_depth {
                max_depth = d;
                last_level.clear();
            }
            if d == max_depth {
                last_level.push(u);
            }
            for &v in &adj[u] {
                if visited_stamp[v] != s {
                    visited_stamp[v] = s;
                    queue.push_back((v, d + 1));
                }
            }
        }

        if max_depth <= best_depth && best_depth > 0 {
            break;
        }
        best_depth = max_depth;

        // Pick minimum-degree vertex in the deepest BFS level (deterministic tie-break by index).
        if let Some(&next_root) = last_level.iter().min_by_key(|&&u| (adj[u].len(), u)) {
            if next_root == root {
                break;
            }
            root = next_root;
        } else {
            break;
        }
    }
    root
}

/// Compute a Reverse Cuthill–McKee (`RCM`) bandwidth- and profile-reducing permutation on an
/// undirected adjacency graph.
///
/// For each connected component (selected deterministically starting from the lowest-degree
/// unvisited vertex):
/// 1. Finds a pseudo-peripheral starting vertex using the George–Liu level-structure heuristic.
/// 2. Runs breadth-first search, visiting unvisited neighbors of each vertex in ascending order of
///    degree (breaking ties by vertex index).
/// 3. Reverses the resulting component ordering (the *Reverse* step of George 1971), which keeps
///    the same matrix bandwidth while strictly reducing or preserving the lower-triangular profile
///    (envelope).
///
/// Improves memory locality in SpMV and SpTRSV, lowers envelope storage for banded/skyline
/// solvers, and reduces fill and level depth in incomplete factorizations.
///
/// # References
/// - E. Cuthill & J. McKee (1969), *Reducing the Bandwidth of Sparse Symmetric Matrices*, Proc.
///   24th National Conference ACM, pp. 157–172.
/// - A. George & J. W. H. Liu (1981), *Computer Solution of Large Sparse Positive Definite
///   Systems*, Prentice-Hall, Chapter 4.
///
/// # Parameters
/// - `n`: Number of vertices (matrix dimension).
/// - `adj`: Symmetric, self-loop-free undirected adjacency list of length `n`.
///
/// # Returns
/// A permutation `perm` of `0..n` where ordered index `i` maps to original vertex `perm[i]`
/// (for reordered matrix `P A Pᵀ`).
pub fn rcm_order(n: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }

    let mut ordered = vec![false; n];
    let mut visited_stamp = vec![0u32; n];
    let mut stamp = 0u32;
    let mut gl_queue: VecDeque<(usize, usize)> = VecDeque::with_capacity(n.min(1024));
    let mut bfs_queue: VecDeque<usize> = VecDeque::with_capacity(n.min(1024));
    let mut perm = Vec::with_capacity(n);
    let mut comp = Vec::new();
    let mut nbr_buf = Vec::new();

    // Process unvisited components starting from lowest-degree unvisited seed (deterministic).
    let mut seeds: Vec<usize> = (0..n).collect();
    seeds.sort_unstable_by_key(|&u| (adj[u].len(), u));

    for seed in seeds {
        if ordered[seed] {
            continue;
        }
        let root = if adj[seed].is_empty() {
            seed
        } else {
            george_liu_pseudo_peripheral(adj, seed, &mut visited_stamp, &mut stamp, &mut gl_queue)
        };

        comp.clear();
        bfs_queue.clear();
        ordered[root] = true;
        bfs_queue.push_back(root);

        while let Some(u) = bfs_queue.pop_front() {
            comp.push(u);
            nbr_buf.clear();
            for &v in &adj[u] {
                if !ordered[v] {
                    nbr_buf.push(v);
                }
            }
            nbr_buf.sort_unstable_by_key(|&v| (adj[v].len(), v));
            for &v in &nbr_buf {
                if !ordered[v] {
                    ordered[v] = true;
                    bfs_queue.push_back(v);
                }
            }
        }

        // Reverse Cuthill–McKee: reverse the component order to shrink lower-triangular profile.
        comp.reverse();
        perm.extend_from_slice(&comp);
    }

    perm
}

/// Compute a Reverse Cuthill–McKee (`RCM`) bandwidth- and profile-reducing permutation directly
/// from a square 0-based CSR sparsity pattern.
///
/// Validates the CSR arrays, builds the symmetrized undirected adjacency graph of `A + Aᵀ`
/// (ignoring self-loops and duplicates), and delegates to [`rcm_order`].
///
/// # References
/// - E. Cuthill & J. McKee (1969), *Reducing the Bandwidth of Sparse Symmetric Matrices*, Proc.
///   24th National Conference ACM, pp. 157–172.
/// - A. George & J. W. H. Liu (1981), *Computer Solution of Large Sparse Positive Definite
///   Systems*, Prentice-Hall, Chapter 4.
///
/// # Parameters
/// - `n`: Matrix dimension (`A` is `n × n`).
/// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1` (non-decreasing, starting at `0`).
/// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]`, with column indices in
///   `0..n`.
///
/// # Returns
/// A permutation `perm` of `0..n` where ordered index `i` maps to original index `perm[i]`.
///
/// # Errors
/// - [`crate::LibreSparseError::InvalidCsr`] if `row_ptr` or `col_ind` violates 0-based CSR
///   structure or contains out-of-bounds indices.
pub fn rcm_order_csr(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
) -> crate::error::Result<Vec<usize>> {
    crate::symbolic::validate_csr_pattern(n, row_ptr, col_ind)?;
    let adj = symmetric_adj_from_csr(n, row_ptr, col_ind);
    Ok(rcm_order(n, &adj))
}

/// Compute the structural `(bandwidth, profile)` of a square CSR matrix pattern under an optional
/// symmetric permutation `P A Pᵀ`.
///
/// Uses the symmetrized pattern `S = pattern(P (A + Aᵀ) Pᵀ)`:
/// - **Bandwidth**: `max_{(i, j) ∈ S} |i - j|`, the maximum distance of any non-zero from the main
///   diagonal.
/// - **Profile (envelope)**: `∑_{i=0}^{n-1} (i - min_{j ≤ i, (i, j) ∈ S} j)`, the total number of
///   strictly lower-triangular entries inside the row envelope of `P (A + Aᵀ) Pᵀ`.
///
/// Useful for quantitatively evaluating bandwidth- and profile-reduction orderings such as
/// [`rcm_order`] and [`rcm_order_csr`].
///
/// # References
/// - A. George & J. W. H. Liu (1981), *Computer Solution of Large Sparse Positive Definite
///   Systems*, Prentice-Hall, Chapter 4.
///
/// # Parameters
/// - `n`: Matrix dimension (`A` is `n × n`).
/// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
/// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]`.
/// - `perm`: Optional symmetric permutation slice of length `n` (`ordered_idx -> orig_idx`). If
///   `None`, measures the matrix in its natural ordering (`P = I`).
///
/// # Returns
/// A tuple `(bandwidth, profile)` (returns `(0, 0)` when `n == 0`).
pub fn csr_bandwidth_and_profile(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    perm: Option<&[usize]>,
) -> (usize, usize) {
    if n == 0 {
        return (0, 0);
    }
    let inv: Vec<usize> = if let Some(p) = perm {
        let mut inv = vec![0usize; n];
        for (new_i, &old_i) in p.iter().enumerate() {
            inv[old_i] = new_i;
        }
        inv
    } else {
        (0..n).collect()
    };

    let mut min_col = vec![0usize; n];
    for (i, mc) in min_col.iter_mut().enumerate() {
        *mc = i;
    }
    let mut max_bw = 0usize;
    for orig_r in 0..n {
        let r = inv[orig_r];
        let start = row_ptr[orig_r] as usize;
        let end = row_ptr[orig_r + 1] as usize;
        for &orig_c_i32 in &col_ind[start..end] {
            let orig_c = orig_c_i32 as usize;
            if orig_c >= n {
                continue;
            }
            let c = inv[orig_c];
            let d = r.abs_diff(c);
            if d > max_bw {
                max_bw = d;
            }
            let hi = r.max(c);
            let lo = r.min(c);
            if lo < min_col[hi] {
                min_col[hi] = lo;
            }
        }
    }
    let profile: usize = min_col.iter().enumerate().map(|(i, &lo)| i - lo).sum();
    (max_bw, profile)
}

/// Heuristic selector for [`Ordering::Auto`] on an undirected symmetric adjacency graph `adj`
/// (`n` vertices, no self-loops).
///
/// Returns `true` when multilevel [`Ordering::NestedDissection`] is expected to outperform
/// [`Ordering::Amd`] on GPU supernodal factorization: medium-to-large 2D, 3D, or general sparse
/// meshes (`n ≥ 8,000` and average off-diagonal degree `≥ 3.0`) where balanced separators roughly
/// halve elimination-tree depth without increasing fill.
///
/// Graphs dominated by a global dense hub (`max_deg * 4 ≥ n`) or ultra-sparse 1D/tree structures
/// (`avg_deg < 3.0`) always select [`Ordering::Amd`].
pub(crate) fn should_use_nested_dissection(n: usize, adj: &[Vec<usize>]) -> bool {
    if n < 8_000 {
        return false;
    }
    let mut two_e = 0usize;
    let mut max_deg = 0usize;
    for nbrs in adj {
        let d = nbrs.len();
        two_e += d;
        if d > max_deg {
            max_deg = d;
        }
    }
    if max_deg.saturating_mul(4) >= n {
        return false;
    }
    two_e >= n.saturating_mul(3)
}

/// Compute a fill-reducing permutation on an undirected adjacency graph using the
/// [`Ordering::Auto`] heuristic ([`should_use_nested_dissection`]).
pub(crate) fn auto_symmetric_order(n: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    if should_use_nested_dissection(n, adj) {
        nested_dissection_order(n, adj)
    } else {
        amd_order(n, adj)
    }
}

/// Resolve any [`Ordering`] into a concrete permutation vector `perm` (`new_idx -> orig_idx`) for
/// a square CSR pattern `(n, row_ptr, col_ind)`.
pub(crate) fn resolve_square_ordering(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    ordering: &Ordering,
) -> crate::error::Result<Vec<usize>> {
    match ordering {
        Ordering::Auto => {
            let adj = symmetric_adj_from_csr(n, row_ptr, col_ind);
            Ok(auto_symmetric_order(n, &adj))
        }
        Ordering::Natural => Ok((0..n).collect()),
        Ordering::Amd => {
            let adj = symmetric_adj_from_csr(n, row_ptr, col_ind);
            Ok(amd_order(n, &adj))
        }
        Ordering::NestedDissection => {
            let adj = symmetric_adj_from_csr(n, row_ptr, col_ind);
            Ok(nested_dissection_order(n, &adj))
        }
        Ordering::Colamd => Ok(colamd_order(n, n, row_ptr, col_ind)),
        Ordering::Rcm => {
            let adj = symmetric_adj_from_csr(n, row_ptr, col_ind);
            Ok(rcm_order(n, &adj))
        }
        Ordering::Custom(p) => {
            crate::symbolic::validate_permutation(n, p)?;
            Ok(p.clone())
        }
    }
}

/// Compute a GPU parallel multi-color permutation ordering from a square
/// [`CsrMatrix`](crate::CsrMatrix) using deterministic GPU Jones–Plassmann + First-Fit greedy
/// graph coloring ([`gpu_graph_coloring`](crate::gpu_graph_coloring)).
///
/// Grouping vertices by independent color class (`0..num_colors`) guarantees that no two vertices
/// of the same color share an edge, collapsing the triangular DAG depth of `L` and `U` in
/// `P A Pᵀ` to at most `num_colors` (e.g., 2–4 wavefront levels on structured 2D/3D grids) and
/// unlocking high GPU concurrency in triangular solves (`SpTRSV`), Gauss–Seidel smoothers, and
/// incomplete factorizations (`IC(0)`, `ILU(0)`).
///
/// # References
/// - M. T. Jones & P. E. Plassmann (1993), *A Parallel Graph Coloring Heuristic*, SIAM J. Sci.
///   Comput. 14(3), pp. 654–669.
/// - M. Naumov, P. Castonguay & J. Cohen (2015), *Parallel Graph Coloring with Applications to
///   the Incomplete-LU Factorization on the GPU*, NVIDIA Technical Report NVR-2015-001.
///
/// # Parameters
/// - `client`: CubeCL compute client associated with the device owning `a`.
/// - `a`: Square (`n × n`) device-resident [`CsrMatrix`](crate::CsrMatrix) whose sparsity graph is
///   colored.
///
/// # Returns
/// A tuple `(perm, coloring)` where `perm` (`perm[new_idx] = orig_idx`) can be passed directly to
/// [`Ordering::Custom`] or [`csr_permute_symmetric`], and `coloring` is the device
/// [`GraphColoring`](crate::GraphColoring) metadata.
///
/// # Errors
/// - [`crate::LibreSparseError::DimensionMismatch`] if `a` is not square.
/// - [`crate::LibreSparseError::InvalidCsr`] or [`crate::LibreSparseError::DeviceError`] if
///   coloring setup or device transfers fail.
pub fn multicolor_order<F: cubecl::prelude::Float + cubecl::prelude::CubeElement>(
    client: &cubecl::prelude::Client,
    a: &crate::types::CsrMatrix<F>,
) -> crate::error::Result<(Vec<usize>, crate::smoothers::GraphColoring)> {
    let coloring = crate::smoothers::gpu_graph_coloring(client, a)?;
    let perm = coloring.ordering();
    Ok((perm, coloring))
}

mod permute_kernel {
    use cubecl::prelude::*;

    #[cube(launch_unchecked)]
    pub(super) fn permute_gather_values_kernel<F: Float>(
        src_vals: &[F],
        src_map: &[i32],
        dst_vals: &mut [F],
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
}
use permute_kernel::permute_gather_values_kernel;

/// Build the permuted sorted CSR pattern `(new_row_ptr, new_col_ind, src_map)` for `B = P_r A P_cᵀ`
/// where `row_perm[new_r] = orig_r` and `col_perm[new_c] = orig_c`.
pub(crate) fn build_permuted_csr_pattern(
    nrows: usize,
    ncols: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    row_perm: &[usize],
    col_perm: &[usize],
) -> crate::error::Result<(Vec<i32>, Vec<i32>, Vec<i32>)> {
    crate::symbolic::validate_permutation(nrows, row_perm)?;
    crate::symbolic::validate_permutation(ncols, col_perm)?;
    let inv_col = crate::symbolic::invert_permutation(col_perm);
    let nnz = row_ptr[nrows] as usize;
    let mut new_row_ptr = Vec::with_capacity(nrows + 1);
    let mut new_col_ind = Vec::with_capacity(nnz);
    let mut src_map = Vec::with_capacity(nnz);
    let mut entries: Vec<(i32, i32)> = Vec::new();
    new_row_ptr.push(0i32);

    for &orig_r in row_perm {
        let start = row_ptr[orig_r] as usize;
        let end = row_ptr[orig_r + 1] as usize;
        entries.clear();
        for (k, &orig_c) in col_ind.iter().enumerate().take(end).skip(start) {
            let new_c = inv_col[orig_c as usize] as i32;
            entries.push((new_c, k as i32));
        }
        entries.sort_unstable_by_key(|&(c, _)| c);
        for &(c, src_k) in &entries {
            new_col_ind.push(c);
            src_map.push(src_k);
        }
        new_row_ptr.push(new_col_ind.len() as i32);
    }

    Ok((new_row_ptr, new_col_ind, src_map))
}

/// Permute a device [`CsrMatrix`](crate::CsrMatrix) into `B = P_r A P_cᵀ` with ascending column
/// indices per row, gathering numeric values on the GPU in a single kernel launch.
///
/// Row `i` of `B` comes from original row `row_perm[i]`, and column `j` of `B` comes from
/// original column `col_perm[j]`, so `B[i, j] = A[row_perm[i], col_perm[j]]`.
///
/// # Parameters
/// - `client`: CubeCL compute client associated with the device owning `a`.
/// - `a`: Device-resident [`CsrMatrix`](crate::CsrMatrix) of shape `nrows × ncols`.
/// - `row_perm`: Row permutation slice of length `a.nrows()` (`new_row -> orig_row`).
/// - `col_perm`: Column permutation slice of length `a.ncols()` (`new_col -> orig_col`).
///
/// # Returns
/// A newly allocated device [`CsrMatrix`](crate::CsrMatrix) storing `P_r A P_cᵀ` with sorted
/// column indices in every row.
///
/// # Errors
/// - [`crate::LibreSparseError::DimensionMismatch`] if `row_perm.len() != a.nrows()` or
///   `col_perm.len() != a.ncols()`.
/// - [`crate::LibreSparseError::InvalidConfig`] if `row_perm` or `col_perm` is not a valid
///   bijection of `0..nrows` / `0..ncols`.
/// - [`crate::LibreSparseError::DeviceError`] if reading the CSR pattern from the device fails.
pub fn csr_permute<F: cubecl::prelude::Float + cubecl::prelude::CubeElement>(
    client: &cubecl::prelude::Client,
    a: &crate::types::CsrMatrix<F>,
    row_perm: &[usize],
    col_perm: &[usize],
) -> crate::error::Result<crate::types::CsrMatrix<F>> {
    use cubecl::prelude::*;
    let nrows = a.nrows();
    let ncols = a.ncols();
    let (rp, ci) = a.pattern_to_host(client)?;
    let (new_rp, new_ci, src_map) =
        build_permuted_csr_pattern(nrows, ncols, &rp, &ci, row_perm, col_perm)?;
    let nnz = new_ci.len();
    let rp_h = client.create_from_slice(i32::as_bytes(&new_rp));
    let ci_h = if nnz == 0 {
        client.empty(core::mem::size_of::<i32>())
    } else {
        client.create_from_slice(i32::as_bytes(&new_ci))
    };
    let val_h = client.empty(nnz.max(1) * core::mem::size_of::<F>());
    if nnz > 0 {
        let map_h = client.create_from_slice(i32::as_bytes(&src_map));
        let (cc, cd) = crate::types::launch_config_1d(nnz);
        unsafe {
            permute_gather_values_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.values_arg(),
                BufferArg::from_raw_parts(map_h, nnz),
                BufferArg::from_raw_parts(val_h.clone(), nnz),
                nnz as u32,
            );
        }
    }
    Ok(crate::types::CsrMatrix::from_raw_parts_unchecked(
        nrows, ncols, nnz, rp_h, ci_h, val_h,
    ))
}

/// Symmetrically permute a square device [`CsrMatrix`](crate::CsrMatrix) into `B = P A Pᵀ` with
/// ascending column indices per row, gathering numeric values on the GPU.
///
/// Convenience wrapper over [`csr_permute`] applying `perm` identically to rows and columns so
/// `B[i, j] = A[perm[i], perm[j]]`. Preserves symmetry, positive definiteness, and Sylvester
/// inertia.
///
/// # Parameters
/// - `client`: CubeCL compute client associated with the device owning `a`.
/// - `a`: Square (`n × n`) device-resident [`CsrMatrix`](crate::CsrMatrix).
/// - `perm`: Symmetric permutation slice of length `n` (`new_idx -> orig_idx`), e.g. from
///   [`amd_order`], [`nested_dissection_order`], [`rcm_order`], or [`multicolor_order`].
///
/// # Returns
/// A newly allocated device [`CsrMatrix`](crate::CsrMatrix) storing `P A Pᵀ`.
///
/// # Errors
/// - [`crate::LibreSparseError::DimensionMismatch`] if `a` is not square or `perm.len() != a.nrows()`.
/// - [`crate::LibreSparseError::InvalidConfig`] if `perm` is not a valid bijection of `0..n`.
/// - [`crate::LibreSparseError::DeviceError`] if reading the CSR pattern from the device fails.
pub fn csr_permute_symmetric<F: cubecl::prelude::Float + cubecl::prelude::CubeElement>(
    client: &cubecl::prelude::Client,
    a: &crate::types::CsrMatrix<F>,
    perm: &[usize],
) -> crate::error::Result<crate::types::CsrMatrix<F>> {
    if a.nrows() != a.ncols() {
        return Err(crate::error::LibreSparseError::DimensionMismatch {
            context: "csr_permute_symmetric (matrix must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    csr_permute(client, a, perm, perm)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_2d_adj(g: usize) -> Vec<Vec<usize>> {
        let n = g * g;
        let mut adj = vec![Vec::new(); n];
        for r in 0..g {
            for c in 0..g {
                let u = r * g + c;
                if r > 0 {
                    adj[u].push((r - 1) * g + c);
                }
                if r + 1 < g {
                    adj[u].push((r + 1) * g + c);
                }
                if c > 0 {
                    adj[u].push(r * g + c - 1);
                }
                if c + 1 < g {
                    adj[u].push(r * g + c + 1);
                }
            }
        }
        adj
    }

    fn grid_3d_adj(g: usize) -> Vec<Vec<usize>> {
        let n = g * g * g;
        let mut adj = vec![Vec::new(); n];
        for z in 0..g {
            for y in 0..g {
                for x in 0..g {
                    let u = (z * g + y) * g + x;
                    if x > 0 {
                        adj[u].push(u - 1);
                    }
                    if x + 1 < g {
                        adj[u].push(u + 1);
                    }
                    if y > 0 {
                        adj[u].push(u - g);
                    }
                    if y + 1 < g {
                        adj[u].push(u + g);
                    }
                    if z > 0 {
                        adj[u].push(u - g * g);
                    }
                    if z + 1 < g {
                        adj[u].push(u + g * g);
                    }
                }
            }
        }
        adj
    }

    #[test]
    fn auto_ordering_heuristic_selection() {
        assert_eq!(Ordering::default(), Ordering::Auto);

        // Small 2D (64^2 = 4,096) and small 3D (16^3 = 4,096) -> AMD.
        let adj_2d_64 = grid_2d_adj(64);
        assert!(!should_use_nested_dissection(adj_2d_64.len(), &adj_2d_64));
        let adj_3d_16 = grid_3d_adj(16);
        assert!(!should_use_nested_dissection(adj_3d_16.len(), &adj_3d_16));

        // Medium-to-large 2D (96^2 = 9,216; 128^2 = 16,384) and 3D (24^3 = 13,824) -> NestedDissection.
        let adj_2d_96 = grid_2d_adj(96);
        assert!(should_use_nested_dissection(adj_2d_96.len(), &adj_2d_96));
        let adj_2d_128 = grid_2d_adj(128);
        assert!(should_use_nested_dissection(adj_2d_128.len(), &adj_2d_128));
        let adj_3d_24 = grid_3d_adj(24);
        assert!(should_use_nested_dissection(adj_3d_24.len(), &adj_3d_24));

        // Large 1D path (n = 20,000, avg_deg ~ 2) -> AMD.
        let n_path = 20_000usize;
        let mut adj_path = vec![Vec::new(); n_path];
        for i in 0..n_path {
            if i > 0 {
                adj_path[i].push(i - 1);
            }
            if i + 1 < n_path {
                adj_path[i].push(i + 1);
            }
        }
        assert!(!should_use_nested_dissection(n_path, &adj_path));

        // Large 2D mesh plus a global dense hub vertex -> AMD.
        let mut adj_hub = grid_2d_adj(128);
        let hub = adj_hub.len() - 1;
        for u in 0..hub {
            if !adj_hub[u].contains(&hub) {
                adj_hub[u].push(hub);
                adj_hub[hub].push(u);
            }
        }
        assert!(!should_use_nested_dissection(adj_hub.len(), &adj_hub));
    }
}
