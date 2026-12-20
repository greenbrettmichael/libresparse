//! Multilevel Nested Dissection (`nested_dissection_order`) fill-reducing ordering.
//!
//! Implements a pure-Rust METIS-style multilevel graph partitioner designed for 2D/3D meshes,
//! FEM stiffness matrices, and large bundle-adjustment / SLAM graphs where Nested Dissection
//! achieves significantly lower Cholesky / $L D L^T$ fill-in than local greedy orderings (AMD):
//!
//! 1. **Connected-component decomposition**: orders independent components separately.
//! 2. **Heavy-Edge Matching (HEM) coarsening**: collapses matched vertex pairs with accumulated
//!    vertex and edge weights until the coarse graph has `<= 60` vertices.
//! 3. **Multi-start GGGP + BFS initial bisection** on the coarsest graph, converting each
//!    candidate to a vertex separator via **exact König minimum vertex cover** (Hopcroft–Karp)
//!    and **Weighted Node-FM refinement**.
//! 4. **Multilevel uncoarsening with Weighted 2-Way Node-FM separator refinement** at every level,
//!    directly minimizing vertex separator weight while preserving partition balance.
//! 5. **Recursive dissection** down to leaf threshold (`n <= 128`), ordering both leaves and
//!    separators with **Halo-aware AMD** (`amd_order_halo`) so boundary vertices adjacent to
//!    ancestor separators retain their true external degrees and are eliminated last.

use std::collections::{HashMap, VecDeque};

use crate::symbolic::amd_order_halo;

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

/// Coarsen a weighted graph via deterministic Heavy-Edge Matching (HEM).
/// Returns `(coarse_graph, fine_to_coarse_map)`.
fn coarsen_hem(g: &WeightedGraph, seed: usize) -> (WeightedGraph, Vec<usize>) {
    let n = g.n;
    let mut matched = vec![false; n];
    let mut map = vec![0usize; n];
    let mut c_vwgt = Vec::with_capacity(n / 2 + 1);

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

        let mut best_v = usize::MAX;
        let mut best_w = 0usize;
        let mut best_vw = usize::MAX;
        for &(v, w) in &g.adj[u] {
            if !matched[v] && (w > best_w || (w == best_w && g.vwgt[v] < best_vw)) {
                best_w = w;
                best_vw = g.vwgt[v];
                best_v = v;
            }
        }

        let cid = c_vwgt.len();
        map[u] = cid;
        if best_v != usize::MAX {
            matched[best_v] = true;
            map[best_v] = cid;
            c_vwgt.push(g.vwgt[u] + g.vwgt[best_v]);
        } else {
            c_vwgt.push(g.vwgt[u]);
        }
    }

    let cn = c_vwgt.len();
    let mut c_adj_maps: Vec<HashMap<usize, usize>> = vec![HashMap::new(); cn];
    for u in 0..n {
        let cu = map[u];
        for &(v, w) in &g.adj[u] {
            let cv = map[v];
            if cu != cv {
                *c_adj_maps[cu].entry(cv).or_insert(0) += w;
            }
        }
    }

    let c_adj = c_adj_maps
        .into_iter()
        .map(|m| {
            let mut v: Vec<(usize, usize)> = m.into_iter().collect();
            v.sort_unstable_by_key(|&(nbr, _)| nbr);
            v
        })
        .collect();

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

/// METIS-style Weighted 2-Way Node-FM vertex-separator refinement (`FM_2WayNodeRefine`).
///
/// Directly minimizes separator vertex weight `w_s = sum_{u in S} vwgt[u]` while maintaining the
/// invariant that no edge connects A (`0`) directly to B (`1`) and keeping `w_a` and `w_b` balanced.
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
    let mut in_sep_list = vec![false; n];
    let mut sep_list: Vec<usize> = Vec::new();

    struct NodeMove {
        u: usize,
        to_side: u8, // 0 = moved S->A, 1 = moved S->B
        pulled: Vec<usize>,
    }

    for _pass in 0..max_passes {
        locked.fill(false);
        in_sep_list.fill(false);
        sep_list.clear();
        for u in 0..n {
            if side[u] == 2 {
                sep_list.push(u);
                in_sep_list[u] = true;
            }
        }
        if sep_list.is_empty() {
            break;
        }

        let max_moves = (sep_list.len() * 2).min(n).min(512);
        let mut moves: Vec<NodeMove> = Vec::with_capacity(max_moves);
        let mut cum_gain = 0isize;
        let mut best_cum_gain = 0isize;
        let mut best_imbal = w_a.abs_diff(w_b);
        let mut best_step = 0usize;
        let mut stale = 0usize;

        for _step in 0..max_moves {
            let cur_imbal = w_a.abs_diff(w_b);

            let mut best_u = usize::MAX;
            let mut best_to = 0u8;
            let mut best_gain = isize::MIN;
            let mut best_move_imbal = usize::MAX;

            for &u in &sep_list {
                if locked[u] || side[u] != 2 {
                    continue;
                }
                let wu = g.vwgt[u];

                // Candidate 1: move u from S -> A (0), pulling B-neighbors into S.
                let pb = pull_b[u];
                let new_wa = w_a + wu;
                let new_wb = w_b.saturating_sub(pb);
                if new_wb > 0 {
                    let ab = new_wa + new_wb;
                    let imbal = new_wa.abs_diff(new_wb);
                    let bal_ok = (new_wa * 100 <= ab * 62 && new_wb * 100 <= ab * 62)
                        || imbal < cur_imbal;
                    if bal_ok {
                        let gain = (wu as isize) - (pb as isize);
                        if gain > best_gain || (gain == best_gain && imbal < best_move_imbal) {
                            best_gain = gain;
                            best_u = u;
                            best_to = 0;
                            best_move_imbal = imbal;
                        }
                    }
                }

                // Candidate 2: move u from S -> B (1), pulling A-neighbors into S.
                let pa = pull_a[u];
                let new_wa = w_a.saturating_sub(pa);
                let new_wb = w_b + wu;
                if new_wa > 0 {
                    let ab = new_wa + new_wb;
                    let imbal = new_wa.abs_diff(new_wb);
                    let bal_ok = (new_wa * 100 <= ab * 62 && new_wb * 100 <= ab * 62)
                        || imbal < cur_imbal;
                    if bal_ok {
                        let gain = (wu as isize) - (pa as isize);
                        if gain > best_gain || (gain == best_gain && imbal < best_move_imbal) {
                            best_gain = gain;
                            best_u = u;
                            best_to = 1;
                            best_move_imbal = imbal;
                        }
                    }
                }
            }

            if best_u == usize::MAX {
                break;
            }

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
                        if !in_sep_list[v] {
                            in_sep_list[v] = true;
                            sep_list.push(v);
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
                        if !in_sep_list[v] {
                            in_sep_list[v] = true;
                            sep_list.push(v);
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
                if stale >= 24 {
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

        if best_cum_gain <= 0 && (best_step == 0 || best_imbal >= w_a.abs_diff(w_b)) {
            break;
        }
    }
}

/// Evaluate separator quality: smaller separator weight wins, breaking ties by better balance.
fn separator_score(g: &WeightedGraph, side: &[u8]) -> (usize, usize) {
    let mut w_a = 0usize;
    let mut w_b = 0usize;
    let mut w_s = 0usize;
    for (u, &s) in side.iter().enumerate() {
        match s {
            0 => w_a += g.vwgt[u],
            1 => w_b += g.vwgt[u],
            _ => w_s += g.vwgt[u],
        }
    }
    if w_a == 0 || w_b == 0 {
        return (usize::MAX, usize::MAX);
    }
    (w_s, w_a.abs_diff(w_b))
}

/// Initial 3-way vertex separator on the coarsest graph via multi-start GGGP + BFS + FM + König
/// + Weighted Node-FM.
fn initial_vertex_separator(g: &WeightedGraph) -> Vec<u8> {
    let n = g.n;
    let total_w = g.total_weight();
    let target_w = total_w / 2;

    // 8 diverse seeds: 4 pseudo-peripheral + 4 spread-out direct vertices (helps catch axis-aligned
    // planar cuts on regular 2D/3D meshes instead of only corner-to-corner diagonal cuts).
    let mut seeds = Vec::with_capacity(8);
    for k in 0..4 {
        let s0 = (k * n) / 4;
        seeds.push(pseudo_peripheral(g, s0.min(n - 1)));
    }
    for k in 0..4 {
        let s0 = ((2 * k + 1) * n) / 8;
        seeds.push(s0.min(n - 1));
    }

    let mut best_side = vec![0u8; n];
    let mut best_score = (usize::MAX, usize::MAX);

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
            refine_node_separator_fm(g, &mut side, 6);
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
            refine_node_separator_fm(g, &mut side, 6);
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
fn multilevel_vertex_separator(adj: &[Vec<usize>]) -> Vec<u8> {
    let mut graphs: Vec<WeightedGraph> = Vec::new();
    let mut maps: Vec<Vec<usize>> = Vec::new();
    graphs.push(WeightedGraph::from_unweighted(adj));

    let mut level = 0usize;
    while graphs.last().unwrap().n > COARSE_STOP_SIZE {
        let cur = graphs.last().unwrap();
        let (coarse, map) = coarsen_hem(cur, level + 1);
        if coarse.n * 10 >= cur.n * 9 {
            break;
        }
        maps.push(map);
        graphs.push(coarse);
        level += 1;
    }

    let mut side = initial_vertex_separator(graphs.last().unwrap());

    while let Some(map) = maps.pop() {
        graphs.pop();
        let fine = graphs.last().unwrap();
        let mut fine_side = vec![0u8; fine.n];
        for (u, &cu) in map.iter().enumerate() {
            fine_side[u] = side[cu];
        }
        refine_node_separator_fm(fine, &mut fine_side, 6);
        side = fine_side;
    }

    side
}

/// Extract induced subgraph on `nodes` with local indices `0..nodes.len()`.
fn induced_subgraph(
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

/// Compute a fill-reducing permutation `perm` of `0..n` using Multilevel Nested Dissection
/// (METIS-style Heavy-Edge coarsening + multilevel 2-way Node-FM separator refinement +
/// Halo-aware AMD leaf ordering).
///
/// `adj` must be a symmetric undirected adjacency list without self-loops (the same format
/// accepted by [`crate::symbolic::amd_order`]).
pub fn nested_dissection_order(n: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    let all_nodes: Vec<usize> = (0..n).collect();
    let mut eliminated = vec![false; n];
    let mut scratch_map = vec![usize::MAX; n];
    let mut perm = Vec::with_capacity(n);
    nd_order_recursive(adj, &all_nodes, &mut eliminated, &mut scratch_map, &mut perm);
    perm
}
