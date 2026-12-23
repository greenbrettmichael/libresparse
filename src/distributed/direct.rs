//! Distributed & Multi-GPU Multifrontal Sparse Direct Solvers (`cuDSS MG` parity).
//!
//! Uses exact recursive multilevel Nested Dissection vertex separators
//! ([`DomainDecompositionPlan`]) to permute an $n \times n$ sparse system into exact block-arrow
//! form with $P$ mutually independent interior subdomains $\Omega_0, \dots, \Omega_{P-1}$ and
//! global vertex separator $\Gamma$:
//!
//! $$P_{\text{nd}} A P_{\text{nd}}^T = \begin{pmatrix}
//!   A_{00} & & & B_0 \\
//!   & \ddots & & \vdots \\
//!   & & A_{P-1,P-1} & B_{P-1} \\
//!   C_0 & \cdots & C_{P-1} & A_{\Gamma\Gamma}
//! \end{pmatrix}$$
//!
//! Each rank / GPU $p$ factorizes its interior subdomain $A_{pp}$ concurrently using GPU
//! multifrontal [`SparseCholesky`], [`SparseLdlt`], or [`SparseLu`], computes its local Schur
//! contribution $\Delta S_p = -C_p A_{pp}^{-1} B_p$ on GPU via batched `solve_mat` + `gemm`,
//! reduces the global Schur complement $S_\Gamma$ across `comm`, and factorizes $S_\Gamma$ on GPU
//! with [`DenseCholesky`], [`DenseLdlt`] (yielding exact global Sylvester [`Inertia`]), or
//! [`DenseLu`].

use core::mem::size_of;

use cubecl::prelude::*;

use crate::blas2::gemv;
use crate::blas3::gemm;
use crate::cholesky::DenseCholesky;
use crate::dense::DenseMatrix;
use crate::descriptors::{Transpose, Uplo};
use crate::distributed::comm::{Communicator, MultiGpuContext, allreduce_min_scalar_i32};
use crate::error::{LibreSparseError, Result};
use crate::lu::DenseLu;
use crate::ordering::{
    Ordering, induced_subgraph, maximum_matching_row_perm, multilevel_vertex_separator,
    symmetric_adj_from_csr,
};
use crate::sparse_cholesky::SparseCholesky;
use crate::sparse_ldlt::{Inertia, LdltConfig, SparseLdlt};
use crate::sparse_lu::{SparseLu, SparseLuConfig};
use crate::spmm::csr_spmm;
use crate::spmv::csr_spmv;
use crate::sytrf::DenseLdlt;
use crate::traits::DirectSolver;
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

#[inline]
fn f_from_f64<F: num_traits::Float>(v: f64) -> F {
    F::from(v).unwrap_or_else(F::zero)
}

#[cube(launch_unchecked)]
fn scatter_csr_to_col_major_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_idx: &Array<i32>,
    values: &Array<F>,
    out_cm: &mut Array<F>,
    nrows: u32,
) {
    let r = ABSOLUTE_POS;
    let m = nrows as usize;
    if r < m {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        let mut k = start;
        while k < end {
            let c = col_idx[k] as usize;
            out_cm[r + c * m] = values[k];
            k += 1;
        }
    }
}

fn broadcast_slice<F: Float + CubeElement + num_traits::Float>(
    comm: &dyn Communicator,
    root: usize,
    buf: &mut [F],
) -> Result<()> {
    if buf.is_empty() || comm.size() <= 1 {
        return Ok(());
    }
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(
            buf.as_mut_ptr().cast::<u8>(),
            core::mem::size_of_val(buf),
        )
    };
    comm.bcast_bytes(root, bytes)
}

// ============================================================================
// Typed Allreduce Helper
// ============================================================================

fn allreduce_sum_slice<F: Float + CubeElement + num_traits::Float>(
    comm: &dyn Communicator,
    local: &[F],
    global: &mut [F],
) -> Result<()> {
    if local.is_empty() {
        return Ok(());
    }
    if size_of::<F>() == size_of::<f64>() {
        let loc_f64: Vec<f64> = local.iter().map(|v| v.to_f64().unwrap_or(0.0)).collect();
        let mut glb_f64 = vec![0.0f64; local.len()];
        comm.allreduce_sum_f64(&loc_f64, &mut glb_f64)?;
        for (dst, src) in global.iter_mut().zip(glb_f64.into_iter()) {
            *dst = f_from_f64(src);
        }
    } else {
        let loc_f32: Vec<f32> = local.iter().map(|v| v.to_f32().unwrap_or(0.0)).collect();
        let mut glb_f32 = vec![0.0f32; local.len()];
        comm.allreduce_sum_f32(&loc_f32, &mut glb_f32)?;
        for (dst, src) in global.iter_mut().zip(glb_f32.into_iter()) {
            *dst = f_from_f64(src as f64);
        }
    }
    Ok(())
}

// ============================================================================
// Exact Multilevel Nested Dissection Domain Decomposition Plan
// ============================================================================

/// Exact $P$-way Nested Dissection domain decomposition of an $n \times n$ sparse graph.
///
/// Guarantees **zero cross-edges** between any two distinct interior subdomains $\Omega_p$ and
/// $\Omega_q$ ($p \neq q$); all inter-subdomain edges pass exclusively through the global vertex
/// separator $\Gamma$.
#[derive(Debug, Clone)]
pub struct DomainDecompositionPlan {
    n: usize,
    num_parts: usize,
    /// `domains[p]` holds the original column (and matched row) indices belonging to $\Omega_p$.
    domains: Vec<Vec<usize>>,
    /// Global separator vertex indices $\Gamma$.
    separator: Vec<usize>,
    /// `owner[v] = p` for interior vertex in $\Omega_p$, or `num_parts` for separator vertex in $\Gamma$.
    owner: Vec<usize>,
    /// Local index of `v` within `domains[owner[v]]` or within `separator`.
    local_idx: Vec<usize>,
    /// Row-matching permutation (`row i` of $Q_r A$ is original row `match_row_perm[i]`).
    /// For symmetric solvers this is the identity `0..n`.
    match_row_perm: Vec<usize>,
}

impl DomainDecompositionPlan {
    /// Partition a symmetric graph `adj` (`0..n`) into `num_parts >= 1` exact independent
    /// subdomains plus a global vertex separator $\Gamma$.
    pub fn build(adj: &[Vec<usize>], num_parts: usize, match_row_perm: Vec<usize>) -> Result<Self> {
        let n = adj.len();
        if num_parts == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "DomainDecompositionPlan::build: num_parts must be >= 1".into(),
            ));
        }
        if match_row_perm.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DomainDecompositionPlan::build(match_row_perm)",
                expected: n,
                actual: match_row_perm.len(),
            });
        }

        if num_parts == 1 {
            let domains = vec![(0..n).collect()];
            let owner = vec![0usize; n];
            let local_idx = (0..n).collect();
            return Ok(Self {
                n,
                num_parts: 1,
                domains,
                separator: Vec::new(),
                owner,
                local_idx,
                match_row_perm,
            });
        }

        let mut domains: Vec<Vec<usize>> = vec![Vec::new(); num_parts];
        let mut separator: Vec<usize> = Vec::new();
        let mut g2l = vec![usize::MAX; n];

        let all_nodes: Vec<usize> = (0..n).collect();
        Self::recurse_bisect(
            adj,
            &all_nodes,
            0,
            num_parts,
            &mut g2l,
            &mut domains,
            &mut separator,
        );

        let mut owner = vec![num_parts; n];
        let mut local_idx = vec![0usize; n];
        for (p, dom) in domains.iter().enumerate() {
            for (li, &u) in dom.iter().enumerate() {
                owner[u] = p;
                local_idx[u] = li;
            }
        }
        for (si, &u) in separator.iter().enumerate() {
            owner[u] = num_parts;
            local_idx[u] = si;
        }

        Ok(Self {
            n,
            num_parts,
            domains,
            separator,
            owner,
            local_idx,
            match_row_perm,
        })
    }

    fn recurse_bisect(
        global_adj: &[Vec<usize>],
        nodes: &[usize],
        r0: usize,
        r1: usize,
        g2l: &mut [usize],
        domains: &mut [Vec<usize>],
        separator: &mut Vec<usize>,
    ) {
        let k = r1 - r0;
        if k == 1 {
            domains[r0].extend_from_slice(nodes);
            return;
        }
        if nodes.len() <= 2 {
            domains[r0].extend_from_slice(nodes);
            return;
        }

        let sub_adj = induced_subgraph(global_adj, nodes, g2l);
        let mut side = multilevel_vertex_separator(&sub_adj);

        // Enforce 100% strict zero-cross-edge invariant between side 0 and side 1.
        for u in 0..sub_adj.len() {
            if side[u] == 0 {
                let mut crosses = false;
                for &v in &sub_adj[u] {
                    if side[v] == 1 {
                        crosses = true;
                        break;
                    }
                }
                if crosses {
                    side[u] = 2;
                }
            }
        }

        let mut left_nodes = Vec::new();
        let mut right_nodes = Vec::new();
        for (li, &u) in nodes.iter().enumerate() {
            match side[li] {
                0 => left_nodes.push(u),
                1 => right_nodes.push(u),
                _ => separator.push(u),
            }
        }

        let k_left = k / 2;
        let mid = r0 + k_left;
        Self::recurse_bisect(global_adj, &left_nodes, r0, mid, g2l, domains, separator);
        Self::recurse_bisect(global_adj, &right_nodes, mid, r1, g2l, domains, separator);
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn num_parts(&self) -> usize {
        self.num_parts
    }

    /// Global separator size $|\Gamma|$.
    #[inline]
    pub fn separator_size(&self) -> usize {
        self.separator.len()
    }

    /// Interior subdomain size $|\Omega_p|$ for rank `p`.
    #[inline]
    pub fn domain_size(&self, p: usize) -> usize {
        self.domains[p].len()
    }

    /// Vertices belonging to interior subdomain $\Omega_p$.
    #[inline]
    pub fn domain_nodes(&self, p: usize) -> &[usize] {
        &self.domains[p]
    }

    /// Global separator vertex indices $\Gamma$.
    #[inline]
    pub fn separator_nodes(&self) -> &[usize] {
        &self.separator
    }
}

// ============================================================================
// Subdomain Extraction Map (Reusable Across Numeric Refactorizations)
// ============================================================================

/// Precomputed gather maps from global CSR value indices into rank `p`'s local $A_{pp}$, $B_p$,
/// $C_p$, and (for rank 0) $A_{\Gamma\Gamma}$, enabling zero-reanalysis numeric `refactorize`.
struct LocalSubdomainMap {
    /// Local interior size $n_p$.
    n_p: usize,
    /// Global separator indices actively coupled to $\Omega_p$ (sorted subset of `0..|\Gamma|`).
    active_sep: Vec<usize>,
    /// CSR structure of $A_{pp}$ (`n_p x n_p`).
    a_pp_row_ptr: Vec<i32>,
    a_pp_col_idx: Vec<i32>,
    /// Index into global CSR `values` for each nonzero in $A_{pp}$.
    a_pp_src_idx: Vec<usize>,
    /// Entries of $B_p$ (`n_p x s_p`): `(local_row, local_sep_col, global_csr_val_idx)`.
    b_p_entries: Vec<(usize, usize, usize)>,
    /// Entries of $C_p$ (`s_p x n_p`): `(local_sep_row, local_col, global_csr_val_idx)`.
    c_p_entries: Vec<(usize, usize, usize)>,
    /// Entries of $A_{\Gamma\Gamma}$ (`s x s`, populated only on rank 0): `(sep_r, sep_c, val_idx)`.
    a_gg_entries: Vec<(usize, usize, usize)>,
}

impl LocalSubdomainMap {
    fn build(
        plan: &DomainDecompositionPlan,
        rank: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
    ) -> Self {
        let p_size = plan.num_parts;
        let dom = &plan.domains[rank];
        let n_p = dom.len();
        let s_total = plan.separator.len();

        let mut active_flag = vec![false; s_total];
        for &u in dom {
            let orig_r = plan.match_row_perm[u];
            let rs = row_ptr[orig_r] as usize;
            let re = row_ptr[orig_r + 1] as usize;
            for &c_i32 in &col_idx[rs..re] {
                let c = c_i32 as usize;
                if plan.owner[c] == p_size {
                    active_flag[plan.local_idx[c]] = true;
                }
            }
        }
        for (si, &u) in plan.separator.iter().enumerate() {
            let orig_r = plan.match_row_perm[u];
            let rs = row_ptr[orig_r] as usize;
            let re = row_ptr[orig_r + 1] as usize;
            for &c_i32 in &col_idx[rs..re] {
                let c = c_i32 as usize;
                if plan.owner[c] == rank {
                    active_flag[si] = true;
                }
            }
        }

        let mut active_sep = Vec::new();
        let mut global_sep_to_local = vec![usize::MAX; s_total];
        for (si, &flag) in active_flag.iter().enumerate() {
            if flag {
                global_sep_to_local[si] = active_sep.len();
                active_sep.push(si);
            }
        }

        let mut a_pp_row_ptr = Vec::with_capacity(n_p + 1);
        let mut a_pp_col_idx = Vec::new();
        let mut a_pp_src_idx = Vec::new();
        let mut b_p_entries = Vec::new();
        a_pp_row_ptr.push(0i32);

        for (lr, &u) in dom.iter().enumerate() {
            let orig_r = plan.match_row_perm[u];
            let rs = row_ptr[orig_r] as usize;
            let re = row_ptr[orig_r + 1] as usize;
            let mut diag_cols: Vec<(i32, usize)> = Vec::new();
            for (k, &c_i32) in col_idx[rs..re].iter().enumerate() {
                let c = c_i32 as usize;
                let val_idx = rs + k;
                let own = plan.owner[c];
                if own == rank {
                    diag_cols.push((plan.local_idx[c] as i32, val_idx));
                } else if own == p_size {
                    let lsep = global_sep_to_local[plan.local_idx[c]];
                    if lsep != usize::MAX {
                        b_p_entries.push((lr, lsep, val_idx));
                    }
                }
            }
            diag_cols.sort_unstable_by_key(|&(lc, _)| lc);
            for (lc, val_idx) in diag_cols {
                a_pp_col_idx.push(lc);
                a_pp_src_idx.push(val_idx);
            }
            a_pp_row_ptr.push(a_pp_col_idx.len() as i32);
        }

        let mut c_p_entries = Vec::new();
        let mut a_gg_entries = Vec::new();
        for (si, &u) in plan.separator.iter().enumerate() {
            let orig_r = plan.match_row_perm[u];
            let rs = row_ptr[orig_r] as usize;
            let re = row_ptr[orig_r + 1] as usize;
            let lsep = global_sep_to_local[si];
            for (k, &c_i32) in col_idx[rs..re].iter().enumerate() {
                let c = c_i32 as usize;
                let val_idx = rs + k;
                let own = plan.owner[c];
                if own == rank && lsep != usize::MAX {
                    c_p_entries.push((lsep, plan.local_idx[c], val_idx));
                } else if own == p_size && rank == 0 {
                    a_gg_entries.push((si, plan.local_idx[c], val_idx));
                }
            }
        }

        Self {
            n_p,
            active_sep,
            a_pp_row_ptr,
            a_pp_col_idx,
            a_pp_src_idx,
            b_p_entries,
            c_p_entries,
            a_gg_entries,
        }
    }

    fn gather_a_pp_values<F: Float>(&self, global_values: &[F]) -> Vec<F> {
        self.a_pp_src_idx
            .iter()
            .map(|&idx| global_values[idx])
            .collect()
    }

    /// Build dense column-major `B_p` (`n_p x s_p`).
    fn build_b_p_col_major<F: Float + num_traits::Float>(&self, global_values: &[F]) -> Vec<F> {
        let sp = self.active_sep.len();
        let mut buf = vec![F::zero(); self.n_p * sp];
        for &(lr, lsep, idx) in &self.b_p_entries {
            buf[lr + lsep * self.n_p] += global_values[idx];
        }
        buf
    }

    /// Build dense column-major `C_p` (`s_p x n_p`).
    fn build_c_p_col_major<F: Float + num_traits::Float>(&self, global_values: &[F]) -> Vec<F> {
        let sp = self.active_sep.len();
        let mut buf = vec![F::zero(); sp * self.n_p];
        for &(lsep, lc, idx) in &self.c_p_entries {
            buf[lsep + lc * sp] += global_values[idx];
        }
        buf
    }

    /// Accumulate `A_gg` (`s x s`, column-major) into `buf` (non-empty only on rank 0).
    fn accumulate_a_gg<F: Float + num_traits::Float>(
        &self,
        s_total: usize,
        global_values: &[F],
        buf: &mut [F],
    ) {
        for &(sr, sc, idx) in &self.a_gg_entries {
            buf[sr + sc * s_total] += global_values[idx];
        }
    }
}

/// Gather distributed subdomain results `x_local` (`n_p x nrhs`) + separator solution
/// `x_sep` (`s x nrhs`) into the global column-major vector/matrix (`n x nrhs`) on all ranks.
fn assemble_global_solution<F: Float + CubeElement + num_traits::Float>(
    comm: &dyn Communicator,
    plan: &DomainDecompositionPlan,
    nrhs: usize,
    x_local_cm: &[F],
    x_sep_cm: &[F],
    use_match_row_perm: bool,
) -> Result<Vec<F>> {
    let n = plan.n;
    let p_size = plan.num_parts;
    let elem_bytes = size_of::<F>();

    let recv_counts: Vec<usize> = (0..p_size)
        .map(|r| plan.domains[r].len() * nrhs * elem_bytes)
        .collect();
    let total_dom_elems: usize = plan.domains.iter().map(|d| d.len() * nrhs).sum();
    let mut all_dom = vec![F::zero(); total_dom_elems];

    let send_bytes = unsafe {
        core::slice::from_raw_parts(
            x_local_cm.as_ptr().cast::<u8>(),
            core::mem::size_of_val(x_local_cm),
        )
    };
    let recv_bytes = unsafe {
        core::slice::from_raw_parts_mut(
            all_dom.as_mut_ptr().cast::<u8>(),
            core::mem::size_of_val(all_dom.as_slice()),
        )
    };
    comm.allgatherv_bytes(send_bytes, &recv_counts, recv_bytes)?;

    let mut x_global = vec![F::zero(); n * nrhs];
    let mut off = 0usize;
    for dom in &plan.domains {
        let np = dom.len();
        for c in 0..nrhs {
            for (li, &u) in dom.iter().enumerate() {
                let dst_row = if use_match_row_perm {
                    plan.match_row_perm[u]
                } else {
                    u
                };
                x_global[dst_row + c * n] = all_dom[off + li + c * np];
            }
        }
        off += np * nrhs;
    }

    let s = plan.separator.len();
    for c in 0..nrhs {
        for (si, &u) in plan.separator.iter().enumerate() {
            let dst_row = if use_match_row_perm {
                plan.match_row_perm[u]
            } else {
                u
            };
            x_global[dst_row + c * n] = x_sep_cm[si + c * s];
        }
    }

    Ok(x_global)
}

fn validate_square_csr(n: usize, row_ptr: &[i32], col_idx: &[i32]) -> Result<()> {
    if row_ptr.len() != n + 1 {
        return Err(LibreSparseError::DimensionMismatch {
            context: "distributed direct solver (row_ptr)",
            expected: n + 1,
            actual: row_ptr.len(),
        });
    }
    let nnz = *row_ptr.last().unwrap_or(&0) as usize;
    if col_idx.len() != nnz {
        return Err(LibreSparseError::DimensionMismatch {
            context: "distributed direct solver (col_idx)",
            expected: nnz,
            actual: col_idx.len(),
        });
    }
    Ok(())
}

// ============================================================================
// DistributedSparseCholesky<R, F> (SPD, cuDSS MG Parity)
// ============================================================================

/// Build CSR (`nrows x ncols`) and per-nnz source-index list from COO triples `(r, c, src_idx)`.
fn build_csr_from_triples<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    nrows: usize,
    ncols: usize,
    triples: &[(usize, usize, usize)],
) -> Result<(CsrMatrix<R, F>, Vec<usize>)> {
    let mut rows: Vec<Vec<(i32, usize)>> = vec![Vec::new(); nrows];
    for &(r, c, src_idx) in triples {
        rows[r].push((c as i32, src_idx));
    }
    let mut rp = Vec::with_capacity(nrows + 1);
    let mut ci = Vec::with_capacity(triples.len());
    let mut src = Vec::with_capacity(triples.len());
    rp.push(0i32);
    for mut row in rows {
        row.sort_unstable_by_key(|&(c, _)| c);
        for (c, sidx) in row {
            ci.push(c);
            src.push(sidx);
        }
        rp.push(ci.len() as i32);
    }
    let zeros = vec![F::zero(); ci.len()];
    let csr = CsrMatrix::from_host(client, nrows, ncols.max(1), &rp, &ci, &zeros)?;
    Ok((csr, src))
}

/// Distributed / multi-GPU multifrontal sparse Cholesky solver ($A = L L^T$ for SPD $A$).
pub struct DistributedSparseCholesky<R: Runtime, F: Float + CubeElement> {
    plan: DomainDecompositionPlan,
    rank: usize,
    map: LocalSubdomainMap,
    local_csr: Option<CsrMatrix<R, F>>,
    local_chol: Option<SparseCholesky<R, F>>,
    /// Sparse coupling matrix $B_p$ (`n_p x s_p`) on device for $O(\mathrm{nnz}(B_p))$ solves & GPU scatter.
    b_p_csr: Option<CsrMatrix<R, F>>,
    b_p_src_idx: Vec<usize>,
    /// Sparse transpose coupling matrix $B_p^T$ (`s_p x n_p`) on device for $O(\mathrm{nnz}(B_p))$ solves.
    b_p_t_csr: Option<CsrMatrix<R, F>>,
    b_p_t_src_idx: Vec<usize>,
    /// Dense separator Cholesky factor $S_\Gamma = L_\Gamma L_\Gamma^T$ (stored on rank 0).
    sep_chol: Option<DenseCholesky<R, F>>,
    factorized: bool,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedSparseCholesky<R, F> {
    /// Perform distributed symbolic analysis (exact Nested Dissection + per-GPU symbolic Cholesky).
    pub fn analyze(
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        validate_square_csr(n, row_ptr, col_idx)?;
        let adj = symmetric_adj_from_csr(n, row_ptr, col_idx);
        let plan = DomainDecompositionPlan::build(&adj, comm.size(), (0..n).collect())?;
        let rank = comm.rank();
        let map = LocalSubdomainMap::build(&plan, rank, row_ptr, col_idx);

        let (local_csr, local_chol) = if map.n_p > 0 {
            let zeros = vec![F::zero(); map.a_pp_col_idx.len()];
            let csr = CsrMatrix::from_host(
                client,
                map.n_p,
                map.n_p,
                &map.a_pp_row_ptr,
                &map.a_pp_col_idx,
                &zeros,
            )?;
            let chol = SparseCholesky::analyze_csr(client, &csr, ordering)?;
            (Some(csr), Some(chol))
        } else {
            (None, None)
        };

        let sp = map.active_sep.len();
        let (b_p_csr, b_p_src_idx, b_p_t_csr, b_p_t_src_idx) = if map.n_p > 0 && sp > 0 {
            let (bp, bp_src) = build_csr_from_triples(client, map.n_p, sp, &map.b_p_entries)?;
            let t_triples: Vec<(usize, usize, usize)> = map
                .b_p_entries
                .iter()
                .map(|&(lr, lsep, idx)| (lsep, lr, idx))
                .collect();
            let (bpt, bpt_src) = build_csr_from_triples(client, sp, map.n_p, &t_triples)?;
            (Some(bp), bp_src, Some(bpt), bpt_src)
        } else {
            (None, Vec::new(), None, Vec::new())
        };

        Ok(Self {
            plan,
            rank,
            map,
            local_csr,
            local_chol,
            b_p_csr,
            b_p_src_idx,
            b_p_t_csr,
            b_p_t_src_idx,
            sep_chol: None,
            factorized: false,
        })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.plan.n
    }

    #[inline]
    pub fn plan(&self) -> &DomainDecompositionPlan {
        &self.plan
    }

    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Compute the distributed numeric Cholesky factorization across all ranks.
    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        self.factorized = false;
        let s_total = self.plan.separator.len();
        let sp = self.map.active_sep.len();

        let mut local_err: Option<LibreSparseError> = None;
        let mut local_schur_full = vec![F::zero(); s_total * s_total];
        if s_total > 0 && self.rank == 0 {
            self.map
                .accumulate_a_gg(s_total, global_values, &mut local_schur_full);
        }

        if let (Some(csr), Some(chol)) = (&mut self.local_csr, &mut self.local_chol) {
            let vals = self.map.gather_a_pp_values(global_values);
            if let Err(e) = csr
                .update_values(client, &vals)
                .and_then(|_| chol.factorize(client, csr))
            {
                local_err = Some(e);
            } else if sp > 0
                && let (Some(bp_csr), Some(bpt_csr)) = (&mut self.b_p_csr, &mut self.b_p_t_csr)
            {
                let bp_vals: Vec<F> = self
                    .b_p_src_idx
                    .iter()
                    .map(|&idx| global_values[idx])
                    .collect();
                let bpt_vals: Vec<F> = self
                    .b_p_t_src_idx
                    .iter()
                    .map(|&idx| global_values[idx])
                    .collect();
                let res = bp_csr
                    .update_values(client, &bp_vals)
                    .and_then(|_| bpt_csr.update_values(client, &bpt_vals))
                    .and_then(|_| {
                        // Scatter sparse B_p directly into dense column-major buffer on GPU
                        // (avoids allocating/uploading an O(n_p * s_p) mostly-zero host matrix).
                        let b_dev = DenseMatrix::<R, F>::zeros(client, self.map.n_p, sp);
                        let (cube_count, cube_dim) = launch_config_1d(self.map.n_p);
                        unsafe {
                            scatter_csr_to_col_major_kernel::launch_unchecked::<F, R>(
                                client,
                                cube_count,
                                cube_dim,
                                bp_csr.row_ptr_arg(),
                                bp_csr.col_ind_arg(),
                                bp_csr.values_arg(),
                                b_dev.as_array_arg(),
                                self.map.n_p as u32,
                            );
                        }
                        // Compute Z = L_pp^{-1} P B_p (forward solve only: 2x faster than full
                        // solve_mat), then Delta S_p = -Z^T Z = -B_p^T A_pp^{-1} B_p.
                        let mut z_dev = DenseMatrix::<R, F>::zeros(client, self.map.n_p, sp);
                        let mut delta_s = DenseMatrix::<R, F>::zeros(client, sp, sp);
                        chol.forward_solve_permuted_mat(client, &b_dev, &mut z_dev)?;
                        gemm(
                            client,
                            Transpose::Trans,
                            Transpose::NoTrans,
                            f_from_f64(-1.0),
                            &z_dev,
                            &z_dev,
                            F::zero(),
                            &mut delta_s,
                        )?;
                        delta_s.to_col_major_vec(client)
                    });
                match res {
                    Ok(ds_cm) => {
                        for (lc, &gc) in self.map.active_sep.iter().enumerate() {
                            for (lr, &gr) in self.map.active_sep.iter().enumerate() {
                                local_schur_full[gr + gc * s_total] += ds_cm[lr + lc * sp];
                            }
                        }
                    }
                    Err(e) => local_err = Some(e),
                }
            }
        }

        let local_ok = if local_err.is_none() { 1i32 } else { 0i32 };
        let global_ok = allreduce_min_scalar_i32(comm, local_ok)?;
        if global_ok == 0 {
            return Err(local_err.unwrap_or(LibreSparseError::NotPositiveDefinite { pivot: 1 }));
        }

        if s_total > 0 {
            let mut global_schur = vec![F::zero(); s_total * s_total];
            allreduce_sum_slice(comm, &local_schur_full, &mut global_schur)?;
            // Factorize the global separator Schur complement on rank 0 only, then broadcast status.
            let mut sep_err: Option<LibreSparseError> = None;
            if self.rank == 0 {
                let half: F = f_from_f64(0.5);
                for j in 0..s_total {
                    for i in (j + 1)..s_total {
                        let avg = (global_schur[i + j * s_total]
                            + global_schur[j + i * s_total])
                            * half;
                        global_schur[i + j * s_total] = avg;
                        global_schur[j + i * s_total] = avg;
                    }
                }
                match DenseMatrix::from_col_major(client, s_total, s_total, &global_schur)
                    .and_then(|s_dev| DenseCholesky::factorize_new(client, Uplo::Lower, &s_dev))
                {
                    Ok(sep_chol) => self.sep_chol = Some(sep_chol),
                    Err(e) => {
                        self.sep_chol = None;
                        sep_err = Some(e);
                    }
                }
            } else {
                self.sep_chol = None;
            }
            let sep_ok = allreduce_min_scalar_i32(comm, if sep_err.is_none() { 1 } else { 0 })?;
            if sep_ok == 0 {
                return Err(sep_err.unwrap_or(LibreSparseError::NotPositiveDefinite { pivot: 1 }));
            }
        } else {
            self.sep_chol = None;
        }

        self.factorized = true;
        Ok(())
    }

    /// Refactorize with new numeric values reusing the existing Nested Dissection & symbolic plan.
    pub fn refactorize(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        self.factorize(client, comm, global_values)
    }

    /// Solve $A x = b$ for a single RHS vector (returns the global solution on every rank).
    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        b_global: &[F],
    ) -> Result<Vec<F>> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("DistributedSparseCholesky"));
        }
        if b_global.len() != self.plan.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedSparseCholesky::solve",
                expected: self.plan.n,
                actual: b_global.len(),
            });
        }

        let s_total = self.plan.separator.len();
        let sp = self.map.active_sep.len();

        let mut g_local = vec![F::zero(); s_total];
        if s_total > 0 && self.rank == 0 {
            for (si, &u) in self.plan.separator.iter().enumerate() {
                g_local[si] = b_global[u];
            }
        }

        let b_p_vec_host: Vec<F> = self.plan.domains[self.rank]
            .iter()
            .map(|&u| b_global[u])
            .collect();
        let b_p_dev = if self.map.n_p > 0 {
            Some(DeviceVec::from_slice(client, &b_p_vec_host))
        } else {
            None
        };

        let mut y_p_dev = if self.map.n_p > 0 {
            Some(DeviceVec::<R, F>::zeros(client, self.map.n_p))
        } else {
            None
        };

        if let (Some(chol), Some(bp), Some(yp)) = (&mut self.local_chol, &b_p_dev, &mut y_p_dev) {
            chol.solve(client, bp, yp)?;
            if sp > 0
                && let Some(bpt_csr) = &self.b_p_t_csr
            {
                let mut dg = DeviceVec::<R, F>::zeros(client, sp);
                csr_spmv(client, f_from_f64(-1.0), bpt_csr, yp, F::zero(), &mut dg)?;
                let dg_host = dg.to_vec(client)?;
                for (li, &gi) in self.map.active_sep.iter().enumerate() {
                    g_local[gi] += dg_host[li];
                }
            }
        }

        let x_sep = if s_total > 0 {
            let mut g_global = vec![F::zero(); s_total];
            allreduce_sum_slice(comm, &g_local, &mut g_global)?;
            let mut x_sep_host = vec![F::zero(); s_total];
            if self.rank == 0 {
                let g_dev = DeviceVec::from_slice(client, &g_global);
                let mut x_sep_dev = DeviceVec::<R, F>::zeros(client, s_total);
                self.sep_chol
                    .as_mut()
                    .expect("sep_chol factorized on rank 0")
                    .solve(client, &g_dev, &mut x_sep_dev)?;
                x_sep_host = x_sep_dev.to_vec(client)?;
            }
            broadcast_slice(comm, 0, &mut x_sep_host)?;
            x_sep_host
        } else {
            Vec::new()
        };

        let x_local_host = if let (Some(chol), Some(bp)) = (&mut self.local_chol, &b_p_dev) {
            if sp > 0
                && let Some(bp_csr) = &self.b_p_csr
            {
                let x_sp_host: Vec<F> = self.map.active_sep.iter().map(|&gi| x_sep[gi]).collect();
                let x_sp_dev = DeviceVec::from_slice(client, &x_sp_host);
                let mut rhs = DeviceVec::<R, F>::zeros(client, self.map.n_p);
                rhs.copy_from(client, bp)?;
                csr_spmv(
                    client,
                    f_from_f64(-1.0),
                    bp_csr,
                    &x_sp_dev,
                    F::one(),
                    &mut rhs,
                )?;
                let mut xp = DeviceVec::<R, F>::zeros(client, self.map.n_p);
                chol.solve(client, &rhs, &mut xp)?;
                xp.to_vec(client)?
            } else {
                y_p_dev.as_ref().unwrap().to_vec(client)?
            }
        } else {
            Vec::new()
        };

        assemble_global_solution(comm, &self.plan, 1, &x_local_host, &x_sep, false)
    }

    /// Solve $A X = B$ for `nrhs` column-major right-hand sides.
    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("DistributedSparseCholesky"));
        }
        let n = self.plan.n;
        if b_global_cm.len() != n * nrhs {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedSparseCholesky::solve_mat",
                expected: n * nrhs,
                actual: b_global_cm.len(),
            });
        }
        if nrhs == 0 {
            return Ok(Vec::new());
        }

        let s_total = self.plan.separator.len();
        let sp = self.map.active_sep.len();

        let mut g_local = vec![F::zero(); s_total * nrhs];
        if s_total > 0 && self.rank == 0 {
            for c in 0..nrhs {
                for (si, &u) in self.plan.separator.iter().enumerate() {
                    g_local[si + c * s_total] = b_global_cm[u + c * n];
                }
            }
        }

        let dom = &self.plan.domains[self.rank];
        let np = self.map.n_p;
        let b_p_dev = if np > 0 {
            let mut bp_cm = vec![F::zero(); np * nrhs];
            for c in 0..nrhs {
                for (li, &u) in dom.iter().enumerate() {
                    bp_cm[li + c * np] = b_global_cm[u + c * n];
                }
            }
            Some(DenseMatrix::from_col_major(client, np, nrhs, &bp_cm)?)
        } else {
            None
        };

        let mut y_p_dev = if np > 0 {
            Some(DenseMatrix::<R, F>::zeros(client, np, nrhs))
        } else {
            None
        };

        if let (Some(chol), Some(bp), Some(yp)) = (&mut self.local_chol, &b_p_dev, &mut y_p_dev) {
            chol.solve_mat(client, bp, yp)?;
            if sp > 0
                && let Some(bpt_csr) = &self.b_p_t_csr
            {
                let mut dg = DenseMatrix::<R, F>::zeros(client, sp, nrhs);
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    f_from_f64(-1.0),
                    bpt_csr,
                    yp,
                    F::zero(),
                    &mut dg,
                )?;
                let dg_cm = dg.to_col_major_vec(client)?;
                for c in 0..nrhs {
                    for (li, &gi) in self.map.active_sep.iter().enumerate() {
                        g_local[gi + c * s_total] += dg_cm[li + c * sp];
                    }
                }
            }
        }

        let x_sep = if s_total > 0 {
            let mut g_global = vec![F::zero(); s_total * nrhs];
            allreduce_sum_slice(comm, &g_local, &mut g_global)?;
            let mut x_sep_cm = vec![F::zero(); s_total * nrhs];
            if self.rank == 0 {
                let g_dev = DenseMatrix::from_col_major(client, s_total, nrhs, &g_global)?;
                let mut x_sep_dev = DenseMatrix::<R, F>::zeros(client, s_total, nrhs);
                self.sep_chol
                    .as_mut()
                    .expect("sep_chol factorized on rank 0")
                    .solve_mat(client, &g_dev, &mut x_sep_dev)?;
                x_sep_cm = x_sep_dev.to_col_major_vec(client)?;
            }
            broadcast_slice(comm, 0, &mut x_sep_cm)?;
            x_sep_cm
        } else {
            Vec::new()
        };

        let x_local_cm = if let (Some(chol), Some(bp)) = (&mut self.local_chol, &b_p_dev) {
            if sp > 0
                && let Some(bp_csr) = &self.b_p_csr
            {
                let mut x_sp_cm = vec![F::zero(); sp * nrhs];
                for c in 0..nrhs {
                    for (li, &gi) in self.map.active_sep.iter().enumerate() {
                        x_sp_cm[li + c * sp] = x_sep[gi + c * s_total];
                    }
                }
                let x_sp_dev = DenseMatrix::from_col_major(client, sp, nrhs, &x_sp_cm)?;
                let mut rhs = bp.clone_device(client);
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    f_from_f64(-1.0),
                    bp_csr,
                    &x_sp_dev,
                    F::one(),
                    &mut rhs,
                )?;
                let mut xp = DenseMatrix::<R, F>::zeros(client, np, nrhs);
                chol.solve_mat(client, &rhs, &mut xp)?;
                xp.to_col_major_vec(client)?
            } else {
                y_p_dev.as_ref().unwrap().to_col_major_vec(client)?
            }
        } else {
            Vec::new()
        };

        assemble_global_solution(comm, &self.plan, nrhs, &x_local_cm, &x_sep, false)
    }
}

// ============================================================================
// DistributedSparseLdlt<R, F> (Symmetric Indefinite + Exact Global Inertia)
// ============================================================================

/// Distributed / multi-GPU symmetric indefinite multifrontal $L D L^T$ solver with exact global
/// Sylvester [`Inertia`].
pub struct DistributedSparseLdlt<R: Runtime, F: Float + CubeElement> {
    plan: DomainDecompositionPlan,
    rank: usize,
    map: LocalSubdomainMap,
    local_csr: Option<CsrMatrix<R, F>>,
    local_ldlt: Option<SparseLdlt<R, F>>,
    b_p: Option<DenseMatrix<R, F>>,
    sep_ldlt: Option<DenseLdlt<R, F>>,
    inertia: Inertia,
    factorized: bool,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedSparseLdlt<R, F> {
    /// Perform distributed symbolic analysis for a symmetric indefinite matrix.
    pub fn analyze(
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        validate_square_csr(n, row_ptr, col_idx)?;
        let adj = symmetric_adj_from_csr(n, row_ptr, col_idx);
        let plan = DomainDecompositionPlan::build(&adj, comm.size(), (0..n).collect())?;
        let rank = comm.rank();
        let map = LocalSubdomainMap::build(&plan, rank, row_ptr, col_idx);

        let (local_csr, local_ldlt) = if map.n_p > 0 {
            let zeros = vec![F::zero(); map.a_pp_col_idx.len()];
            let csr = CsrMatrix::from_host(
                client,
                map.n_p,
                map.n_p,
                &map.a_pp_row_ptr,
                &map.a_pp_col_idx,
                &zeros,
            )?;
            let ldlt = SparseLdlt::analyze_csr_with_config(client, &csr, ordering, config)?;
            (Some(csr), Some(ldlt))
        } else {
            (None, None)
        };

        Ok(Self {
            plan,
            rank,
            map,
            local_csr,
            local_ldlt,
            b_p: None,
            sep_ldlt: None,
            inertia: Inertia::default(),
            factorized: false,
        })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.plan.n
    }

    #[inline]
    pub fn plan(&self) -> &DomainDecompositionPlan {
        &self.plan
    }

    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Exact global Sylvester [`Inertia`] (`positive`, `negative`, `zero` eigenvalues) summed
    /// across all interior subdomains and the Schur-complement separator.
    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    /// Compute the distributed numeric $L D L^T$ factorization and exact global Sylvester inertia.
    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        self.factorized = false;
        let s_total = self.plan.separator.len();
        let sp = self.map.active_sep.len();

        let mut local_err: Option<LibreSparseError> = None;
        let mut local_inertia = Inertia::default();
        let mut local_schur_full = vec![F::zero(); s_total * s_total];
        if s_total > 0 && self.rank == 0 {
            self.map
                .accumulate_a_gg(s_total, global_values, &mut local_schur_full);
        }

        if let (Some(csr), Some(ldlt)) = (&mut self.local_csr, &mut self.local_ldlt) {
            let vals = self.map.gather_a_pp_values(global_values);
            if let Err(e) = csr
                .update_values(client, &vals)
                .and_then(|_| ldlt.factorize(client, csr))
            {
                local_err = Some(e);
            } else {
                local_inertia = ldlt.inertia();
                if sp > 0 {
                    let b_cm = self.map.build_b_p_col_major(global_values);
                    match DenseMatrix::from_col_major(client, self.map.n_p, sp, &b_cm) {
                        Ok(b_dev) => {
                            let mut w_dev = DenseMatrix::<R, F>::zeros(client, self.map.n_p, sp);
                            let mut delta_s = DenseMatrix::<R, F>::zeros(client, sp, sp);
                            let res = ldlt
                                .solve_mat(client, &b_dev, &mut w_dev)
                                .and_then(|_| {
                                    gemm(
                                        client,
                                        Transpose::Trans,
                                        Transpose::NoTrans,
                                        f_from_f64(-1.0),
                                        &b_dev,
                                        &w_dev,
                                        F::zero(),
                                        &mut delta_s,
                                    )
                                })
                                .and_then(|_| delta_s.to_col_major_vec(client));
                            match res {
                                Ok(ds_cm) => {
                                    for (lc, &gc) in self.map.active_sep.iter().enumerate() {
                                        for (lr, &gr) in self.map.active_sep.iter().enumerate() {
                                            local_schur_full[gr + gc * s_total] +=
                                                ds_cm[lr + lc * sp];
                                        }
                                    }
                                    self.b_p = Some(b_dev);
                                }
                                Err(e) => local_err = Some(e),
                            }
                        }
                        Err(e) => local_err = Some(e),
                    }
                } else {
                    self.b_p = None;
                }
            }
        }

        let local_ok = if local_err.is_none() { 1i32 } else { 0i32 };
        let global_ok = allreduce_min_scalar_i32(comm, local_ok)?;
        if global_ok == 0 {
            return Err(local_err.unwrap_or(LibreSparseError::SingularMatrix { pivot: 1 }));
        }

        let loc_in = [
            local_inertia.positive as u64,
            local_inertia.negative as u64,
            local_inertia.zero as u64,
        ];
        let mut glb_in = [0u64; 3];
        comm.allreduce_sum_u64(&loc_in, &mut glb_in)?;

        let mut sep_inertia = Inertia::default();
        if s_total > 0 {
            let mut global_schur = vec![F::zero(); s_total * s_total];
            allreduce_sum_slice(comm, &local_schur_full, &mut global_schur)?;
            let half: F = f_from_f64(0.5);
            for j in 0..s_total {
                for i in (j + 1)..s_total {
                    let avg =
                        (global_schur[i + j * s_total] + global_schur[j + i * s_total]) * half;
                    global_schur[i + j * s_total] = avg;
                    global_schur[j + i * s_total] = avg;
                }
            }
            let s_dev = DenseMatrix::from_col_major(client, s_total, s_total, &global_schur)?;
            let sep_ldlt = DenseLdlt::factorize_new(client, Uplo::Lower, &s_dev)?;
            sep_inertia = sep_ldlt.inertia();
            self.sep_ldlt = Some(sep_ldlt);
        } else {
            self.sep_ldlt = None;
        }

        self.inertia = Inertia {
            positive: glb_in[0] as usize + sep_inertia.positive,
            negative: glb_in[1] as usize + sep_inertia.negative,
            zero: glb_in[2] as usize + sep_inertia.zero,
        };
        self.factorized = true;
        Ok(())
    }

    /// Refactorize with new numeric values reusing the existing Nested Dissection & symbolic plan.
    pub fn refactorize(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        self.factorize(client, comm, global_values)
    }

    /// Solve $A x = b$ for a single RHS vector.
    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        b_global: &[F],
    ) -> Result<Vec<F>> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("DistributedSparseLdlt"));
        }
        if b_global.len() != self.plan.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedSparseLdlt::solve",
                expected: self.plan.n,
                actual: b_global.len(),
            });
        }

        let s_total = self.plan.separator.len();
        let sp = self.map.active_sep.len();

        let mut g_local = vec![F::zero(); s_total];
        if s_total > 0 && self.rank == 0 {
            for (si, &u) in self.plan.separator.iter().enumerate() {
                g_local[si] = b_global[u];
            }
        }

        let b_p_vec_host: Vec<F> = self.plan.domains[self.rank]
            .iter()
            .map(|&u| b_global[u])
            .collect();
        let b_p_dev = if self.map.n_p > 0 {
            Some(DeviceVec::from_slice(client, &b_p_vec_host))
        } else {
            None
        };
        let mut y_p_dev = if self.map.n_p > 0 {
            Some(DeviceVec::<R, F>::zeros(client, self.map.n_p))
        } else {
            None
        };

        if let (Some(ldlt), Some(bp), Some(yp)) = (&mut self.local_ldlt, &b_p_dev, &mut y_p_dev) {
            ldlt.solve(client, bp, yp)?;
            if sp > 0
                && let Some(b_mat) = &self.b_p
            {
                let mut dg = DeviceVec::<R, F>::zeros(client, sp);
                gemv(
                    client,
                    Transpose::Trans,
                    f_from_f64(-1.0),
                    b_mat,
                    yp,
                    F::zero(),
                    &mut dg,
                )?;
                let dg_host = dg.to_vec(client)?;
                for (li, &gi) in self.map.active_sep.iter().enumerate() {
                    g_local[gi] += dg_host[li];
                }
            }
        }

        let x_sep = if s_total > 0 {
            let mut g_global = vec![F::zero(); s_total];
            allreduce_sum_slice(comm, &g_local, &mut g_global)?;
            let g_dev = DeviceVec::from_slice(client, &g_global);
            let mut x_sep_dev = DeviceVec::<R, F>::zeros(client, s_total);
            self.sep_ldlt
                .as_mut()
                .expect("sep_ldlt factorized")
                .solve(client, &g_dev, &mut x_sep_dev)?;
            x_sep_dev.to_vec(client)?
        } else {
            Vec::new()
        };

        let x_local_host = if let (Some(ldlt), Some(bp)) = (&mut self.local_ldlt, &b_p_dev) {
            if sp > 0 {
                let x_sp_host: Vec<F> = self.map.active_sep.iter().map(|&gi| x_sep[gi]).collect();
                let x_sp_dev = DeviceVec::from_slice(client, &x_sp_host);
                let mut rhs = DeviceVec::<R, F>::zeros(client, self.map.n_p);
                rhs.copy_from(client, bp)?;
                gemv(
                    client,
                    Transpose::NoTrans,
                    f_from_f64(-1.0),
                    self.b_p.as_ref().expect("b_p exists"),
                    &x_sp_dev,
                    F::one(),
                    &mut rhs,
                )?;
                let mut xp = DeviceVec::<R, F>::zeros(client, self.map.n_p);
                ldlt.solve(client, &rhs, &mut xp)?;
                xp.to_vec(client)?
            } else {
                y_p_dev.as_ref().unwrap().to_vec(client)?
            }
        } else {
            Vec::new()
        };

        assemble_global_solution(comm, &self.plan, 1, &x_local_host, &x_sep, false)
    }

    /// Solve $A X = B$ for `nrhs` column-major right-hand sides.
    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("DistributedSparseLdlt"));
        }
        let n = self.plan.n;
        if b_global_cm.len() != n * nrhs {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedSparseLdlt::solve_mat",
                expected: n * nrhs,
                actual: b_global_cm.len(),
            });
        }
        if nrhs == 0 {
            return Ok(Vec::new());
        }

        let s_total = self.plan.separator.len();
        let sp = self.map.active_sep.len();

        let mut g_local = vec![F::zero(); s_total * nrhs];
        if s_total > 0 && self.rank == 0 {
            for c in 0..nrhs {
                for (si, &u) in self.plan.separator.iter().enumerate() {
                    g_local[si + c * s_total] = b_global_cm[u + c * n];
                }
            }
        }

        let dom = &self.plan.domains[self.rank];
        let np = self.map.n_p;
        let b_p_dev = if np > 0 {
            let mut bp_cm = vec![F::zero(); np * nrhs];
            for c in 0..nrhs {
                for (li, &u) in dom.iter().enumerate() {
                    bp_cm[li + c * np] = b_global_cm[u + c * n];
                }
            }
            Some(DenseMatrix::from_col_major(client, np, nrhs, &bp_cm)?)
        } else {
            None
        };
        let mut y_p_dev = if np > 0 {
            Some(DenseMatrix::<R, F>::zeros(client, np, nrhs))
        } else {
            None
        };

        if let (Some(ldlt), Some(bp), Some(yp)) = (&mut self.local_ldlt, &b_p_dev, &mut y_p_dev) {
            ldlt.solve_mat(client, bp, yp)?;
            if sp > 0
                && let Some(b_mat) = &self.b_p
            {
                let mut dg = DenseMatrix::<R, F>::zeros(client, sp, nrhs);
                gemm(
                    client,
                    Transpose::Trans,
                    Transpose::NoTrans,
                    f_from_f64(-1.0),
                    b_mat,
                    yp,
                    F::zero(),
                    &mut dg,
                )?;
                let dg_cm = dg.to_col_major_vec(client)?;
                for c in 0..nrhs {
                    for (li, &gi) in self.map.active_sep.iter().enumerate() {
                        g_local[gi + c * s_total] += dg_cm[li + c * sp];
                    }
                }
            }
        }

        let x_sep = if s_total > 0 {
            let mut g_global = vec![F::zero(); s_total * nrhs];
            allreduce_sum_slice(comm, &g_local, &mut g_global)?;
            let g_dev = DenseMatrix::from_col_major(client, s_total, nrhs, &g_global)?;
            let mut x_sep_dev = DenseMatrix::<R, F>::zeros(client, s_total, nrhs);
            self.sep_ldlt
                .as_mut()
                .expect("sep_ldlt factorized")
                .solve_mat(client, &g_dev, &mut x_sep_dev)?;
            x_sep_dev.to_col_major_vec(client)?
        } else {
            Vec::new()
        };

        let x_local_cm = if let (Some(ldlt), Some(bp)) = (&mut self.local_ldlt, &b_p_dev) {
            if sp > 0 {
                let mut x_sp_cm = vec![F::zero(); sp * nrhs];
                for c in 0..nrhs {
                    for (li, &gi) in self.map.active_sep.iter().enumerate() {
                        x_sp_cm[li + c * sp] = x_sep[gi + c * s_total];
                    }
                }
                let x_sp_dev = DenseMatrix::from_col_major(client, sp, nrhs, &x_sp_cm)?;
                let mut rhs = bp.clone_device(client);
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    f_from_f64(-1.0),
                    self.b_p.as_ref().expect("b_p exists"),
                    &x_sp_dev,
                    F::one(),
                    &mut rhs,
                )?;
                let mut xp = DenseMatrix::<R, F>::zeros(client, np, nrhs);
                ldlt.solve_mat(client, &rhs, &mut xp)?;
                xp.to_col_major_vec(client)?
            } else {
                y_p_dev.as_ref().unwrap().to_col_major_vec(client)?
            }
        } else {
            Vec::new()
        };

        assemble_global_solution(comm, &self.plan, nrhs, &x_local_cm, &x_sep, false)
    }
}

// ============================================================================
// DistributedSparseLu<R, F> (General Non-Symmetric + Transpose Solve)
// ============================================================================

/// Distributed / multi-GPU general non-symmetric multifrontal sparse LU solver with global
/// Hopcroft–Karp row matching and full `NoTrans` / `Trans` single- and multi-RHS solves.
pub struct DistributedSparseLu<R: Runtime, F: Float> {
    plan: DomainDecompositionPlan,
    rank: usize,
    map: LocalSubdomainMap,
    local_csr: Option<CsrMatrix<R, F>>,
    local_lu: Option<SparseLu<R, F>>,
    b_p: Option<DenseMatrix<R, F>>,
    c_p: Option<DenseMatrix<R, F>>,
    sep_lu: Option<DenseLu<R, F>>,
    factorized: bool,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DistributedSparseLu<R, F> {
    /// Perform distributed symbolic analysis (Hopcroft–Karp matching + exact Nested Dissection +
    /// per-GPU symbolic LU).
    pub fn analyze(
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
        config: SparseLuConfig,
    ) -> Result<Self> {
        validate_square_csr(n, row_ptr, col_idx)?;

        // Global Hopcroft–Karp maximum matching to place structurally nonzero pivots on the diagonal.
        let (match_row_perm, _) = maximum_matching_row_perm(n, row_ptr, col_idx);

        // Build symmetrized adjacency of Q_r * A + (Q_r * A)^T.
        let mut perm_rp = Vec::with_capacity(n + 1);
        let mut perm_ci = Vec::with_capacity(col_idx.len());
        perm_rp.push(0i32);
        for &orig_r in &match_row_perm {
            let s = row_ptr[orig_r] as usize;
            let e = row_ptr[orig_r + 1] as usize;
            perm_ci.extend_from_slice(&col_idx[s..e]);
            perm_rp.push(perm_ci.len() as i32);
        }
        let adj = symmetric_adj_from_csr(n, &perm_rp, &perm_ci);
        let plan = DomainDecompositionPlan::build(&adj, comm.size(), match_row_perm)?;
        let rank = comm.rank();
        let map = LocalSubdomainMap::build(&plan, rank, row_ptr, col_idx);

        let (local_csr, local_lu) = if map.n_p > 0 {
            let zeros = vec![F::zero(); map.a_pp_col_idx.len()];
            let csr = CsrMatrix::from_host(
                client,
                map.n_p,
                map.n_p,
                &map.a_pp_row_ptr,
                &map.a_pp_col_idx,
                &zeros,
            )?;
            let mut local_cfg = config;
            local_cfg.ordering = ordering;
            let lu = SparseLu::analyze_csr_with_config(client, &csr, &local_cfg)?;
            (Some(csr), Some(lu))
        } else {
            (None, None)
        };

        Ok(Self {
            plan,
            rank,
            map,
            local_csr,
            local_lu,
            b_p: None,
            c_p: None,
            sep_lu: None,
            factorized: false,
        })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.plan.n
    }

    #[inline]
    pub fn plan(&self) -> &DomainDecompositionPlan {
        &self.plan
    }

    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Compute the distributed numeric LU factorization across all ranks.
    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        self.factorized = false;
        let s_total = self.plan.separator.len();
        let sp = self.map.active_sep.len();

        let mut local_err: Option<LibreSparseError> = None;
        let mut local_schur_full = vec![F::zero(); s_total * s_total];
        if s_total > 0 && self.rank == 0 {
            self.map
                .accumulate_a_gg(s_total, global_values, &mut local_schur_full);
        }

        if let (Some(csr), Some(lu)) = (&mut self.local_csr, &mut self.local_lu) {
            let vals = self.map.gather_a_pp_values(global_values);
            if let Err(e) = csr
                .update_values(client, &vals)
                .and_then(|_| lu.factorize(client, csr))
            {
                local_err = Some(e);
            } else if sp > 0 {
                let b_cm = self.map.build_b_p_col_major(global_values);
                let c_cm = self.map.build_c_p_col_major(global_values);
                let res =
                    DenseMatrix::from_col_major(client, self.map.n_p, sp, &b_cm).and_then(
                        |b_dev| {
                            let c_dev =
                                DenseMatrix::from_col_major(client, sp, self.map.n_p, &c_cm)?;
                            let mut w_dev = DenseMatrix::<R, F>::zeros(client, self.map.n_p, sp);
                            let mut delta_s = DenseMatrix::<R, F>::zeros(client, sp, sp);
                            lu.solve_mat(client, &b_dev, &mut w_dev)?;
                            gemm(
                                client,
                                Transpose::NoTrans,
                                Transpose::NoTrans,
                                f_from_f64(-1.0),
                                &c_dev,
                                &w_dev,
                                F::zero(),
                                &mut delta_s,
                            )?;
                            let ds_cm = delta_s.to_col_major_vec(client)?;
                            Ok((b_dev, c_dev, ds_cm))
                        },
                    );
                match res {
                    Ok((b_dev, c_dev, ds_cm)) => {
                        for (lc, &gc) in self.map.active_sep.iter().enumerate() {
                            for (lr, &gr) in self.map.active_sep.iter().enumerate() {
                                local_schur_full[gr + gc * s_total] += ds_cm[lr + lc * sp];
                            }
                        }
                        self.b_p = Some(b_dev);
                        self.c_p = Some(c_dev);
                    }
                    Err(e) => local_err = Some(e),
                }
            } else {
                self.b_p = None;
                self.c_p = None;
            }
        }

        let local_ok = if local_err.is_none() { 1i32 } else { 0i32 };
        let global_ok = allreduce_min_scalar_i32(comm, local_ok)?;
        if global_ok == 0 {
            return Err(local_err.unwrap_or(LibreSparseError::SingularMatrix { pivot: 1 }));
        }

        if s_total > 0 {
            let mut global_schur = vec![F::zero(); s_total * s_total];
            allreduce_sum_slice(comm, &local_schur_full, &mut global_schur)?;
            let s_dev = DenseMatrix::from_col_major(client, s_total, s_total, &global_schur)?;
            let sep_lu = DenseLu::factorize_new(client, &s_dev)?;
            self.sep_lu = Some(sep_lu);
        } else {
            self.sep_lu = None;
        }

        self.factorized = true;
        Ok(())
    }

    /// Refactorize with new numeric values reusing the existing Nested Dissection & symbolic plan.
    pub fn refactorize(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        self.factorize(client, comm, global_values)
    }

    /// Solve $A x = b$.
    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        b_global: &[F],
    ) -> Result<Vec<F>> {
        self.solve_op(client, comm, Transpose::NoTrans, b_global)
    }

    /// Solve $\operatorname{op}(A) x = b$ (`Transpose::NoTrans` or `Transpose::Trans`).
    pub fn solve_op(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        trans: Transpose,
        b_global: &[F],
    ) -> Result<Vec<F>> {
        self.solve_mat_op(client, comm, trans, 1, b_global)
    }

    /// Solve $A X = B$ for `nrhs` column-major right-hand sides.
    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        self.solve_mat_op(client, comm, Transpose::NoTrans, nrhs, b_global_cm)
    }

    /// Solve $\operatorname{op}(A) X = B$ for `nrhs` column-major right-hand sides.
    pub fn solve_mat_op(
        &mut self,
        client: &ComputeClient<R>,
        comm: &dyn Communicator,
        trans: Transpose,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("DistributedSparseLu"));
        }
        let n = self.plan.n;
        if b_global_cm.len() != n * nrhs {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DistributedSparseLu::solve_mat_op",
                expected: n * nrhs,
                actual: b_global_cm.len(),
            });
        }
        if nrhs == 0 {
            return Ok(Vec::new());
        }

        let is_trans = matches!(trans, Transpose::Trans);
        let s_total = self.plan.separator.len();
        let sp = self.map.active_sep.len();

        let mut g_local = vec![F::zero(); s_total * nrhs];
        if s_total > 0 && self.rank == 0 {
            for c in 0..nrhs {
                for (si, &u) in self.plan.separator.iter().enumerate() {
                    let src_row = if is_trans {
                        u
                    } else {
                        self.plan.match_row_perm[u]
                    };
                    g_local[si + c * s_total] = b_global_cm[src_row + c * n];
                }
            }
        }

        let dom = &self.plan.domains[self.rank];
        let np = self.map.n_p;
        let b_p_dev = if np > 0 {
            let mut bp_cm = vec![F::zero(); np * nrhs];
            for c in 0..nrhs {
                for (li, &u) in dom.iter().enumerate() {
                    let src_row = if is_trans {
                        u
                    } else {
                        self.plan.match_row_perm[u]
                    };
                    bp_cm[li + c * np] = b_global_cm[src_row + c * n];
                }
            }
            Some(DenseMatrix::from_col_major(client, np, nrhs, &bp_cm)?)
        } else {
            None
        };
        let mut y_p_dev = if np > 0 {
            Some(DenseMatrix::<R, F>::zeros(client, np, nrhs))
        } else {
            None
        };

        if let (Some(lu), Some(bp), Some(yp)) = (&mut self.local_lu, &b_p_dev, &mut y_p_dev) {
            lu.solve_mat_op(client, trans, bp, yp)?;
            if sp > 0 {
                let mut dg = DenseMatrix::<R, F>::zeros(client, sp, nrhs);
                if !is_trans {
                    gemm(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        f_from_f64(-1.0),
                        self.c_p.as_ref().expect("c_p exists"),
                        yp,
                        F::zero(),
                        &mut dg,
                    )?;
                } else {
                    gemm(
                        client,
                        Transpose::Trans,
                        Transpose::NoTrans,
                        f_from_f64(-1.0),
                        self.b_p.as_ref().expect("b_p exists"),
                        yp,
                        F::zero(),
                        &mut dg,
                    )?;
                }
                let dg_cm = dg.to_col_major_vec(client)?;
                for c in 0..nrhs {
                    for (li, &gi) in self.map.active_sep.iter().enumerate() {
                        g_local[gi + c * s_total] += dg_cm[li + c * sp];
                    }
                }
            }
        }

        let x_sep = if s_total > 0 {
            let mut g_global = vec![F::zero(); s_total * nrhs];
            allreduce_sum_slice(comm, &g_local, &mut g_global)?;
            let g_dev = DenseMatrix::from_col_major(client, s_total, nrhs, &g_global)?;
            let mut x_sep_dev = DenseMatrix::<R, F>::zeros(client, s_total, nrhs);
            self.sep_lu
                .as_mut()
                .expect("sep_lu factorized")
                .solve_mat_op(client, trans, &g_dev, &mut x_sep_dev)?;
            x_sep_dev.to_col_major_vec(client)?
        } else {
            Vec::new()
        };

        let x_local_cm = if let (Some(lu), Some(bp)) = (&mut self.local_lu, &b_p_dev) {
            if sp > 0 {
                let mut x_sp_cm = vec![F::zero(); sp * nrhs];
                for c in 0..nrhs {
                    for (li, &gi) in self.map.active_sep.iter().enumerate() {
                        x_sp_cm[li + c * sp] = x_sep[gi + c * s_total];
                    }
                }
                let x_sp_dev = DenseMatrix::from_col_major(client, sp, nrhs, &x_sp_cm)?;
                let mut rhs = bp.clone_device(client);
                if !is_trans {
                    gemm(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        f_from_f64(-1.0),
                        self.b_p.as_ref().expect("b_p exists"),
                        &x_sp_dev,
                        F::one(),
                        &mut rhs,
                    )?;
                } else {
                    gemm(
                        client,
                        Transpose::Trans,
                        Transpose::NoTrans,
                        f_from_f64(-1.0),
                        self.c_p.as_ref().expect("c_p exists"),
                        &x_sp_dev,
                        F::one(),
                        &mut rhs,
                    )?;
                }
                let mut xp = DenseMatrix::<R, F>::zeros(client, np, nrhs);
                lu.solve_mat_op(client, trans, &rhs, &mut xp)?;
                xp.to_col_major_vec(client)?
            } else {
                y_p_dev.as_ref().unwrap().to_col_major_vec(client)?
            }
        } else {
            Vec::new()
        };

        assemble_global_solution(
            comm,
            &self.plan,
            nrhs,
            &x_local_cm,
            &x_sep,
            is_trans,
        )
    }
}

// ============================================================================
// Single-Process Multi-GPU Direct Solver Wrappers (`cuDSS MG` Ergonomic API)
// ============================================================================

/// Run a mutable per-rank closure concurrently across all GPUs in a [`MultiGpuContext`].
fn run_spmd_mut<R, S, T, F>(mg: &MultiGpuContext<R>, solvers: &mut [S], f: F) -> Result<Vec<T>>
where
    R: Runtime,
    S: Send,
    T: Send,
    F: Fn(usize, &ComputeClient<R>, &crate::distributed::comm::InProcessComm, &mut S) -> Result<T>
        + Sync,
{
    let p = mg.num_devices();
    if solvers.len() != p {
        return Err(LibreSparseError::DimensionMismatch {
            context: "MultiGpuContext solver count",
            expected: p,
            actual: solvers.len(),
        });
    }
    if p == 1 {
        return Ok(vec![f(0, &mg.clients()[0], &mg.comms()[0], &mut solvers[0])?]);
    }
    let mut results: Vec<Option<Result<T>>> = (0..p).map(|_| None).collect();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(p);
        for (rank, solver) in solvers.iter_mut().enumerate() {
            let client = &mg.clients()[rank];
            let comm = &mg.comms()[rank];
            let f_ref = &f;
            handles.push(s.spawn(move || f_ref(rank, client, comm, solver)));
        }
        for (rank, h) in handles.into_iter().enumerate() {
            let res = h.join().unwrap_or_else(|_| {
                Err(LibreSparseError::DeviceError(format!(
                    "MultiGpu direct solver worker {rank} panicked"
                )))
            });
            results[rank] = Some(res);
        }
    });
    results.into_iter().map(|r| r.unwrap()).collect()
}

/// Single-process multi-GPU sparse Cholesky solver (`cuDSS MG` style).
pub struct MultiGpuSparseCholesky<R: Runtime, F: Float + CubeElement> {
    solvers: Vec<DistributedSparseCholesky<R, F>>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> MultiGpuSparseCholesky<R, F> {
    pub fn analyze(
        mg: &MultiGpuContext<R>,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        let solvers = mg.run_spmd(|_rank, client, comm| {
            DistributedSparseCholesky::analyze(client, comm, n, row_ptr, col_idx, ordering.clone())
        })?;
        Ok(Self { solvers })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.solvers[0].dim()
    }

    #[inline]
    pub fn num_devices(&self) -> usize {
        self.solvers.len()
    }

    #[inline]
    pub fn separator_size(&self) -> usize {
        self.solvers[0].plan().separator_size()
    }

    pub fn factorize(&mut self, mg: &MultiGpuContext<R>, global_values: &[F]) -> Result<()> {
        run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.factorize(client, comm, global_values)
        })?;
        Ok(())
    }

    pub fn refactorize(&mut self, mg: &MultiGpuContext<R>, global_values: &[F]) -> Result<()> {
        self.factorize(mg, global_values)
    }

    pub fn solve(&mut self, mg: &MultiGpuContext<R>, b_global: &[F]) -> Result<Vec<F>> {
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve(client, comm, b_global)
        })?;
        Ok(outs.swap_remove(0))
    }

    pub fn solve_mat(
        &mut self,
        mg: &MultiGpuContext<R>,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve_mat(client, comm, nrhs, b_global_cm)
        })?;
        Ok(outs.swap_remove(0))
    }
}

/// Single-process multi-GPU symmetric indefinite sparse $L D L^T$ solver with exact global
/// Sylvester [`Inertia`] (`cuDSS MG` style).
pub struct MultiGpuSparseLdlt<R: Runtime, F: Float + CubeElement> {
    solvers: Vec<DistributedSparseLdlt<R, F>>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> MultiGpuSparseLdlt<R, F> {
    pub fn analyze(
        mg: &MultiGpuContext<R>,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        let solvers = mg.run_spmd(|_rank, client, comm| {
            DistributedSparseLdlt::analyze(
                client,
                comm,
                n,
                row_ptr,
                col_idx,
                ordering.clone(),
                config,
            )
        })?;
        Ok(Self { solvers })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.solvers[0].dim()
    }

    #[inline]
    pub fn num_devices(&self) -> usize {
        self.solvers.len()
    }

    #[inline]
    pub fn separator_size(&self) -> usize {
        self.solvers[0].plan().separator_size()
    }

    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.solvers[0].inertia()
    }

    pub fn factorize(&mut self, mg: &MultiGpuContext<R>, global_values: &[F]) -> Result<()> {
        run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.factorize(client, comm, global_values)
        })?;
        Ok(())
    }

    pub fn refactorize(&mut self, mg: &MultiGpuContext<R>, global_values: &[F]) -> Result<()> {
        self.factorize(mg, global_values)
    }

    pub fn solve(&mut self, mg: &MultiGpuContext<R>, b_global: &[F]) -> Result<Vec<F>> {
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve(client, comm, b_global)
        })?;
        Ok(outs.swap_remove(0))
    }

    pub fn solve_mat(
        &mut self,
        mg: &MultiGpuContext<R>,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve_mat(client, comm, nrhs, b_global_cm)
        })?;
        Ok(outs.swap_remove(0))
    }
}

/// Single-process multi-GPU general non-symmetric sparse LU solver (`cuDSS MG` style).
pub struct MultiGpuSparseLu<R: Runtime, F: Float> {
    solvers: Vec<DistributedSparseLu<R, F>>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> MultiGpuSparseLu<R, F> {
    pub fn analyze(
        mg: &MultiGpuContext<R>,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
        config: SparseLuConfig,
    ) -> Result<Self> {
        let solvers = mg.run_spmd(|_rank, client, comm| {
            DistributedSparseLu::analyze(
                client,
                comm,
                n,
                row_ptr,
                col_idx,
                ordering.clone(),
                config.clone(),
            )
        })?;
        Ok(Self { solvers })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.solvers[0].dim()
    }

    #[inline]
    pub fn num_devices(&self) -> usize {
        self.solvers.len()
    }

    #[inline]
    pub fn separator_size(&self) -> usize {
        self.solvers[0].plan().separator_size()
    }

    pub fn factorize(&mut self, mg: &MultiGpuContext<R>, global_values: &[F]) -> Result<()> {
        run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.factorize(client, comm, global_values)
        })?;
        Ok(())
    }

    pub fn refactorize(&mut self, mg: &MultiGpuContext<R>, global_values: &[F]) -> Result<()> {
        self.factorize(mg, global_values)
    }

    pub fn solve(&mut self, mg: &MultiGpuContext<R>, b_global: &[F]) -> Result<Vec<F>> {
        self.solve_op(mg, Transpose::NoTrans, b_global)
    }

    pub fn solve_op(
        &mut self,
        mg: &MultiGpuContext<R>,
        trans: Transpose,
        b_global: &[F],
    ) -> Result<Vec<F>> {
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve_op(client, comm, trans, b_global)
        })?;
        Ok(outs.swap_remove(0))
    }

    pub fn solve_mat(
        &mut self,
        mg: &MultiGpuContext<R>,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        self.solve_mat_op(mg, Transpose::NoTrans, nrhs, b_global_cm)
    }

    pub fn solve_mat_op(
        &mut self,
        mg: &MultiGpuContext<R>,
        trans: Transpose,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve_mat_op(client, comm, trans, nrhs, b_global_cm)
        })?;
        Ok(outs.swap_remove(0))
    }
}
