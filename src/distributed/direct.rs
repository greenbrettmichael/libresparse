//! Distributed and multi-GPU multifrontal sparse direct solvers (`cuDSS MG` style).
//!
//! This module implements exact non-overlapping domain-decomposition (Schur-complement) sparse
//! direct solvers for symmetric positive-definite (Cholesky), symmetric indefinite (`L D Lᵀ`
//! with exact global Sylvester [`Inertia`]), and general non-symmetric (`LU` with transpose
//! solves) linear systems across multiple GPUs or distributed MPI ranks.
//!
//! # Block-Arrow Nested Dissection Formulation
//!
//! [`DomainDecompositionPlan`] recursively partitions the symmetric adjacency graph of an
//! `n × n` sparse matrix via multilevel Nested Dissection vertex separators into `P` mutually
//! independent interior subdomains `Ω_0, …, Ω_{P-1}` (with **strictly zero cross-edges**
//! between any `Ω_p` and `Ω_q`, `p ≠ q`) and a global vertex separator `Γ`:
//!
//! ```text
//!               ┌ A_{0,0}                 B_0     ┐
//!               │          ⋱              ⋮       │
//! P_nd A P_ndᵀ =│            A_{P-1,P-1}  B_{P-1} │
//!               └ C_0      ⋯   C_{P-1}    A_{Γ,Γ} ┘
//! ```
//!
//! (For symmetric systems `C_p = B_pᵀ`; for general non-symmetric systems a global
//! Hopcroft–Karp maximum matching row permutation `Q_r` is applied first so structurally
//! nonzero pivots lie on the diagonal of `Q_r A`.)
//!
//! # Distributed Schur-Complement Factorization and Solve
//!
//! 1. **Symbolic analysis** (`analyze`): computes [`DomainDecompositionPlan`], builds reusable
//!    per-rank gather maps from global CSR indices to local `(A_pp, B_p, C_p, A_{Γ,Γ})`, and
//!    runs local GPU symbolic analysis ([`SparseCholesky`], [`SparseLdlt`], or [`SparseLu`]) on
//!    each rank's interior block `A_pp`.
//! 2. **Numeric factorization** (`factorize` / `refactorize`): each rank / GPU `p` concurrently
//!    factorizes `A_pp`, evaluates its local Schur-complement update
//!    `ΔS_p = -C_p A_pp⁻¹ B_p` on GPU via batched `solve_mat` (or half-cost forward solve
//!    `Z = L_pp⁻¹ P B_p`, `ΔS_p = -Zᵀ Z` for Cholesky) and `gemm`, reduces the global Schur
//!    complement `S_Γ = A_{Γ,Γ} + Σ_p ΔS_p` across `comm`, and factorizes `S_Γ` on GPU using
//!    [`DenseCholesky`], [`DenseLdlt`] (accumulating exact global Sylvester [`Inertia`]), or
//!    [`DenseLu`]. Subsequent numeric updates with the same sparsity pattern reuse the symbolic
//!    plan via `refactorize`.
//! 3. **Triangular solve** (`solve` / `solve_mat`): computes local interior contributions
//!    `y_p = A_pp⁻¹ b_p`, reduces the condensed separator right-hand side
//!    `g_Γ = b_Γ - Σ_p C_p y_p`, solves `S_Γ x_Γ = g_Γ`, substitutes back into each interior
//!    `A_pp x_p = b_p - B_p x_Γ` in parallel, and gathers the global solution vector(s).
//!
//! # Choosing Between `DistributedSparse*` and `MultiGpuSparse*`
//!
//! - Use [`DistributedSparseCholesky`], [`DistributedSparseLdlt`], and [`DistributedSparseLu`]
//!   inside an explicit SPMD loop (one solver instance per rank/GPU communicating over any
//!   [`Communicator`], such as [`crate::distributed::comm::MpiComm`] across nodes or
//!   [`crate::distributed::comm::InProcessComm`] across threads).
//! - Use [`MultiGpuSparseCholesky`], [`MultiGpuSparseLdlt`], and [`MultiGpuSparseLu`] as
//!   ergonomic single-process multi-GPU facades (`cuDSS MG` style) that manage per-GPU solver
//!   instances and scoped worker threads automatically over a [`MultiGpuContext`].
//!
//! # References
//! - A. George, *Nested Dissection of a Regular Finite Element Mesh*, SIAM J. Numer. Anal.,
//!   10(2):345–363, 1973.
//! - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
//!   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
//! - A. Toselli and O. B. Widlund, *Domain Decomposition Methods — Algorithms and Theory*,
//!   Springer, 2005.
//! - P. R. Amestoy, I. S. Duff, J.-Y. L'Excellent, and J. Koster, *A Fully Asynchronous
//!   Multifrontal Solver Using Distributed Dynamic Scheduling*, SIAM J. Matrix Anal. Appl.,
//!   23(1):15–41, 2001.
//! - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
//!   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.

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
    row_ptr: &[i32],
    col_idx: &[i32],
    values: &[F],
    out_cm: &mut [F],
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
        core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), core::mem::size_of_val(buf))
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
        for (dst, src) in global.iter_mut().zip(glb_f64) {
            *dst = f_from_f64(src);
        }
    } else {
        let loc_f32: Vec<f32> = local.iter().map(|v| v.to_f32().unwrap_or(0.0)).collect();
        let mut glb_f32 = vec![0.0f32; local.len()];
        comm.allreduce_sum_f32(&loc_f32, &mut glb_f32)?;
        for (dst, src) in global.iter_mut().zip(glb_f32) {
            *dst = f_from_f64(src as f64);
        }
    }
    Ok(())
}

// ============================================================================
// Exact Multilevel Nested Dissection Domain Decomposition Plan
// ============================================================================

/// Exact `P`-way Nested Dissection domain decomposition plan for an `n × n` sparse graph.
///
/// Commonly used by [`DistributedSparseCholesky`], [`DistributedSparseLdlt`], and
/// [`DistributedSparseLu`] (as well as custom domain-decomposition preconditioners or Schur
/// solvers) to permute a sparse matrix into exact block-arrow form. It partitions the vertex
/// set `{0, …, n - 1}` into `P` disjoint interior subdomains `Ω_0, …, Ω_{P-1}` and a global
/// vertex separator `Γ` while guaranteeing **strictly zero cross-edges** between any two
/// distinct interior subdomains `Ω_p` and `Ω_q` (`p ≠ q`); every inter-subdomain coupling
/// passes exclusively through `Γ`.
///
/// For general non-symmetric systems, the plan also stores a row-matching permutation
/// (`match_row_perm`) so that row `i` of `Q_r A` maps to original row `match_row_perm[i]`.
///
/// # References
/// - A. George, *Nested Dissection of a Regular Finite Element Mesh*, SIAM J. Numer. Anal.,
///   10(2):345–363, 1973.
/// - G. Karypis and V. Kumar, *A Fast and High Quality Multilevel Scheme for Partitioning
///   Irregular Graphs*, SIAM J. Sci. Comput., 20(1):359–392, 1998.
#[derive(Debug, Clone)]
pub struct DomainDecompositionPlan {
    n: usize,
    num_parts: usize,
    /// `domains[p]` holds the original column (and matched row) indices belonging to `Ω_p`.
    domains: Vec<Vec<usize>>,
    /// Global separator vertex indices `Γ`.
    separator: Vec<usize>,
    /// `owner[v] = p` for interior vertex in `Ω_p`, or `num_parts` for separator vertex in `Γ`.
    owner: Vec<usize>,
    /// Local index of `v` within `domains[owner[v]]` or within `separator`.
    local_idx: Vec<usize>,
    /// Row-matching permutation (`row i` of `Q_r A` is original row `match_row_perm[i]`).
    /// For symmetric solvers this is the identity `0..n`.
    match_row_perm: Vec<usize>,
}

impl DomainDecompositionPlan {
    /// Builds an exact `num_parts`-way Nested Dissection domain decomposition from a symmetric
    /// adjacency list.
    ///
    /// Recursively bisects the vertex set using multilevel vertex separators until `num_parts`
    /// subdomains are obtained. At every bisection level, any boundary vertex on side `0` still
    /// adjacent to side `1` is promoted to the separator `Γ`, enforcing the strict
    /// zero-cross-edge invariant between distinct interior subdomains. When `num_parts == 1`,
    /// all vertices are placed in `Ω_0` with an empty separator (`|Γ| = 0`).
    ///
    /// # Parameters
    /// - `adj`: Symmetric adjacency lists for vertices `0..n` (`adj[u]` lists neighbors of `u`).
    /// - `num_parts`: Number of interior subdomains `P` (typically equal to
    ///   [`Communicator::size`]); must be `>= 1`.
    /// - `match_row_perm`: Row-matching permutation of length `n` mapping matched row `i` to
    ///   original row `match_row_perm[i]` (pass `(0..n).collect()` for symmetric matrices).
    ///
    /// # Returns
    /// A [`DomainDecompositionPlan`] encoding the `P` disjoint interior subdomains `Ω_p`, the
    /// global vertex separator `Γ`, and vertex-to-owner lookup tables.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `num_parts == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `match_row_perm.len() != adj.len()`.
    ///
    /// # References
    /// - A. George, *Nested Dissection of a Regular Finite Element Mesh*, SIAM J. Numer. Anal.,
    ///   10(2):345–363, 1973.
    /// - G. Karypis and V. Kumar, *A Fast and High Quality Multilevel Scheme for Partitioning
    ///   Irregular Graphs*, SIAM J. Sci. Comput., 20(1):359–392, 1998.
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

    /// Returns the total matrix dimension `n` (number of graph vertices).
    ///
    /// # Returns
    /// Total number of vertices `n = |Γ| + Σ_p |Ω_p|`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Returns the number of interior subdomains `P` in the decomposition.
    ///
    /// # Returns
    /// Subdomain count `P >= 1`.
    #[inline]
    pub fn num_parts(&self) -> usize {
        self.num_parts
    }

    /// Returns the global vertex separator size `|Γ|`.
    ///
    /// This determines the dimension of the dense global Schur complement `S_Γ` (`|Γ| × |Γ|`)
    /// assembled during factorization.
    ///
    /// # Returns
    /// Number of vertices in the global separator `Γ`.
    #[inline]
    pub fn separator_size(&self) -> usize {
        self.separator.len()
    }

    /// Returns the number of interior vertices `|Ω_p|` owned by subdomain `p`.
    ///
    /// # Parameters
    /// - `p`: Subdomain (rank) index in `0..self.num_parts()`.
    ///
    /// # Returns
    /// Interior subdomain size `|Ω_p|`.
    #[inline]
    pub fn domain_size(&self, p: usize) -> usize {
        self.domains[p].len()
    }

    /// Returns the slice of global vertex indices belonging to interior subdomain `Ω_p`.
    ///
    /// # Parameters
    /// - `p`: Subdomain (rank) index in `0..self.num_parts()`.
    ///
    /// # Returns
    /// Slice of original column (and matched row) indices in `Ω_p`.
    #[inline]
    pub fn domain_nodes(&self, p: usize) -> &[usize] {
        &self.domains[p]
    }

    /// Returns the slice of global vertex indices forming the vertex separator `Γ`.
    ///
    /// # Returns
    /// Slice of original column (and matched row) indices in `Γ`.
    #[inline]
    pub fn separator_nodes(&self) -> &[usize] {
        &self.separator
    }
}

// ============================================================================
// Subdomain Extraction Map (Reusable Across Numeric Refactorizations)
// ============================================================================

/// Precomputed gather maps from global CSR value indices into rank `p`'s local `A_pp`, `B_p`,
/// `C_p`, and (for rank 0) `A_{Γ,Γ}`, enabling zero-reanalysis numeric `refactorize`.
struct LocalSubdomainMap {
    /// Local interior size `n_p`.
    n_p: usize,
    /// Global separator indices actively coupled to `Ω_p` (sorted subset of `0..|Γ|`).
    active_sep: Vec<usize>,
    /// CSR structure of `A_pp` (`n_p × n_p`).
    a_pp_row_ptr: Vec<i32>,
    a_pp_col_idx: Vec<i32>,
    /// Index into global CSR `values` for each nonzero in `A_pp`.
    a_pp_src_idx: Vec<usize>,
    /// Entries of `B_p` (`n_p × s_p`): `(local_row, local_sep_col, global_csr_val_idx)`.
    b_p_entries: Vec<(usize, usize, usize)>,
    /// Entries of `C_p` (`s_p × n_p`): `(local_sep_row, local_col, global_csr_val_idx)`.
    c_p_entries: Vec<(usize, usize, usize)>,
    /// Entries of `A_{Γ,Γ}` (`s × s`, populated only on rank 0): `(sep_r, sep_c, val_idx)`.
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
fn build_csr_from_triples<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    nrows: usize,
    ncols: usize,
    triples: &[(usize, usize, usize)],
) -> Result<(CsrMatrix<F>, Vec<usize>)> {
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

/// Distributed and multi-GPU multifrontal sparse Cholesky solver (`A = L Lᵀ`) for symmetric
/// positive-definite (SPD) linear systems.
///
/// Commonly used in SPMD applications (both multi-node MPI via
/// [`crate::distributed::comm::MpiComm`] and multi-threaded multi-GPU via
/// [`crate::distributed::comm::InProcessComm`]) when solving large SPD sparse systems from
/// elliptic PDEs, structural mechanics, or normal equations where the factorization exceeds a
/// single GPU's memory or compute budget. For single-process multi-GPU applications without a
/// manual SPMD loop, see the [`MultiGpuSparseCholesky`] facade.
///
/// Uses [`DomainDecompositionPlan`] to partition `A` into `P` independent interior SPD blocks
/// `A_pp` and a global vertex separator `Γ`. Each rank keeps its sparse coupling blocks `B_p`
/// and `B_pᵀ` on GPU in CSR format for `O(nnz(B_p))` solves, computes `Z = L_pp⁻¹ P B_p` via a
/// half-cost forward solve and `ΔS_p = -Zᵀ Z` via `gemm`, reduces the symmetric global Schur
/// complement `S_Γ` across `comm`, and factorizes `S_Γ = L_Γ L_Γᵀ` on rank 0 using GPU
/// [`DenseCholesky`].
///
/// # References
/// - A. George, *Nested Dissection of a Regular Finite Element Mesh*, SIAM J. Numer. Anal.,
///   10(2):345–363, 1973.
/// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
pub struct DistributedSparseCholesky<F: Float + CubeElement> {
    plan: DomainDecompositionPlan,
    rank: usize,
    map: LocalSubdomainMap,
    local_csr: Option<CsrMatrix<F>>,
    local_chol: Option<SparseCholesky<F>>,
    /// Sparse coupling matrix `B_p` (`n_p × s_p`) on device for `O(nnz(B_p))` solves and GPU scatter.
    b_p_csr: Option<CsrMatrix<F>>,
    b_p_src_idx: Vec<usize>,
    /// Sparse transpose coupling matrix `B_pᵀ` (`s_p × n_p`) on device for `O(nnz(B_p))` solves.
    b_p_t_csr: Option<CsrMatrix<F>>,
    b_p_t_src_idx: Vec<usize>,
    /// Dense separator Cholesky factor `S_Γ = L_Γ L_Γᵀ` (stored on rank 0).
    sep_chol: Option<DenseCholesky<F>>,
    factorized: bool,
}

impl<F: Float + CubeElement + num_traits::Float> DistributedSparseCholesky<F> {
    /// Performs distributed symbolic analysis for an `n × n` symmetric positive-definite CSR
    /// sparsity pattern.
    ///
    /// Builds the exact `comm.size()`-way [`DomainDecompositionPlan`] from the symmetrized CSR
    /// graph, constructs reusable per-rank gather maps for `A_pp`, `B_p`, `B_pᵀ`, and `A_{Γ,Γ}`,
    /// uploads the sparse coupling structures to GPU, and executes local GPU symbolic Cholesky
    /// analysis ([`SparseCholesky::analyze_csr`]) on each rank's interior block `A_pp` using the
    /// specified fill-reducing `ordering`.
    ///
    /// All ranks in `comm` must pass identical `(n, row_ptr, col_idx)`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `n`: Global matrix dimension `n` (square `n × n`).
    /// - `row_ptr`: Global CSR row pointer array of length `n + 1`.
    /// - `col_idx`: Global CSR column index array of length `nnz`.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]) applied locally to each
    ///   rank's interior block `A_pp`.
    ///
    /// # Returns
    /// An unfactorized [`DistributedSparseCholesky`] handle ready for [`Self::factorize`] and
    /// repeated [`Self::refactorize`] calls on matrices with the same sparsity pattern.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `row_ptr.len() != n + 1` or
    ///   `col_idx.len() != row_ptr[n]`.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if CSR
    ///   construction or domain decomposition fails.
    /// - Propagates any local GPU symbolic Cholesky error.
    ///
    /// # References
    /// - A. George, *Nested Dissection of a Regular Finite Element Mesh*, SIAM J. Numer. Anal.,
    ///   10(2):345–363, 1973.
    /// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006, Chapter 4.
    pub fn analyze(
        client: &Client,
        comm: &dyn Communicator,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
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

    /// Returns the global matrix dimension `n`.
    ///
    /// # Returns
    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.plan.n
    }

    /// Returns the Nested Dissection [`DomainDecompositionPlan`] computed during analysis.
    ///
    /// # Returns
    /// Reference to the solver's [`DomainDecompositionPlan`].
    #[inline]
    pub fn plan(&self) -> &DomainDecompositionPlan {
        &self.plan
    }

    /// Returns `true` if a valid numeric factorization is currently stored and ready for solves.
    ///
    /// # Returns
    /// `true` after a successful [`Self::factorize`] or [`Self::refactorize`], `false` otherwise.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Computes the distributed numeric Cholesky factorization across all ranks.
    ///
    /// Each rank gathers its numeric values for `A_pp`, factorizes `A_pp = Pᵀ L_pp L_ppᵀ P`
    /// locally on GPU, scatters sparse `B_p` into a dense GPU buffer, computes the permuted
    /// forward solve `Z = L_pp⁻¹ P B_p` (twice as fast as a full triangular solve), and forms
    /// its symmetric Schur-complement contribution `ΔS_p = -Zᵀ Z` via GPU `gemm`. Contributions
    /// are summed across `comm` with `A_{Γ,Γ}` (added on rank 0), symmetrized, and factorized on
    /// rank 0 with [`DenseCholesky::factorize_new`]. Failure on any rank is synchronized across
    /// `comm` so all ranks return an error consistently.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `global_values`: Global CSR nonzero values matching the sparsity pattern passed to
    ///   [`Self::analyze`].
    ///
    /// # Returns
    /// `Ok(())` once all interior blocks and the global Schur complement have been factorized.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotPositiveDefinite`] if any local interior block `A_pp` or the
    ///   global Schur complement `S_Γ` fails positive-definiteness during Cholesky factorization.
    /// - Propagates any GPU kernel, memory transfer, or communicator collective errors.
    ///
    /// # References
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996,
    ///   Section 4.1 (Schur Complement Methods).
    /// - G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins
    ///   University Press, 2013, Section 4.2.
    pub fn factorize(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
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
                        let b_dev = DenseMatrix::<F>::zeros(client, self.map.n_p, sp);
                        let (cube_count, cube_dim) = launch_config_1d(self.map.n_p);
                        unsafe {
                            scatter_csr_to_col_major_kernel::launch_unchecked::<F>(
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
                        let mut z_dev = DenseMatrix::<F>::zeros(client, self.map.n_p, sp);
                        let mut delta_s = DenseMatrix::<F>::zeros(client, sp, sp);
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
                        let avg =
                            (global_schur[i + j * s_total] + global_schur[j + i * s_total]) * half;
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

    /// Refactorizes the matrix with new numeric values while reusing the existing Nested
    /// Dissection plan and per-GPU symbolic Cholesky structures.
    ///
    /// Equivalent to calling [`Self::factorize`] with updated CSR nonzero values for the same
    /// sparsity pattern, avoiding symbolic reanalysis overhead across nonlinear Newton iterations
    /// or time steps.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `global_values`: Updated global CSR nonzero values matching the analyzed sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` once the updated numeric factorization succeeds across all ranks.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotPositiveDefinite`] if any interior block `A_pp` or the global
    ///   Schur complement `S_Γ` is not positive definite.
    /// - Propagates any GPU kernel, memory transfer, or communicator collective errors.
    ///
    /// # References
    /// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006, Section 4.9.
    pub fn refactorize(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        self.factorize(client, comm, global_values)
    }

    /// Solves the SPD system `A x = b` for a single right-hand side vector, returning the global
    /// solution vector on every rank.
    ///
    /// Executes the three-stage Schur-complement triangular solve:
    /// 1. Local interior solve `y_p = A_pp⁻¹ b_p` and sparse GPU SpMV contribution
    ///    `Δg_p = -B_pᵀ y_p` on every rank concurrently;
    /// 2. Global `Allreduce(SUM)` of `g_Γ = b_Γ + Σ_p Δg_p`, dense GPU Cholesky solve
    ///    `S_Γ x_Γ = g_Γ` on rank 0, and broadcast of `x_Γ` to all ranks;
    /// 3. Parallel interior back-substitution `A_pp x_p = b_p - B_p x_Γ` via sparse GPU SpMV,
    ///    followed by `Allgatherv` assembly of the full solution `x`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `b_global`: Global right-hand side vector of length `self.dim()`.
    ///
    /// # Returns
    /// The global solution vector `x` of length `self.dim()` (identical on every rank).
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not completed
    ///   successfully.
    /// - [`LibreSparseError::DimensionMismatch`] if `b_global.len() != self.dim()`.
    /// - Propagates any local solve, GPU SpMV, memory transfer, or communicator collective errors.
    ///
    /// # References
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996,
    ///   Section 4.1.
    pub fn solve(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        b_global: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "solve")?;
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
            Some(DeviceVec::<F>::zeros(client, self.map.n_p))
        } else {
            None
        };

        if let (Some(chol), Some(bp), Some(yp)) = (&mut self.local_chol, &b_p_dev, &mut y_p_dev) {
            chol.solve(client, bp, yp)?;
            if sp > 0
                && let Some(bpt_csr) = &self.b_p_t_csr
            {
                let mut dg = DeviceVec::<F>::zeros(client, sp);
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
                let mut x_sep_dev = DeviceVec::<F>::zeros(client, s_total);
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
                let mut rhs = DeviceVec::<F>::zeros(client, self.map.n_p);
                rhs.copy_from(client, bp)?;
                csr_spmv(
                    client,
                    f_from_f64(-1.0),
                    bp_csr,
                    &x_sp_dev,
                    F::one(),
                    &mut rhs,
                )?;
                let mut xp = DeviceVec::<F>::zeros(client, self.map.n_p);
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

    /// Solves the SPD system `A X = B` for `nrhs` column-major right-hand sides simultaneously,
    /// returning the global column-major solution matrix on every rank.
    ///
    /// Batches all `nrhs` right-hand sides through GPU `solve_mat` and sparse GPU `csr_spmm`
    /// (`B_pᵀ Y_p` and `B_p X_Γ`), amortizing kernel launch and collective communication latency
    /// across multiple right-hand sides.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `nrhs`: Number of right-hand side columns (`0` returns an empty `Vec`).
    /// - `b_global_cm`: Column-major global right-hand side buffer of length `self.dim() * nrhs`.
    ///
    /// # Returns
    /// Column-major global solution matrix `X` of length `self.dim() * nrhs` (identical on every
    /// rank).
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not completed
    ///   successfully.
    /// - [`LibreSparseError::DimensionMismatch`] if `b_global_cm.len() != self.dim() * nrhs`.
    /// - Propagates any local batched solve, GPU SpMM, memory transfer, or communicator errors.
    ///
    /// # References
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996,
    ///   Section 4.1.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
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
            Some(DenseMatrix::<F>::zeros(client, np, nrhs))
        } else {
            None
        };

        if let (Some(chol), Some(bp), Some(yp)) = (&mut self.local_chol, &b_p_dev, &mut y_p_dev) {
            chol.solve_mat(client, bp, yp)?;
            if sp > 0
                && let Some(bpt_csr) = &self.b_p_t_csr
            {
                let mut dg = DenseMatrix::<F>::zeros(client, sp, nrhs);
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
                let mut x_sep_dev = DenseMatrix::<F>::zeros(client, s_total, nrhs);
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
                let mut xp = DenseMatrix::<F>::zeros(client, np, nrhs);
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

/// Distributed and multi-GPU symmetric indefinite multifrontal sparse `L D Lᵀ` solver with
/// exact global Sylvester [`Inertia`].
///
/// Commonly used in SPMD applications for large symmetric indefinite linear systems — such as
/// KKT saddle-point systems in interior-point optimization, mixed finite elements (Stokes /
/// elasticity), or shift-and-invert eigenvalue solvers — where positive definiteness does not
/// hold and exact inertia `(n_+, n_-, n_0)` is needed for trust-region regularization or
/// spectrum slicing. For single-process multi-GPU usage without an explicit SPMD loop, see
/// [`MultiGpuSparseLdlt`].
///
/// Partitions the matrix via [`DomainDecompositionPlan`], factorizes each interior subdomain
/// `A_pp` concurrently with GPU [`SparseLdlt`] (Bunch–Kaufman `1×1` / `2×2` pivoting), forms
/// `ΔS_p = -B_pᵀ A_pp⁻¹ B_p` on GPU, reduces the global Schur complement `S_Γ`, and factorizes
/// `S_Γ` with [`DenseLdlt`]. By Sylvester's law of inertia and block-congruence, the exact
/// global inertia equals `inertia(A) = Σ_p inertia(A_pp) + inertia(S_Γ)`.
///
/// # References
/// - J. R. Bunch and L. Kaufman, *Some Stable Methods for Calculating Inertia and Solving
///   Symmetric Linear Systems*, Math. Comp., 31(137):163–179, 1977.
/// - I. S. Duff and J. K. Reid, *The Multifrontal Solution of Indefinite Sparse Symmetric
///   Linear Systems*, ACM Trans. Math. Softw., 9(3):302–325, 1983.
/// - O. Schenk and K. Gärtner, *On Fast Factorization Pivoting Methods for Sparse Symmetric
///   Indefinite Systems*, Electron. Trans. Numer. Anal., 23:158–179, 2006.
pub struct DistributedSparseLdlt<F: Float + CubeElement> {
    plan: DomainDecompositionPlan,
    rank: usize,
    map: LocalSubdomainMap,
    local_csr: Option<CsrMatrix<F>>,
    local_ldlt: Option<SparseLdlt<F>>,
    b_p: Option<DenseMatrix<F>>,
    sep_ldlt: Option<DenseLdlt<F>>,
    inertia: Inertia,
    factorized: bool,
}

impl<F: Float + CubeElement + num_traits::Float> DistributedSparseLdlt<F> {
    /// Performs distributed symbolic analysis for an `n × n` symmetric indefinite CSR sparsity
    /// pattern.
    ///
    /// Builds the exact `comm.size()`-way [`DomainDecompositionPlan`] from the symmetrized CSR
    /// graph, constructs reusable per-rank gather maps, and runs local GPU symbolic `L D Lᵀ`
    /// analysis ([`SparseLdlt::analyze_csr_with_config`]) on each rank's interior block `A_pp`.
    ///
    /// All ranks in `comm` must pass identical `(n, row_ptr, col_idx)`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `n`: Global matrix dimension `n` (square `n × n`).
    /// - `row_ptr`: Global CSR row pointer array of length `n + 1`.
    /// - `col_idx`: Global CSR column index array of length `nnz`.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]) applied locally to each
    ///   rank's interior block `A_pp`.
    /// - `config`: Local `L D Lᵀ` pivoting and regularization configuration ([`LdltConfig`]).
    ///
    /// # Returns
    /// An unfactorized [`DistributedSparseLdlt`] handle ready for [`Self::factorize`] and
    /// repeated [`Self::refactorize`] calls on matrices with the same sparsity pattern.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `row_ptr.len() != n + 1` or
    ///   `col_idx.len() != row_ptr[n]`.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if CSR
    ///   construction, domain decomposition, or `config` validation fails.
    /// - Propagates any local GPU symbolic `L D Lᵀ` error.
    ///
    /// # References
    /// - I. S. Duff and J. K. Reid, *The Multifrontal Solution of Indefinite Sparse Symmetric
    ///   Linear Systems*, ACM Trans. Math. Softw., 9(3):302–325, 1983.
    pub fn analyze(
        client: &Client,
        comm: &dyn Communicator,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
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

    /// Returns the global matrix dimension `n`.
    ///
    /// # Returns
    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.plan.n
    }

    /// Returns the Nested Dissection [`DomainDecompositionPlan`] computed during analysis.
    ///
    /// # Returns
    /// Reference to the solver's [`DomainDecompositionPlan`].
    #[inline]
    pub fn plan(&self) -> &DomainDecompositionPlan {
        &self.plan
    }

    /// Returns `true` if a valid numeric factorization is currently stored and ready for solves.
    ///
    /// # Returns
    /// `true` after a successful [`Self::factorize`] or [`Self::refactorize`], `false` otherwise.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Returns the exact global Sylvester [`Inertia`] (`positive`, `negative`, and `zero`
    /// eigenvalue counts) of the factorized symmetric matrix.
    ///
    /// Computed as `Σ_p inertia(A_pp) + inertia(S_Γ)` via [`Communicator::allreduce_sum_u64`].
    /// Returns [`Inertia::default`] before the first successful factorization.
    ///
    /// # Returns
    /// Global [`Inertia`] `(n_+, n_-, n_0)` of the factorized matrix `A`.
    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    /// Computes the distributed numeric `L D Lᵀ` factorization and exact global Sylvester
    /// [`Inertia`] across all ranks.
    ///
    /// Each rank factorizes its interior block `A_pp` on GPU with [`SparseLdlt`], builds the
    /// dense coupling matrix `B_p` on GPU, solves `A_pp W_p = B_p`, computes
    /// `ΔS_p = -B_pᵀ W_p` via GPU `gemm`, reduces both the interior inertia counts and the
    /// global Schur complement `S_Γ` across `comm`, symmetrizes `S_Γ`, and factorizes `S_Γ` on
    /// GPU via [`DenseLdlt::factorize_new`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `global_values`: Global CSR nonzero values matching the sparsity pattern passed to
    ///   [`Self::analyze`].
    ///
    /// # Returns
    /// `Ok(())` once the distributed `L D Lᵀ` factorization and global [`Inertia`] have been
    /// computed.
    ///
    /// # Errors
    /// - [`LibreSparseError::SingularMatrix`] if any local interior block `A_pp` or the global
    ///   Schur complement `S_Γ` encounters an exact zero pivot (unless regularized by `config`).
    /// - Propagates any GPU kernel, memory transfer, or communicator collective errors.
    ///
    /// # References
    /// - J. R. Bunch and L. Kaufman, *Some Stable Methods for Calculating Inertia and Solving
    ///   Symmetric Linear Systems*, Math. Comp., 31(137):163–179, 1977.
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
    pub fn factorize(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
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
                            let mut w_dev = DenseMatrix::<F>::zeros(client, self.map.n_p, sp);
                            let mut delta_s = DenseMatrix::<F>::zeros(client, sp, sp);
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

    /// Refactorizes the matrix with new numeric values while reusing the existing Nested
    /// Dissection plan and per-GPU symbolic `L D Lᵀ` structures, updating the global [`Inertia`].
    ///
    /// Equivalent to calling [`Self::factorize`] with updated CSR nonzero values for the same
    /// sparsity pattern.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `global_values`: Updated global CSR nonzero values matching the analyzed sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` once the updated numeric `L D Lᵀ` factorization and global [`Inertia`] succeed.
    ///
    /// # Errors
    /// - [`LibreSparseError::SingularMatrix`] if any interior block `A_pp` or the global Schur
    ///   complement `S_Γ` is numerically singular.
    /// - Propagates any GPU kernel, memory transfer, or communicator collective errors.
    ///
    /// # References
    /// - I. S. Duff and J. K. Reid, *The Multifrontal Solution of Indefinite Sparse Symmetric
    ///   Linear Systems*, ACM Trans. Math. Softw., 9(3):302–325, 1983.
    pub fn refactorize(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        self.factorize(client, comm, global_values)
    }

    /// Solves the symmetric indefinite system `A x = b` for a single right-hand side vector,
    /// returning the global solution vector on every rank.
    ///
    /// Executes the three-stage Schur-complement triangular solve:
    /// 1. Local interior solve `y_p = A_pp⁻¹ b_p` and GPU `gemv` contribution `Δg_p = -B_pᵀ y_p`;
    /// 2. Global `Allreduce(SUM)` of `g_Γ = b_Γ + Σ_p Δg_p` and dense GPU `L D Lᵀ` solve
    ///    `S_Γ x_Γ = g_Γ`;
    /// 3. Parallel interior back-substitution `A_pp x_p = b_p - B_p x_Γ` followed by `Allgatherv`
    ///    assembly of the global vector `x`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `b_global`: Global right-hand side vector of length `self.dim()`.
    ///
    /// # Returns
    /// The global solution vector `x` of length `self.dim()` (identical on every rank).
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not completed
    ///   successfully.
    /// - [`LibreSparseError::DimensionMismatch`] if `b_global.len() != self.dim()`.
    /// - Propagates any local solve, GPU BLAS, memory transfer, or communicator collective errors.
    ///
    /// # References
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
    pub fn solve(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        b_global: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "solve")?;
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
            Some(DeviceVec::<F>::zeros(client, self.map.n_p))
        } else {
            None
        };

        if let (Some(ldlt), Some(bp), Some(yp)) = (&mut self.local_ldlt, &b_p_dev, &mut y_p_dev) {
            ldlt.solve(client, bp, yp)?;
            if sp > 0
                && let Some(b_mat) = &self.b_p
            {
                let mut dg = DeviceVec::<F>::zeros(client, sp);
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
            let mut x_sep_dev = DeviceVec::<F>::zeros(client, s_total);
            self.sep_ldlt.as_mut().expect("sep_ldlt factorized").solve(
                client,
                &g_dev,
                &mut x_sep_dev,
            )?;
            x_sep_dev.to_vec(client)?
        } else {
            Vec::new()
        };

        let x_local_host = if let (Some(ldlt), Some(bp)) = (&mut self.local_ldlt, &b_p_dev) {
            if sp > 0 {
                let x_sp_host: Vec<F> = self.map.active_sep.iter().map(|&gi| x_sep[gi]).collect();
                let x_sp_dev = DeviceVec::from_slice(client, &x_sp_host);
                let mut rhs = DeviceVec::<F>::zeros(client, self.map.n_p);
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
                let mut xp = DeviceVec::<F>::zeros(client, self.map.n_p);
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

    /// Solves the symmetric indefinite system `A X = B` for `nrhs` column-major right-hand sides
    /// simultaneously, returning the global column-major solution matrix on every rank.
    ///
    /// Batches all `nrhs` columns through GPU `solve_mat` and dense GPU `gemm` (`B_pᵀ Y_p` and
    /// `B_p X_Γ`), minimizing kernel launch and collective communication overhead.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `nrhs`: Number of right-hand side columns (`0` returns an empty `Vec`).
    /// - `b_global_cm`: Column-major global right-hand side buffer of length `self.dim() * nrhs`.
    ///
    /// # Returns
    /// Column-major global solution matrix `X` of length `self.dim() * nrhs` (identical on every
    /// rank).
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not completed
    ///   successfully.
    /// - [`LibreSparseError::DimensionMismatch`] if `b_global_cm.len() != self.dim() * nrhs`.
    /// - Propagates any local batched solve, GPU `gemm`, memory transfer, or communicator errors.
    ///
    /// # References
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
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
            Some(DenseMatrix::<F>::zeros(client, np, nrhs))
        } else {
            None
        };

        if let (Some(ldlt), Some(bp), Some(yp)) = (&mut self.local_ldlt, &b_p_dev, &mut y_p_dev) {
            ldlt.solve_mat(client, bp, yp)?;
            if sp > 0
                && let Some(b_mat) = &self.b_p
            {
                let mut dg = DenseMatrix::<F>::zeros(client, sp, nrhs);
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
            let mut x_sep_dev = DenseMatrix::<F>::zeros(client, s_total, nrhs);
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
                let mut xp = DenseMatrix::<F>::zeros(client, np, nrhs);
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

/// Distributed and multi-GPU general non-symmetric multifrontal sparse `LU` solver with global
/// Hopcroft–Karp row matching and full `NoTrans` / `Trans` solves.
///
/// Commonly used in SPMD applications for large non-symmetric sparse linear systems — such as
/// convection-diffusion / Navier–Stokes CFD, circuit simulation (SPICE), and coupled
/// multiphysics Jacobians — where matrices lack symmetry or have zero diagonal entries. For
/// single-process multi-GPU usage without an explicit SPMD loop, see [`MultiGpuSparseLu`].
///
/// During analysis, a global Hopcroft–Karp maximum-cardinality bipartite matching computes a
/// row permutation `Q_r` placing structurally nonzero pivots on the diagonal of `Q_r A`. The
/// symmetrized graph of `Q_r A + (Q_r A)ᵀ` is then partitioned via [`DomainDecompositionPlan`]
/// into independent interior subdomains `A_pp` coupled to the global separator `Γ` via distinct
/// off-diagonal blocks `B_p` and `C_p`. Each rank factorizes `A_pp` on GPU with [`SparseLu`],
/// forms `ΔS_p = -C_p A_pp⁻¹ B_p`, reduces `S_Γ` across `comm`, and factorizes `S_Γ` on GPU
/// with [`DenseLu`]. Both `A x = b` and `Aᵀ x = b` (single- and multi-RHS) are supported.
///
/// # References
/// - J. E. Hopcroft and R. M. Karp, *An n^{5/2} Algorithm for Maximum Matchings in Bipartite
///   Graphs*, SIAM J. Comput., 2(4):225–231, 1973.
/// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
pub struct DistributedSparseLu<F: Float> {
    plan: DomainDecompositionPlan,
    rank: usize,
    map: LocalSubdomainMap,
    local_csr: Option<CsrMatrix<F>>,
    local_lu: Option<SparseLu<F>>,
    b_p: Option<DenseMatrix<F>>,
    c_p: Option<DenseMatrix<F>>,
    sep_lu: Option<DenseLu<F>>,
    factorized: bool,
}

impl<F: Float + CubeElement + num_traits::Float> DistributedSparseLu<F> {
    /// Performs distributed symbolic analysis for an `n × n` general non-symmetric CSR sparsity
    /// pattern.
    ///
    /// Computes a global Hopcroft–Karp maximum matching row permutation `Q_r`, builds the
    /// symmetrized adjacency graph of `Q_r A + (Q_r A)ᵀ`, constructs the `comm.size()`-way
    /// [`DomainDecompositionPlan`], builds reusable per-rank gather maps for `A_pp`, `B_p`,
    /// `C_p`, and `A_{Γ,Γ}`, and runs local GPU symbolic `LU` analysis
    /// ([`SparseLu::analyze_csr_with_config`]) on each rank's interior block `A_pp`.
    ///
    /// All ranks in `comm` must pass identical `(n, row_ptr, col_idx)`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `n`: Global matrix dimension `n` (square `n × n`).
    /// - `row_ptr`: Global CSR row pointer array of length `n + 1`.
    /// - `col_idx`: Global CSR column index array of length `nnz`.
    /// - `ordering`: Fill-reducing permutation strategy ([`Ordering`]) applied locally to each
    ///   rank's interior block `A_pp` (overrides `config.ordering`).
    /// - `config`: Local `LU` pivoting threshold and numerical parameters ([`SparseLuConfig`]).
    ///
    /// # Returns
    /// An unfactorized [`DistributedSparseLu`] handle ready for [`Self::factorize`] and
    /// repeated [`Self::refactorize`] calls on matrices with the same sparsity pattern.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `row_ptr.len() != n + 1` or
    ///   `col_idx.len() != row_ptr[n]`.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if CSR
    ///   construction, domain decomposition, or local configuration fails.
    /// - Propagates any local GPU symbolic `LU` error.
    ///
    /// # References
    /// - J. E. Hopcroft and R. M. Karp, *An n^{5/2} Algorithm for Maximum Matchings in Bipartite
    ///   Graphs*, SIAM J. Comput., 2(4):225–231, 1973.
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn analyze(
        client: &Client,
        comm: &dyn Communicator,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
        config: SparseLuConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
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

    /// Returns the global matrix dimension `n`.
    ///
    /// # Returns
    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.plan.n
    }

    /// Returns the Nested Dissection [`DomainDecompositionPlan`] (including the Hopcroft–Karp
    /// row matching permutation) computed during analysis.
    ///
    /// # Returns
    /// Reference to the solver's [`DomainDecompositionPlan`].
    #[inline]
    pub fn plan(&self) -> &DomainDecompositionPlan {
        &self.plan
    }

    /// Returns `true` if a valid numeric factorization is currently stored and ready for solves.
    ///
    /// # Returns
    /// `true` after a successful [`Self::factorize`] or [`Self::refactorize`], `false` otherwise.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Computes the distributed numeric `LU` factorization across all ranks.
    ///
    /// Each rank updates and factorizes its interior block `A_pp` on GPU with [`SparseLu`],
    /// builds dense GPU coupling blocks `B_p` (`n_p × s_p`) and `C_p` (`s_p × n_p`), solves
    /// `A_pp W_p = B_p` via `solve_mat`, evaluates its local non-symmetric Schur update
    /// `ΔS_p = -C_p W_p` via GPU `gemm`, reduces `S_Γ = A_{Γ,Γ} + Σ_p ΔS_p` across `comm`, and
    /// factorizes `S_Γ` on GPU with [`DenseLu::factorize_new`]. Failure on any rank is
    /// synchronized across `comm` so all ranks return an error consistently.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `global_values`: Global CSR nonzero values matching the sparsity pattern passed to
    ///   [`Self::analyze`].
    ///
    /// # Returns
    /// `Ok(())` once all interior blocks and the global Schur complement have been factorized.
    ///
    /// # Errors
    /// - [`LibreSparseError::SingularMatrix`] if any local interior block `A_pp` or the global
    ///   Schur complement `S_Γ` is numerically singular.
    /// - Propagates any GPU kernel, memory transfer, or communicator collective errors.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    /// - G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins
    ///   University Press, 2013, Section 3.4.
    pub fn factorize(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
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
                let res = DenseMatrix::from_col_major(client, self.map.n_p, sp, &b_cm).and_then(
                    |b_dev| {
                        let c_dev = DenseMatrix::from_col_major(client, sp, self.map.n_p, &c_cm)?;
                        let mut w_dev = DenseMatrix::<F>::zeros(client, self.map.n_p, sp);
                        let mut delta_s = DenseMatrix::<F>::zeros(client, sp, sp);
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

    /// Refactorizes the matrix with new numeric values while reusing the existing Hopcroft–Karp
    /// matching, Nested Dissection plan, and per-GPU symbolic `LU` structures.
    ///
    /// Equivalent to calling [`Self::factorize`] with updated CSR nonzero values for the same
    /// sparsity pattern.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `global_values`: Updated global CSR nonzero values matching the analyzed sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` once the updated numeric `LU` factorization succeeds across all ranks.
    ///
    /// # Errors
    /// - [`LibreSparseError::SingularMatrix`] if any interior block `A_pp` or the global Schur
    ///   complement `S_Γ` is numerically singular.
    /// - Propagates any GPU kernel, memory transfer, or communicator collective errors.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn refactorize(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        global_values: &[F],
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        self.factorize(client, comm, global_values)
    }

    /// Solves the non-symmetric system `A x = b` for a single right-hand side vector, returning
    /// the global solution vector on every rank.
    ///
    /// Convenience wrapper around [`Self::solve_op`] with [`Transpose::NoTrans`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `b_global`: Global right-hand side vector of length `self.dim()`.
    ///
    /// # Returns
    /// The global solution vector `x` of length `self.dim()` (identical on every rank).
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not completed
    ///   successfully.
    /// - [`LibreSparseError::DimensionMismatch`] if `b_global.len() != self.dim()`.
    /// - Propagates any local solve, GPU `gemm`, memory transfer, or communicator errors.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn solve(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        b_global: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.solve_op(client, comm, Transpose::NoTrans, b_global)
    }

    /// Solves `op(A) x = b` for a single right-hand side vector, where `op(A)` is `A`
    /// ([`Transpose::NoTrans`]) or `Aᵀ` ([`Transpose::Trans`]).
    ///
    /// Convenience wrapper around [`Self::solve_mat_op`] with `nrhs = 1`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `trans`: Whether to solve with `A` ([`Transpose::NoTrans`]) or `Aᵀ`
    ///   ([`Transpose::Trans`]).
    /// - `b_global`: Global right-hand side vector of length `self.dim()`.
    ///
    /// # Returns
    /// The global solution vector `x` of length `self.dim()` (identical on every rank).
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not completed
    ///   successfully.
    /// - [`LibreSparseError::DimensionMismatch`] if `b_global.len() != self.dim()`.
    /// - Propagates any local solve, GPU `gemm`, memory transfer, or communicator errors.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn solve_op(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        trans: Transpose,
        b_global: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "solve_op")?;
        self.solve_mat_op(client, comm, trans, 1, b_global)
    }

    /// Solves `A X = B` for `nrhs` column-major right-hand sides simultaneously, returning the
    /// global column-major solution matrix on every rank.
    ///
    /// Convenience wrapper around [`Self::solve_mat_op`] with [`Transpose::NoTrans`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `nrhs`: Number of right-hand side columns (`0` returns an empty `Vec`).
    /// - `b_global_cm`: Column-major global right-hand side buffer of length `self.dim() * nrhs`.
    ///
    /// # Returns
    /// Column-major global solution matrix `X` of length `self.dim() * nrhs` (identical on every
    /// rank).
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not completed
    ///   successfully.
    /// - [`LibreSparseError::DimensionMismatch`] if `b_global_cm.len() != self.dim() * nrhs`.
    /// - Propagates any local batched solve, GPU `gemm`, memory transfer, or communicator errors.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.solve_mat_op(client, comm, Transpose::NoTrans, nrhs, b_global_cm)
    }

    /// Solves `op(A) X = B` for `nrhs` column-major right-hand sides simultaneously, where `op(A)`
    /// is `A` ([`Transpose::NoTrans`]) or `Aᵀ` ([`Transpose::Trans`]).
    ///
    /// Applies the Hopcroft–Karp row permutation `Q_r` on the right-hand side (for `NoTrans`) or
    /// its inverse on the output (for `Trans`) and executes the three-stage Schur-complement
    /// batched solve:
    /// 1. Local interior solve `op(A_pp) Y_p = B_p_rhs` and Schur RHS reduction
    ///    `ΔG_p = -C_p Y_p` (for `NoTrans`) or `ΔG_p = -B_pᵀ Y_p` (for `Trans`);
    /// 2. Global `Allreduce(SUM)` of `G_Γ` and dense GPU `LU` solve `op(S_Γ) X_Γ = G_Γ`;
    /// 3. Parallel interior back-substitution with `-B_p X_Γ` (`NoTrans`) or `-C_pᵀ X_Γ`
    ///    (`Trans`), followed by `Allgatherv` assembly of the global solution matrix `X`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client for this rank's GPU.
    /// - `comm`: Communicator shared across all participating ranks.
    /// - `trans`: Whether to solve with `A` ([`Transpose::NoTrans`]) or `Aᵀ`
    ///   ([`Transpose::Trans`]).
    /// - `nrhs`: Number of right-hand side columns (`0` returns an empty `Vec`).
    /// - `b_global_cm`: Column-major global right-hand side buffer of length `self.dim() * nrhs`.
    ///
    /// # Returns
    /// Column-major global solution matrix `X` of length `self.dim() * nrhs` (identical on every
    /// rank).
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not completed
    ///   successfully.
    /// - [`LibreSparseError::DimensionMismatch`] if `b_global_cm.len() != self.dim() * nrhs`.
    /// - Propagates any local batched solve, GPU `gemm`, memory transfer, or communicator errors.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
    pub fn solve_mat_op(
        &mut self,
        client: &Client,
        comm: &dyn Communicator,
        trans: Transpose,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "solve_mat_op")?;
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
            Some(DenseMatrix::<F>::zeros(client, np, nrhs))
        } else {
            None
        };

        if let (Some(lu), Some(bp), Some(yp)) = (&mut self.local_lu, &b_p_dev, &mut y_p_dev) {
            lu.solve_mat_op(client, trans, bp, yp)?;
            if sp > 0 {
                let mut dg = DenseMatrix::<F>::zeros(client, sp, nrhs);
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
            let mut x_sep_dev = DenseMatrix::<F>::zeros(client, s_total, nrhs);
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
                let mut xp = DenseMatrix::<F>::zeros(client, np, nrhs);
                lu.solve_mat_op(client, trans, &rhs, &mut xp)?;
                xp.to_col_major_vec(client)?
            } else {
                y_p_dev.as_ref().unwrap().to_col_major_vec(client)?
            }
        } else {
            Vec::new()
        };

        assemble_global_solution(comm, &self.plan, nrhs, &x_local_cm, &x_sep, is_trans)
    }
}

// ============================================================================
// Single-Process Multi-GPU Direct Solver Wrappers (`cuDSS MG` Ergonomic API)
// ============================================================================

/// Run a mutable per-rank closure concurrently across all GPUs in a [`MultiGpuContext`].
fn run_spmd_mut<S, T, F>(mg: &MultiGpuContext, solvers: &mut [S], f: F) -> Result<Vec<T>>
where
    S: Send,
    T: Send,
    F: Fn(usize, &Client, &crate::distributed::comm::InProcessComm, &mut S) -> Result<T> + Sync,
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
        return Ok(vec![f(
            0,
            &mg.clients()[0],
            &mg.comms()[0],
            &mut solvers[0],
        )?]);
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

/// Ergonomic single-process multi-GPU sparse Cholesky solver (`cuDSS MG` style) for symmetric
/// positive-definite (SPD) linear systems.
///
/// Commonly used on single-node multi-GPU workstations and servers (e.g., 2–8 GPUs connected
/// via NVLink or PCIe) to accelerate large SPD sparse factorizations without writing an explicit
/// SPMD thread loop. Wraps one [`DistributedSparseCholesky`] instance per GPU in a
/// [`MultiGpuContext`] and dispatches `analyze`, `factorize`, `refactorize`, and `solve*`
/// concurrently across scoped host threads communicating over
/// [`crate::distributed::comm::InProcessComm`]. For multi-node MPI execution, use
/// [`DistributedSparseCholesky`] directly.
///
/// # References
/// - A. George, *Nested Dissection of a Regular Finite Element Mesh*, SIAM J. Numer. Anal.,
///   10(2):345–363, 1973.
/// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
pub struct MultiGpuSparseCholesky<F: Float + CubeElement> {
    solvers: Vec<DistributedSparseCholesky<F>>,
}

impl<F: Float + CubeElement + num_traits::Float> MultiGpuSparseCholesky<F> {
    /// Performs multi-GPU symbolic analysis across all devices in `mg`.
    ///
    /// Spawns one worker per GPU via [`MultiGpuContext::run_spmd`] and invokes
    /// [`DistributedSparseCholesky::analyze`] on each device using the same Nested Dissection
    /// decomposition (`num_parts = mg.num_devices()`).
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU execution context owning the device clients and communicators.
    /// - `n`: Global matrix dimension `n` (square `n × n`).
    /// - `row_ptr`: Global CSR row pointer array of length `n + 1`.
    /// - `col_idx`: Global CSR column index array of length `nnz`.
    /// - `ordering`: Fill-reducing [`Ordering`] applied locally to each GPU's interior block.
    ///
    /// # Returns
    /// An unfactorized [`MultiGpuSparseCholesky`] solver ready for [`Self::factorize`] and
    /// [`Self::refactorize`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `row_ptr.len() != n + 1` or
    ///   `col_idx.len() != row_ptr[n]`.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] on invalid CSR
    ///   structure or decomposition configuration.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics.
    /// - Propagates any per-GPU symbolic Cholesky error.
    ///
    /// # References
    /// - A. George, *Nested Dissection of a Regular Finite Element Mesh*, SIAM J. Numer. Anal.,
    ///   10(2):345–363, 1973.
    pub fn analyze(
        mg: &MultiGpuContext,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_mg_float_support::<F>(mg, "analyze")?;
        let solvers = mg.run_spmd(|_rank, client, comm| {
            DistributedSparseCholesky::analyze(client, comm, n, row_ptr, col_idx, ordering.clone())
        })?;
        Ok(Self { solvers })
    }

    /// Returns the global matrix dimension `n`.
    ///
    /// # Returns
    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.solvers[0].dim()
    }

    /// Returns the number of GPUs participating in this multi-GPU solver.
    ///
    /// # Returns
    /// Device count `P` matching the [`MultiGpuContext`] used during [`Self::analyze`].
    #[inline]
    pub fn num_devices(&self) -> usize {
        self.solvers.len()
    }

    /// Returns the global Nested Dissection vertex separator size `|Γ|`.
    ///
    /// # Returns
    /// Separator dimension `|Γ|` (dimension of the dense global Schur complement `S_Γ`).
    #[inline]
    pub fn separator_size(&self) -> usize {
        self.solvers[0].plan().separator_size()
    }

    /// Computes the multi-GPU numeric Cholesky factorization across all devices in `mg`.
    ///
    /// Delegates concurrently to [`DistributedSparseCholesky::factorize`] on every device.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `global_values`: Global CSR nonzero values matching the analyzed sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` once all interior subdomains and the global Schur complement are factorized.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()`.
    /// - [`LibreSparseError::NotPositiveDefinite`] if any interior block or `S_Γ` is not SPD.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
    pub fn factorize(&mut self, mg: &MultiGpuContext, global_values: &[F]) -> Result<()> {
        crate::context::require_mg_float_support::<F>(mg, "factorize")?;
        run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.factorize(client, comm, global_values)
        })?;
        Ok(())
    }

    /// Refactorizes the matrix with new numeric values while reusing the symbolic Nested
    /// Dissection plan across all GPUs.
    ///
    /// Equivalent to [`Self::factorize`] without re-running symbolic analysis.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `global_values`: Updated global CSR nonzero values matching the analyzed sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` once the updated numeric Cholesky factorization succeeds.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()`.
    /// - [`LibreSparseError::NotPositiveDefinite`] if any interior block or `S_Γ` is not SPD.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006, Section 4.9.
    pub fn refactorize(&mut self, mg: &MultiGpuContext, global_values: &[F]) -> Result<()> {
        crate::context::require_mg_float_support::<F>(mg, "refactorize")?;
        self.factorize(mg, global_values)
    }

    /// Solves the SPD system `A x = b` across all GPUs for a single right-hand side vector.
    ///
    /// Delegates concurrently to [`DistributedSparseCholesky::solve`] and returns the assembled
    /// global solution vector from rank 0.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `b_global`: Global right-hand side vector of length `self.dim()`.
    ///
    /// # Returns
    /// The global solution vector `x` of length `self.dim()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()` or
    ///   `b_global.len() != self.dim()`.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
    pub fn solve(&mut self, mg: &MultiGpuContext, b_global: &[F]) -> Result<Vec<F>> {
        crate::context::require_mg_float_support::<F>(mg, "solve")?;
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve(client, comm, b_global)
        })?;
        Ok(outs.swap_remove(0))
    }

    /// Solves the SPD system `A X = B` across all GPUs for `nrhs` column-major right-hand sides.
    ///
    /// Delegates concurrently to [`DistributedSparseCholesky::solve_mat`] and returns the
    /// assembled column-major global solution matrix from rank 0.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `nrhs`: Number of right-hand side columns (`0` returns an empty `Vec`).
    /// - `b_global_cm`: Column-major global right-hand side buffer of length `self.dim() * nrhs`.
    ///
    /// # Returns
    /// Column-major global solution matrix `X` of length `self.dim() * nrhs`.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()` or
    ///   `b_global_cm.len() != self.dim() * nrhs`.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
    pub fn solve_mat(
        &mut self,
        mg: &MultiGpuContext,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_mg_float_support::<F>(mg, "solve_mat")?;
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve_mat(client, comm, nrhs, b_global_cm)
        })?;
        Ok(outs.swap_remove(0))
    }
}

/// Ergonomic single-process multi-GPU symmetric indefinite sparse `L D Lᵀ` solver with exact
/// global Sylvester [`Inertia`] (`cuDSS MG` style).
///
/// Commonly used on single-node multi-GPU workstations and servers for large symmetric
/// indefinite KKT systems, mixed finite elements, and shift-and-invert eigensolvers where both
/// factorization throughput and exact inertia `(n_+, n_-, n_0)` are required without writing an
/// explicit SPMD thread loop. Wraps one [`DistributedSparseLdlt`] per GPU in a
/// [`MultiGpuContext`]. For multi-node MPI execution, use [`DistributedSparseLdlt`] directly.
///
/// # References
/// - J. R. Bunch and L. Kaufman, *Some Stable Methods for Calculating Inertia and Solving
///   Symmetric Linear Systems*, Math. Comp., 31(137):163–179, 1977.
/// - I. S. Duff and J. K. Reid, *The Multifrontal Solution of Indefinite Sparse Symmetric
///   Linear Systems*, ACM Trans. Math. Softw., 9(3):302–325, 1983.
pub struct MultiGpuSparseLdlt<F: Float + CubeElement> {
    solvers: Vec<DistributedSparseLdlt<F>>,
}

impl<F: Float + CubeElement + num_traits::Float> MultiGpuSparseLdlt<F> {
    /// Performs multi-GPU symbolic `L D Lᵀ` analysis across all devices in `mg`.
    ///
    /// Spawns one worker per GPU via [`MultiGpuContext::run_spmd`] and invokes
    /// [`DistributedSparseLdlt::analyze`] on each device.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU execution context owning the device clients and communicators.
    /// - `n`: Global matrix dimension `n` (square `n × n`).
    /// - `row_ptr`: Global CSR row pointer array of length `n + 1`.
    /// - `col_idx`: Global CSR column index array of length `nnz`.
    /// - `ordering`: Fill-reducing [`Ordering`] applied locally to each GPU's interior block.
    /// - `config`: Local `L D Lᵀ` pivoting and regularization configuration ([`LdltConfig`]).
    ///
    /// # Returns
    /// An unfactorized [`MultiGpuSparseLdlt`] solver ready for [`Self::factorize`] and
    /// [`Self::refactorize`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `row_ptr.len() != n + 1` or
    ///   `col_idx.len() != row_ptr[n]`.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] on invalid CSR
    ///   structure, decomposition, or `config`.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics.
    /// - Propagates any per-GPU symbolic `L D Lᵀ` error.
    ///
    /// # References
    /// - I. S. Duff and J. K. Reid, *The Multifrontal Solution of Indefinite Sparse Symmetric
    ///   Linear Systems*, ACM Trans. Math. Softw., 9(3):302–325, 1983.
    pub fn analyze(
        mg: &MultiGpuContext,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        crate::context::require_mg_float_support::<F>(mg, "analyze")?;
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

    /// Returns the global matrix dimension `n`.
    ///
    /// # Returns
    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.solvers[0].dim()
    }

    /// Returns the number of GPUs participating in this multi-GPU solver.
    ///
    /// # Returns
    /// Device count `P` matching the [`MultiGpuContext`] used during [`Self::analyze`].
    #[inline]
    pub fn num_devices(&self) -> usize {
        self.solvers.len()
    }

    /// Returns the global Nested Dissection vertex separator size `|Γ|`.
    ///
    /// # Returns
    /// Separator dimension `|Γ|` (dimension of the dense global Schur complement `S_Γ`).
    #[inline]
    pub fn separator_size(&self) -> usize {
        self.solvers[0].plan().separator_size()
    }

    /// Returns the exact global Sylvester [`Inertia`] (`positive`, `negative`, `zero` eigenvalue
    /// counts) of the factorized symmetric matrix.
    ///
    /// # Returns
    /// Global [`Inertia`] `(n_+, n_-, n_0)` computed during the latest [`Self::factorize`] or
    /// [`Self::refactorize`].
    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.solvers[0].inertia()
    }

    /// Computes the multi-GPU numeric `L D Lᵀ` factorization and exact global [`Inertia`] across
    /// all devices in `mg`.
    ///
    /// Delegates concurrently to [`DistributedSparseLdlt::factorize`] on every device.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `global_values`: Global CSR nonzero values matching the analyzed sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` once all interior subdomains and the global Schur complement are factorized.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()`.
    /// - [`LibreSparseError::SingularMatrix`] if any interior block or `S_Γ` is singular.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - J. R. Bunch and L. Kaufman, *Some Stable Methods for Calculating Inertia and Solving
    ///   Symmetric Linear Systems*, Math. Comp., 31(137):163–179, 1977.
    pub fn factorize(&mut self, mg: &MultiGpuContext, global_values: &[F]) -> Result<()> {
        crate::context::require_mg_float_support::<F>(mg, "factorize")?;
        run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.factorize(client, comm, global_values)
        })?;
        Ok(())
    }

    /// Refactorizes the matrix with new numeric values while reusing the symbolic Nested
    /// Dissection plan across all GPUs, updating the global [`Inertia`].
    ///
    /// Equivalent to [`Self::factorize`] without re-running symbolic analysis.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `global_values`: Updated global CSR nonzero values matching the analyzed sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` once the updated numeric `L D Lᵀ` factorization succeeds.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()`.
    /// - [`LibreSparseError::SingularMatrix`] if any interior block or `S_Γ` is singular.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - I. S. Duff and J. K. Reid, *The Multifrontal Solution of Indefinite Sparse Symmetric
    ///   Linear Systems*, ACM Trans. Math. Softw., 9(3):302–325, 1983.
    pub fn refactorize(&mut self, mg: &MultiGpuContext, global_values: &[F]) -> Result<()> {
        crate::context::require_mg_float_support::<F>(mg, "refactorize")?;
        self.factorize(mg, global_values)
    }

    /// Solves the symmetric indefinite system `A x = b` across all GPUs for a single right-hand
    /// side vector.
    ///
    /// Delegates concurrently to [`DistributedSparseLdlt::solve`] and returns the assembled
    /// global solution vector from rank 0.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `b_global`: Global right-hand side vector of length `self.dim()`.
    ///
    /// # Returns
    /// The global solution vector `x` of length `self.dim()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()` or
    ///   `b_global.len() != self.dim()`.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
    pub fn solve(&mut self, mg: &MultiGpuContext, b_global: &[F]) -> Result<Vec<F>> {
        crate::context::require_mg_float_support::<F>(mg, "solve")?;
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve(client, comm, b_global)
        })?;
        Ok(outs.swap_remove(0))
    }

    /// Solves the symmetric indefinite system `A X = B` across all GPUs for `nrhs` column-major
    /// right-hand sides.
    ///
    /// Delegates concurrently to [`DistributedSparseLdlt::solve_mat`] and returns the assembled
    /// column-major global solution matrix from rank 0.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `nrhs`: Number of right-hand side columns (`0` returns an empty `Vec`).
    /// - `b_global_cm`: Column-major global right-hand side buffer of length `self.dim() * nrhs`.
    ///
    /// # Returns
    /// Column-major global solution matrix `X` of length `self.dim() * nrhs`.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()` or
    ///   `b_global_cm.len() != self.dim() * nrhs`.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - B. F. Smith, P. E. Bjørstad, and W. D. Gropp, *Domain Decomposition: Parallel Multilevel
    ///   Methods for Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
    pub fn solve_mat(
        &mut self,
        mg: &MultiGpuContext,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_mg_float_support::<F>(mg, "solve_mat")?;
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve_mat(client, comm, nrhs, b_global_cm)
        })?;
        Ok(outs.swap_remove(0))
    }
}

/// Ergonomic single-process multi-GPU general non-symmetric sparse `LU` solver (`cuDSS MG`
/// style) with Hopcroft–Karp row matching and full `NoTrans` / `Trans` solves.
///
/// Commonly used on single-node multi-GPU workstations and servers for large non-symmetric
/// sparse linear systems (CFD, circuit simulation, coupled Jacobians) without writing an
/// explicit SPMD thread loop. Wraps one [`DistributedSparseLu`] per GPU in a
/// [`MultiGpuContext`]. For multi-node MPI execution, use [`DistributedSparseLu`] directly.
///
/// # References
/// - J. E. Hopcroft and R. M. Karp, *An n^{5/2} Algorithm for Maximum Matchings in Bipartite
///   Graphs*, SIAM J. Comput., 2(4):225–231, 1973.
/// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
pub struct MultiGpuSparseLu<F: Float> {
    solvers: Vec<DistributedSparseLu<F>>,
}

impl<F: Float + CubeElement + num_traits::Float> MultiGpuSparseLu<F> {
    /// Performs multi-GPU symbolic `LU` analysis (including global Hopcroft–Karp row matching
    /// and Nested Dissection) across all devices in `mg`.
    ///
    /// Spawns one worker per GPU via [`MultiGpuContext::run_spmd`] and invokes
    /// [`DistributedSparseLu::analyze`] on each device.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU execution context owning the device clients and communicators.
    /// - `n`: Global matrix dimension `n` (square `n × n`).
    /// - `row_ptr`: Global CSR row pointer array of length `n + 1`.
    /// - `col_idx`: Global CSR column index array of length `nnz`.
    /// - `ordering`: Fill-reducing [`Ordering`] applied locally to each GPU's interior block
    ///   (overrides `config.ordering`).
    /// - `config`: Local `LU` pivoting and numerical configuration ([`SparseLuConfig`]).
    ///
    /// # Returns
    /// An unfactorized [`MultiGpuSparseLu`] solver ready for [`Self::factorize`] and
    /// [`Self::refactorize`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `row_ptr.len() != n + 1` or
    ///   `col_idx.len() != row_ptr[n]`.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] on invalid CSR
    ///   structure, decomposition, or `config`.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics.
    /// - Propagates any per-GPU symbolic `LU` error.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn analyze(
        mg: &MultiGpuContext,
        n: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        ordering: Ordering,
        config: SparseLuConfig,
    ) -> Result<Self> {
        crate::context::require_mg_float_support::<F>(mg, "analyze")?;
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

    /// Returns the global matrix dimension `n`.
    ///
    /// # Returns
    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.solvers[0].dim()
    }

    /// Returns the number of GPUs participating in this multi-GPU solver.
    ///
    /// # Returns
    /// Device count `P` matching the [`MultiGpuContext`] used during [`Self::analyze`].
    #[inline]
    pub fn num_devices(&self) -> usize {
        self.solvers.len()
    }

    /// Returns the global Nested Dissection vertex separator size `|Γ|`.
    ///
    /// # Returns
    /// Separator dimension `|Γ|` (dimension of the dense global Schur complement `S_Γ`).
    #[inline]
    pub fn separator_size(&self) -> usize {
        self.solvers[0].plan().separator_size()
    }

    /// Computes the multi-GPU numeric `LU` factorization across all devices in `mg`.
    ///
    /// Delegates concurrently to [`DistributedSparseLu::factorize`] on every device.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `global_values`: Global CSR nonzero values matching the analyzed sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` once all interior subdomains and the global Schur complement are factorized.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()`.
    /// - [`LibreSparseError::SingularMatrix`] if any interior block or `S_Γ` is singular.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn factorize(&mut self, mg: &MultiGpuContext, global_values: &[F]) -> Result<()> {
        crate::context::require_mg_float_support::<F>(mg, "factorize")?;
        run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.factorize(client, comm, global_values)
        })?;
        Ok(())
    }

    /// Refactorizes the matrix with new numeric values while reusing the Hopcroft–Karp matching
    /// and symbolic Nested Dissection plan across all GPUs.
    ///
    /// Equivalent to [`Self::factorize`] without re-running symbolic analysis.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `global_values`: Updated global CSR nonzero values matching the analyzed sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` once the updated numeric `LU` factorization succeeds.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()`.
    /// - [`LibreSparseError::SingularMatrix`] if any interior block or `S_Γ` is singular.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn refactorize(&mut self, mg: &MultiGpuContext, global_values: &[F]) -> Result<()> {
        crate::context::require_mg_float_support::<F>(mg, "refactorize")?;
        self.factorize(mg, global_values)
    }

    /// Solves the non-symmetric system `A x = b` across all GPUs for a single right-hand side
    /// vector.
    ///
    /// Convenience wrapper around [`Self::solve_op`] with [`Transpose::NoTrans`].
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `b_global`: Global right-hand side vector of length `self.dim()`.
    ///
    /// # Returns
    /// The global solution vector `x` of length `self.dim()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()` or
    ///   `b_global.len() != self.dim()`.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn solve(&mut self, mg: &MultiGpuContext, b_global: &[F]) -> Result<Vec<F>> {
        crate::context::require_mg_float_support::<F>(mg, "solve")?;
        self.solve_op(mg, Transpose::NoTrans, b_global)
    }

    /// Solves `op(A) x = b` across all GPUs for a single right-hand side vector, where `op(A)`
    /// is `A` ([`Transpose::NoTrans`]) or `Aᵀ` ([`Transpose::Trans`]).
    ///
    /// Delegates concurrently to [`DistributedSparseLu::solve_op`] and returns the assembled
    /// global solution vector from rank 0.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `trans`: Whether to solve with `A` ([`Transpose::NoTrans`]) or `Aᵀ`
    ///   ([`Transpose::Trans`]).
    /// - `b_global`: Global right-hand side vector of length `self.dim()`.
    ///
    /// # Returns
    /// The global solution vector `x` of length `self.dim()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()` or
    ///   `b_global.len() != self.dim()`.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn solve_op(
        &mut self,
        mg: &MultiGpuContext,
        trans: Transpose,
        b_global: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_mg_float_support::<F>(mg, "solve_op")?;
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve_op(client, comm, trans, b_global)
        })?;
        Ok(outs.swap_remove(0))
    }

    /// Solves `A X = B` across all GPUs for `nrhs` column-major right-hand sides.
    ///
    /// Convenience wrapper around [`Self::solve_mat_op`] with [`Transpose::NoTrans`].
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `nrhs`: Number of right-hand side columns (`0` returns an empty `Vec`).
    /// - `b_global_cm`: Column-major global right-hand side buffer of length `self.dim() * nrhs`.
    ///
    /// # Returns
    /// Column-major global solution matrix `X` of length `self.dim() * nrhs`.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()` or
    ///   `b_global_cm.len() != self.dim() * nrhs`.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn solve_mat(
        &mut self,
        mg: &MultiGpuContext,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_mg_float_support::<F>(mg, "solve_mat")?;
        self.solve_mat_op(mg, Transpose::NoTrans, nrhs, b_global_cm)
    }

    /// Solves `op(A) X = B` across all GPUs for `nrhs` column-major right-hand sides, where
    /// `op(A)` is `A` ([`Transpose::NoTrans`]) or `Aᵀ` ([`Transpose::Trans`]).
    ///
    /// Delegates concurrently to [`DistributedSparseLu::solve_mat_op`] and returns the assembled
    /// column-major global solution matrix from rank 0.
    ///
    /// # Parameters
    /// - `mg`: Multi-GPU context with `mg.num_devices() == self.num_devices()`.
    /// - `trans`: Whether to solve with `A` ([`Transpose::NoTrans`]) or `Aᵀ`
    ///   ([`Transpose::Trans`]).
    /// - `nrhs`: Number of right-hand side columns (`0` returns an empty `Vec`).
    /// - `b_global_cm`: Column-major global right-hand side buffer of length `self.dim() * nrhs`.
    ///
    /// # Returns
    /// Column-major global solution matrix `X` of length `self.dim() * nrhs`.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `mg.num_devices() != self.num_devices()` or
    ///   `b_global_cm.len() != self.dim() * nrhs`.
    /// - [`LibreSparseError::DeviceError`] if a worker thread panics or a GPU operation fails.
    ///
    /// # References
    /// - X. S. Li and J. W. Demmel, *SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
    ///   Solver for Unsymmetric Linear Systems*, ACM Trans. Math. Softw., 29(2):110–140, 2003.
    pub fn solve_mat_op(
        &mut self,
        mg: &MultiGpuContext,
        trans: Transpose,
        nrhs: usize,
        b_global_cm: &[F],
    ) -> Result<Vec<F>> {
        crate::context::require_mg_float_support::<F>(mg, "solve_mat_op")?;
        let mut outs = run_spmd_mut(mg, &mut self.solvers, |_rank, client, comm, s| {
            s.solve_mat_op(client, comm, trans, nrhs, b_global_cm)
        })?;
        Ok(outs.swap_remove(0))
    }
}
