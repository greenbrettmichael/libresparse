//! GPU supernodal / multifrontal sparse direct unsymmetric LU solver ([`SparseLu`]).
//!
//! Computes a static-envelope multifrontal supernodal LU factorization
//! `P Q_r D_r A D_c Pᵀ = L̃ Ũ` (with optional diagonal scaling `D_r, D_c`, Hopcroft–Karp or
//! Duff–Koster MC64 maximum bipartite diagonal matching `Q_r`, fill-reducing ordering `P`, and
//! partial pivoting inside every supernode diagonal block) and solves `A x = b`, `Aᵀ x = b`,
//! `A X = B`, or `Aᵀ X = B` entirely on the GPU:
//!
//! - **Analyze-once, factorize-many workflow**: build [`SymbolicLu`] once for a sparsity pattern
//!   and reuse pre-allocated GPU buffers across repeated numeric factorizations (e.g., Newton or
//!   transient implicit time-stepping loops).
//! - **Zero GPU workspace allocations** and **zero host synchronization** during
//!   [`SparseLu::factorize_device_status`] (when `pivot_perturbation == 0.0` and equilibration is
//!   disabled) and single-RHS [`SparseLu::solve`] / [`SparseLu::solve_op`].
//! - **Zero float atomics** anywhere in factorization or solve (conflict-free child-rank
//!   extend-add batches and deterministic CSR forward-solve gather tables).
//! - **Hybrid batched SMEM + Tier-2 BLAS-3 execution**:
//!   - Small supernodes (`ncols ≤ 32`) factor `F_11`, solve `U_12` and `L_21`, and compute small
//!     Schur complements in parallel batched shared-memory kernels.
//!   - Large supernodes (`ncols > 32` or large fronts) dispatch directly to blocked GPU submatrix
//!     LU, triangular solves (cf. [`crate::trsm`]), and matrix multiplication (cf. [`crate::gemm`]),
//!     overlapping independent sibling supernodes via [`crate::low_level::StreamPool`].
//! - Implements [`DirectSolver`] for seamless polymorphic use alongside [`crate::SparseCholesky`],
//!   [`crate::SparseLdlt`], [`crate::DenseCholesky`], and [`crate::DenseLu`].
//!
//! # References
//!
//! - J. R. Gilbert and T. Peierls, *"Sparse Partial Pivoting in Time Proportional to Arithmetic
//!   Operations"*, SIAM J. Sci. Stat. Comput. 9(5):862–874, 1988.
//! - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
//!   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999 (SuperLU).
//! - I. S. Duff and J. Koster, *"On Algorithms for Permuting Large Entries to the Diagonal of a
//!   Sparse Matrix"*, SIAM J. Matrix Anal. Appl. 22(4):973–996, 2001 (HSL MC64).
//! - T. A. Davis, *"Algorithm 832: UMFPACK V4.3—An Unsymmetric-Pattern Multifrontal Method"*,
//!   ACM TOMS 30(2):196–199, 2004.
//! - T. A. Davis and E. Palamadai Natarajan, *"Algorithm 907: KLU, A Direct Sparse Solver for
//!   Circuit Simulation Problems"*, ACM TOMS 37(3):36:1–36:17, 2010.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{inf_norm, plane_reduce_params};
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
use crate::sparse_cholesky::{CachedGraph, default_graph_capture};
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
const LU_MED_SNODE_COLS: usize = 64;
const LU_MED_SMEM_STRIDE: usize = LU_MED_SNODE_COLS + 1;
const LU_MED_SMEM_BYTES_MIN: usize = 36_864;
const LU_BATCHED_SCHUR_MAX_MOFF: usize = 128;
const LU_SCHUR_TILE: usize = 32;
const LU_PANEL_NB: usize = 32;
const LU_ZERO_CHUNK_ELEMS: usize = 4096;
const LU_EXTEND_CHUNK_ELEMS: usize = 4096;
const LU_SOLVE_SMALL_MAX_MOFF: usize = 64;
const LU_SOLVE_MED_MAX_COLS: usize = 256;
const LU_SOLVE_BATCHED_MAX_NRHS: usize = 4;
const LU_SOLVE_GEMV_ROWS: usize = 32;
const LU_SOLVE_GEMV_KSLICES: usize = 8;
const LU_SOLVE_GEMV_STRIDE: usize = 33;
const MAX_GRID_X: usize = 32_768;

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
// Configuration & Symbolic Plan
// ============================================================================

/// Configuration options for [`SparseLu`] symbolic analysis and numeric factorization.
///
/// Controls fill-reducing ordering, supernode amalgamation, bipartite diagonal matching,
/// static pivot perturbation, and row/column equilibration for general nonsymmetric sparse
/// linear systems.
#[derive(Debug, Clone)]
pub struct SparseLuConfig {
    /// Fill-reducing permutation strategy (default: [`Ordering::Amd`]).
    ///
    /// Supports [`Ordering::Amd`], [`Ordering::NestedDissection`], [`Ordering::Colamd`],
    /// [`Ordering::Rcm`], [`Ordering::Natural`], and [`Ordering::Custom`]. When
    /// [`Ordering::Colamd`] is chosen, COLAMD operates directly on the row-matched nonsymmetric
    /// matrix `M = Q_r A` without forming `Mᵀ M`.
    pub ordering: Ordering,
    /// Relaxed supernode amalgamation settings controlling how small elimination-tree nodes are
    /// merged into dense BLAS-3 supernode panels.
    pub supernode_config: SupernodeConfig,
    /// Whether to apply diagonal-first Hopcroft–Karp maximum-cardinality bipartite matching
    /// `Q_r` before symbolic analysis to place structurally nonzero entries on the diagonal
    /// (default: `true`).
    ///
    /// Automatically overridden by Duff–Koster maximum-product weighted matching when
    /// [`Self::equilibration`] is [`EquilibrationMethod::Mc64`] or
    /// [`EquilibrationMethod::Mc64Ruiz`] and analysis is run via
    /// [`SparseLu::analyze_csr_with_config`] or [`SymbolicLu::analyze_mc64`].
    pub use_matching: bool,
    /// Optional SuperLU_DIST / cuDSS-style static pivot perturbation threshold relative to
    /// `max_{i,j} |A_{ij}|` (default: `0.0`).
    ///
    /// - When `0.0`: exact zero pivots are flagged as [`LibreSparseError::SingularMatrix`] and
    ///   [`SparseLu::factorize_device_status`] performs zero host synchronization.
    /// - When `> 0.0` (e.g., `1e-12`): pivots satisfying `|u_kk| < pivot_perturbation · max |A|`
    ///   are shifted to `±pivot_perturbation · max |A|` to prevent breakdown on nearly singular
    ///   or poorly scaled systems (pair with iterative refinement such as
    ///   [`crate::mixed_precision_sparse_lu_refine`] to recover full accuracy).
    pub pivot_perturbation: f64,
    /// Optional static row/column equilibration and weighted MC64 matching strategy (default:
    /// [`EquilibrationMethod::None`]).
    ///
    /// When set to [`EquilibrationMethod::Mc64`] or [`EquilibrationMethod::Mc64Ruiz`],
    /// [`SparseLu::analyze_csr_with_config`] uses Duff–Koster maximum-product weighted bipartite
    /// matching for `Q_r` and automatically scales `A` and right-hand sides / unscales solutions
    /// during [`SparseLu::factorize`] and [`SparseLu::solve`].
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

/// Complete CPU symbolic factorization plan for unsymmetric supernodal multifrontal [`SparseLu`].
///
/// Captures the bipartite diagonal-matching row permutation `Q_r`, the fill-reducing symmetric
/// envelope permutation `P` on `S = (Q_r A) + (Q_r A)ᵀ`, the post-ordered supernodal elimination
/// tree, `L` and `U` panel offsets, conflict-free extend-add schedules, and CSR scatter maps.
///
/// Built once for a nonsymmetric sparsity pattern and uploaded via [`SparseLu::from_symbolic`]
/// (or implicitly through [`SparseLu::analyze`] / [`SparseLu::analyze_csr`]) so that repeated
/// numeric factorizations sharing the same sparsity structure perform zero re-analysis.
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
    /// Runs symbolic LU analysis on a square 0-based nonsymmetric CSR sparsity pattern using
    /// default [`SparseLuConfig`] settings and the requested fill-reducing `ordering`.
    ///
    /// Applies Hopcroft–Karp maximum-cardinality diagonal matching `Q_r`, computes the
    /// fill-reducing ordering `P` on the symmetric envelope `(Q_r A) + (Q_r A)ᵀ` (or COLAMD on
    /// `Q_r A`), constructs the amalgamated supernodal elimination tree, and builds deterministic
    /// scatter maps into the `L` and `U` factor panels.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    /// - J. E. Hopcroft and R. M. Karp, *"An n^(5/2) Algorithm for Maximum Matchings in Bipartite
    ///   Graphs"*, SIAM J. Comput. 2(4):225–231, 1973.
    ///
    /// # Parameters
    ///
    /// - `n`: Matrix dimension (number of rows and columns of the square matrix `A`).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]`.
    /// - `ordering`: Fill-reducing [`Ordering`] strategy.
    ///
    /// # Returns
    ///
    /// A [`SymbolicLu`] plan ready to inspect or upload to a GPU via [`SparseLu::from_symbolic`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `(n, row_ptr, col_ind)` is not a valid 0-based
    ///   square CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is [`Ordering::Custom`] and does not
    ///   contain a valid permutation of `0..n`.
    pub fn analyze(n: usize, row_ptr: &[i32], col_ind: &[i32], ordering: Ordering) -> Result<Self> {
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

    /// Runs symbolic LU analysis on a square 0-based nonsymmetric CSR pattern with full
    /// [`SparseLuConfig`] control.
    ///
    /// When `config.use_matching` is `true`, computes a diagonal-first Hopcroft–Karp
    /// maximum-cardinality bipartite matching `Q_r` before building the symmetric-envelope
    /// supernodal elimination tree; otherwise uses the identity row permutation `Q_r = I`.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    /// - T. A. Davis, *"Algorithm 832: UMFPACK V4.3—An Unsymmetric-Pattern Multifrontal Method"*,
    ///   ACM TOMS 30(2):196–199, 2004.
    ///
    /// # Parameters
    ///
    /// - `n`: Matrix dimension (number of rows and columns).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]`.
    /// - `config`: [`SparseLuConfig`] specifying ordering, supernode amalgamation, and matching.
    ///
    /// # Returns
    ///
    /// A [`SymbolicLu`] plan containing permutations, supernode metadata, and scatter tables.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `(n, row_ptr, col_ind)` is not a valid 0-based
    ///   square CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `config.ordering` is [`Ordering::Custom`] with
    ///   an invalid permutation of `0..n`.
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

    /// Runs symbolic LU analysis using HSL MC64 maximum-product weighted bipartite matching on
    /// host numeric values to determine the row permutation `Q_r`.
    ///
    /// Uses [`crate::mc64_matching`] to find a row permutation maximizing the product of
    /// diagonal magnitudes (putting large entries on the diagonal and simultaneously yielding
    /// dual row/column scaling factors), then builds the static-envelope supernodal plan on
    /// `M = Q_r A`. Particularly effective for strongly unsymmetric, indefinite, or
    /// circuit/saddle-point matrices (such as those targeted by KLU and SuperLU_DIST).
    ///
    /// # References
    ///
    /// - I. S. Duff and J. Koster, *"On Algorithms for Permuting Large Entries to the Diagonal of
    ///   a Sparse Matrix"*, SIAM J. Matrix Anal. Appl. 22(4):973–996, 2001 (HSL MC64).
    /// - T. A. Davis and E. Palamadai Natarajan, *"Algorithm 907: KLU, A Direct Sparse Solver for
    ///   Circuit Simulation Problems"*, ACM TOMS 37(3):36:1–36:17, 2010.
    ///
    /// # Parameters
    ///
    /// - `n`: Matrix dimension (number of rows and columns).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]`.
    /// - `values`: Host numeric nonzero values slice of length `row_ptr[n]` in `f64` precision.
    /// - `config`: [`SparseLuConfig`] controlling fill-reducing ordering and supernode
    ///   amalgamation.
    ///
    /// # Returns
    ///
    /// A tuple `(symbolic, mc64_result)` containing the [`SymbolicLu`] plan and the
    /// [`Mc64Result`] (including the weighted row permutation and dual scaling factors).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `(n, row_ptr, col_ind)` is invalid or `values.len()`
    ///   does not match `row_ptr[n]`.
    /// - [`LibreSparseError::InvalidConfig`] if `config.ordering` is [`Ordering::Custom`] with
    ///   an invalid permutation of `0..n`.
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

    /// Returns the dimension `n` of the analyzed square matrix `A`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic LU plan.
    ///
    /// # Returns
    ///
    /// The matrix order `n` (number of rows and columns).
    #[inline]
    pub fn dim(&self) -> usize {
        self.sym.dim()
    }

    /// Returns the number of structural nonzeros in the analyzed CSR matrix `A`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic LU plan.
    ///
    /// # Returns
    ///
    /// Total nonzero count `nnz(A)` recorded during analysis.
    #[inline]
    pub fn nnz_a(&self) -> usize {
        self.sym.nnz_a()
    }

    /// Returns the total number of stored elements across both supernodal `L` and `U` panels.
    ///
    /// Includes any explicit zero padding introduced by supernode amalgamation and static
    /// symmetric-envelope storage (`L` lower panels plus `U_12` upper panels).
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic LU plan.
    ///
    /// # Returns
    ///
    /// Combined element count `l_total_elems + u_total_elems` allocated on the GPU for numeric
    /// factors.
    #[inline]
    pub fn nnz_lu(&self) -> usize {
        self.sym.l_total_elems + self.u_total_elems
    }

    /// Returns the number of amalgamated supernodes in the elimination tree.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic LU plan.
    ///
    /// # Returns
    ///
    /// Total count of supernodes.
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.sym.num_supernodes()
    }

    /// Returns the largest frontal matrix dimension across the elimination tree.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic LU plan.
    ///
    /// # Returns
    ///
    /// Maximum frontal row/column count `max_s nrows(s)`.
    #[inline]
    pub fn max_front_size(&self) -> usize {
        self.sym.max_front_size()
    }

    /// Returns the combined global row permutation `P Q_r`.
    ///
    /// Ordered row `i` of the permuted matrix corresponds to original row `row_perm[i]` of `A`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic LU plan.
    ///
    /// # Returns
    ///
    /// Slice of length [`Self::dim`] mapping ordered row indices to original row indices.
    #[inline]
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm
    }

    /// Returns the inverse global row permutation `(P Q_r)⁻¹`.
    ///
    /// Original row `r` of `A` maps to ordered row `inv_row_perm[r]`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic LU plan.
    ///
    /// # Returns
    ///
    /// Slice of length [`Self::dim`] mapping original row indices to ordered row indices.
    #[inline]
    pub fn inv_row_perm(&self) -> &[usize] {
        &self.inv_row_perm
    }

    /// Returns the global fill-reducing column permutation `P`.
    ///
    /// Ordered column `j` of the permuted matrix corresponds to original column `col_perm[j]`
    /// of `A`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic LU plan.
    ///
    /// # Returns
    ///
    /// Slice of length [`Self::dim`] mapping ordered column indices to original column indices.
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Returns the inverse global column permutation `P⁻¹`.
    ///
    /// Original column `c` of `A` maps to ordered column `inv_col_perm[c]`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic LU plan.
    ///
    /// # Returns
    ///
    /// Slice of length [`Self::dim`] mapping original column indices to ordered column indices.
    #[inline]
    pub fn inv_col_perm(&self) -> &[usize] {
        &self.inv_col_perm
    }

    /// Returns the number of rows matched onto the structural diagonal by Hopcroft–Karp or
    /// MC64 bipartite matching.
    ///
    /// Equals [`Self::dim`] whenever `A` is structurally nonsingular (or when matching was
    /// disabled via `use_matching = false`). A value strictly less than [`Self::dim`] indicates
    /// structural rank deficiency.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic LU plan.
    ///
    /// # Returns
    ///
    /// Cardinality of the bipartite diagonal matching (`≤ dim()`).
    #[inline]
    pub fn matched_count(&self) -> usize {
        self.matched_count
    }
}

// ============================================================================
// GPU Kernels
// ============================================================================

#[cube(launch_unchecked)]
fn zero_i32_scalar_kernel(buf: &mut [i32]) {
    if ABSOLUTE_POS == 0 {
        buf[0] = 0i32;
    }
}

#[cube(launch_unchecked)]
fn zero_f_buf_kernel<F: Float>(buf: &mut [F], len: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = len as usize;
    while i < limit {
        buf[i] = F::new(0.0_f32);
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn scatter_indexed_kernel<F: Float>(
    src: &[F],
    src_idx: &[u32],
    dst_idx: &[u32],
    dst: &mut [F],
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

/// Conflict-free extend-add of unsymmetric child contribution blocks `C_child` (`m_off_c x m_off_c`)
/// into parent supernode `(L_P, U_P, C_P)`. Every `(child, parent)` pair in the batch has a
/// distinct parent, so zero atomics are needed.
///
/// `snode_meta` stride = 8: `[col_start, ncols, nrows, l_offset, u_offset, cb_offset, row_offset, rel_map_offset]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_extend_add_kernel<F: Float>(
    cb: &mut [F],
    l_values: &mut [F],
    u_values: &mut [F],
    snode_meta: &[u32],
    rel_maps: &[u32],
    tasks: &[u32],
    num_tasks: u32,
) {
    let task_idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if task_idx >= num_tasks as usize {
        terminate!();
    }
    let child = tasks[task_idx * 4] as usize;
    let parent = tasks[task_idx * 4 + 1] as usize;
    let elem_start = tasks[task_idx * 4 + 2] as usize;
    let elem_end = tasks[task_idx * 4 + 3] as usize;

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

    let mut idx = elem_start + UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while idx < elem_end {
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
    l_values: &mut [F],
    u_values: &mut [F],
    pivots: &mut [u32],
    status: &mut [i32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    pivot_eps: InputScalar,
) {
    let pivot_eps = pivot_eps.get::<F>();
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

    let mut s_f11 = Shared::<[F]>::new_slice(comptime!(LU_SMALL_SNODE_COLS * LU_SMALL_SMEM_STRIDE));
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(LU_SMALL_SNODE_COLS));
    let mut s_meta_p = Shared::<[u32]>::new_slice(1usize);
    let mut s_meta_inv = Shared::<[F]>::new_slice(1usize);
    let mut s_failed = Shared::<[u32]>::new_slice(1usize);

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
            let mut best = F::new(-1.0_f32);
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
                if pivot_eps > F::new(0.0_f32) && best < pivot_eps {
                    diag = if diag >= F::new(0.0_f32) {
                        pivot_eps
                    } else {
                        -pivot_eps
                    };
                    s_f11[k * LU_SMALL_SMEM_STRIDE + piv] = diag;
                    s_meta_inv[0] = F::new(1.0_f32) / diag;
                } else if best == F::new(0.0_f32) {
                    s_meta_inv[0] = F::new(0.0_f32);
                    s_failed[0] = 1u32;
                    status[0] = (c0 + k + 1) as i32;
                } else {
                    s_meta_inv[0] = F::new(1.0_f32) / diag;
                }
            } else {
                s_meta_inv[0] = F::new(0.0_f32);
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

        if valid && inv_d != F::new(0.0_f32) && tid > k && tid < k_s {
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
            F::new(1.0_f32) / s_f11[tid * LU_SMALL_SMEM_STRIDE + tid];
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
                    sum -=
                        l_values[l_off + row_idx + j * m_s] * s_f11[c * LU_SMALL_SMEM_STRIDE + j];
                    j += 1;
                }
                l_values[l_off + row_idx + c * m_s] = sum * s_f11[c * LU_SMALL_SMEM_STRIDE + c];
                c += 1;
            }
            r += LU_SMALL_SNODE_COLS;
        }
    }
}

/// Batched medium-supernode LU diagonal factorization (`32 < k_s <= 64`).
/// One 64-thread CTA per supernode factors `F_11` in `64 x 65` padded SMEM with partial pivoting
/// and writes `L_11/U_11` back to `l_values` and local pivot indices to `pivots`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_lu_med_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    pivots: &mut [u32],
    status: &mut [i32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    pivot_eps: InputScalar,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tid = UNIT_POS_X as usize;
    let valid = idx < num_snodes as usize;

    let mut c0 = 0usize;
    let mut k_s = 0usize;
    let mut m_s = 0usize;
    let mut l_off = 0usize;
    if valid {
        let s = snode_ids[idx] as usize;
        c0 = snode_meta[s * 8] as usize;
        k_s = snode_meta[s * 8 + 1] as usize;
        m_s = snode_meta[s * 8 + 2] as usize;
        l_off = snode_meta[s * 8 + 3] as usize;
    }

    let mut s_f11 = Shared::<[F]>::new_slice(comptime!(LU_MED_SNODE_COLS * LU_MED_SMEM_STRIDE));
    let mut s_meta_p = Shared::<[u32]>::new_slice(1usize);
    let mut s_meta_inv = Shared::<[F]>::new_slice(1usize);

    if valid && tid < k_s {
        let mut c = 0usize;
        while c < k_s {
            s_f11[c * LU_MED_SMEM_STRIDE + tid] = l_values[l_off + tid + c * m_s];
            c += 1;
        }
    }
    sync_cube();

    let mut k = 0usize;
    while k < k_s {
        if tid == 0 {
            let mut piv = k;
            let mut best = F::new(-1.0_f32);
            if valid {
                let mut r = k;
                while r < k_s {
                    let v = F::abs(s_f11[k * LU_MED_SMEM_STRIDE + r]);
                    if v > best {
                        best = v;
                        piv = r;
                    }
                    r += 1;
                }
                pivots[c0 + k] = piv as u32;
            }
            s_meta_p[0] = piv as u32;
            if valid {
                let mut diag = s_f11[k * LU_MED_SMEM_STRIDE + piv];
                if pivot_eps > F::new(0.0_f32) && best < pivot_eps {
                    diag = if diag >= F::new(0.0_f32) {
                        pivot_eps
                    } else {
                        -pivot_eps
                    };
                    s_f11[k * LU_MED_SMEM_STRIDE + piv] = diag;
                    s_meta_inv[0] = F::new(1.0_f32) / diag;
                } else if best == F::new(0.0_f32) {
                    s_meta_inv[0] = F::new(0.0_f32);
                    status[0] = (c0 + k + 1) as i32;
                } else {
                    s_meta_inv[0] = F::new(1.0_f32) / diag;
                }
            } else {
                s_meta_inv[0] = F::new(0.0_f32);
            }
        }
        sync_cube();

        let piv = s_meta_p[0] as usize;
        let inv_d = s_meta_inv[0];
        if valid && piv != k && tid < k_s {
            let tmp = s_f11[tid * LU_MED_SMEM_STRIDE + k];
            s_f11[tid * LU_MED_SMEM_STRIDE + k] = s_f11[tid * LU_MED_SMEM_STRIDE + piv];
            s_f11[tid * LU_MED_SMEM_STRIDE + piv] = tmp;
        }
        sync_cube();

        if valid && inv_d != F::new(0.0_f32) && tid > k && tid < k_s {
            let l_ik = s_f11[k * LU_MED_SMEM_STRIDE + tid] * inv_d;
            s_f11[k * LU_MED_SMEM_STRIDE + tid] = l_ik;
            let mut c = k + 1;
            while c < k_s {
                let u_kc = s_f11[c * LU_MED_SMEM_STRIDE + k];
                s_f11[c * LU_MED_SMEM_STRIDE + tid] -= l_ik * u_kc;
                c += 1;
            }
        }
        sync_cube();
        k += 1;
    }

    if valid && tid < k_s {
        let mut c = 0usize;
        while c < k_s {
            l_values[l_off + tid + c * m_s] = s_f11[c * LU_MED_SMEM_STRIDE + tid];
            c += 1;
        }
    }
}

/// Batched tiled `U_12 = L_11^{-1} (P_s F_12)` for medium supernodes (`32 < k_s <= 64`).
/// Each 64-thread CTA caches `L_11` (`64 x 65`) and `pivots` in SMEM and solves 64 columns of `U_12`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_lu_med_u12_kernel<F: Float>(
    l_values: &[F],
    u_values: &mut [F],
    pivots: &[u32],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let valid = tidx < num_tiles as usize;
    let tid = UNIT_POS_X as usize;

    let mut c0 = 0usize;
    let mut k_s = 0usize;
    let mut m_s = 0usize;
    let mut l_off = 0usize;
    let mut u_off = 0usize;
    let mut col0 = 0usize;
    if valid {
        let s = tiles[tidx * 2] as usize;
        col0 = tiles[tidx * 2 + 1] as usize;
        c0 = snode_meta[s * 8] as usize;
        k_s = snode_meta[s * 8 + 1] as usize;
        m_s = snode_meta[s * 8 + 2] as usize;
        l_off = snode_meta[s * 8 + 3] as usize;
        u_off = snode_meta[s * 8 + 4] as usize;
    }
    let m_off = m_s - k_s;

    let mut s_l11 = Shared::<[F]>::new_slice(comptime!(LU_MED_SNODE_COLS * LU_MED_SMEM_STRIDE));
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(LU_MED_SNODE_COLS));

    if valid && tid < k_s {
        s_piv[tid] = pivots[c0 + tid];
        let mut c = 0usize;
        while c < tid {
            s_l11[c * LU_MED_SMEM_STRIDE + tid] = l_values[l_off + tid + c * m_s];
            c += 1;
        }
    }
    sync_cube();

    let col = col0 + tid;
    if valid && col < m_off {
        let base = u_off + col * k_s;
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
        let mut r = 0usize;
        while r < k_s {
            let mut sum = u_values[base + r];
            let mut j = 0usize;
            while j < r {
                sum -= s_l11[j * LU_MED_SMEM_STRIDE + r] * u_values[base + j];
                j += 1;
            }
            u_values[base + r] = sum;
            r += 1;
        }
    }
}

/// Batched tiled `L_21 = F_21 U_11^{-1}` for medium supernodes (`32 < k_s <= 64`).
/// Each 64-thread CTA caches `U_11` (`64 x 65`) with inverted diagonal in SMEM and solves 64
/// coalesced rows of `L_21`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_lu_med_l21_kernel<F: Float>(
    l_values: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let valid = tidx < num_tiles as usize;
    let tid = UNIT_POS_X as usize;

    let mut k_s = 0usize;
    let mut m_s = 0usize;
    let mut l_off = 0usize;
    let mut row0 = 0usize;
    if valid {
        let s = tiles[tidx * 2] as usize;
        row0 = tiles[tidx * 2 + 1] as usize;
        k_s = snode_meta[s * 8 + 1] as usize;
        m_s = snode_meta[s * 8 + 2] as usize;
        l_off = snode_meta[s * 8 + 3] as usize;
    }
    let m_off = m_s - k_s;

    let mut s_u11 = Shared::<[F]>::new_slice(comptime!(LU_MED_SNODE_COLS * LU_MED_SMEM_STRIDE));
    if valid && tid < k_s {
        let mut c = tid;
        while c < k_s {
            let v = l_values[l_off + tid + c * m_s];
            if c == tid {
                s_u11[c * LU_MED_SMEM_STRIDE + tid] = if v != F::new(0.0_f32) {
                    F::new(1.0_f32) / v
                } else {
                    F::new(0.0_f32)
                };
            } else {
                s_u11[c * LU_MED_SMEM_STRIDE + tid] = v;
            }
            c += 1;
        }
    }
    sync_cube();

    let r = row0 + tid;
    if valid && r < m_off {
        let row_idx = k_s + r;
        let mut c = 0usize;
        while c < k_s {
            let mut sum = l_values[l_off + row_idx + c * m_s];
            let mut j = 0usize;
            while j < c {
                sum -= l_values[l_off + row_idx + j * m_s] * s_u11[c * LU_MED_SMEM_STRIDE + j];
                j += 1;
            }
            l_values[l_off + row_idx + c * m_s] = sum * s_u11[c * LU_MED_SMEM_STRIDE + c];
            c += 1;
        }
    }
}

/// Batched tiled `32 x 32` (`2 x 2` per thread in `16 x 16` CTA, K-block `16`) Schur-complement
/// update `C_s -= L_21 * U_12` for small and medium fronts (`m_off <= 256`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_lu_schur_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    cb: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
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
        r0 = (tasks[tidx * 3 + 1] as usize) * LU_SCHUR_TILE;
        c0 = (tasks[tidx * 3 + 2] as usize) * LU_SCHUR_TILE;
        k_s = snode_meta[s * 8 + 1] as usize;
        m_s = snode_meta[s * 8 + 2] as usize;
        l_off = snode_meta[s * 8 + 3] as usize;
        u_off = snode_meta[s * 8 + 4] as usize;
        cb_off = snode_meta[s * 8 + 5] as usize;
    }
    let m_off = m_s - k_s;

    // s_l: 16 x 33 (k in 0..16, row in 0..32); s_u: 32 x 17 (col in 0..32, k in 0..16).
    let mut s_l = Shared::<[F]>::new_slice(comptime!(16usize * 33usize));
    let mut s_u = Shared::<[F]>::new_slice(comptime!(32usize * 17usize));

    let ra = r0 + tx;
    let rb = r0 + tx + 16;
    let ca = c0 + ty;
    let cb_c = c0 + ty + 16;

    let mut acc00 = F::new(0.0_f32);
    let mut acc10 = F::new(0.0_f32);
    let mut acc01 = F::new(0.0_f32);
    let mut acc11 = F::new(0.0_f32);

    let mut kk = 0usize;
    while kk < k_s {
        let k_l = kk + ty;
        s_l[ty * 33 + tx] = if valid && ra < m_off && k_l < k_s {
            l_values[l_off + (k_s + ra) + k_l * m_s]
        } else {
            F::new(0.0_f32)
        };
        s_l[ty * 33 + tx + 16] = if valid && rb < m_off && k_l < k_s {
            l_values[l_off + (k_s + rb) + k_l * m_s]
        } else {
            F::new(0.0_f32)
        };

        let k_u = kk + tx;
        s_u[ty * 17 + tx] = if valid && ca < m_off && k_u < k_s {
            u_values[u_off + k_u + ca * k_s]
        } else {
            F::new(0.0_f32)
        };
        s_u[(ty + 16) * 17 + tx] = if valid && cb_c < m_off && k_u < k_s {
            u_values[u_off + k_u + cb_c * k_s]
        } else {
            F::new(0.0_f32)
        };
        sync_cube();

        let mut step_k = k_s - kk;
        if step_k > 16usize {
            step_k = 16usize;
        }
        let mut p = 0usize;
        while p < step_k {
            let l0 = s_l[p * 33 + tx];
            let l1 = s_l[p * 33 + tx + 16];
            let u0 = s_u[ty * 17 + p];
            let u1 = s_u[(ty + 16) * 17 + p];
            acc00 += l0 * u0;
            acc10 += l1 * u0;
            acc01 += l0 * u1;
            acc11 += l1 * u1;
            p += 1;
        }
        sync_cube();
        kk += 16;
    }

    if valid {
        if ra < m_off && ca < m_off {
            cb[cb_off + ra + ca * m_off] -= acc00;
        }
        if rb < m_off && ca < m_off {
            cb[cb_off + rb + ca * m_off] -= acc10;
        }
        if ra < m_off && cb_c < m_off {
            cb[cb_off + ra + cb_c * m_off] -= acc01;
        }
        if rb < m_off && cb_c < m_off {
            cb[cb_off + rb + cb_c * m_off] -= acc11;
        }
    }
}

/// Factor one rectangular panel `A[j0..k_s, j0..j0+jb]` (`jb <= 32`) inside a large supernode's
/// diagonal block `F_11` (`k_s x k_s`, `ld = m_s`), recording 0-based local pivots in `pivots[c0 + j0..]`
/// (relative to `0..k_s`). Single cooperative CTA of `128` threads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn large_lu_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    pivots: &mut [u32],
    status: &mut [i32],
    l_off_u32: u32,
    m_s_u32: u32,
    c0_u32: u32,
    k_s_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    pivot_eps: InputScalar,
    #[comptime] block_size: usize,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let tid = UNIT_POS_X as usize;
    let l_off = l_off_u32 as usize;
    let m_s = m_s_u32 as usize;
    let c0 = c0_u32 as usize;
    let k_s = k_s_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_val = Shared::<[F]>::new_slice(block_size);
    let mut s_idx = Shared::<[u32]>::new_slice(block_size);
    let mut s_piv = Shared::<[u32]>::new_slice(1usize);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    let mut jj = 0usize;
    while jj < jb {
        let k = j0 + jj;
        // Parallel argmax over rows k..k_s in column k.
        let mut local_best = F::new(-1.0_f32);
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
            let d_raw = l_off + piv + k * m_s;
            let d_idx = if d_raw < l_values.len() {
                d_raw
            } else {
                0usize
            };
            let mut diag = l_values[d_idx];
            if pivot_eps > F::new(0.0_f32) && best < pivot_eps {
                diag = if diag >= F::new(0.0_f32) {
                    pivot_eps
                } else {
                    -pivot_eps
                };
                l_values[d_idx] = diag;
                s_inv[0] = F::new(1.0_f32) / diag;
            } else if best == F::new(0.0_f32) {
                s_inv[0] = F::new(0.0_f32);
                status[0] = (c0 + k + 1) as i32;
            } else {
                s_inv[0] = F::new(1.0_f32) / diag;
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
        if inv_d != F::new(0.0_f32) {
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
        if inv_d != F::new(0.0_f32) && rem_c > 0 && rem_r > 0 {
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
    buf: &mut [F],
    pivots: &[u32],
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
        let p_raw = piv_off + k;
        let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
        let p = pivots[p_idx] as usize;
        if p != k && col_base + k < buf.len() && col_base + p < buf.len() {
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
    b: &[F],
    perm: &[u32],
    y: &mut [F],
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
    y: &[F],
    perm: &[u32],
    x: &mut [F],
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
    l_values: &[F],
    pivots: &[u32],
    y: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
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
    l_values: &[F],
    u_values: &[F],
    y: &[F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    fwd_offsets: &[u32],
    snode_ids: &[u32],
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
        let mut sum = F::new(0.0_f32);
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
    fwd_work: &[F],
    target_rows: &[u32],
    row_ptr: &[u32],
    src_indices: &[u32],
    y: &mut [F],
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
        let mut acc = F::new(0.0_f32);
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
    l_values: &[F],
    u_values: &[F],
    snode_rows: &[u32],
    y: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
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
        let mut sum = F::new(0.0_f32);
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
    l_values: &[F],
    pivots: &[u32],
    y: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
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
            let yi = if y_base + i < y.len() {
                y_base + i
            } else {
                0usize
            };
            let mut sum = y[yi];
            let mut j = i + 1;
            while j < k_s {
                sum -= l_values[l_off + i + j * m_s] * y[y_base + j];
                j += 1;
            }
            let d_raw = l_off + i + i * m_s;
            let d_idx = if d_raw < l_values.len() {
                d_raw
            } else {
                0usize
            };
            y[yi] = sum / l_values[d_idx];
            step += 1;
        }
    } else {
        // Unit lower-transpose backward substitution: L_11^T * y_1 = y_1.
        let mut step = 0usize;
        while step < k_s {
            let i = k_s - 1 - step;
            let yi = if y_base + i < y.len() {
                y_base + i
            } else {
                0usize
            };
            let mut sum = y[yi];
            let mut j = i + 1;
            while j < k_s {
                sum -= l_values[l_off + j + i * m_s] * y[y_base + j];
                j += 1;
            }
            y[yi] = sum;
            step += 1;
        }
        // Apply inverse swaps P_s^T.
        let mut step = 0usize;
        while step < k_s {
            let k = k_s - 1 - step;
            let p_raw = c0 + k;
            let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
            let p = pivots[p_idx] as usize;
            if p != k && y_base + k < y.len() && y_base + p < y.len() {
                let tmp = y[y_base + k];
                y[y_base + k] = y[y_base + p];
                y[y_base + p] = tmp;
            }
            step += 1;
        }
    }
}

/// Fused small-supernode forward solve (`k_s <= 32`, `m_off <= 64`):
/// applies `P_s` + solves `L_11` (or `U_11^T` for `Trans`) in SMEM and computes `fwd_work`
/// (`L_21 * y_1` or `U_12^T * y_1`) in a single 32-thread CTA per `(snode, rhs)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_fwd_small_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    pivots: &[u32],
    y: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    fwd_offsets: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    n_u32: u32,
    max_fwd_len_u32: u32,
    #[comptime] is_trans: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let s = snode_ids[bidx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let u_off = snode_meta[s * 8 + 4] as usize;
    let m_off = m_s - k_s;
    let y_base = c0 + rhs * (n_u32 as usize);
    let w_base = (fwd_offsets[s] as usize) + rhs * (max_fwd_len_u32 as usize);
    let tid = UNIT_POS_X as usize;

    let mut s_y = Shared::<[F]>::new_slice(comptime!(LU_SMALL_SNODE_COLS));
    if tid < k_s {
        s_y[tid] = y[y_base + tid];
    }
    sync_cube();

    if comptime!(!is_trans) {
        if tid == 0 {
            let mut k = 0usize;
            while k < k_s {
                let p_raw = c0 + k;
                let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
                let p = pivots[p_idx] as usize;
                if p != k && k < LU_SMALL_SNODE_COLS && p < LU_SMALL_SNODE_COLS {
                    let tmp = s_y[k];
                    s_y[k] = s_y[p];
                    s_y[p] = tmp;
                }
                k += 1;
            }
        }
        sync_cube();

        let mut j = 0usize;
        while j < k_s {
            let yj = s_y[j];
            if tid > j && tid < k_s {
                s_y[tid] -= l_values[l_off + tid + j * m_s] * yj;
            }
            sync_cube();
            j += 1;
        }
    } else {
        let mut i = 0usize;
        while i < k_s {
            if tid == 0 {
                let d_raw = l_off + i + i * m_s;
                let d_idx = if d_raw < l_values.len() {
                    d_raw
                } else {
                    0usize
                };
                s_y[i] = s_y[i] / l_values[d_idx];
            }
            sync_cube();
            let yi = s_y[i];
            if tid > i && tid < k_s {
                // (U_11^T)[tid, i] = U_11[i, tid]
                s_y[tid] -= l_values[l_off + i + tid * m_s] * yi;
            }
            sync_cube();
            i += 1;
        }
    }

    if tid < k_s {
        y[y_base + tid] = s_y[tid];
    }

    if m_off > 0 {
        let mut r = tid;
        while r < m_off {
            let mut sum = F::new(0.0_f32);
            let mut j = 0usize;
            while j < k_s {
                let a_rj = if comptime!(!is_trans) {
                    l_values[l_off + (k_s + r) + j * m_s]
                } else {
                    u_values[u_off + j + r * k_s]
                };
                sum += a_rj * s_y[j];
                j += 1;
            }
            fwd_work[w_base + r] = sum;
            r += LU_SMALL_SNODE_COLS;
        }
    }
}

/// Fused small-supernode backward solve (`k_s <= 32`, `m_off <= 64`):
/// gathers `y[snode_rows[k_s..]]` into SMEM, subtracts `U_12 * y_off` (or `L_21^T * y_off`),
/// solves `U_11` (or `L_11^T` + `P_s^T`) in a single 32-thread CTA per `(snode, rhs)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_bwd_small_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    pivots: &[u32],
    snode_rows: &[u32],
    y: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    n_u32: u32,
    #[comptime] is_trans: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let s = snode_ids[bidx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let u_off = snode_meta[s * 8 + 4] as usize;
    let row_off = snode_meta[s * 8 + 6] as usize;
    let m_off = m_s - k_s;
    let y_col = rhs * (n_u32 as usize);
    let y_base = c0 + y_col;
    let tid = UNIT_POS_X as usize;

    let mut s_y = Shared::<[F]>::new_slice(comptime!(LU_SMALL_SNODE_COLS));
    let mut s_yoff = Shared::<[F]>::new_slice(comptime!(LU_SOLVE_SMALL_MAX_MOFF));

    if tid < k_s {
        s_y[tid] = y[y_base + tid];
    }
    let mut gr = tid;
    while gr < m_off {
        let g_row = snode_rows[row_off + k_s + gr] as usize;
        s_yoff[gr] = y[y_col + g_row];
        gr += LU_SMALL_SNODE_COLS;
    }
    sync_cube();

    if m_off > 0 && tid < k_s {
        let mut sum = F::new(0.0_f32);
        let mut r = 0usize;
        while r < m_off {
            let a_ir = if comptime!(!is_trans) {
                u_values[u_off + tid + r * k_s]
            } else {
                l_values[l_off + (k_s + r) + tid * m_s]
            };
            sum += a_ir * s_yoff[r];
            r += 1;
        }
        s_y[tid] -= sum;
    }
    sync_cube();

    if comptime!(!is_trans) {
        let mut step = 0usize;
        while step < k_s {
            let col_raw = k_s - 1 - step;
            let col = if step < k_s && col_raw < LU_SMALL_SNODE_COLS {
                col_raw
            } else {
                0usize
            };
            if tid == 0 {
                let d_raw = l_off + col + col * m_s;
                let d_idx = if d_raw < l_values.len() {
                    d_raw
                } else {
                    0usize
                };
                s_y[col] = s_y[col] / l_values[d_idx];
            }
            sync_cube();
            let yc = s_y[col];
            if tid < col {
                s_y[tid] -= l_values[l_off + tid + col * m_s] * yc;
            }
            sync_cube();
            step += 1;
        }
    } else {
        let mut step = 0usize;
        while step < k_s {
            let col_raw = k_s - 1 - step;
            let col = if step < k_s && col_raw < LU_SMALL_SNODE_COLS {
                col_raw
            } else {
                0usize
            };
            let yc = s_y[col];
            if tid < col {
                // (L_11^T)[tid, col] = L_11[col, tid]
                s_y[tid] -= l_values[l_off + col + tid * m_s] * yc;
            }
            sync_cube();
            step += 1;
        }
        if tid == 0 {
            let mut step = 0usize;
            while step < k_s {
                let k_raw = k_s - 1 - step;
                let k = if step < k_s && k_raw < LU_SMALL_SNODE_COLS {
                    k_raw
                } else {
                    0usize
                };
                let p_raw = c0 + k;
                let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
                let p = pivots[p_idx] as usize;
                if p != k && p < LU_SMALL_SNODE_COLS {
                    let tmp = s_y[k];
                    s_y[k] = s_y[p];
                    s_y[p] = tmp;
                }
                step += 1;
            }
        }
        sync_cube();
    }

    if tid < k_s {
        y[y_base + tid] = s_y[tid];
    }
}

/// Batched medium-supernode diagonal triangular solve (`k_s <= 256`, `nrhs <= 4`):
/// One 256-thread CTA per `(snode, rhs)` solves `P_s` + `L_11` / `U_11^T` (forward) or
/// `U_11` / `L_11^T` + `P_s^T` (backward) entirely in SMEM.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_med_trsv_kernel<F: Float>(
    l_values: &[F],
    pivots: &[u32],
    y: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    n_u32: u32,
    #[comptime] is_fwd: bool,
    #[comptime] is_trans: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let s = snode_ids[bidx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let y_base = c0 + rhs * (n_u32 as usize);
    let tid = UNIT_POS_X as usize;

    let mut s_y = Shared::<[F]>::new_slice(comptime!(LU_SOLVE_MED_MAX_COLS));
    if tid < k_s {
        s_y[tid] = y[y_base + tid];
    }
    sync_cube();

    if comptime!(is_fwd) {
        if comptime!(!is_trans) {
            if tid == 0 {
                let mut k = 0usize;
                while k < k_s {
                    let p_raw = c0 + k;
                    let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
                    let p = pivots[p_idx] as usize;
                    if p != k && k < LU_SOLVE_MED_MAX_COLS && p < LU_SOLVE_MED_MAX_COLS {
                        let tmp = s_y[k];
                        s_y[k] = s_y[p];
                        s_y[p] = tmp;
                    }
                    k += 1;
                }
            }
            sync_cube();
            let mut j = 0usize;
            while j < k_s {
                let yj = s_y[j];
                if tid > j && tid < k_s {
                    s_y[tid] -= l_values[l_off + tid + j * m_s] * yj;
                }
                sync_cube();
                j += 1;
            }
        } else {
            let mut i = 0usize;
            while i < k_s {
                if tid == 0 {
                    let d_raw = l_off + i + i * m_s;
                    let d_idx = if d_raw < l_values.len() {
                        d_raw
                    } else {
                        0usize
                    };
                    s_y[i] = s_y[i] / l_values[d_idx];
                }
                sync_cube();
                let yi = s_y[i];
                if tid > i && tid < k_s {
                    s_y[tid] -= l_values[l_off + i + tid * m_s] * yi;
                }
                sync_cube();
                i += 1;
            }
        }
    } else if comptime!(!is_trans) {
        let mut step = 0usize;
        while step < k_s {
            let col_raw = k_s - 1 - step;
            let col = if step < k_s && col_raw < LU_SOLVE_MED_MAX_COLS {
                col_raw
            } else {
                0usize
            };
            if tid == 0 {
                let d_raw = l_off + col + col * m_s;
                let d_idx = if d_raw < l_values.len() {
                    d_raw
                } else {
                    0usize
                };
                s_y[col] = s_y[col] / l_values[d_idx];
            }
            sync_cube();
            let yc = s_y[col];
            if tid < col {
                s_y[tid] -= l_values[l_off + tid + col * m_s] * yc;
            }
            sync_cube();
            step += 1;
        }
    } else {
        let mut step = 0usize;
        while step < k_s {
            let col_raw = k_s - 1 - step;
            let col = if step < k_s && col_raw < LU_SOLVE_MED_MAX_COLS {
                col_raw
            } else {
                0usize
            };
            let yc = s_y[col];
            if tid < col {
                s_y[tid] -= l_values[l_off + col + tid * m_s] * yc;
            }
            sync_cube();
            step += 1;
        }
        if tid == 0 {
            let mut step = 0usize;
            while step < k_s {
                let k_raw = k_s - 1 - step;
                let k = if step < k_s && k_raw < LU_SOLVE_MED_MAX_COLS {
                    k_raw
                } else {
                    0usize
                };
                let p_raw = c0 + k;
                let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
                let p = pivots[p_idx] as usize;
                if p != k && p < LU_SOLVE_MED_MAX_COLS {
                    let tmp = s_y[k];
                    s_y[k] = s_y[p];
                    s_y[p] = tmp;
                }
                step += 1;
            }
        }
        sync_cube();
    }

    if tid < k_s {
        y[y_base + tid] = s_y[tid];
    }
}

/// Level-batched tiled forward off-diagonal GEMV (`NoTrans`: `fwd_work = L_21 * y_1`).
/// `32 x 8 = 256` threads per CTA compute `32` coalesced rows across `8` parallel K-slices.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_fwd_gemv_nt_kernel<F: Float>(
    l_values: &[F],
    y: &[F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    fwd_offsets: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
    ld_work: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_base = rhs * (ld_y as usize);
    let w_base = rhs * (ld_work as usize);

    let s = tiles[bidx * 2] as usize;
    let r0 = tiles[bidx * 2 + 1] as usize;

    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let fwd_off = fwd_offsets[s] as usize;
    let m_off = nrows - ncols;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let row = r0 + tx;
    let valid_row = row < m_off;

    let mut partials =
        Shared::<[F]>::new_slice(comptime!(LU_SOLVE_GEMV_KSLICES * LU_SOLVE_GEMV_STRIDE));
    let mut acc0 = F::new(0.0_f32);
    let mut acc1 = F::new(0.0_f32);

    if valid_row {
        let mut col = ty;
        let mut a_idx = val_off + (ncols + row) + ty * nrows;
        let col_step = LU_SOLVE_GEMV_KSLICES * nrows;
        let col_step2 = 2 * col_step;
        let y_off = y_base + col_start;
        while col + LU_SOLVE_GEMV_KSLICES < ncols {
            acc0 += l_values[a_idx] * y[y_off + col];
            acc1 += l_values[a_idx + col_step] * y[y_off + col + LU_SOLVE_GEMV_KSLICES];
            a_idx += col_step2;
            col += 2 * LU_SOLVE_GEMV_KSLICES;
        }
        while col < ncols {
            acc0 += l_values[a_idx] * y[y_off + col];
            a_idx += col_step;
            col += LU_SOLVE_GEMV_KSLICES;
        }
    }

    partials[ty * LU_SOLVE_GEMV_STRIDE + tx] = acc0 + acc1;
    sync_cube();

    if ty == 0 && valid_row {
        let sum = partials[tx]
            + partials[LU_SOLVE_GEMV_STRIDE + tx]
            + partials[2 * LU_SOLVE_GEMV_STRIDE + tx]
            + partials[3 * LU_SOLVE_GEMV_STRIDE + tx]
            + partials[4 * LU_SOLVE_GEMV_STRIDE + tx]
            + partials[5 * LU_SOLVE_GEMV_STRIDE + tx]
            + partials[6 * LU_SOLVE_GEMV_STRIDE + tx]
            + partials[7 * LU_SOLVE_GEMV_STRIDE + tx];
        fwd_work[w_base + fwd_off + row] = sum;
    }
}

/// Level-batched tiled forward off-diagonal GEMV (`Trans`: `fwd_work = U_12^T * y_1`).
/// `256` threads (`8` warps x `2` rows = `16` rows/CTA) cooperatively tile `256`-element chunks of
/// `y_1` into SMEM and stream `U_12` (`k_s x m_off` col-major) with 100% coalesced reads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_lu_fwd_gemv_t_kernel<F: Float>(
    u_values: &[F],
    y: &[F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    fwd_offsets: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
    ld_work: u32,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_base = rhs * (ld_y as usize);
    let w_base = rhs * (ld_work as usize);

    let s = tiles[bidx * 2] as usize;
    let r0 = tiles[bidx * 2 + 1] as usize;

    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k_s = snode_meta[base + 1] as usize;
    let m_s = snode_meta[base + 2] as usize;
    let u_off = snode_meta[base + 4] as usize;
    let fwd_off = fwd_offsets[s] as usize;
    let m_off = m_s - k_s;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;

    let row0 = r0 + warp * 2;
    let row1 = row0 + 1;
    let row0_base = u_off + row0 * k_s;
    let row1_base = u_off + row1 * k_s;

    let mut s_y = Shared::<[F]>::new_slice(256usize);
    let mut acc0 = F::new(0.0_f32);
    let mut acc1 = F::new(0.0_f32);

    let mut j0 = 0usize;
    while j0 < k_s {
        let gj = j0 + tid;
        if gj < k_s {
            s_y[tid] = y[y_base + col_start + gj];
        }
        sync_cube();

        let rem = k_s - j0;
        let mut chunk = rem;
        if chunk > 256 {
            chunk = 256;
        }
        if row1 < m_off {
            let mut j = lane;
            while j < chunk {
                let yv = s_y[j];
                acc0 += u_values[row0_base + j0 + j] * yv;
                acc1 += u_values[row1_base + j0 + j] * yv;
                j += 32;
            }
        } else if row0 < m_off {
            let mut j = lane;
            while j < chunk {
                acc0 += u_values[row0_base + j0 + j] * s_y[j];
                j += 32;
            }
        }
        sync_cube();
        j0 += 256;
    }

    if comptime!(use_plane) {
        let sum0 = plane_sum(acc0);
        let sum1 = plane_sum(acc1);
        if lane == 0 {
            if row0 < m_off {
                fwd_work[w_base + fwd_off + row0] = sum0;
            }
            if row1 < m_off {
                fwd_work[w_base + fwd_off + row1] = sum1;
            }
        }
    } else {
        let mut s_red = Shared::<[F]>::new_slice(sred_len);
        s_red[tid] = acc0;
        sync_cube();
        let mut stride = 16usize;
        while stride > 0 {
            if lane < stride {
                let other = s_red[tid + stride];
                s_red[tid] += other;
            }
            sync_cube();
            stride /= 2;
        }
        if lane == 0 && row0 < m_off {
            fwd_work[w_base + fwd_off + row0] = s_red[warp * 32];
        }
        sync_cube();
        s_red[tid] = acc1;
        sync_cube();
        let mut stride2 = 16usize;
        while stride2 > 0 {
            if lane < stride2 {
                let other = s_red[tid + stride2];
                s_red[tid] += other;
            }
            sync_cube();
            stride2 /= 2;
        }
        if lane == 0 && row1 < m_off {
            fwd_work[w_base + fwd_off + row1] = s_red[warp * 32];
        }
    }
}

/// Level-batched tiled backward off-diagonal GEMV (`NoTrans`: `y_1 -= U_12 * y[U_s]`).
/// `32 x 8 = 256` threads per CTA compute `32` coalesced rows of `y_1` (`U_12` is `k_s x m_off`
/// col-major, so `i = c0 + tx` is contiguous!) across `8` parallel `r`-slices with warp-broadcast
/// gather of `y[snode_rows[k_s + r]]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_bwd_gemv_nt_kernel<F: Float>(
    u_values: &[F],
    snode_rows: &[u32],
    y: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_base = rhs * (ld_y as usize);

    let s = tiles[bidx * 2] as usize;
    let c0 = tiles[bidx * 2 + 1] as usize;

    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k_s = snode_meta[base + 1] as usize;
    let m_s = snode_meta[base + 2] as usize;
    let u_off = snode_meta[base + 4] as usize;
    let row_off = snode_meta[base + 6] as usize;
    let m_off = m_s - k_s;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let i = c0 + tx;
    let valid_i = i < k_s;

    let mut partials =
        Shared::<[F]>::new_slice(comptime!(LU_SOLVE_GEMV_KSLICES * LU_SOLVE_GEMV_STRIDE));
    let mut acc0 = F::new(0.0_f32);
    let mut acc1 = F::new(0.0_f32);

    if valid_i {
        let mut r = ty;
        let mut u_idx = u_off + i + ty * k_s;
        let r_step = LU_SOLVE_GEMV_KSLICES * k_s;
        let r_step2 = 2 * r_step;
        let rows_base = row_off + k_s;
        while r + LU_SOLVE_GEMV_KSLICES < m_off {
            let sr0 = if rows_base + r < snode_rows.len() {
                rows_base + r
            } else {
                0usize
            };
            let sr1 = if rows_base + r + LU_SOLVE_GEMV_KSLICES < snode_rows.len() {
                rows_base + r + LU_SOLVE_GEMV_KSLICES
            } else {
                0usize
            };
            let g0 = snode_rows[sr0] as usize;
            let g1 = snode_rows[sr1] as usize;
            let y0 = if y_base + g0 < y.len() {
                y_base + g0
            } else {
                0usize
            };
            let y1 = if y_base + g1 < y.len() {
                y_base + g1
            } else {
                0usize
            };
            acc0 += u_values[u_idx] * y[y0];
            acc1 += u_values[u_idx + r_step] * y[y1];
            u_idx += r_step2;
            r += 2 * LU_SOLVE_GEMV_KSLICES;
        }
        while r < m_off {
            let sr0 = if rows_base + r < snode_rows.len() {
                rows_base + r
            } else {
                0usize
            };
            let g0 = snode_rows[sr0] as usize;
            let y0 = if y_base + g0 < y.len() {
                y_base + g0
            } else {
                0usize
            };
            acc0 += u_values[u_idx] * y[y0];
            u_idx += r_step;
            r += LU_SOLVE_GEMV_KSLICES;
        }
    }

    partials[ty * LU_SOLVE_GEMV_STRIDE + tx] = acc0 + acc1;
    sync_cube();

    if ty == 0 && valid_i {
        let sum = partials[tx]
            + partials[LU_SOLVE_GEMV_STRIDE + tx]
            + partials[2 * LU_SOLVE_GEMV_STRIDE + tx]
            + partials[3 * LU_SOLVE_GEMV_STRIDE + tx]
            + partials[4 * LU_SOLVE_GEMV_STRIDE + tx]
            + partials[5 * LU_SOLVE_GEMV_STRIDE + tx]
            + partials[6 * LU_SOLVE_GEMV_STRIDE + tx]
            + partials[7 * LU_SOLVE_GEMV_STRIDE + tx];
        y[y_base + col_start + i] -= sum;
    }
}

/// Level-batched tiled backward off-diagonal GEMV (`Trans`: `y_1 -= L_21^T * y[U_s]`).
/// `256` threads (`8` warps x `2` cols = `16` cols/CTA) cooperatively gather `256`-element tiles
/// of `y[U_s]` into SMEM and stream `L_21` with 100% coalesced reads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_lu_bwd_gemv_t_kernel<F: Float>(
    l_values: &[F],
    snode_rows: &[u32],
    y: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_base = rhs * (ld_y as usize);

    let s = tiles[bidx * 2] as usize;
    let c0 = tiles[bidx * 2 + 1] as usize;

    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let ncols = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let row_off = snode_meta[base + 6] as usize;
    let m_off = nrows - ncols;

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;

    let col0 = c0 + warp * 2;
    let col1 = col0 + 1;
    let col0_base = val_off + ncols + col0 * nrows;
    let col1_base = val_off + ncols + col1 * nrows;

    let mut s_zu = Shared::<[F]>::new_slice(256usize);
    let mut acc0 = F::new(0.0_f32);
    let mut acc1 = F::new(0.0_f32);

    let mut i0 = 0usize;
    while i0 < m_off {
        let gi = i0 + tid;
        if gi < m_off {
            let r = snode_rows[row_off + ncols + gi] as usize;
            s_zu[tid] = y[y_base + r];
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
                let zv = s_zu[r];
                acc0 += l_values[col0_base + i0 + r] * zv;
                acc1 += l_values[col1_base + i0 + r] * zv;
                r += 32;
            }
        } else if col0 < ncols {
            let mut r = lane;
            while r < chunk {
                acc0 += l_values[col0_base + i0 + r] * s_zu[r];
                r += 32;
            }
        }
        sync_cube();
        i0 += 256;
    }

    if comptime!(use_plane) {
        let sum0 = plane_sum(acc0);
        let sum1 = plane_sum(acc1);
        if lane == 0 {
            if col0 < ncols {
                y[y_base + col_start + col0] -= sum0;
            }
            if col1 < ncols {
                y[y_base + col_start + col1] -= sum1;
            }
        }
    } else {
        let mut s_red = Shared::<[F]>::new_slice(sred_len);
        s_red[tid] = acc0;
        sync_cube();
        let mut stride = 16usize;
        while stride > 0 {
            if lane < stride {
                let other = s_red[tid + stride];
                s_red[tid] += other;
            }
            sync_cube();
            stride /= 2;
        }
        if lane == 0 && col0 < ncols {
            y[y_base + col_start + col0] -= s_red[warp * 32];
        }
        sync_cube();
        s_red[tid] = acc1;
        sync_cube();
        let mut stride2 = 16usize;
        while stride2 > 0 {
            if lane < stride2 {
                let other = s_red[tid + stride2];
                s_red[tid] += other;
            }
            sync_cube();
            stride2 /= 2;
        }
        if lane == 0 && col1 < ncols {
            y[y_base + col_start + col1] -= s_red[warp * 32];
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
    med_snodes: Handle,
    num_med_snodes: usize,
    med_u12_tiles: Handle,
    num_med_u12_tiles: usize,
    med_l21_tiles: Handle,
    num_med_l21_tiles: usize,
    large_snodes: Vec<usize>,
    batched_schur_tasks: Handle,
    num_batched_schur_tasks: usize,
    large_schur_snodes: Vec<usize>,
    off_snodes: Handle,
    num_off_snodes: usize,
    // Batched solve schedules (used when nrhs <= LU_SOLVE_BATCHED_MAX_NRHS).
    solve_small_snodes: Handle,
    num_solve_small_snodes: usize,
    solve_med_trsv_snodes: Handle,
    num_solve_med_trsv_snodes: usize,
    solve_huge_trsv_snodes: Vec<usize>,
    solve_fwd_gemv_nt_tiles: Handle,
    num_solve_fwd_gemv_nt_tiles: usize,
    solve_fwd_gemv_t_tiles: Handle,
    num_solve_fwd_gemv_t_tiles: usize,
    solve_bwd_gemv_nt_tiles: Handle,
    num_solve_bwd_gemv_nt_tiles: usize,
    solve_bwd_gemv_t_tiles: Handle,
    num_solve_bwd_gemv_t_tiles: usize,
    // Fallback list of all `ncols > 32` supernodes for `nrhs > LU_SOLVE_BATCHED_MAX_NRHS`.
    solve_non_small_snodes: Vec<usize>,
    fwd_gather: LuFwdGatherDev,
}

/// GPU supernodal / multifrontal sparse direct unsymmetric LU solver.
///
/// Designed for general nonsymmetric square sparse linear systems `A x = b`, `Aᵀ x = b`,
/// `A X = B`, and `Aᵀ X = B` (such as convection–diffusion PDEs, circuit simulation Jacobians,
/// CFD linearizations, and nonsymmetric saddle-point problems).
///
/// Follows the classic **analyze-once, factorize-many, solve-many** workflow:
/// 1. Construct a solver once for a sparsity pattern via [`Self::analyze`],
///    [`Self::analyze_csr`], [`Self::analyze_with_config`], [`Self::analyze_csr_with_config`],
///    or [`Self::from_symbolic`]. This computes bipartite diagonal matching `Q_r`, fill-reducing
///    ordering `P`, the static symmetric-envelope supernode elimination tree, and allocates all
///    GPU factor and workspace buffers.
/// 2. Call [`Self::factorize`] (or non-blocking [`Self::factorize_device_status`]) for each
///    numeric matrix sharing that sparsity pattern to compute `P Q_r D_r A D_c Pᵀ = L̃ Ũ` with
///    intra-supernode partial pivoting and optional equilibration / static pivot perturbation.
/// 3. Solve single or multiple right-hand sides (normal or transposed) via [`Self::solve`],
///    [`Self::solve_op`], [`Self::solve_mat`], or [`Self::solve_mat_op`].
pub struct SparseLu<F: Float> {
    pub(crate) symbolic: SymbolicLu,
    pub(crate) pivot_perturbation: f64,
    equilibration: EquilibrationMethod,
    pub(crate) pattern_id: Option<u64>,
    pub(crate) factorized: bool,

    // Portable lazy CubeCL command-graph caches (declared BEFORE device buffers so Rust's
    // declaration-order field drop guarantees graphs release before their referenced allocations).
    graph_capture: bool,
    factorize_graph: CachedGraph,
    solve_graph: CachedGraph,
    solve_trans_graph: CachedGraph,

    // Optional GPU equilibration state (allocated lazily only when equilibration != None).
    pub(crate) eq_row_scale: Option<DeviceVec<F>>,
    pub(crate) eq_col_scale: Option<DeviceVec<F>>,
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

    streams: StreamPool,
    lowp: Option<LowPrecision>,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> SparseLu<F> {
    /// Performs symbolic LU analysis on a host CSR sparsity pattern and allocates GPU factor
    /// and workspace buffers using default [`SparseLuConfig`] options.
    ///
    /// Applies Hopcroft–Karp maximum-cardinality diagonal matching `Q_r` and the requested
    /// fill-reducing `ordering`, builds the supernodal elimination tree, and uploads all static
    /// lookup tables to the GPU.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to allocate GPU buffers and upload symbolic
    ///   tables.
    /// - `n`: Matrix dimension (number of rows and columns of the square matrix `A`).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]`.
    /// - `ordering`: Fill-reducing [`Ordering`] strategy (typically [`Ordering::Amd`],
    ///   [`Ordering::Colamd`], or [`Ordering::NestedDissection`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`SparseLu`] instance ready for [`Self::factorize`] or
    /// [`Self::factorize_device_status`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `(n, row_ptr, col_ind)` is not a valid 0-based
    ///   square CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is [`Ordering::Custom`] and contains
    ///   an invalid permutation of `0..n`.
    pub fn analyze(
        client: &Client,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        let cfg = SparseLuConfig {
            ordering,
            ..Default::default()
        };
        Self::analyze_with_config(client, n, row_ptr, col_ind, &cfg)
    }

    /// Performs symbolic LU analysis on a device [`CsrMatrix`] and allocates GPU workspaces
    /// using default [`SparseLuConfig`] options.
    ///
    /// Downloads `row_ptr` and `col_ind` once to the host to run symbolic analysis and records
    /// the matrix's `pattern_id` so subsequent [`Self::factorize`] calls verify structural
    /// compatibility in `O(1)`.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Square nonsymmetric sparse matrix in device CSR format.
    /// - `ordering`: Fill-reducing [`Ordering`] strategy.
    ///
    /// # Returns
    ///
    /// An unfactorized [`SparseLu`] instance bound to `a`'s sparsity pattern.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidMatrix`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s CSR index arrays are malformed.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is an invalid [`Ordering::Custom`].
    /// - [`LibreSparseError::DeviceError`] if downloading `a`'s CSR pattern from the GPU fails.
    pub fn analyze_csr(client: &Client, a: &CsrMatrix<F>, ordering: Ordering) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr")?;
        let cfg = SparseLuConfig {
            ordering,
            ..Default::default()
        };
        Self::analyze_csr_with_config(client, a, &cfg)
    }

    /// Performs symbolic LU analysis on a device [`CsrMatrix`] with full [`SparseLuConfig`]
    /// control.
    ///
    /// When `config.equilibration` is [`EquilibrationMethod::Mc64`] or
    /// [`EquilibrationMethod::Mc64Ruiz`], runs Duff–Koster MC64 maximum-product weighted
    /// bipartite matching ([`crate::mc64_matching_csr`]) on `a`'s numeric values to select the
    /// row permutation `Q_r` before fill-reducing ordering, and automatically equilibrates `A`,
    /// scales right-hand sides, and unscales solutions during subsequent [`Self::factorize`] and
    /// [`Self::solve`] calls.
    ///
    /// # References
    ///
    /// - I. S. Duff and J. Koster, *"On Algorithms for Permuting Large Entries to the Diagonal of
    ///   a Sparse Matrix"*, SIAM J. Matrix Anal. Appl. 22(4):973–996, 2001 (HSL MC64).
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Square nonsymmetric sparse matrix in device CSR format.
    /// - `config`: [`SparseLuConfig`] specifying ordering, supernode amalgamation, matching,
    ///   static pivot perturbation, and equilibration method.
    ///
    /// # Returns
    ///
    /// An unfactorized [`SparseLu`] instance bound to `a`'s sparsity pattern and `config`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidMatrix`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s CSR structure is invalid.
    /// - [`LibreSparseError::InvalidConfig`] if `config.ordering` is an invalid
    ///   [`Ordering::Custom`].
    /// - [`LibreSparseError::DeviceError`] if reading `a`'s pattern or values for MC64 fails.
    pub fn analyze_csr_with_config(
        client: &Client,
        a: &CsrMatrix<F>,
        config: &SparseLuConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr_with_config")?;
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

    /// Performs symbolic LU analysis on a host CSR sparsity pattern with full [`SparseLuConfig`]
    /// control and allocates GPU workspaces.
    ///
    /// Note that because numeric values are not passed here, MC64 weighted matching cannot run
    /// during this call; unweighted Hopcroft–Karp matching is used if `config.use_matching` is
    /// `true`, while `config.equilibration` and `config.pivot_perturbation` are still applied
    /// during [`Self::factorize`]. To also use MC64 matching for the row permutation `Q_r`, call
    /// [`Self::analyze_csr_with_config`] or [`SymbolicLu::analyze_mc64`].
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `n`: Matrix dimension (number of rows and columns).
    /// - `row_ptr`: 0-based CSR row pointer slice of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[n]`.
    /// - `config`: [`SparseLuConfig`] controlling ordering, amalgamation, matching, pivot
    ///   perturbation, and equilibration.
    ///
    /// # Returns
    ///
    /// An unfactorized [`SparseLu`] instance ready for numeric factorization.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `(n, row_ptr, col_ind)` is not a valid 0-based
    ///   square CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `config.ordering` is an invalid
    ///   [`Ordering::Custom`].
    pub fn analyze_with_config(
        client: &Client,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        config: &SparseLuConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_with_config")?;
        let symbolic = SymbolicLu::analyze_with_config(n, row_ptr, col_ind, config)?;
        Ok(Self::from_symbolic_with_options(
            client,
            symbolic,
            config.pivot_perturbation,
            config.equilibration,
        ))
    }

    /// Uploads a precomputed [`SymbolicLu`] plan to the GPU and allocates numeric factor and
    /// workspace buffers.
    ///
    /// Uses `pivot_perturbation = 0.0` and [`EquilibrationMethod::None`]. Useful when a single
    /// CPU [`SymbolicLu`] analysis is shared across multiple solver instances (for example, `f32`
    /// and `f64` solvers in mixed-precision refinement or multiple independent devices).
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `symbolic`: Precomputed [`SymbolicLu`] plan to take ownership of and upload.
    ///
    /// # Returns
    ///
    /// An unfactorized [`SparseLu`] instance with pre-allocated GPU factor and scratch buffers.
    pub fn from_symbolic(client: &Client, symbolic: SymbolicLu) -> Self {
        Self::from_symbolic_with_options(client, symbolic, 0.0, EquilibrationMethod::None)
    }

    fn from_symbolic_with_options(
        client: &Client,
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

        let use_med = size_of::<F>() <= 4
            || client.properties().hardware.max_shared_memory_size >= LU_MED_SMEM_BYTES_MIN;

        let mut levels = Vec::with_capacity(sym.level_snodes.len());
        for lvl in 0..sym.level_snodes.len() {
            let lvl_snodes = &sym.level_snodes[lvl];

            // Build chunked zero list for contribution blocks at this level.
            let mut zero_chunks_host = Vec::<u32>::new();
            let mut small_snodes_host = Vec::<u32>::new();
            let mut med_snodes_host = Vec::<u32>::new();
            let mut med_u12_tiles_host = Vec::<u32>::new();
            let mut med_l21_tiles_host = Vec::<u32>::new();
            let mut large_snodes = Vec::<usize>::new();
            let mut schur_tasks_host = Vec::<u32>::new();
            let mut large_schur_snodes = Vec::<usize>::new();
            let mut off_snodes_host = Vec::<u32>::new();

            let mut solve_small_host = Vec::<u32>::new();
            let mut solve_med_trsv_host = Vec::<u32>::new();
            let mut solve_huge_trsv = Vec::<usize>::new();
            let mut solve_fwd_gemv_nt_host = Vec::<u32>::new();
            let mut solve_fwd_gemv_t_host = Vec::<u32>::new();
            let mut solve_bwd_gemv_nt_host = Vec::<u32>::new();
            let mut solve_bwd_gemv_t_host = Vec::<u32>::new();
            let mut solve_non_small_snodes = Vec::<usize>::new();

            for &s in lvl_snodes {
                let m = &sym.snodes[s];
                let k_s = m.ncols;
                let m_off = m.nrows - k_s;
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
                if k_s <= LU_SMALL_SNODE_COLS {
                    small_snodes_host.push(s as u32);
                    if m_off > 0 {
                        if m_off <= LU_BATCHED_SCHUR_MAX_MOFF {
                            let tiles = m_off.div_ceil(LU_SCHUR_TILE);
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
                    solve_non_small_snodes.push(s);
                    if use_med && k_s <= LU_MED_SNODE_COLS {
                        med_snodes_host.push(s as u32);
                        if m_off > 0 {
                            let mut off = 0usize;
                            while off < m_off {
                                med_u12_tiles_host.push(s as u32);
                                med_u12_tiles_host.push(off as u32);
                                med_l21_tiles_host.push(s as u32);
                                med_l21_tiles_host.push(off as u32);
                                off += LU_MED_SNODE_COLS;
                            }
                            if m_off <= LU_BATCHED_SCHUR_MAX_MOFF {
                                let tiles = m_off.div_ceil(LU_SCHUR_TILE);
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

                // Solve classification for `nrhs <= LU_SOLVE_BATCHED_MAX_NRHS`.
                if k_s <= LU_SMALL_SNODE_COLS && m_off <= LU_SOLVE_SMALL_MAX_MOFF {
                    solve_small_host.push(s as u32);
                } else {
                    if k_s <= LU_SOLVE_MED_MAX_COLS {
                        solve_med_trsv_host.push(s as u32);
                    } else {
                        solve_huge_trsv.push(s);
                    }
                    if m_off > 0 {
                        let mut r0 = 0usize;
                        while r0 < m_off {
                            solve_fwd_gemv_nt_host.push(s as u32);
                            solve_fwd_gemv_nt_host.push(r0 as u32);
                            r0 += LU_SOLVE_GEMV_ROWS;
                        }
                        let mut r0t = 0usize;
                        while r0t < m_off {
                            solve_fwd_gemv_t_host.push(s as u32);
                            solve_fwd_gemv_t_host.push(r0t as u32);
                            r0t += 16;
                        }
                        let mut c0 = 0usize;
                        while c0 < k_s {
                            solve_bwd_gemv_nt_host.push(s as u32);
                            solve_bwd_gemv_nt_host.push(c0 as u32);
                            c0 += LU_SOLVE_GEMV_ROWS;
                        }
                        let mut c0t = 0usize;
                        while c0t < k_s {
                            solve_bwd_gemv_t_host.push(s as u32);
                            solve_bwd_gemv_t_host.push(c0t as u32);
                            c0t += 16;
                        }
                    }
                }
            }

            let mut extend_batches = Vec::with_capacity(sym.level_extend_batches[lvl].len());
            for batch in &sym.level_extend_batches[lvl] {
                let mut tasks_host = Vec::with_capacity(batch.children.len() * 4);
                for (&c, &p) in batch.children.iter().zip(batch.parents.iter()) {
                    let cm = &sym.snodes[c as usize];
                    let m_off_c = cm.nrows - cm.ncols;
                    let total = m_off_c * m_off_c;
                    let mut start = 0usize;
                    while start < total {
                        let end = (start + LU_EXTEND_CHUNK_ELEMS).min(total);
                        tasks_host.push(c);
                        tasks_host.push(p);
                        tasks_host.push(start as u32);
                        tasks_host.push(end as u32);
                        start = end;
                    }
                }
                extend_batches.push(LuExtendBatchDev {
                    num_pairs: tasks_host.len() / 4,
                    pairs: upload_u32_slice(client, &tasks_host),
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
                num_med_snodes: med_snodes_host.len(),
                med_snodes: upload_u32_slice(client, &med_snodes_host),
                num_med_u12_tiles: med_u12_tiles_host.len() / 2,
                med_u12_tiles: upload_u32_slice(client, &med_u12_tiles_host),
                num_med_l21_tiles: med_l21_tiles_host.len() / 2,
                med_l21_tiles: upload_u32_slice(client, &med_l21_tiles_host),
                large_snodes,
                num_batched_schur_tasks: schur_tasks_host.len() / 3,
                batched_schur_tasks: upload_u32_slice(client, &schur_tasks_host),
                large_schur_snodes,
                num_off_snodes: off_snodes_host.len(),
                off_snodes: upload_u32_slice(client, &off_snodes_host),
                num_solve_small_snodes: solve_small_host.len(),
                solve_small_snodes: upload_u32_slice(client, &solve_small_host),
                num_solve_med_trsv_snodes: solve_med_trsv_host.len(),
                solve_med_trsv_snodes: upload_u32_slice(client, &solve_med_trsv_host),
                solve_huge_trsv_snodes: solve_huge_trsv,
                num_solve_fwd_gemv_nt_tiles: solve_fwd_gemv_nt_host.len() / 2,
                solve_fwd_gemv_nt_tiles: upload_u32_slice(client, &solve_fwd_gemv_nt_host),
                num_solve_fwd_gemv_t_tiles: solve_fwd_gemv_t_host.len() / 2,
                solve_fwd_gemv_t_tiles: upload_u32_slice(client, &solve_fwd_gemv_t_host),
                num_solve_bwd_gemv_nt_tiles: solve_bwd_gemv_nt_host.len() / 2,
                solve_bwd_gemv_nt_tiles: upload_u32_slice(client, &solve_bwd_gemv_nt_host),
                num_solve_bwd_gemv_t_tiles: solve_bwd_gemv_t_host.len() / 2,
                solve_bwd_gemv_t_tiles: upload_u32_slice(client, &solve_bwd_gemv_t_host),
                solve_non_small_snodes,
                fwd_gather,
            });
        }

        let worker_count = if levels.iter().any(|l| l.large_snodes.len() >= 2) {
            7
        } else {
            0
        };
        let streams = StreamPool::new(client, worker_count);

        Self {
            symbolic,
            pivot_perturbation,
            equilibration,
            pattern_id: None,
            factorized: false,
            graph_capture: default_graph_capture(client),
            factorize_graph: CachedGraph::Cold,
            solve_graph: CachedGraph::Cold,
            solve_trans_graph: CachedGraph::Cold,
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

    /// Enables or disables lazy portable CubeCL command-graph capture and replay for repeated
    /// single-RHS solves and single-stream factorizations.
    ///
    /// Mirrors [`crate::SparseCholesky::set_graph_capture`]: enabled by default on WGPU/Vulkan
    /// and opt-in on CUDA/HIP (via this setter or `LIBRESPARSE_CUDA_GRAPHS=1`).
    pub fn set_graph_capture(&mut self, enabled: bool) {
        if self.graph_capture != enabled {
            self.graph_capture = enabled;
            if enabled {
                self.factorize_graph.reset();
                self.solve_graph.reset();
                self.solve_trans_graph.reset();
            } else {
                self.factorize_graph.invalidate();
                self.solve_graph.invalidate();
                self.solve_trans_graph.invalidate();
            }
        }
    }

    /// Returns whether lazy portable command-graph capture and replay is enabled for this solver.
    #[inline]
    pub fn graph_capture(&self) -> bool {
        self.graph_capture
    }

    /// Enables or disables low-precision Tensor Core acceleration (`f16` / `bf16` / `tf32`
    /// inputs with `f32` accumulation) for large supernode Schur-complement GEMM updates during
    /// `f32` factorization.
    ///
    /// Has no effect when `F = f64`. Pair with
    /// [`crate::mixed_precision_sparse_lu_lowp_solve`] to refine the resulting approximate
    /// factor back to full `f32` or `f64` accuracy.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this solver.
    /// - `lowp`: Desired [`LowPrecision`] Tensor Core mode, or `None` to use full `F` precision.
    pub fn set_low_precision(&mut self, lowp: Option<LowPrecision>) {
        if self.lowp != lowp {
            self.lowp = lowp;
            self.factorize_graph.invalidate();
        }
    }

    /// Returns the currently configured low-precision Tensor Core mode for `f32` Schur updates,
    /// if any.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this solver.
    ///
    /// # Returns
    ///
    /// `Some(LowPrecision)` if Tensor Core acceleration is enabled, or `None` for standard
    /// precision.
    #[inline]
    pub fn low_precision(&self) -> Option<LowPrecision> {
        self.lowp
    }

    /// Borrows the underlying [`SymbolicLu`] analysis plan.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this solver.
    ///
    /// # Returns
    ///
    /// Immutable reference to the [`SymbolicLu`] plan (permutations, supernode counts, factor
    /// storage sizes, and matching cardinality).
    #[inline]
    pub fn symbolic(&self) -> &SymbolicLu {
        &self.symbolic
    }

    /// Returns the dimension `n` of the analyzed square matrix.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this solver.
    ///
    /// # Returns
    ///
    /// Matrix order `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    /// Returns `true` if [`Self::factorize`] or [`Self::factorize_device_status`] has
    /// populated valid numeric `L` and `U` factors.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this solver.
    ///
    /// # Returns
    ///
    /// `true` when ready for [`Self::solve`], [`Self::solve_op`], [`Self::solve_mat`], and
    /// [`Self::solve_mat_op`]; `false` before factorization or after a failed [`Self::factorize`].
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Factorize a large supernode (`ncols > 32`) on `c`:
    /// blocked LU of `F_11` (`NB = 32`), row-swap + `TRSM` for `U_12`, `TRSM` for `L_21`, and
    /// `GEMM` Schur complement update `C_s -= L_21 * U_12`.
    fn factorize_large_snode(&self, c: &Client, s: usize, pivot_eps: F) {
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
        let cb_buf = RawBuf::new(
            &self.cb_workspace,
            self.symbolic.sym.cb_workspace_elems.max(1),
        );

        // 1. Blocked right-looking LU on F_11 (k_s x k_s, ld = m_s).
        let mut j0 = 0usize;
        while j0 < k_s {
            let jb = (k_s - j0).min(LU_PANEL_NB);
            let block_size = 128usize;
            unsafe {
                large_lu_panel_kernel::launch_unchecked::<F>(
                    c,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(block_size as u32),
                    l_buf.as_arg(),
                    BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                    BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                    l_off as u32,
                    m_s as u32,
                    c0 as u32,
                    k_s as u32,
                    j0 as u32,
                    jb as u32,
                    InputScalar::new(pivot_eps, F::elem_type_native()),
                    block_size,
                );
            }
            // Apply row swaps from panel [j0..j0+jb) to columns left of j0 (0..j0).
            if j0 > 0 {
                let (cc, cd) = launch_config_1d(j0);
                unsafe {
                    laswp_submatrix_kernel::launch_unchecked::<F>(
                        c,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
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
                    laswp_submatrix_kernel::launch_unchecked::<F>(
                        c,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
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
                laswp_submatrix_kernel::launch_unchecked::<F>(
                    c,
                    cc,
                    cd,
                    u_buf.as_arg(),
                    BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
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

    fn stage_a_into_lu(&self, client: &Client, scatter_vals_handle: &Handle, nnz: usize) {
        let sym = &self.symbolic.sym;
        let l_len = sym.l_total_elems;
        let u_len = self.symbolic.u_total_elems;

        // Reset status scalar and zero L/U factor buffers.
        unsafe {
            zero_i32_scalar_kernel::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(self.status_buf.clone(), 1),
            );
        }
        if l_len > 0 {
            let (cc, cd) = launch_config_1d(l_len);
            unsafe {
                zero_f_buf_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.l_values.clone(), l_len),
                    l_len as u32,
                );
            }
        }
        if u_len > 0 {
            let (cc, cd) = launch_config_1d(u_len);
            unsafe {
                zero_f_buf_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.u_values.clone(), u_len),
                    u_len as u32,
                );
            }
        }

        // Scatter A (or equilibrated D_r * A * D_c) entries into L and U panels (zero atomics).
        let n_l = self.symbolic.a_to_l_src.len();
        if n_l > 0 {
            let (cc, cd) = launch_config_1d(n_l);
            unsafe {
                scatter_indexed_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(scatter_vals_handle.clone(), nnz.max(1)),
                    BufferArg::from_raw_parts(self.a_to_l_src_dev.clone(), n_l),
                    BufferArg::from_raw_parts(self.a_to_l_dst_dev.clone(), n_l),
                    BufferArg::from_raw_parts(self.l_values.clone(), l_len.max(1)),
                    n_l as u32,
                );
            }
        }
        let n_u = self.symbolic.a_to_u_src.len();
        if n_u > 0 {
            let (cc, cd) = launch_config_1d(n_u);
            unsafe {
                scatter_indexed_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(scatter_vals_handle.clone(), nnz.max(1)),
                    BufferArg::from_raw_parts(self.a_to_u_src_dev.clone(), n_u),
                    BufferArg::from_raw_parts(self.a_to_u_dst_dev.clone(), n_u),
                    BufferArg::from_raw_parts(self.u_values.clone(), u_len.max(1)),
                    n_u as u32,
                );
            }
        }
    }

    fn has_parallel_large_snodes(&self) -> bool {
        self.levels.iter().any(|lvl| lvl.large_snodes.len() >= 2)
    }

    fn factorize_interior(&self, client: &Client, pivot_eps: F) {
        let n = self.symbolic.dim();
        let sym = &self.symbolic.sym;
        let l_len = sym.l_total_elems;
        let u_len = self.symbolic.u_total_elems;
        let cb_len = sym.cb_workspace_elems;
        let num_snodes = sym.snodes.len();

        let l_buf = RawBuf::new(&self.l_values, l_len.max(1));
        let u_buf = RawBuf::new(&self.u_values, u_len.max(1));
        let cb_buf = RawBuf::new(&self.cb_workspace, cb_len.max(1));
        let active_lowp = if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
            self.lowp
        } else {
            None
        };

        for lvl in &self.levels {
            // 1. Zero contribution blocks for this level.
            if lvl.num_zero_chunks > 0 {
                let cc = grid_2d_for_blocks(lvl.num_zero_chunks, 1);
                unsafe {
                    batched_zero_chunks_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(lvl.zero_chunks.clone(), lvl.num_zero_chunks * 2),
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
                    batched_lu_extend_add_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        cb_buf.as_arg(),
                        l_buf.as_arg(),
                        u_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(
                            self.rel_maps_dev.clone(),
                            sym.child_rel_maps_flat.len().max(1),
                        ),
                        BufferArg::from_raw_parts(batch.pairs.clone(), batch.num_pairs * 4),
                        batch.num_pairs as u32,
                    );
                }
            }

            // 3a. Small supernodes (`ncols <= 32`): fused SMEM panel + U_12 + L_21.
            if lvl.num_small_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_small_snodes, 1);
                unsafe {
                    batched_snode_lu_small_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(LU_SMALL_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        u_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(lvl.small_snodes.clone(), lvl.num_small_snodes),
                        lvl.num_small_snodes as u32,
                        InputScalar::new(pivot_eps, F::elem_type_native()),
                    );
                }
            }

            // 3b. Medium supernodes (`32 < ncols <= 64`): batched SMEM panel + tiled U_12 + L_21.
            if lvl.num_med_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_med_snodes, 1);
                unsafe {
                    batched_snode_lu_med_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(LU_MED_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(lvl.med_snodes.clone(), lvl.num_med_snodes),
                        lvl.num_med_snodes as u32,
                        InputScalar::new(pivot_eps, F::elem_type_native()),
                    );
                }
                if lvl.num_med_u12_tiles > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_med_u12_tiles, 1);
                    unsafe {
                        batched_snode_lu_med_u12_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(LU_MED_SNODE_COLS as u32),
                            l_buf.as_arg(),
                            u_buf.as_arg(),
                            BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                lvl.med_u12_tiles.clone(),
                                lvl.num_med_u12_tiles * 2,
                            ),
                            lvl.num_med_u12_tiles as u32,
                        );
                    }
                }
                if lvl.num_med_l21_tiles > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_med_l21_tiles, 1);
                    unsafe {
                        batched_snode_lu_med_l21_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(LU_MED_SNODE_COLS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                lvl.med_l21_tiles.clone(),
                                lvl.num_med_l21_tiles * 2,
                            ),
                            lvl.num_med_l21_tiles as u32,
                        );
                    }
                }
            }

            // 3c. Batched tiled `32x32` Schur complements for small & medium supernodes.
            if lvl.num_batched_schur_tasks > 0 {
                let cc = grid_2d_for_blocks(lvl.num_batched_schur_tasks, 1);
                unsafe {
                    batched_snode_lu_schur_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(16, 16),
                        l_buf.as_arg(),
                        u_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(
                            lvl.batched_schur_tasks.clone(),
                            lvl.num_batched_schur_tasks * 3,
                        ),
                        lvl.num_batched_schur_tasks as u32,
                    );
                }
            }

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

            // 4. Large supernodes (`ncols > 64`), optionally overlapped via StreamPool.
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
    }

    /// Performs GPU numeric unsymmetric LU factorization without host synchronization, returning
    /// a device-resident [`LuStatus`] handle.
    ///
    /// Executes the complete multifrontal supernodal LU pipeline on the GPU:
    /// 1. Optionally equilibrates `A` (`D_r A D_c`) if [`SparseLuConfig::equilibration`] is
    ///    enabled.
    /// 2. Scatters `A` (or equilibrated `D_r A D_c`) into pre-allocated `L` and `U` supernode
    ///    panels without atomics.
    /// 3. Traverses the elimination tree bottom-up level by level: runs conflict-free child-rank
    ///    extend-add batches, factors small (`ncols ≤ 32`) and medium (`32 < ncols ≤ 64`)
    ///    supernodes in batched shared-memory partial-pivoting kernels, and factors large
    ///    supernodes via blocked GPU LU + `TRSM` + `GEMM` (optionally with Tensor Core
    ///    [`LowPrecision`] and multi-stream sibling overlap).
    ///
    /// Performs **zero GPU workspace allocations** and **zero host synchronization** when
    /// `pivot_perturbation == 0.0` and `equilibration == EquilibrationMethod::None`. Call
    /// [`LuStatus::check`] (or [`Self::factorize`]) to inspect whether a zero pivot occurred.
    ///
    /// # References
    ///
    /// - J. R. Gilbert and T. Peierls, *"Sparse Partial Pivoting in Time Proportional to
    ///   Arithmetic Operations"*, SIAM J. Sci. Stat. Comput. 9(5):862–874, 1988.
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this solver; populates device `L`, `U`, and intra-front
    ///   pivot arrays and marks [`Self::is_factorized`] as `true`.
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Square nonsymmetric sparse matrix in device CSR format matching the analyzed
    ///   dimension, nonzero count, and sparsity pattern.
    ///
    /// # Returns
    ///
    /// A device-resident [`LuStatus`] handle encoding `0` when nonsingular or the 1-based column
    /// index `k ≥ 1` of the first zero pivot encountered.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not `n × n` (`n == self.dim()`) or
    ///   `a.nnz()` differs from the analyzed pattern.
    /// - [`LibreSparseError::InvalidCsr`] if `self` was created via [`Self::analyze_csr`] /
    ///   [`Self::analyze_csr_with_config`] and `a.pattern_id()` does not match.
    /// - [`LibreSparseError::DeviceError`] if equilibration or computing `max |A|` (when
    ///   `pivot_perturbation > 0.0`) fails on the device.
    pub fn factorize_device_status(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
    ) -> Result<LuStatus> {
        crate::context::require_float_support::<F>(client, "factorize_device_status")?;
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
            let vals_vec = DeviceVec::<F>::from_handle(scatter_vals_handle.clone(), a.nnz());
            let max_a = inf_norm(client, &vals_vec)?.to_host(client)?;
            let max_a_f64 = num_traits::ToPrimitive::to_f64(&max_a).unwrap_or(1.0);
            num_traits::NumCast::from(self.pivot_perturbation * max_a_f64.max(1.0)).unwrap()
        } else {
            F::new(0.0)
        };

        // 1. Stage A into solver-owned L and U buffers outside any graph capture.
        self.stage_a_into_lu(client, &scatter_vals_handle, a.nnz());

        // 2. Execute bottom-up multifrontal elimination over fixed solver-owned buffers.
        let use_graph = self.graph_capture
            && self.pivot_perturbation == 0.0
            && !(self.has_parallel_large_snodes() && self.streams.is_multi_stream());
        if use_graph {
            let mut graph = core::mem::take(&mut self.factorize_graph);
            let needs_clean_fallback = graph.execute_or_replay(client, true, || {
                self.factorize_interior(client, pivot_eps);
            });
            self.factorize_graph = graph;
            if needs_clean_fallback {
                self.stage_a_into_lu(client, &scatter_vals_handle, a.nnz());
                self.factorize_interior(client, pivot_eps);
            }
        } else {
            self.factorize_interior(client, pivot_eps);
        }

        self.factorized = true;
        Ok(LuStatus::from_handle(self.status_buf.clone()))
    }

    /// Performs GPU numeric unsymmetric LU factorization and validates non-singularity on the
    /// host.
    ///
    /// Executes the full supernodal multifrontal LU factorization via
    /// [`Self::factorize_device_status`] and synchronizes once to verify that no zero diagonal
    /// pivot was encountered. On failure, resets [`Self::is_factorized`] to `false` so stale
    /// factors cannot accidentally be used in subsequent solves.
    ///
    /// Can be called repeatedly on new numeric matrices sharing the analyzed sparsity pattern
    /// without redoing symbolic analysis or reallocating GPU factor storage.
    ///
    /// # References
    ///
    /// - J. R. Gilbert and T. Peierls, *"Sparse Partial Pivoting in Time Proportional to
    ///   Arithmetic Operations"*, SIAM J. Sci. Stat. Comput. 9(5):862–874, 1988.
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    /// - T. A. Davis, *"Algorithm 832: UMFPACK V4.3—An Unsymmetric-Pattern Multifrontal Method"*,
    ///   ACM TOMS 30(2):196–199, 2004.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this solver; populates the numeric `L`, `U`, and pivot
    ///   factors and sets [`Self::is_factorized`] to `true` upon success.
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Square nonsymmetric sparse matrix in device CSR format matching the analyzed
    ///   dimension, nonzero count, and sparsity pattern.
    ///
    /// # Returns
    ///
    /// `Ok(())` when factorization succeeds without encountering a zero pivot.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not `n × n` or `a.nnz()` mismatches
    ///   the analyzed pattern.
    /// - [`LibreSparseError::InvalidCsr`] if `a.pattern_id()` mismatches the pattern analyzed
    ///   by [`Self::analyze_csr`] / [`Self::analyze_csr_with_config`].
    /// - [`LibreSparseError::SingularMatrix`] if a zero pivot is encountered (and
    ///   `pivot_perturbation == 0.0`).
    /// - [`LibreSparseError::DeviceError`] if reading back the status flag or running device
    ///   equilibration fails.
    pub fn factorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let status = self.factorize_device_status(client, a)?;
        if let Err(err) = status.check(client) {
            self.factorized = false;
            return Err(err);
        }
        Ok(())
    }

    fn ensure_solve_workspace(&mut self, client: &Client, nrhs: usize) {
        if nrhs > self.work_nrhs_cap {
            let n = self.symbolic.dim();
            let max_fwd = self.symbolic.sym.max_fwd_work_len;
            self.solve_graph.invalidate();
            self.solve_trans_graph.invalidate();
            self.y_work = client.empty((n * nrhs).max(1) * size_of::<F>());
            self.fwd_work = client.empty((max_fwd * nrhs).max(1) * size_of::<F>());
            self.work_nrhs_cap = nrhs;
        }
    }

    fn solve_interior(&self, client: &Client, is_trans: bool, nrhs: usize) {
        let n = self.symbolic.dim();
        let sym = &self.symbolic.sym;
        let num_snodes = sym.snodes.len();
        let l_len = sym.l_total_elems.max(1);
        let u_len = self.symbolic.u_total_elems.max(1);
        let max_fwd = sym.max_fwd_work_len.max(1);
        let y_len = n * nrhs;
        let fwd_len = max_fwd * nrhs;

        let l_buf = RawBuf::new(&self.l_values, l_len);
        let y_buf = RawBuf::new(&self.y_work, y_len.max(1));

        if nrhs <= LU_SOLVE_BATCHED_MAX_NRHS {
            let (use_plane_raw, num_warps) = plane_reduce_params(client);
            let use_plane = use_plane_raw && num_warps == 8;
            let sred_len = if use_plane { 1usize } else { 256usize };

            // Forward sweep (bottom-up over elimination tree levels).
            for lvl in &self.levels {
                if lvl.num_solve_small_snodes > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_solve_small_snodes, nrhs);
                    unsafe {
                        batched_lu_fwd_small_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(LU_SMALL_SNODE_COLS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.u_values.clone(), u_len),
                            BufferArg::from_raw_parts(self.pivots.clone(), n),
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(self.fwd_offsets_dev.clone(), num_snodes),
                            BufferArg::from_raw_parts(
                                lvl.solve_small_snodes.clone(),
                                lvl.num_solve_small_snodes,
                            ),
                            lvl.num_solve_small_snodes as u32,
                            n as u32,
                            max_fwd as u32,
                            is_trans,
                        );
                    }
                }
                if lvl.num_solve_med_trsv_snodes > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_solve_med_trsv_snodes, nrhs);
                    unsafe {
                        batched_lu_med_trsv_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(LU_SOLVE_MED_MAX_COLS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.pivots.clone(), n),
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                lvl.solve_med_trsv_snodes.clone(),
                                lvl.num_solve_med_trsv_snodes,
                            ),
                            lvl.num_solve_med_trsv_snodes as u32,
                            n as u32,
                            true,
                            is_trans,
                        );
                    }
                }
                for &s in &lvl.solve_huge_trsv_snodes {
                    let m = &sym.snodes[s];
                    let c0 = m.col_start;
                    let k_s = m.ncols;
                    let m_s = m.nrows;
                    let l_off = m.val_offset;
                    if !is_trans {
                        let (cc, cd) = launch_config_1d(nrhs);
                        unsafe {
                            laswp_submatrix_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                cd,
                                y_buf.as_arg(),
                                BufferArg::from_raw_parts(self.pivots.clone(), n),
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
                            trsv_submatrix::<F>(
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
                        trsv_submatrix::<F>(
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
                if !is_trans {
                    if lvl.num_solve_fwd_gemv_nt_tiles > 0 {
                        let cc = grid_2d_for_blocks(lvl.num_solve_fwd_gemv_nt_tiles, nrhs);
                        unsafe {
                            batched_lu_fwd_gemv_nt_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(
                                    LU_SOLVE_GEMV_ROWS as u32,
                                    LU_SOLVE_GEMV_KSLICES as u32,
                                ),
                                l_buf.as_arg(),
                                y_buf.as_arg(),
                                BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                                BufferArg::from_raw_parts(
                                    self.snode_meta_dev.clone(),
                                    num_snodes * 8,
                                ),
                                BufferArg::from_raw_parts(self.fwd_offsets_dev.clone(), num_snodes),
                                BufferArg::from_raw_parts(
                                    lvl.solve_fwd_gemv_nt_tiles.clone(),
                                    lvl.num_solve_fwd_gemv_nt_tiles * 2,
                                ),
                                lvl.num_solve_fwd_gemv_nt_tiles as u32,
                                n as u32,
                                max_fwd as u32,
                            );
                        }
                    }
                } else if lvl.num_solve_fwd_gemv_t_tiles > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_solve_fwd_gemv_t_tiles, nrhs);
                    unsafe {
                        batched_lu_fwd_gemv_t_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(256),
                            BufferArg::from_raw_parts(self.u_values.clone(), u_len),
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(self.fwd_offsets_dev.clone(), num_snodes),
                            BufferArg::from_raw_parts(
                                lvl.solve_fwd_gemv_t_tiles.clone(),
                                lvl.num_solve_fwd_gemv_t_tiles * 2,
                            ),
                            lvl.num_solve_fwd_gemv_t_tiles as u32,
                            n as u32,
                            max_fwd as u32,
                            use_plane,
                            sred_len,
                        );
                    }
                }
                if lvl.fwd_gather.num_targets > 0 {
                    let (cc, cd) = launch_config_1d(lvl.fwd_gather.num_targets * nrhs);
                    unsafe {
                        lu_fwd_gather_subtract_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                            BufferArg::from_raw_parts(
                                lvl.fwd_gather.target_rows.clone(),
                                lvl.fwd_gather.num_targets,
                            ),
                            BufferArg::from_raw_parts(
                                lvl.fwd_gather.row_ptr.clone(),
                                lvl.fwd_gather.num_targets + 1,
                            ),
                            BufferArg::from_raw_parts(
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

            // Backward sweep (top-down over elimination tree levels).
            for lvl in self.levels.iter().rev() {
                if lvl.num_solve_small_snodes > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_solve_small_snodes, nrhs);
                    unsafe {
                        batched_lu_bwd_small_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(LU_SMALL_SNODE_COLS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.u_values.clone(), u_len),
                            BufferArg::from_raw_parts(self.pivots.clone(), n),
                            BufferArg::from_raw_parts(
                                self.snode_rows_dev.clone(),
                                sym.snode_rows_flat.len().max(1),
                            ),
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                lvl.solve_small_snodes.clone(),
                                lvl.num_solve_small_snodes,
                            ),
                            lvl.num_solve_small_snodes as u32,
                            n as u32,
                            is_trans,
                        );
                    }
                }
                if !is_trans {
                    if lvl.num_solve_bwd_gemv_nt_tiles > 0 {
                        let cc = grid_2d_for_blocks(lvl.num_solve_bwd_gemv_nt_tiles, nrhs);
                        unsafe {
                            batched_lu_bwd_gemv_nt_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(
                                    LU_SOLVE_GEMV_ROWS as u32,
                                    LU_SOLVE_GEMV_KSLICES as u32,
                                ),
                                BufferArg::from_raw_parts(self.u_values.clone(), u_len),
                                BufferArg::from_raw_parts(
                                    self.snode_rows_dev.clone(),
                                    sym.snode_rows_flat.len().max(1),
                                ),
                                y_buf.as_arg(),
                                BufferArg::from_raw_parts(
                                    self.snode_meta_dev.clone(),
                                    num_snodes * 8,
                                ),
                                BufferArg::from_raw_parts(
                                    lvl.solve_bwd_gemv_nt_tiles.clone(),
                                    lvl.num_solve_bwd_gemv_nt_tiles * 2,
                                ),
                                lvl.num_solve_bwd_gemv_nt_tiles as u32,
                                n as u32,
                            );
                        }
                    }
                } else if lvl.num_solve_bwd_gemv_t_tiles > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_solve_bwd_gemv_t_tiles, nrhs);
                    unsafe {
                        batched_lu_bwd_gemv_t_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(256),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(
                                self.snode_rows_dev.clone(),
                                sym.snode_rows_flat.len().max(1),
                            ),
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                lvl.solve_bwd_gemv_t_tiles.clone(),
                                lvl.num_solve_bwd_gemv_t_tiles * 2,
                            ),
                            lvl.num_solve_bwd_gemv_t_tiles as u32,
                            n as u32,
                            use_plane,
                            sred_len,
                        );
                    }
                }
                if lvl.num_solve_med_trsv_snodes > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_solve_med_trsv_snodes, nrhs);
                    unsafe {
                        batched_lu_med_trsv_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(LU_SOLVE_MED_MAX_COLS as u32),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.pivots.clone(), n),
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                lvl.solve_med_trsv_snodes.clone(),
                                lvl.num_solve_med_trsv_snodes,
                            ),
                            lvl.num_solve_med_trsv_snodes as u32,
                            n as u32,
                            false,
                            is_trans,
                        );
                    }
                }
                for &s in &lvl.solve_huge_trsv_snodes {
                    let m = &sym.snodes[s];
                    let c0 = m.col_start;
                    let k_s = m.ncols;
                    let m_s = m.nrows;
                    let l_off = m.val_offset;
                    if !is_trans {
                        if nrhs == 1 {
                            trsv_submatrix::<F>(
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
                            trsv_submatrix::<F>(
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
                            laswp_submatrix_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                cd,
                                y_buf.as_arg(),
                                BufferArg::from_raw_parts(self.pivots.clone(), n),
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
            return;
        }

        // General multi-RHS path (`nrhs > LU_SOLVE_BATCHED_MAX_NRHS`):
        // 2. Forward sweep (bottom-up over elimination tree levels).
        for lvl in &self.levels {
            if lvl.num_small_snodes > 0 {
                let (cc, cd) = launch_config_1d(lvl.num_small_snodes * nrhs);
                unsafe {
                    batched_lu_fwd_diag_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n),
                        y_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(lvl.small_snodes.clone(), lvl.num_small_snodes),
                        lvl.num_small_snodes as u32,
                        n as u32,
                        nrhs as u32,
                        is_trans,
                    );
                }
            }
            for &s in &lvl.solve_non_small_snodes {
                let m = &sym.snodes[s];
                let c0 = m.col_start;
                let k_s = m.ncols;
                let m_s = m.nrows;
                let l_off = m.val_offset;
                if !is_trans {
                    let (cc, cd) = launch_config_1d(nrhs);
                    unsafe {
                        laswp_submatrix_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.pivots.clone(), n),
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
                    batched_lu_fwd_off_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.u_values.clone(), u_len),
                        y_buf.as_arg(),
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(self.fwd_offsets_dev.clone(), num_snodes),
                        BufferArg::from_raw_parts(lvl.off_snodes.clone(), lvl.num_off_snodes),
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
                    lu_fwd_gather_subtract_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(
                            lvl.fwd_gather.target_rows.clone(),
                            lvl.fwd_gather.num_targets,
                        ),
                        BufferArg::from_raw_parts(
                            lvl.fwd_gather.row_ptr.clone(),
                            lvl.fwd_gather.num_targets + 1,
                        ),
                        BufferArg::from_raw_parts(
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
                    batched_lu_bwd_off_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.u_values.clone(), u_len),
                        BufferArg::from_raw_parts(
                            self.snode_rows_dev.clone(),
                            sym.snode_rows_flat.len().max(1),
                        ),
                        y_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(lvl.off_snodes.clone(), lvl.num_off_snodes),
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
                    batched_lu_bwd_diag_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n),
                        y_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(lvl.small_snodes.clone(), lvl.num_small_snodes),
                        lvl.num_small_snodes as u32,
                        n as u32,
                        nrhs as u32,
                        is_trans,
                    );
                }
            }
            for &s in &lvl.solve_non_small_snodes {
                let m = &sym.snodes[s];
                let c0 = m.col_start;
                let k_s = m.ncols;
                let m_s = m.nrows;
                let l_off = m.val_offset;
                if !is_trans {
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
                    let (cc, cd) = launch_config_1d(nrhs);
                    unsafe {
                        laswp_submatrix_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.pivots.clone(), n),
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
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_raw_mat(
        &mut self,
        client: &Client,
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
        let y_len = n * nrhs;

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

        let permute_in = |rhs_perm: &Handle| {
            let (cc, cd) = launch_config_1d(y_len);
            unsafe {
                permute_rhs_mat_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(eff_b_handle.clone(), (eff_ldb * nrhs).max(1)),
                    BufferArg::from_raw_parts(rhs_perm.clone(), n),
                    BufferArg::from_raw_parts(self.y_work.clone(), y_len),
                    n as u32,
                    eff_ldb as u32,
                    nrhs as u32,
                );
            }
        };
        let rhs_perm_handle = if is_trans {
            self.col_perm_dev.clone()
        } else {
            self.row_perm_dev.clone()
        };
        permute_in(&rhs_perm_handle);

        // 2 & 3. Forward and backward sweeps over fixed solver-owned buffers.
        if nrhs == 1 && self.graph_capture {
            let mut graph = if is_trans {
                core::mem::take(&mut self.solve_trans_graph)
            } else {
                core::mem::take(&mut self.solve_graph)
            };
            let needs_clean_fallback = graph.execute_or_replay(client, true, || {
                self.solve_interior(client, is_trans, 1);
            });
            if is_trans {
                self.solve_trans_graph = graph;
            } else {
                self.solve_graph = graph;
            }
            if needs_clean_fallback {
                permute_in(&rhs_perm_handle);
                self.solve_interior(client, is_trans, 1);
            }
        } else {
            self.solve_interior(client, is_trans, nrhs);
        }

        // 4. Unpermute solution into X and optionally unscale by D_c (or D_r for Trans).
        let sol_perm_handle = if is_trans {
            self.row_perm_dev.clone()
        } else {
            self.col_perm_dev.clone()
        };
        {
            let (cc, cd) = launch_config_1d(y_len);
            unsafe {
                unpermute_sol_mat_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.y_work.clone(), y_len),
                    BufferArg::from_raw_parts(sol_perm_handle, n),
                    BufferArg::from_raw_parts(x_handle.clone(), (ldx * nrhs).max(1)),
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

    /// Solves the nonsymmetric linear system `A x = b` for a single right-hand side vector `b`,
    /// writing the solution into `x`.
    ///
    /// Shorthand for `self.solve_op(client, Transpose::NoTrans, b, x)`. Executes entirely on the
    /// GPU with zero workspace allocations and zero host synchronization (automatically applying
    /// row/column equilibration scaling when enabled).
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `b`: Right-hand side device vector of length [`Self::dim`].
    /// - `x`: Output device vector of length [`Self::dim`] overwritten with `A⁻¹ b`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after enqueueing the GPU triangular solve sequence.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if the solver has not been factorized yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != self.dim()` or
    ///   `x.len() != self.dim()`.
    pub fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.solve_op(client, Transpose::NoTrans, b, x)
    }

    /// Solves `op(A) x = b` for a single right-hand side vector `b`, where `op(A)` is either `A`
    /// (`Transpose::NoTrans`) or `Aᵀ` (`Transpose::Trans`).
    ///
    /// Executes the four-stage GPU solve with zero host synchronization:
    /// 1. Optional equilibration scaling (`D_r b` for `NoTrans`, `D_c b` for `Trans`) and
    ///    permutation into `y_work`.
    /// 2. Bottom-up supernodal forward sweep (`L̃` with intra-front row swaps for `NoTrans`, or
    ///    `Ũᵀ` for `Trans`).
    /// 3. Top-down supernodal backward sweep (`Ũ` for `NoTrans`, or `L̃ᵀ` with inverse row swaps
    ///    for `Trans`).
    /// 4. Inverse permutation into `x` and optional equilibration unscaling (`D_c` for `NoTrans`,
    ///    `D_r` for `Trans`).
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `trans`: [`Transpose::NoTrans`] to solve `A x = b`, or [`Transpose::Trans`] to solve
    ///   `Aᵀ x = b` (useful for adjoint sensitivities and dual systems).
    /// - `b`: Right-hand side device vector of length [`Self::dim`].
    /// - `x`: Output device vector of length [`Self::dim`] overwritten with `op(A)⁻¹ b`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after enqueueing the GPU triangular solve kernels.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if the solver has not been factorized yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != self.dim()` or
    ///   `x.len() != self.dim()`.
    pub fn solve_op(
        &mut self,
        client: &Client,
        trans: Transpose,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_op")?;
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

    /// Solves the multi-right-hand-side nonsymmetric linear system `A X = B` for column-major
    /// [`DenseMatrix`]es, writing the solution into `x`.
    ///
    /// Shorthand for `self.solve_mat_op(client, Transpose::NoTrans, b, x)`. Processes all
    /// `nrhs = b.ncols()` columns simultaneously on the GPU, using BLAS-3 TRSM on large
    /// supernodes.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver (grows reusable multi-RHS solve
    ///   workspace if `b.ncols()` exceeds the previous high-water mark).
    /// - `client`: Active CubeCL compute client.
    /// - `b`: Column-major right-hand side matrix `B` of dimensions `n × nrhs`
    ///   (`n == self.dim()`).
    /// - `x`: Column-major output matrix `X` of dimensions `n × nrhs` overwritten with `A⁻¹ B`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after enqueueing the batched multi-RHS GPU solve.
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
        self.solve_mat_op(client, Transpose::NoTrans, b, x)
    }

    /// Solves the multi-right-hand-side system `op(A) X = B` (`Transpose::NoTrans` or
    /// `Transpose::Trans`) for column-major [`DenseMatrix`]es.
    ///
    /// Applies the full supernodal LU (or transposed LU) forward and backward sweeps
    /// simultaneously across all `nrhs = b.ncols()` columns on the GPU, including any active
    /// row/column equilibration scaling and unscaling.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, and J. W. H. Liu, *"A Supernodal
    ///   Approach to Sparse Partial Pivoting"*, SIAM J. Matrix Anal. Appl. 20(3):720–755, 1999.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver (reuses and lazily grows internal
    ///   multi-RHS device scratch buffers).
    /// - `client`: Active CubeCL compute client.
    /// - `trans`: [`Transpose::NoTrans`] to solve `A X = B`, or [`Transpose::Trans`] to solve
    ///   `Aᵀ X = B`.
    /// - `b`: Column-major right-hand side matrix `B` of dimensions `n × nrhs`
    ///   (`n == self.dim()`).
    /// - `x`: Column-major output matrix `X` of dimensions `n × nrhs` overwritten with
    ///   `op(A)⁻¹ B`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after enqueueing the batched multi-RHS GPU solve.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if the solver has not been factorized yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != self.dim()`,
    ///   `x.nrows() != self.dim()`, or `b.ncols() != x.ncols()`.
    pub fn solve_mat_op(
        &mut self,
        client: &Client,
        trans: Transpose,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat_op")?;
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

impl<F: Float + CubeElement + num_traits::Float> DirectSolver<F> for SparseLu<F> {
    fn dim(&self) -> usize {
        self.dim()
    }

    fn is_factorized(&self) -> bool {
        self.is_factorized()
    }

    fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        SparseLu::solve(self, client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        SparseLu::solve_mat(self, client, b, x)
    }
}
