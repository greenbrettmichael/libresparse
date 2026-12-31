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
use std::collections::BTreeMap;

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
const LU_SMALL_CB_MOFF: usize = 64;
const LU_SMALL_CB_MOFF_K16: usize = 80;
const LU_PARENT_EXTEND_MAX_MOFF: usize = 192;
const LU_SUBTREE_MAX_NODES: usize = 24;
const LU_SUBTREE_MIN_ROOTS: usize = 64;
const LU_SOLVE_APEX_SMALL_COLS: usize = 64;
const LU_SMEM_PANEL_COLS_F32_MAX: usize = 108;
const LU_SMEM_PANEL_COLS_F32_HI: usize = 96;
const LU_SMEM_PANEL_COLS_F32_LO: usize = 64;
const LU_SMEM_PANEL_COLS_F64_HI: usize = 76;
const LU_SMEM_PANEL_COLS_F64_LO: usize = 60;
const LU_EXT_ROOT_MAX_K: usize = 128;
const LU_EXT_ROOT_NB: usize = 32;
const LU_EXT_ROOT_FIN_K: usize = 64;
const LU_EXT_ROOT_FIN_STRIDE: usize = LU_EXT_ROOT_FIN_K + 1;
const LU_EXT_ROOT_PANEL_STRIDE: usize = LU_EXT_ROOT_MAX_K + 1;
const LU_EXT_ROOT_SA_ELEMS: usize = LU_EXT_ROOT_FIN_K * LU_EXT_ROOT_FIN_STRIDE; // 4160 (>= 32 * 129 = 4128)
const LU_BLOCKED_MAX_COLS: usize = 192;
const LU_BLOCKED_PANEL_STRIDE: usize = LU_BLOCKED_MAX_COLS + 1;
const LU_STEP_PANEL_MAX_K_96: usize = 96;
const LU_STEP_PANEL_STRIDE_96: usize = LU_STEP_PANEL_MAX_K_96 + 1;
const LU_STEP_PANEL_MAX_K_160: usize = 160;
const LU_STEP_PANEL_STRIDE_160: usize = LU_STEP_PANEL_MAX_K_160 + 1;
const LU_BLOCKED_NB: usize = 8;
const LU_STEP_NB_F32: usize = 40;
const LU_STEP_NB_F64_MAX: usize = 32;
const LU_STEP_NB_F64_HI: usize = 24;
const LU_STEP_NB_F64_LO: usize = 16;
const LU_STEP_STRIP_W_F32: usize = 8;
const LU_STEP_STRIP_W_F64: usize = 4;
const LU_OFFDIAG_TILE: usize = 16;
const LU_OFFDIAG_TILE_STRIDE: usize = LU_OFFDIAG_TILE + 1;
const LU_OFFDIAG_MAX_K_64: usize = 64;
const LU_BATCHED_SCHUR_MAX_MOFF: usize = 384;
const LU_SCHUR16_TILE: usize = 16;
const LU_SCHUR_TILE: usize = 32;
const LU_SCHUR64_TILE: usize = 64;
const LU_SCHUR64_STRIDE: usize = LU_SCHUR64_TILE + 1;
const LU_SCHUR64_K: usize = 16;
const LU_SCHUR64_SMEM: usize = LU_SCHUR64_K * LU_SCHUR64_STRIDE; // 1040 elems (16.6 KB total in f64)
const LU_LARGE_EXTEND_TILE: usize = 16;
const LU_PANEL_NB: usize = 32;
const LU_ZERO_CHUNK_ELEMS: usize = 4096;
const LU_SOLVE_SMALL_MAX_MOFF: usize = 256;
const LU_SOLVE_MED_MAX_COLS: usize = 512;
const LU_SOLVE_MED_FUSE_MAX_MOFF: usize = 256;
const LU_SOLVE_TRSV_PANEL: usize = 32;
const LU_SOLVE_TRSV_SMEM_STRIDE: usize = LU_SOLVE_TRSV_PANEL + 1;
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
            supernode_config: SupernodeConfig {
                max_amalg_zeros: 16,
                relax_cols: 12,
                max_snode_cols: 256,
                max_fill_ratio: 0.10,
            },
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
fn zero_lu_and_status_kernel<F: Float>(
    l_values: &mut [F],
    u_values: &mut [F],
    status: &mut [i32],
    l_len_u32: u32,
    u_len_u32: u32,
) {
    let l_len = l_len_u32 as usize;
    let u_len = u_len_u32 as usize;
    let limit = if l_len >= u_len { l_len } else { u_len };
    let zero = F::new(0.0_f32);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    if i == 0 {
        status[0] = 0i32;
    }
    while i < limit {
        if i < l_len {
            l_values[i] = zero;
        }
        if i < u_len {
            u_values[i] = zero;
        }
        i += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn init_lu_and_status_kernel<F: Float>(
    src: &[F],
    l_init_src: &[u32],
    u_init_src: &[u32],
    l_values: &mut [F],
    u_values: &mut [F],
    status: &mut [i32],
    l_len_u32: u32,
    u_len_u32: u32,
) {
    let l_len = l_len_u32 as usize;
    let u_len = u_len_u32 as usize;
    let limit = if l_len >= u_len { l_len } else { u_len };
    let zero = F::new(0.0_f32);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    if i == 0 {
        status[0] = 0i32;
    }
    while i < limit {
        if i < l_len {
            let s = l_init_src[i];
            l_values[i] = if s == 0xffff_ffffu32 {
                zero
            } else {
                src[s as usize]
            };
        }
        if i < u_len {
            let s = u_init_src[i];
            u_values[i] = if s == 0xffff_ffffu32 {
                zero
            } else {
                src[s as usize]
            };
        }
        i += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scatter_a_to_lu_kernel<F: Float>(
    src: &[F],
    l_src: &[u32],
    l_dst: &[u32],
    u_src: &[u32],
    u_dst: &[u32],
    l_values: &mut [F],
    u_values: &mut [F],
    n_l_u32: u32,
    n_u_u32: u32,
) {
    let n_l = n_l_u32 as usize;
    let n_u = n_u_u32 as usize;
    let limit = if n_l >= n_u { n_l } else { n_u };
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < limit {
        if i < n_l {
            let d = l_dst[i] as usize;
            let s = l_src[i] as usize;
            l_values[d] = src[s];
        }
        if i < n_u {
            let d = u_dst[i] as usize;
            let s = u_src[i] as usize;
            u_values[d] = src[s];
        }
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

/// Parent-centric small extend-add (`m_off_c <= 64`) with optional fused CB zeroing:
/// one 256-thread CTA per parent zeroes `CB_p` (when bit 31 of `parent_meta[pidx * 3]` is set)
/// and sequentially accumulates all small children of `p` into `(L_p, U_p, CB_p)` with zero
/// child-rank batch launches and zero float atomics.
///
/// `snode_meta` stride = 8: `[col_start, ncols, nrows, l_offset, u_offset, cb_offset, row_offset, rel_map_offset]`.
/// `parent_meta` stride = 3: `[p | (need_zero << 31), c_start, c_end]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_parent_extend_add_kernel<F: Float>(
    cb: &mut [F],
    l_values: &mut [F],
    u_values: &mut [F],
    snode_meta: &[u32],
    rel_maps: &[u32],
    parent_meta: &[u32],
    child_ids: &[u32],
    num_parents: u32,
    #[comptime] need_storage_sync: bool,
) {
    let pidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if pidx >= num_parents as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    let w0 = parent_meta[pidx * 3];
    let need_zero = (w0 & 0x8000_0000u32) != 0u32;
    let parent = (w0 & 0x7fff_ffffu32) as usize;
    let c_start = parent_meta[pidx * 3 + 1] as usize;
    let c_end = parent_meta[pidx * 3 + 2] as usize;

    let p_ncols = snode_meta[parent * 8 + 1] as usize;
    let p_nrows = snode_meta[parent * 8 + 2] as usize;
    let p_l_off = snode_meta[parent * 8 + 3] as usize;
    let p_u_off = snode_meta[parent * 8 + 4] as usize;
    let p_cb_off = snode_meta[parent * 8 + 5] as usize;
    let p_m_off = p_nrows - p_ncols;

    if need_zero && p_m_off > 0usize {
        let total = p_m_off * p_m_off;
        let zero = F::new(0.0_f32);
        let mut zi = tid;
        while zi < total {
            cb[p_cb_off + zi] = zero;
            zi += stride;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
    }

    let mut s_rel = Shared::<[u32]>::new_slice(comptime!(LU_PARENT_EXTEND_MAX_MOFF));

    let mut e = c_start;
    while e < c_end {
        let e_safe = if e < child_ids.len() { e } else { 0usize };
        let child = child_ids[e_safe] as usize;
        let cbase = if child * 8 + 7 < snode_meta.len() {
            child * 8
        } else {
            0usize
        };
        let c_ncols = snode_meta[cbase + 1] as usize;
        let c_nrows = snode_meta[cbase + 2] as usize;
        let c_cb_off = snode_meta[cbase + 5] as usize;
        let c_rel_off = snode_meta[cbase + 7] as usize;
        let m_off_c = c_nrows - c_ncols;

        if tid < m_off_c && tid < LU_PARENT_EXTEND_MAX_MOFF {
            s_rel[tid] = rel_maps[c_rel_off + tid];
        }
        sync_cube();

        if m_off_c <= 16usize {
            let p = tid & 15usize;
            let q = tid >> 4usize;
            if p < m_off_c && q < m_off_c {
                let val = cb[c_cb_off + p + q * m_off_c];
                let r_p = s_rel[p] as usize;
                let c_p = s_rel[q] as usize;
                if c_p < p_ncols {
                    l_values[p_l_off + r_p + c_p * p_nrows] += val;
                } else if r_p < p_ncols {
                    u_values[p_u_off + r_p + (c_p - p_ncols) * p_ncols] += val;
                } else {
                    cb[p_cb_off + (r_p - p_ncols) + (c_p - p_ncols) * p_m_off] += val;
                }
            }
        } else {
            let lane = tid & 31usize;
            let warp = tid >> 5usize;
            let mut q = warp;
            while q < m_off_c {
                let q_safe = if q < LU_PARENT_EXTEND_MAX_MOFF {
                    q
                } else {
                    0usize
                };
                let c_p = s_rel[q_safe] as usize;
                let c_col = c_cb_off + q * m_off_c;
                let mut p = lane;
                if c_p < p_ncols {
                    let dst_col = p_l_off + c_p * p_nrows;
                    while p < m_off_c {
                        let p_safe = if p < LU_PARENT_EXTEND_MAX_MOFF {
                            p
                        } else {
                            0usize
                        };
                        let r_p = s_rel[p_safe] as usize;
                        l_values[dst_col + r_p] += cb[c_col + p];
                        p += 32usize;
                    }
                } else {
                    let u_col = p_u_off + (c_p - p_ncols) * p_ncols;
                    let cb_col = p_cb_off + (c_p - p_ncols) * p_m_off;
                    while p < m_off_c {
                        let p_safe = if p < LU_PARENT_EXTEND_MAX_MOFF {
                            p
                        } else {
                            0usize
                        };
                        let r_p = s_rel[p_safe] as usize;
                        let val = cb[c_col + p];
                        if r_p < p_ncols {
                            u_values[u_col + r_p] += val;
                        } else {
                            cb[cb_col + (r_p - p_ncols)] += val;
                        }
                        p += 32usize;
                    }
                }
                q += 8usize;
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        e += 1;
    }
}

/// 2D-tiled conflict-free extend-add for large child contribution blocks (`m_off_c > 64`).
/// Each `16 x 16` CTA caches 16 row and 16 column `rel_maps` entries in SMEM and streams
/// coalesced column-major `cb` reads into `(L_p, U_p, CB_p)` with zero integer div/mod.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_lu_large_extend_add_kernel<F: Float>(
    cb: &mut [F],
    l_values: &mut [F],
    u_values: &mut [F],
    snode_meta: &[u32],
    rel_maps: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let child = tiles[tidx * 4] as usize;
    let parent = tiles[tidx * 4 + 1] as usize;
    let r0 = tiles[tidx * 4 + 2] as usize;
    let c0 = tiles[tidx * 4 + 3] as usize;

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

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let mut s_rel_r = Shared::<[u32]>::new_slice(comptime!(LU_LARGE_EXTEND_TILE));
    let mut s_rel_c = Shared::<[u32]>::new_slice(comptime!(LU_LARGE_EXTEND_TILE));

    if ty == 0 && r0 + tx < m_off_c {
        s_rel_r[tx] = rel_maps[c_rel_off + r0 + tx];
    }
    if ty == 1 && c0 + tx < m_off_c {
        s_rel_c[tx] = rel_maps[c_rel_off + c0 + tx];
    }
    sync_cube();

    let r = r0 + tx;
    let c = c0 + ty;
    if r < m_off_c && c < m_off_c {
        let val = cb[c_cb_off + r + c * m_off_c];
        let r_p = s_rel_r[tx] as usize;
        let c_p = s_rel_c[ty] as usize;
        if c_p < p_ncols {
            l_values[p_l_off + r_p + c_p * p_nrows] += val;
        } else if r_p < p_ncols {
            u_values[p_u_off + r_p + (c_p - p_ncols) * p_ncols] += val;
        } else {
            cb[p_cb_off + (r_p - p_ncols) + (c_p - p_ncols) * p_m_off] += val;
        }
    }
}

/// Shared 1-warp (32-thread) SMEM partial-pivoting LU factorization of `F_11` (`k_s <= 32`).
/// When `use_plane` is enabled, runs exclusively in warp 0 (`tid < 32`) with strictly own-row
/// SMEM accesses (`s_f11[c * smem_stride + tid]`) and warp shuffles — **zero `sync_cube()`
/// barriers** inside the factorization loop.
/// Records local pivots in `s_piv[0..k_s]`, optional row gather map in `s_row_src[0..k_s]`,
/// writes `s_ctrl[1] = c0 + k + 1` on exact zero pivot, and returns that singular code (valid on
/// warp 0 when `use_plane`, and on all threads when `!use_plane`).
#[cube]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::if_same_then_else,
    unused_assignments
)]
fn smem_lu_factorize_32<F: Float>(
    s_f11: &mut Shared<[F]>,
    s_piv: &mut Shared<[u32]>,
    s_ctrl: &mut Shared<[u32]>,
    s_inv: &mut Shared<[F]>,
    s_row_src: &mut Shared<[u32]>,
    c0: usize,
    k_s: usize,
    tid: usize,
    pivot_eps: F,
    #[comptime] use_plane: bool,
    #[comptime] write_row_src: bool,
    #[comptime] max_k: usize,
    #[comptime] smem_stride: usize,
) -> u32 {
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    if comptime!(use_plane) {
        let mut sing_out = 0u32;
        if tid < 32usize {
            let mut my_piv = tid as u32;
            let mut row_src = tid as u32;
            let mut sing0 = 0u32;
            let mut k = 0usize;
            while k < k_s {
                let k_safe = if k < max_k { k } else { 0usize };
                let col_k_val = if tid < k_s {
                    s_f11[k_safe * smem_stride + tid]
                } else {
                    zero
                };
                let v = if tid >= k && tid < k_s {
                    F::abs(col_k_val)
                } else {
                    F::new(-1.0_f32)
                };
                let best = plane_max(v);
                let cand = if tid >= k && tid < k_s && v == best {
                    tid as u32
                } else {
                    k_s as u32
                };
                let piv_raw = plane_min(cand) as usize;
                let piv = if piv_raw < k_s { piv_raw } else { k };
                if tid == k {
                    my_piv = piv as u32;
                }
                let diag_raw = plane_shuffle(col_k_val, piv as u32);
                let perturbed = pivot_eps > zero && best < pivot_eps;
                let diag_pert = if perturbed {
                    if diag_raw >= zero {
                        pivot_eps
                    } else {
                        -pivot_eps
                    }
                } else {
                    zero
                };
                let mut inv0 = zero;
                if tid == 0 {
                    if perturbed {
                        inv0 = one / diag_pert;
                    } else if best == zero {
                        inv0 = zero;
                        sing0 = (c0 + k + 1) as u32;
                    } else {
                        inv0 = one / diag_raw;
                    }
                }
                let inv_d = plane_shuffle(inv0, 0u32);
                if piv != k {
                    if comptime!(write_row_src) {
                        let rk = plane_shuffle(row_src, k as u32);
                        let rp = plane_shuffle(row_src, piv as u32);
                        if tid == k {
                            row_src = rp;
                        } else if tid == piv {
                            row_src = rk;
                        }
                    }
                    let mut c = 0usize;
                    while c < k_s {
                        let val = if tid < k_s {
                            s_f11[c * smem_stride + tid]
                        } else {
                            zero
                        };
                        let vk = plane_shuffle(val, k as u32);
                        let vp = plane_shuffle(val, piv as u32);
                        if tid == k {
                            s_f11[c * smem_stride + tid] =
                                if perturbed && c == k { diag_pert } else { vp };
                        } else if tid == piv {
                            s_f11[c * smem_stride + tid] = vk;
                        }
                        c += 1;
                    }
                } else if perturbed && tid == k {
                    s_f11[k_safe * smem_stride + k_safe] = diag_pert;
                }

                if inv_d != zero {
                    let a_tk = if tid > k && tid < k_s {
                        s_f11[k_safe * smem_stride + tid]
                    } else {
                        zero
                    };
                    let l_ik = a_tk * inv_d;
                    if tid > k && tid < k_s {
                        s_f11[k_safe * smem_stride + tid] = l_ik;
                    }
                    let mut c = k + 1;
                    while c < k_s {
                        let cur_val = if tid < k_s {
                            s_f11[c * smem_stride + tid]
                        } else {
                            zero
                        };
                        let u_kc = plane_shuffle(cur_val, k as u32);
                        if tid > k && tid < k_s {
                            s_f11[c * smem_stride + tid] = cur_val - l_ik * u_kc;
                        }
                        c += 1;
                    }
                }
                k += 1;
            }
            if tid < k_s {
                s_piv[tid] = my_piv;
                if comptime!(write_row_src) {
                    s_row_src[tid] = row_src;
                }
            }
            if tid == 0 {
                s_ctrl[1] = sing0;
            }
            sing_out = plane_shuffle(sing0, 0u32);
        }
        sing_out
    } else {
        let mut k = 0usize;
        while k < k_s {
            let k_safe = if k < max_k { k } else { 0usize };
            if tid == 0 {
                let mut p_best = k;
                let mut best = F::new(-1.0_f32);
                let mut r = k;
                while r < k_s {
                    let r_safe = if r < max_k { r } else { 0usize };
                    let v = F::abs(s_f11[k_safe * smem_stride + r_safe]);
                    if v > best {
                        best = v;
                        p_best = r;
                    }
                    r += 1;
                }
                let p_safe = if p_best < max_k { p_best } else { 0usize };
                s_piv[k_safe] = p_best as u32;
                s_ctrl[0] = p_best as u32;
                let mut diag = s_f11[k_safe * smem_stride + p_safe];
                if pivot_eps > zero && best < pivot_eps {
                    diag = if diag >= zero { pivot_eps } else { -pivot_eps };
                    s_f11[k_safe * smem_stride + p_safe] = diag;
                    s_inv[0] = one / diag;
                } else if best == zero {
                    s_inv[0] = zero;
                    s_ctrl[1] = (c0 + k + 1) as u32;
                } else {
                    s_inv[0] = one / diag;
                }
            }
            sync_cube();
            let piv = s_ctrl[0] as usize;
            let inv_d = s_inv[0];
            let piv_safe = if piv < max_k { piv } else { 0usize };
            if piv != k && tid < k_s {
                let tmp = s_f11[tid * smem_stride + k_safe];
                s_f11[tid * smem_stride + k_safe] = s_f11[tid * smem_stride + piv_safe];
                s_f11[tid * smem_stride + piv_safe] = tmp;
            }
            sync_cube();

            if inv_d != zero && tid > k && tid < k_s {
                let l_ik = s_f11[k_safe * smem_stride + tid] * inv_d;
                s_f11[k_safe * smem_stride + tid] = l_ik;
                let mut c = k + 1;
                while c < k_s {
                    let u_kc = s_f11[c * smem_stride + k_safe];
                    s_f11[c * smem_stride + tid] -= l_ik * u_kc;
                    c += 1;
                }
            }
            sync_cube();
            k += 1;
        }
        s_ctrl[1]
    }
}

/// Fused shared-memory batched LU panel kernel for small supernodes (`ncols <= 32`):
/// 1. Factors $P_s F_{11} = L_{11} U_{11}$ in SMEM (`32 x 33`) with warp-accelerated partial pivoting.
/// 2. Solves $L_{11} U_{12} = P_s F_{12}$ in SMEM (`32 x 33` column scratch) and writes `u_values`.
/// 3. Solves $L_{21} U_{11} = F_{21}$ in-place in `l_values` (if `m_off > 0`).
///
/// One 32-thread CTA per supernode; `~17 KB` SMEM in `f64` (`<= 32 KB` Metal limit).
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
    #[comptime] use_plane: bool,
    #[comptime] num_threads: usize,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let s = snode_ids[idx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let u_off = snode_meta[s * 8 + 4] as usize;
    let m_off = m_s - k_s;

    let mut s_f11 = Shared::<[F]>::new_slice(comptime!(LU_SMALL_SNODE_COLS * LU_SMALL_SMEM_STRIDE));
    let mut s_buf = Shared::<[F]>::new_slice(comptime!(num_threads * LU_SMALL_SMEM_STRIDE));
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(LU_SMALL_SNODE_COLS));
    let mut s_ctrl = Shared::<[u32]>::new_slice(2usize);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);
    let mut s_dummy = Shared::<[u32]>::new_slice(1usize);

    if tid < k_s {
        let mut c = 0usize;
        while c < k_s {
            s_f11[c * LU_SMALL_SMEM_STRIDE + tid] = l_values[l_off + tid + c * m_s];
            c += 1;
        }
    }
    if comptime!(!use_plane) {
        if tid < 2 {
            s_ctrl[tid] = 0u32;
        }
        sync_cube();
    }

    let singular = smem_lu_factorize_32(
        &mut s_f11,
        &mut s_piv,
        &mut s_ctrl,
        &mut s_inv,
        &mut s_dummy,
        c0,
        k_s,
        tid,
        pivot_eps,
        use_plane,
        false,
        LU_SMALL_SNODE_COLS,
        LU_SMALL_SMEM_STRIDE,
    );

    if tid < k_s {
        pivots[c0 + tid] = s_piv[tid];
        let mut c = 0usize;
        while c < k_s {
            l_values[l_off + tid + c * m_s] = s_f11[c * LU_SMALL_SMEM_STRIDE + tid];
            c += 1;
        }
        if singular == 0u32 {
            s_f11[tid * LU_SMALL_SMEM_STRIDE + tid] =
                F::new(1.0_f32) / s_f11[tid * LU_SMALL_SMEM_STRIDE + tid];
        }
    }
    if tid == 0 && singular != 0u32 {
        status[0] = singular as i32;
    }
    sync_cube();

    if s_ctrl[1] == 0u32 && m_off > 0 {
        // 2. Solve L_11 * U_12 = P_s * F_12 using SMEM column buffer `s_buf` (zero global RMW).
        let mut col = tid;
        while col < m_off {
            let base = u_off + col * k_s;
            let sb = tid * LU_SMALL_SMEM_STRIDE;
            let mut r0 = 0usize;
            while r0 < k_s {
                s_buf[sb + r0] = u_values[base + r0];
                r0 += 1;
            }
            let mut step = 0usize;
            while step < k_s {
                let p = s_piv[step] as usize;
                if p != step {
                    let tmp = s_buf[sb + step];
                    s_buf[sb + step] = s_buf[sb + p];
                    s_buf[sb + p] = tmp;
                }
                step += 1;
            }
            let mut r = 0usize;
            while r < k_s {
                let mut sum = s_buf[sb + r];
                let mut j = 0usize;
                while j < r {
                    sum -= s_f11[j * LU_SMALL_SMEM_STRIDE + r] * s_buf[sb + j];
                    j += 1;
                }
                s_buf[sb + r] = sum;
                u_values[base + r] = sum;
                r += 1;
            }
            col += num_threads;
        }

        // 3. Solve L_21 * U_11 = F_21 (1 thread per off-diagonal row, buffered in SMEM `s_buf`).
        let mut r = tid;
        while r < m_off {
            let row_idx = k_s + r;
            let sb = tid * LU_SMALL_SMEM_STRIDE;
            let mut c0_l = 0usize;
            while c0_l < k_s {
                s_buf[sb + c0_l] = l_values[l_off + row_idx + c0_l * m_s];
                c0_l += 1;
            }
            let mut c = 0usize;
            while c < k_s {
                let mut sum = s_buf[sb + c];
                let mut j = 0usize;
                while j < c {
                    sum -= s_buf[sb + j] * s_f11[c * LU_SMALL_SMEM_STRIDE + j];
                    j += 1;
                }
                let val = sum * s_f11[c * LU_SMALL_SMEM_STRIDE + c];
                s_buf[sb + c] = val;
                l_values[l_off + row_idx + c * m_s] = val;
                c += 1;
            }
            r += num_threads;
        }
    }
}

/// Fused level-batched extend-add + CB zero + small-supernode panel (`k_s <= 32`) + optional
/// in-CTA Schur complement (`fuse_schur` when `max_moff <= 64`).
///
/// Packs `[parent_meta (3 * num_snodes) | child_ids]` into `ext_tables` to stay at strictly 8
/// storage buffers (`<= 8` WebGPU limit) and `<= 26 KB` SMEM at 64 threads (`<= 32 KB` Metal)
/// or `<= 43 KB` SMEM at 128 threads (`<= 48 KB` CUDA/Vulkan).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_lu_small_ext_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    u_values: &mut [F],
    cb: &mut [F],
    pivots: &mut [u32],
    status: &mut [i32],
    snode_meta: &[u32],
    rel_maps: &[u32],
    ext_tables: &[u32], // [parent_meta (3 * num_snodes) | child_ids]
    num_snodes: u32,
    children_base_u32: u32,
    pivot_eps: InputScalar,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
    #[comptime] num_threads: usize,
    #[comptime] fuse_schur: bool,
    #[comptime] max_k: usize,
    #[comptime] use_4x4: bool,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let children_base = children_base_u32 as usize;
    let smem_stride = comptime!(max_k + 1usize);

    let w0 = ext_tables[idx * 3];
    let cb_touched = (w0 & 0x8000_0000u32) != 0u32;
    let s = (w0 & 0x7fff_ffffu32) as usize;
    let c_start = ext_tables[idx * 3 + 1] as usize;
    let c_end = ext_tables[idx * 3 + 2] as usize;

    let sbase = if s * 8 + 7 < snode_meta.len() {
        s * 8
    } else {
        0usize
    };
    let c0 = snode_meta[sbase] as usize;
    let k_s = snode_meta[sbase + 1] as usize;
    let m_s = snode_meta[sbase + 2] as usize;
    let l_off = snode_meta[sbase + 3] as usize;
    let u_off = snode_meta[sbase + 4] as usize;
    let cb_off = snode_meta[sbase + 5] as usize;
    let m_off = m_s - k_s;

    let l_buf_base = comptime!(if fuse_schur && max_k <= 16usize {
        LU_SMALL_CB_MOFF_K16
    } else {
        64usize
    });
    let preload_ul = comptime!(fuse_schur && use_plane && num_threads >= 128usize);
    let mut s_f11 = Shared::<[F]>::new_slice(comptime!(max_k * smem_stride));
    let mut s_buf = Shared::<[F]>::new_slice(comptime!(if !fuse_schur
        && use_plane
        && num_threads >= 256usize
    {
        (if max_k <= 16usize { 128usize } else { 96usize }) * smem_stride
    } else if fuse_schur && max_k <= 16usize && num_threads >= 128usize {
        (2usize * LU_SMALL_CB_MOFF_K16) * smem_stride
    } else {
        num_threads * smem_stride
    }));
    let mut s_rel = Shared::<[u32]>::new_slice(comptime!(LU_PARENT_EXTEND_MAX_MOFF));
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(max_k));
    let mut s_ctrl = Shared::<[u32]>::new_slice(2usize);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    // 1. Preload F_11 (and U_12 + L_21 when `preload_ul`) into SMEM and zero CB_s when touched.
    if comptime!(num_threads >= 128usize) {
        let mut lc = tid >> 5usize;
        let r = tid & 31usize;
        let nwarps = comptime!(num_threads >> 5usize);
        while lc < k_s {
            if r < k_s {
                s_f11[lc * smem_stride + r] = l_values[l_off + r + lc * m_s];
            }
            lc += nwarps;
        }
    } else if tid < k_s {
        let mut c = 0usize;
        while c < k_s {
            s_f11[c * smem_stride + tid] = l_values[l_off + tid + c * m_s];
            c += 1;
        }
    }
    if comptime!(preload_ul) {
        if m_off > 0usize {
            let u_elems = k_s * m_off;
            let mut ui = tid;
            while ui < u_elems {
                s_buf[ui] = u_values[u_off + ui];
                ui += num_threads;
            }
            let mut r_l = tid;
            while r_l < m_off {
                let row_idx = k_s + r_l;
                let sb = (l_buf_base + r_l) * smem_stride;
                let mut c = 0usize;
                while c < k_s {
                    s_buf[sb + c] = l_values[l_off + row_idx + c * m_s];
                    c += 1;
                }
                r_l += num_threads;
            }
        }
    }
    if comptime!(!use_plane) {
        if tid < 2 {
            s_ctrl[tid] = 0u32;
        }
    }
    if cb_touched && m_off > 0usize {
        let total = m_off * m_off;
        let mut zi = tid;
        while zi < total {
            cb[cb_off + zi] = zero;
            zi += num_threads;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
    }
    sync_cube();

    // 2. Extend-add all children (`m_off_c <= 128`): F_11 (and U_12/L_21 when `preload_ul`)
    //    accumulate directly in SMEM, eliminating global RMWs and subsequent reload passes.
    let mut e = c_start;
    while e < c_end {
        let e_raw = children_base + e;
        let e_safe = if e_raw < ext_tables.len() {
            e_raw
        } else {
            0usize
        };
        let child = ext_tables[e_safe] as usize;
        let cbase = if child * 8 + 7 < snode_meta.len() {
            child * 8
        } else {
            0usize
        };
        let c_ncols = snode_meta[cbase + 1] as usize;
        let c_nrows = snode_meta[cbase + 2] as usize;
        let c_cb_off = snode_meta[cbase + 5] as usize;
        let c_rel_off = snode_meta[cbase + 7] as usize;
        let m_off_c = c_nrows - c_ncols;

        let mut ri = tid;
        while ri < m_off_c && ri < LU_PARENT_EXTEND_MAX_MOFF {
            s_rel[ri] = rel_maps[c_rel_off + ri];
            ri += num_threads;
        }
        sync_cube();

        if m_off_c <= 16usize {
            let p = tid & 15usize;
            let mut q = tid >> 4usize;
            let q_step = comptime!(num_threads >> 4);
            while q < m_off_c {
                if p < m_off_c {
                    let val = cb[c_cb_off + p + q * m_off_c];
                    let r_p = s_rel[p] as usize;
                    let c_p = s_rel[q] as usize;
                    if c_p < k_s {
                        if r_p < k_s {
                            s_f11[c_p * smem_stride + r_p] += val;
                        } else if comptime!(preload_ul) {
                            s_buf[(l_buf_base + (r_p - k_s)) * smem_stride + c_p] += val;
                        } else {
                            l_values[l_off + r_p + c_p * m_s] += val;
                        }
                    } else if r_p < k_s {
                        if comptime!(preload_ul) {
                            s_buf[(c_p - k_s) * k_s + r_p] += val;
                        } else {
                            u_values[u_off + r_p + (c_p - k_s) * k_s] += val;
                        }
                    } else {
                        cb[cb_off + (r_p - k_s) + (c_p - k_s) * m_off] += val;
                    }
                }
                q += q_step;
            }
        } else {
            let lane = tid & 31usize;
            let warp = tid >> 5usize;
            let nwarps = comptime!(num_threads >> 5);
            let mut q = warp;
            while q < m_off_c {
                let q_safe = if q < LU_PARENT_EXTEND_MAX_MOFF {
                    q
                } else {
                    0usize
                };
                let c_p = s_rel[q_safe] as usize;
                let c_col = c_cb_off + q * m_off_c;
                let mut p = lane;
                if c_p < k_s {
                    let f_col = c_p * smem_stride;
                    let dst_col = l_off + c_p * m_s;
                    while p < m_off_c {
                        let p_safe = if p < LU_PARENT_EXTEND_MAX_MOFF {
                            p
                        } else {
                            0usize
                        };
                        let r_p = s_rel[p_safe] as usize;
                        let val = cb[c_col + p];
                        if r_p < k_s {
                            s_f11[f_col + r_p] += val;
                        } else if comptime!(preload_ul) {
                            s_buf[(l_buf_base + (r_p - k_s)) * smem_stride + c_p] += val;
                        } else {
                            l_values[dst_col + r_p] += val;
                        }
                        p += 32usize;
                    }
                } else {
                    let u_rel = (c_p - k_s) * k_s;
                    let u_col = u_off + u_rel;
                    let cb_col = cb_off + (c_p - k_s) * m_off;
                    while p < m_off_c {
                        let p_safe = if p < LU_PARENT_EXTEND_MAX_MOFF {
                            p
                        } else {
                            0usize
                        };
                        let r_p = s_rel[p_safe] as usize;
                        let val = cb[c_col + p];
                        if r_p < k_s {
                            if comptime!(preload_ul) {
                                s_buf[u_rel + r_p] += val;
                            } else {
                                u_values[u_col + r_p] += val;
                            }
                        } else {
                            cb[cb_col + (r_p - k_s)] += val;
                        }
                        p += 32usize;
                    }
                }
                q += nwarps;
            }
        }
        if comptime!(need_storage_sync) {
            if comptime!(!preload_ul) || (cb_touched && m_off > 0usize) {
                sync_storage();
            }
        }
        sync_cube();
        e += 1;
    }

    // 3. Factor F_11 in SMEM with partial pivoting (preload U_12 on warps 1.. for 64-thread fuse_schur).
    if comptime!(use_plane && fuse_schur && !preload_ul && num_threads >= 64usize) {
        if m_off > 0usize && tid >= 32usize {
            let u_elems = k_s * m_off;
            let mut ui = tid - 32usize;
            while ui < u_elems {
                s_buf[ui] = u_values[u_off + ui];
                ui += comptime!(num_threads - 32usize);
            }
        }
    }

    let singular = smem_lu_factorize_32(
        &mut s_f11,
        &mut s_piv,
        &mut s_ctrl,
        &mut s_inv,
        &mut s_rel,
        c0,
        k_s,
        tid,
        pivot_eps,
        use_plane,
        use_plane,
        max_k,
        smem_stride,
    );

    if tid < k_s {
        pivots[c0 + tid] = s_piv[tid];
        let mut c = 0usize;
        while c < k_s {
            l_values[l_off + tid + c * m_s] = s_f11[c * smem_stride + tid];
            c += 1;
        }
        if singular == 0u32 {
            s_f11[tid * smem_stride + tid] = one / s_f11[tid * smem_stride + tid];
        }
    }
    if tid == 0 && singular != 0u32 {
        status[0] = singular as i32;
    }
    if comptime!(fuse_schur && (!use_plane || num_threads < 64usize)) {
        if singular == 0u32 && m_off > 0usize {
            // Coalesced load of full U_12 (`k_s * m_off <= 64 * max_k < 64 * smem_stride`) into
            // `s_buf[0 .. k_s * m_off]` before the existing barrier (zero extra sync_cube).
            let u_elems = k_s * m_off;
            let mut ui = tid;
            while ui < u_elems {
                s_buf[ui] = u_values[u_off + ui];
                ui += num_threads;
            }
        }
    }
    sync_cube();
    let do_off = s_ctrl[1] == 0u32 && m_off > 0usize;

    // 4. Solve U_12, L_21, and (when `fuse_schur`, m_off <= 64) compute Schur complement in-CTA.
    if comptime!(fuse_schur) {
        if comptime!(num_threads >= 128) {
            if do_off {
                // Threads 0..63 solve U_12 in-place in `s_buf[0..m_off*k_s]` while threads 64..127
                // simultaneously solve L_21 in `s_buf[l_buf_base*smem_stride..]` + l_values.
                if tid < 64usize {
                    if comptime!(use_plane) {
                        let lane = tid & 31usize;
                        let warp = tid >> 5usize;
                        if comptime!(max_k <= 16usize) {
                            let half = lane >> 4usize;
                            let r = lane & 15usize;
                            let half_base = half << 4usize;
                            let has_r = r < k_s;
                            let sr = if has_r { s_rel[r] as usize } else { 0usize };
                            let mut base_col = warp * 4usize;
                            while base_col < m_off {
                                let col0 = base_col + half * 2usize;
                                let col1 = col0 + 1usize;
                                let has_c0 = col0 < m_off;
                                let has_c1 = col1 < m_off;
                                let sb0 = if has_c0 { col0 * k_s } else { 0usize };
                                let sb1 = if has_c1 { col1 * k_s } else { 0usize };
                                let mut v0 = if has_c0 && has_r {
                                    s_buf[sb0 + sr]
                                } else {
                                    zero
                                };
                                let mut v1 = if has_c1 && has_r {
                                    s_buf[sb1 + sr]
                                } else {
                                    zero
                                };
                                let mut j = 0usize;
                                while j < k_s {
                                    let vj0 = plane_shuffle(v0, (half_base + j) as u32);
                                    let vj1 = plane_shuffle(v1, (half_base + j) as u32);
                                    if r > j && has_r {
                                        let l = s_f11[j * smem_stride + r];
                                        v0 -= l * vj0;
                                        v1 -= l * vj1;
                                    }
                                    j += 1;
                                }
                                if has_c0 && has_r {
                                    s_buf[sb0 + r] = v0;
                                    u_values[u_off + sb0 + r] = v0;
                                }
                                if has_c1 && has_r {
                                    s_buf[sb1 + r] = v1;
                                    u_values[u_off + sb1 + r] = v1;
                                }
                                base_col += 8usize;
                            }
                        } else {
                            let r = lane;
                            let has_r = r < k_s;
                            let sr = if has_r { s_rel[r] as usize } else { 0usize };
                            let mut col0 = warp * 2usize;
                            while col0 < m_off {
                                let col1 = col0 + 1usize;
                                let has_c1 = col1 < m_off;
                                let sb0 = col0 * k_s;
                                let sb1 = if has_c1 { col1 * k_s } else { 0usize };
                                let mut v0 = if has_r { s_buf[sb0 + sr] } else { zero };
                                let mut v1 = if has_c1 && has_r {
                                    s_buf[sb1 + sr]
                                } else {
                                    zero
                                };
                                let mut j = 0usize;
                                while j < k_s {
                                    let vj0 = plane_shuffle(v0, j as u32);
                                    let vj1 = plane_shuffle(v1, j as u32);
                                    if r > j && has_r {
                                        let l = s_f11[j * smem_stride + r];
                                        v0 -= l * vj0;
                                        v1 -= l * vj1;
                                    }
                                    j += 1;
                                }
                                if has_r {
                                    s_buf[sb0 + r] = v0;
                                    u_values[u_off + sb0 + r] = v0;
                                    if has_c1 {
                                        s_buf[sb1 + r] = v1;
                                        u_values[u_off + sb1 + r] = v1;
                                    }
                                }
                                col0 += 4usize;
                            }
                        }
                    } else {
                        let mut col = tid;
                        while col < m_off {
                            let sb = col * k_s;
                            let mut step = 0usize;
                            while step < k_s {
                                let pv = s_piv[step] as usize;
                                if pv != step && pv < k_s {
                                    let tmp = s_buf[sb + step];
                                    s_buf[sb + step] = s_buf[sb + pv];
                                    s_buf[sb + pv] = tmp;
                                }
                                step += 1;
                            }
                            let mut r = 0usize;
                            while r < k_s {
                                let mut sum = s_buf[sb + r];
                                let mut j = 0usize;
                                while j < r {
                                    sum -= s_f11[j * smem_stride + r] * s_buf[sb + j];
                                    j += 1;
                                }
                                s_buf[sb + r] = sum;
                                r += 1;
                            }
                            col += 64usize;
                        }
                    }
                } else {
                    let mut r_l = tid - 64usize;
                    while r_l < m_off {
                        let row_idx = k_s + r_l;
                        let sb = (l_buf_base + r_l) * smem_stride;
                        let mut c = 0usize;
                        while c < k_s {
                            let mut s0 = if comptime!(use_plane) {
                                s_buf[sb + c]
                            } else {
                                l_values[l_off + row_idx + c * m_s]
                            };
                            let mut s1 = zero;
                            let mut s2 = zero;
                            let mut s3 = zero;
                            let fc = c * smem_stride;
                            let mut j = 0usize;
                            while j + 4usize <= c {
                                s0 -= s_buf[sb + j] * s_f11[fc + j];
                                s1 -= s_buf[sb + j + 1usize] * s_f11[fc + j + 1usize];
                                s2 -= s_buf[sb + j + 2usize] * s_f11[fc + j + 2usize];
                                s3 -= s_buf[sb + j + 3usize] * s_f11[fc + j + 3usize];
                                j += 4usize;
                            }
                            while j < c {
                                s0 -= s_buf[sb + j] * s_f11[fc + j];
                                j += 1;
                            }
                            let val = ((s0 + s1) + (s2 + s3)) * s_f11[fc + c];
                            s_buf[sb + c] = val;
                            l_values[l_off + row_idx + c * m_s] = val;
                            c += 1;
                        }
                        r_l += 64usize;
                    }
                }
            }
        } else if do_off {
            // 64 threads: solve U_12 in-place in `s_buf[0..m_off*k_s]`, L_21 in-place in l_values.
            if tid < m_off {
                let sb = tid * k_s;
                let mut step = 0usize;
                while step < k_s {
                    let pv = s_piv[step] as usize;
                    if pv != step && pv < k_s {
                        let tmp = s_buf[sb + step];
                        s_buf[sb + step] = s_buf[sb + pv];
                        s_buf[sb + pv] = tmp;
                    }
                    step += 1;
                }
                let mut r = 0usize;
                while r < k_s {
                    let mut sum = s_buf[sb + r];
                    let mut j = 0usize;
                    while j < r {
                        sum -= s_f11[j * smem_stride + r] * s_buf[sb + j];
                        j += 1;
                    }
                    s_buf[sb + r] = sum;
                    r += 1;
                }
                let row_idx = k_s + tid;
                let mut c = 0usize;
                while c < k_s {
                    let mut sum = l_values[l_off + row_idx + c * m_s];
                    let mut j = 0usize;
                    while j < c {
                        sum -= l_values[l_off + row_idx + j * m_s] * s_f11[c * smem_stride + j];
                        j += 1;
                    }
                    l_values[l_off + row_idx + c * m_s] = sum * s_f11[c * smem_stride + c];
                    c += 1;
                }
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();

        if do_off {
            // Coalesced store of solved U_12 back to global memory (already stored in use_plane>=128).
            if comptime!(!use_plane || num_threads < 128usize) {
                let u_elems = k_s * m_off;
                let mut ui = tid;
                while ui < u_elems {
                    u_values[u_off + ui] = s_buf[ui];
                    ui += num_threads;
                }
            }

            if comptime!(num_threads >= 128) {
                // 2x4 (m_off <= 32) / 4x4 (m_off > 32) register-blocked Schur complement
                // CB_s -= L_21 * U_12 across 16x8 threads (100% coalesced global CB writes).
                let tx = tid & 15usize;
                let ty = tid >> 4usize;
                if m_off <= 32usize {
                    let r0 = tx;
                    let r1 = tx + 16usize;
                    let c0 = ty;
                    let c1 = ty + 8usize;
                    let c2 = ty + 16usize;
                    let c3 = ty + 24usize;
                    let has_r0 = r0 < m_off;
                    let has_r1 = r1 < m_off;
                    let has_c0 = c0 < m_off;
                    let has_c1 = c1 < m_off;
                    let has_c2 = c2 < m_off;
                    let has_c3 = c3 < m_off;
                    let lb0 = (l_buf_base + if has_r0 { r0 } else { 0usize }) * smem_stride;
                    let lb1 = (l_buf_base + if has_r1 { r1 } else { 0usize }) * smem_stride;
                    let ub0 = if has_c0 { c0 * k_s } else { 0usize };
                    let ub1 = if has_c1 { c1 * k_s } else { 0usize };
                    let ub2 = if has_c2 { c2 * k_s } else { 0usize };
                    let ub3 = if has_c3 { c3 * k_s } else { 0usize };
                    let mut a00 = zero;
                    let mut a10 = zero;
                    let mut a01 = zero;
                    let mut a11 = zero;
                    let mut a02 = zero;
                    let mut a12 = zero;
                    let mut a03 = zero;
                    let mut a13 = zero;
                    let mut kk = 0usize;
                    while kk < k_s {
                        let l0 = s_buf[lb0 + kk];
                        let l1 = s_buf[lb1 + kk];
                        let u0 = s_buf[ub0 + kk];
                        let u1 = s_buf[ub1 + kk];
                        let u2 = s_buf[ub2 + kk];
                        let u3 = s_buf[ub3 + kk];
                        a00 += l0 * u0;
                        a10 += l1 * u0;
                        a01 += l0 * u1;
                        a11 += l1 * u1;
                        a02 += l0 * u2;
                        a12 += l1 * u2;
                        a03 += l0 * u3;
                        a13 += l1 * u3;
                        kk += 1;
                    }
                    if cb_touched {
                        if has_c0 {
                            let off = cb_off + c0 * m_off;
                            if has_r0 {
                                cb[off + r0] -= a00;
                            }
                            if has_r1 {
                                cb[off + r1] -= a10;
                            }
                        }
                        if has_c1 {
                            let off = cb_off + c1 * m_off;
                            if has_r0 {
                                cb[off + r0] -= a01;
                            }
                            if has_r1 {
                                cb[off + r1] -= a11;
                            }
                        }
                        if has_c2 {
                            let off = cb_off + c2 * m_off;
                            if has_r0 {
                                cb[off + r0] -= a02;
                            }
                            if has_r1 {
                                cb[off + r1] -= a12;
                            }
                        }
                        if has_c3 {
                            let off = cb_off + c3 * m_off;
                            if has_r0 {
                                cb[off + r0] -= a03;
                            }
                            if has_r1 {
                                cb[off + r1] -= a13;
                            }
                        }
                    } else {
                        if has_c0 {
                            let off = cb_off + c0 * m_off;
                            if has_r0 {
                                cb[off + r0] = zero - a00;
                            }
                            if has_r1 {
                                cb[off + r1] = zero - a10;
                            }
                        }
                        if has_c1 {
                            let off = cb_off + c1 * m_off;
                            if has_r0 {
                                cb[off + r0] = zero - a01;
                            }
                            if has_r1 {
                                cb[off + r1] = zero - a11;
                            }
                        }
                        if has_c2 {
                            let off = cb_off + c2 * m_off;
                            if has_r0 {
                                cb[off + r0] = zero - a02;
                            }
                            if has_r1 {
                                cb[off + r1] = zero - a12;
                            }
                        }
                        if has_c3 {
                            let off = cb_off + c3 * m_off;
                            if has_r0 {
                                cb[off + r0] = zero - a03;
                            }
                            if has_r1 {
                                cb[off + r1] = zero - a13;
                            }
                        }
                    }
                } else if comptime!(use_4x4) {
                    let mut c_base = 0usize;
                    while c_base < m_off {
                        let c0 = c_base + ty;
                        let c1 = c0 + 8usize;
                        let c2 = c0 + 16usize;
                        let c3 = c0 + 24usize;
                        let has_c0 = c0 < m_off;
                        let has_c1 = c1 < m_off;
                        let has_c2 = c2 < m_off;
                        let has_c3 = c3 < m_off;
                        let ub0 = if has_c0 { c0 * k_s } else { 0usize };
                        let ub1 = if has_c1 { c1 * k_s } else { 0usize };
                        let ub2 = if has_c2 { c2 * k_s } else { 0usize };
                        let ub3 = if has_c3 { c3 * k_s } else { 0usize };
                        let mut r_base = 0usize;
                        while r_base < m_off {
                            let r0 = r_base + tx;
                            let r1 = r0 + 16usize;
                            let r2 = r0 + 32usize;
                            let r3 = r0 + 48usize;
                            let has_r0 = r0 < m_off;
                            let has_r1 = r1 < m_off;
                            let has_r2 = r2 < m_off;
                            let has_r3 = r3 < m_off;
                            let lb0 = (l_buf_base + if has_r0 { r0 } else { 0usize }) * smem_stride;
                            let lb1 = (l_buf_base + if has_r1 { r1 } else { 0usize }) * smem_stride;
                            let lb2 = (l_buf_base + if has_r2 { r2 } else { 0usize }) * smem_stride;
                            let lb3 = (l_buf_base + if has_r3 { r3 } else { 0usize }) * smem_stride;
                            let mut a00 = zero;
                            let mut a10 = zero;
                            let mut a20 = zero;
                            let mut a30 = zero;
                            let mut a01 = zero;
                            let mut a11 = zero;
                            let mut a21 = zero;
                            let mut a31 = zero;
                            let mut a02 = zero;
                            let mut a12 = zero;
                            let mut a22 = zero;
                            let mut a32 = zero;
                            let mut a03 = zero;
                            let mut a13 = zero;
                            let mut a23 = zero;
                            let mut a33 = zero;
                            let mut kk = 0usize;
                            while kk < k_s {
                                let l0 = s_buf[lb0 + kk];
                                let l1 = s_buf[lb1 + kk];
                                let l2 = s_buf[lb2 + kk];
                                let l3 = s_buf[lb3 + kk];
                                let u0 = s_buf[ub0 + kk];
                                let u1 = s_buf[ub1 + kk];
                                let u2 = s_buf[ub2 + kk];
                                let u3 = s_buf[ub3 + kk];
                                a00 += l0 * u0;
                                a10 += l1 * u0;
                                a20 += l2 * u0;
                                a30 += l3 * u0;
                                a01 += l0 * u1;
                                a11 += l1 * u1;
                                a21 += l2 * u1;
                                a31 += l3 * u1;
                                a02 += l0 * u2;
                                a12 += l1 * u2;
                                a22 += l2 * u2;
                                a32 += l3 * u2;
                                a03 += l0 * u3;
                                a13 += l1 * u3;
                                a23 += l2 * u3;
                                a33 += l3 * u3;
                                kk += 1;
                            }
                            if cb_touched {
                                if has_c0 {
                                    let off = cb_off + c0 * m_off;
                                    if has_r0 {
                                        cb[off + r0] -= a00;
                                    }
                                    if has_r1 {
                                        cb[off + r1] -= a10;
                                    }
                                    if has_r2 {
                                        cb[off + r2] -= a20;
                                    }
                                    if has_r3 {
                                        cb[off + r3] -= a30;
                                    }
                                }
                                if has_c1 {
                                    let off = cb_off + c1 * m_off;
                                    if has_r0 {
                                        cb[off + r0] -= a01;
                                    }
                                    if has_r1 {
                                        cb[off + r1] -= a11;
                                    }
                                    if has_r2 {
                                        cb[off + r2] -= a21;
                                    }
                                    if has_r3 {
                                        cb[off + r3] -= a31;
                                    }
                                }
                                if has_c2 {
                                    let off = cb_off + c2 * m_off;
                                    if has_r0 {
                                        cb[off + r0] -= a02;
                                    }
                                    if has_r1 {
                                        cb[off + r1] -= a12;
                                    }
                                    if has_r2 {
                                        cb[off + r2] -= a22;
                                    }
                                    if has_r3 {
                                        cb[off + r3] -= a32;
                                    }
                                }
                                if has_c3 {
                                    let off = cb_off + c3 * m_off;
                                    if has_r0 {
                                        cb[off + r0] -= a03;
                                    }
                                    if has_r1 {
                                        cb[off + r1] -= a13;
                                    }
                                    if has_r2 {
                                        cb[off + r2] -= a23;
                                    }
                                    if has_r3 {
                                        cb[off + r3] -= a33;
                                    }
                                }
                            } else {
                                if has_c0 {
                                    let off = cb_off + c0 * m_off;
                                    if has_r0 {
                                        cb[off + r0] = zero - a00;
                                    }
                                    if has_r1 {
                                        cb[off + r1] = zero - a10;
                                    }
                                    if has_r2 {
                                        cb[off + r2] = zero - a20;
                                    }
                                    if has_r3 {
                                        cb[off + r3] = zero - a30;
                                    }
                                }
                                if has_c1 {
                                    let off = cb_off + c1 * m_off;
                                    if has_r0 {
                                        cb[off + r0] = zero - a01;
                                    }
                                    if has_r1 {
                                        cb[off + r1] = zero - a11;
                                    }
                                    if has_r2 {
                                        cb[off + r2] = zero - a21;
                                    }
                                    if has_r3 {
                                        cb[off + r3] = zero - a31;
                                    }
                                }
                                if has_c2 {
                                    let off = cb_off + c2 * m_off;
                                    if has_r0 {
                                        cb[off + r0] = zero - a02;
                                    }
                                    if has_r1 {
                                        cb[off + r1] = zero - a12;
                                    }
                                    if has_r2 {
                                        cb[off + r2] = zero - a22;
                                    }
                                    if has_r3 {
                                        cb[off + r3] = zero - a32;
                                    }
                                }
                                if has_c3 {
                                    let off = cb_off + c3 * m_off;
                                    if has_r0 {
                                        cb[off + r0] = zero - a03;
                                    }
                                    if has_r1 {
                                        cb[off + r1] = zero - a13;
                                    }
                                    if has_r2 {
                                        cb[off + r2] = zero - a23;
                                    }
                                    if has_r3 {
                                        cb[off + r3] = zero - a33;
                                    }
                                }
                            }
                            r_base += 64usize;
                        }
                        c_base += 32usize;
                    }
                } else {
                    let mut c_base = 0usize;
                    while c_base < m_off {
                        let c0 = c_base + ty;
                        let c1 = c0 + 8usize;
                        let c2 = c0 + 16usize;
                        let c3 = c0 + 24usize;
                        let has_c0 = c0 < m_off;
                        let has_c1 = c1 < m_off;
                        let has_c2 = c2 < m_off;
                        let has_c3 = c3 < m_off;
                        let ub0 = if has_c0 { c0 * k_s } else { 0usize };
                        let ub1 = if has_c1 { c1 * k_s } else { 0usize };
                        let ub2 = if has_c2 { c2 * k_s } else { 0usize };
                        let ub3 = if has_c3 { c3 * k_s } else { 0usize };
                        let mut r_base = 0usize;
                        while r_base < m_off {
                            let r0 = r_base + tx;
                            let r1 = r0 + 16usize;
                            let has_r0 = r0 < m_off;
                            let has_r1 = r1 < m_off;
                            let lb0 = (l_buf_base + if has_r0 { r0 } else { 0usize }) * smem_stride;
                            let lb1 = (l_buf_base + if has_r1 { r1 } else { 0usize }) * smem_stride;
                            let mut a00 = zero;
                            let mut a10 = zero;
                            let mut a01 = zero;
                            let mut a11 = zero;
                            let mut a02 = zero;
                            let mut a12 = zero;
                            let mut a03 = zero;
                            let mut a13 = zero;
                            let mut kk = 0usize;
                            while kk < k_s {
                                let l0 = s_buf[lb0 + kk];
                                let l1 = s_buf[lb1 + kk];
                                let u0 = s_buf[ub0 + kk];
                                let u1 = s_buf[ub1 + kk];
                                let u2 = s_buf[ub2 + kk];
                                let u3 = s_buf[ub3 + kk];
                                a00 += l0 * u0;
                                a10 += l1 * u0;
                                a01 += l0 * u1;
                                a11 += l1 * u1;
                                a02 += l0 * u2;
                                a12 += l1 * u2;
                                a03 += l0 * u3;
                                a13 += l1 * u3;
                                kk += 1;
                            }
                            if cb_touched {
                                if has_c0 {
                                    let off = cb_off + c0 * m_off;
                                    if has_r0 {
                                        cb[off + r0] -= a00;
                                    }
                                    if has_r1 {
                                        cb[off + r1] -= a10;
                                    }
                                }
                                if has_c1 {
                                    let off = cb_off + c1 * m_off;
                                    if has_r0 {
                                        cb[off + r0] -= a01;
                                    }
                                    if has_r1 {
                                        cb[off + r1] -= a11;
                                    }
                                }
                                if has_c2 {
                                    let off = cb_off + c2 * m_off;
                                    if has_r0 {
                                        cb[off + r0] -= a02;
                                    }
                                    if has_r1 {
                                        cb[off + r1] -= a12;
                                    }
                                }
                                if has_c3 {
                                    let off = cb_off + c3 * m_off;
                                    if has_r0 {
                                        cb[off + r0] -= a03;
                                    }
                                    if has_r1 {
                                        cb[off + r1] -= a13;
                                    }
                                }
                            } else {
                                if has_c0 {
                                    let off = cb_off + c0 * m_off;
                                    if has_r0 {
                                        cb[off + r0] = zero - a00;
                                    }
                                    if has_r1 {
                                        cb[off + r1] = zero - a10;
                                    }
                                }
                                if has_c1 {
                                    let off = cb_off + c1 * m_off;
                                    if has_r0 {
                                        cb[off + r0] = zero - a01;
                                    }
                                    if has_r1 {
                                        cb[off + r1] = zero - a11;
                                    }
                                }
                                if has_c2 {
                                    let off = cb_off + c2 * m_off;
                                    if has_r0 {
                                        cb[off + r0] = zero - a02;
                                    }
                                    if has_r1 {
                                        cb[off + r1] = zero - a12;
                                    }
                                }
                                if has_c3 {
                                    let off = cb_off + c3 * m_off;
                                    if has_r0 {
                                        cb[off + r0] = zero - a03;
                                    }
                                    if has_r1 {
                                        cb[off + r1] = zero - a13;
                                    }
                                }
                            }
                            r_base += 32usize;
                        }
                        c_base += 32usize;
                    }
                }
            } else {
                let mut r_s = tid;
                while r_s < m_off {
                    let row_idx = k_s + r_s;
                    let mut col = 0usize;
                    while col < m_off {
                        let has1 = col + 1 < m_off;
                        let has2 = col + 2 < m_off;
                        let has3 = col + 3 < m_off;
                        let b0 = col * k_s;
                        let b1 = if has1 { b0 + k_s } else { b0 };
                        let b2 = if has2 { b0 + 2 * k_s } else { b0 };
                        let b3 = if has3 { b0 + 3 * k_s } else { b0 };
                        let mut a0 = zero;
                        let mut a1 = zero;
                        let mut a2 = zero;
                        let mut a3 = zero;
                        let mut kk = 0usize;
                        while kk < k_s {
                            let lv = l_values[l_off + row_idx + kk * m_s];
                            a0 += lv * s_buf[b0 + kk];
                            a1 += lv * s_buf[b1 + kk];
                            a2 += lv * s_buf[b2 + kk];
                            a3 += lv * s_buf[b3 + kk];
                            kk += 1;
                        }
                        let dst0 = cb_off + r_s + col * m_off;
                        if cb_touched {
                            cb[dst0] -= a0;
                            if has1 {
                                cb[dst0 + m_off] -= a1;
                            }
                            if has2 {
                                cb[dst0 + 2 * m_off] -= a2;
                            }
                            if has3 {
                                cb[dst0 + 3 * m_off] -= a3;
                            }
                        } else {
                            cb[dst0] = zero - a0;
                            if has1 {
                                cb[dst0 + m_off] = zero - a1;
                            }
                            if has2 {
                                cb[dst0 + 2 * m_off] = zero - a2;
                            }
                            if has3 {
                                cb[dst0 + 3 * m_off] = zero - a3;
                            }
                        }
                        col += 4usize;
                    }
                    r_s += num_threads;
                }
            }
        }
    } else if do_off {
        let l_split = comptime!(if max_k <= 16usize { 128usize } else { 96usize });
        let l_warps = comptime!(l_split >> 5usize);
        if comptime!(use_plane) {
            // Zero-barrier register + plane_shuffle U_12 solve (`L_11 * U_12 = P_s * F_12`,
            // L_11 hot in s_f11, P_s row gather map prebuilt in s_rel[0..k_s]).
            // At 256 threads (8 warps), warps `l_warps..8` solve U_12 concurrently while warps
            // `0..l_warps` (96 or 128 threads) solve L_21 below.
            if comptime!(num_threads < 256usize) || tid >= l_split {
                let lane = tid & 31usize;
                let warp = tid >> 5usize;
                let u_warp = if comptime!(num_threads >= 256usize) {
                    warp - l_warps
                } else {
                    warp
                };
                let num_u_warps = comptime!(if num_threads >= 256usize {
                    (num_threads >> 5usize) - l_warps
                } else {
                    num_threads >> 5usize
                });
                if comptime!(max_k <= 16usize) {
                    let half = lane >> 4usize;
                    let r = lane & 15usize;
                    let half_base = half << 4usize;
                    let has_r = r < k_s;
                    let sr = if has_r { s_rel[r] as usize } else { 0usize };
                    let mut base_col = u_warp * 4usize;
                    while base_col < m_off {
                        let col0 = base_col + half * 2usize;
                        let col1 = col0 + 1usize;
                        let has_c0 = col0 < m_off;
                        let has_c1 = col1 < m_off;
                        let u_col0 = if has_c0 { u_off + col0 * k_s } else { 0usize };
                        let u_col1 = if has_c1 { u_off + col1 * k_s } else { 0usize };
                        let mut v0 = if has_c0 && has_r {
                            u_values[u_col0 + sr]
                        } else {
                            zero
                        };
                        let mut v1 = if has_c1 && has_r {
                            u_values[u_col1 + sr]
                        } else {
                            zero
                        };
                        let mut j = 0usize;
                        while j < k_s {
                            let vj0 = plane_shuffle(v0, (half_base + j) as u32);
                            let vj1 = plane_shuffle(v1, (half_base + j) as u32);
                            if r > j && has_r {
                                let l = s_f11[j * smem_stride + r];
                                v0 -= l * vj0;
                                v1 -= l * vj1;
                            }
                            j += 1;
                        }
                        if has_c0 && has_r {
                            u_values[u_col0 + r] = v0;
                        }
                        if has_c1 && has_r {
                            u_values[u_col1 + r] = v1;
                        }
                        base_col += comptime!(num_u_warps * 4usize);
                    }
                } else {
                    let r = lane;
                    let has_r = r < k_s;
                    let sr = if has_r { s_rel[r] as usize } else { 0usize };
                    let mut col0 = u_warp * 2usize;
                    while col0 < m_off {
                        let col1 = col0 + 1usize;
                        let has_c1 = col1 < m_off;
                        let u_col0 = u_off + col0 * k_s;
                        let u_col1 = if has_c1 { u_off + col1 * k_s } else { 0usize };
                        let mut v0 = if has_r { u_values[u_col0 + sr] } else { zero };
                        let mut v1 = if has_c1 && has_r {
                            u_values[u_col1 + sr]
                        } else {
                            zero
                        };
                        let mut j = 0usize;
                        while j < k_s {
                            let vj0 = plane_shuffle(v0, j as u32);
                            let vj1 = plane_shuffle(v1, j as u32);
                            if r > j && has_r {
                                let l = s_f11[j * smem_stride + r];
                                v0 -= l * vj0;
                                v1 -= l * vj1;
                            }
                            j += 1;
                        }
                        if has_r {
                            u_values[u_col0 + r] = v0;
                            if has_c1 {
                                u_values[u_col1 + r] = v1;
                            }
                        }
                        col0 += comptime!(num_u_warps * 2usize);
                    }
                }
            }
        } else {
            // Process U_12 in cube-uniform strips of up to `num_threads` columns with coalesced
            // global load/store and in-place SMEM solve (`strip_cols * k_s <= num_threads * max_k`).
            let mut col0 = 0usize;
            while col0 < m_off {
                let rem = m_off - col0;
                let strip_cols = if rem < num_threads { rem } else { num_threads };
                let strip_elems = strip_cols * k_s;
                let strip_base = u_off + col0 * k_s;
                let mut ui = tid;
                while ui < strip_elems {
                    s_buf[ui] = u_values[strip_base + ui];
                    ui += num_threads;
                }
                sync_cube();
                if tid < strip_cols {
                    let sb = tid * k_s;
                    let mut step = 0usize;
                    while step < k_s {
                        let pv = s_piv[step] as usize;
                        if pv != step && pv < k_s {
                            let tmp = s_buf[sb + step];
                            s_buf[sb + step] = s_buf[sb + pv];
                            s_buf[sb + pv] = tmp;
                        }
                        step += 1;
                    }
                    let mut r = 0usize;
                    while r < k_s {
                        let mut sum = s_buf[sb + r];
                        let mut j = 0usize;
                        while j < r {
                            sum -= s_f11[j * smem_stride + r] * s_buf[sb + j];
                            j += 1;
                        }
                        s_buf[sb + r] = sum;
                        r += 1;
                    }
                }
                sync_cube();
                let mut uo = tid;
                while uo < strip_elems {
                    u_values[strip_base + uo] = s_buf[uo];
                    uo += num_threads;
                }
                sync_cube();
                col0 += num_threads;
            }
        }

        if comptime!(!use_plane || num_threads < 256usize) || tid < l_split {
            let l_step = comptime!(if use_plane && num_threads >= 256usize {
                l_split
            } else {
                num_threads
            });
            let mut r = tid;
            while r < m_off {
                let row_idx = k_s + r;
                let sb = tid * smem_stride;
                let mut c0_l = 0usize;
                while c0_l < k_s {
                    s_buf[sb + c0_l] = l_values[l_off + row_idx + c0_l * m_s];
                    c0_l += 1;
                }
                let mut c = 0usize;
                while c < k_s {
                    let mut s0 = s_buf[sb + c];
                    let mut s1 = zero;
                    let mut s2 = zero;
                    let mut s3 = zero;
                    let fc = c * smem_stride;
                    let mut j = 0usize;
                    while j + 4usize <= c {
                        s0 -= s_buf[sb + j] * s_f11[fc + j];
                        s1 -= s_buf[sb + j + 1usize] * s_f11[fc + j + 1usize];
                        s2 -= s_buf[sb + j + 2usize] * s_f11[fc + j + 2usize];
                        s3 -= s_buf[sb + j + 3usize] * s_f11[fc + j + 3usize];
                        j += 4usize;
                    }
                    while j < c {
                        s0 -= s_buf[sb + j] * s_f11[fc + j];
                        j += 1;
                    }
                    let val = ((s0 + s1) + (s2 + s3)) * s_f11[fc + c];
                    s_buf[sb + c] = val;
                    l_values[l_off + row_idx + c * m_s] = val;
                    c += 1;
                }
                r += l_step;
            }
        }
    }
}

/// Fused bottom-subtree multifrontal unsymmetric LU factorization: processes an entire bottom
/// subtree (levels `0..K` with `ncols <= 32, m_off <= 64`) per warp (32 threads) in one launch.
///
/// Packs internal CB scratch at the tail of `cb_workspace` and `[ranges | nodes | children]` into
/// one `subtree_tables` buffer to stay at strictly 8 storage buffers (`<= 8` WebGPU limit) and
/// `~16.9 KB` SMEM in `f64` (`<= 32 KB` Metal limit).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_lu_subtree_factorize_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    u_values: &mut [F],
    cb_workspace: &mut [F],
    pivots: &mut [u32],
    status: &mut [i32],
    snode_meta: &[u32],
    rel_maps: &[u32],
    subtree_tables: &[u32], // [ranges (2*num_subtrees) | nodes (4*num_nodes) | children (2*num_children)]
    num_subtrees: u32,
    nodes_base_u32: u32,
    children_base_u32: u32,
    pivot_eps: InputScalar,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
    #[comptime] max_k: usize,
    #[comptime] max_moff: usize,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_subtrees as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let nodes_base = nodes_base_u32 as usize;
    let children_base = children_base_u32 as usize;
    let separate_l21 = comptime!(max_k <= 16usize && max_moff <= LU_SMALL_SNODE_COLS);
    let f11_stride = comptime!(if separate_l21 {
        max_k + 1usize
    } else {
        LU_SMALL_SMEM_STRIDE
    });

    let mut s_f11 = Shared::<[F]>::new_slice(comptime!(max_k * f11_stride));
    let mut s_buf = Shared::<[F]>::new_slice(comptime!(if max_moff <= LU_SMALL_SNODE_COLS {
        LU_SMALL_SNODE_COLS * max_k
    } else {
        LU_SMALL_SNODE_COLS * LU_SMALL_SMEM_STRIDE
    }));
    let mut s_l21 = Shared::<[F]>::new_slice(comptime!(if separate_l21 {
        max_k * LU_SMALL_SMEM_STRIDE
    } else {
        1usize
    }));
    let mut s_rel = Shared::<[u32]>::new_slice(comptime!(max_moff));
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(max_k));
    let mut s_ctrl = Shared::<[u32]>::new_slice(2usize);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    let node_start = subtree_tables[bidx * 2] as usize;
    let node_end = subtree_tables[bidx * 2 + 1] as usize;

    let mut node_idx = node_start;
    while node_idx < node_end {
        let nb_raw = nodes_base + node_idx * 4;
        let nb = if nb_raw + 3 < subtree_tables.len() {
            nb_raw
        } else {
            0usize
        };
        let p = subtree_tables[nb] as usize;
        let w1 = subtree_tables[nb + 1];
        let c_end = subtree_tables[nb + 2] as usize;
        let dst_cb_off = subtree_tables[nb + 3] as usize;
        let cb_touched = (w1 & 0x8000_0000u32) != 0u32;
        let c_start = (w1 & 0x7fff_ffffu32) as usize;

        let pbase_raw = p * 8;
        let pbase = if pbase_raw + 7 < snode_meta.len() {
            pbase_raw
        } else {
            0usize
        };
        let c0 = snode_meta[pbase] as usize;
        let k_s = snode_meta[pbase + 1] as usize;
        let m_s = snode_meta[pbase + 2] as usize;
        let l_off = snode_meta[pbase + 3] as usize;
        let u_off = snode_meta[pbase + 4] as usize;
        let m_off = m_s - k_s;

        // 1. Zero CB_p when at least one child contributes to CB_p.
        if cb_touched && m_off > 0usize {
            let total = m_off * m_off;
            let mut zi = tid;
            while zi < total {
                cb_workspace[dst_cb_off + zi] = zero;
                zi += 32usize;
            }
            if comptime!(need_storage_sync) {
                sync_storage();
            }
            sync_cube();
        }

        // 2. Extend-add all children of `p` from private L1-hot `cb_workspace` tail into (L_p, U_p, CB_p).
        if c_start < c_end {
            let mut e = c_start;
            while e < c_end {
                let e_raw = children_base + e * 2;
                let e_off = if e_raw + 1 < subtree_tables.len() {
                    e_raw
                } else {
                    0usize
                };
                let c = subtree_tables[e_off] as usize;
                let c_cb_off = subtree_tables[e_off + 1] as usize;
                let cbase_raw = c * 8;
                let cbase = if cbase_raw + 7 < snode_meta.len() {
                    cbase_raw
                } else {
                    0usize
                };
                let c_ncols = snode_meta[cbase + 1] as usize;
                let c_nrows = snode_meta[cbase + 2] as usize;
                let c_rel_off = snode_meta[cbase + 7] as usize;
                let m_off_c = c_nrows - c_ncols;

                let mut ii = tid;
                while ii < m_off_c && ii < max_moff {
                    s_rel[ii] = rel_maps[c_rel_off + ii];
                    ii += 32usize;
                }
                sync_cube();

                if m_off_c <= 8usize {
                    let r = tid & 7usize;
                    let c_lane = tid >> 3usize;
                    let mut q0 = 0usize;
                    while q0 < m_off_c {
                        let q = q0 + c_lane;
                        if q < m_off_c && r < m_off_c {
                            let val = cb_workspace[c_cb_off + r + q * m_off_c];
                            let r_p = s_rel[r] as usize;
                            let c_p = s_rel[q] as usize;
                            if c_p < k_s {
                                l_values[l_off + r_p + c_p * m_s] += val;
                            } else if r_p < k_s {
                                u_values[u_off + r_p + (c_p - k_s) * k_s] += val;
                            } else {
                                cb_workspace[dst_cb_off + (r_p - k_s) + (c_p - k_s) * m_off] += val;
                            }
                        }
                        q0 += 4usize;
                    }
                } else if m_off_c <= 16usize {
                    let r = tid & 15usize;
                    let c_lane = tid >> 4usize;
                    let mut q0 = 0usize;
                    while q0 < m_off_c {
                        let q = q0 + c_lane;
                        if q < m_off_c && r < m_off_c {
                            let val = cb_workspace[c_cb_off + r + q * m_off_c];
                            let r_p = s_rel[r] as usize;
                            let c_p = s_rel[q] as usize;
                            if c_p < k_s {
                                l_values[l_off + r_p + c_p * m_s] += val;
                            } else if r_p < k_s {
                                u_values[u_off + r_p + (c_p - k_s) * k_s] += val;
                            } else {
                                cb_workspace[dst_cb_off + (r_p - k_s) + (c_p - k_s) * m_off] += val;
                            }
                        }
                        q0 += 2usize;
                    }
                } else {
                    let mut q = 0usize;
                    while q < m_off_c {
                        let q_safe = if q < max_moff { q } else { 0usize };
                        let c_p = s_rel[q_safe] as usize;
                        let src_col = c_cb_off + q * m_off_c;
                        let mut r = tid;
                        if c_p < k_s {
                            let l_col = l_off + c_p * m_s;
                            while r < m_off_c {
                                let r_p = s_rel[r] as usize;
                                l_values[l_col + r_p] += cb_workspace[src_col + r];
                                r += 32usize;
                            }
                        } else {
                            let u_col = u_off + (c_p - k_s) * k_s;
                            let cb_col = dst_cb_off + (c_p - k_s) * m_off;
                            while r < m_off_c {
                                let r_p = s_rel[r] as usize;
                                let val = cb_workspace[src_col + r];
                                if r_p < k_s {
                                    u_values[u_col + r_p] += val;
                                } else {
                                    cb_workspace[cb_col + (r_p - k_s)] += val;
                                }
                                r += 32usize;
                            }
                        }
                        q += 1;
                    }
                }
                if comptime!(need_storage_sync) {
                    sync_storage();
                }
                sync_cube();
                e += 1;
            }
        }

        // 3. Load F_11 into SMEM and factor with partial pivoting.
        if tid < k_s {
            let mut c = 0usize;
            while c < k_s {
                s_f11[c * f11_stride + tid] = l_values[l_off + tid + c * m_s];
                c += 1;
            }
        }
        if comptime!(!use_plane) {
            if tid < 2 {
                s_ctrl[tid] = 0u32;
            }
            sync_cube();
        }

        let singular = smem_lu_factorize_32(
            &mut s_f11,
            &mut s_piv,
            &mut s_ctrl,
            &mut s_inv,
            &mut s_rel,
            c0,
            k_s,
            tid,
            pivot_eps,
            use_plane,
            false,
            max_k,
            f11_stride,
        );

        if tid < k_s {
            pivots[c0 + tid] = s_piv[tid];
            let mut c = 0usize;
            while c < k_s {
                l_values[l_off + tid + c * m_s] = s_f11[c * f11_stride + tid];
                c += 1;
            }
            if singular == 0u32 {
                s_f11[tid * f11_stride + tid] = one / s_f11[tid * f11_stride + tid];
            }
        }
        if tid == 0 && singular != 0u32 {
            status[0] = singular as i32;
        }
        if singular == 0u32 && m_off > 0usize && m_off <= LU_SMALL_SNODE_COLS {
            // Coalesced load of full U_12 into `s_buf[0 .. k_s * m_off]` before the existing barrier.
            let u_elems = k_s * m_off;
            let mut ui = tid;
            while ui < u_elems {
                s_buf[ui] = u_values[u_off + ui];
                ui += LU_SMALL_SNODE_COLS;
            }
        }
        sync_cube();

        // 4. Solve U_12, L_21, and compute 4-col register-blocked Schur complement into CB_p.
        if singular == 0u32 && m_off > 0usize {
            let mut has_swap = true;
            if comptime!(use_plane) {
                let local_sw = if tid < k_s && s_piv[tid] != tid as u32 {
                    1u32
                } else {
                    0u32
                };
                has_swap = plane_max(local_sw) != 0u32;
            }
            if m_off <= LU_SMALL_SNODE_COLS {
                // Case A (m_off <= 32): 100% SMEM U_12 (`s_buf`) and L_21 (`s_l21` or `s_f11`).
                if tid < m_off {
                    let sb = tid * k_s;
                    if has_swap {
                        let mut step = 0usize;
                        while step < k_s {
                            let pv = s_piv[step] as usize;
                            if pv != step && pv < k_s {
                                let tmp = s_buf[sb + step];
                                s_buf[sb + step] = s_buf[sb + pv];
                                s_buf[sb + pv] = tmp;
                            }
                            step += 1;
                        }
                    }
                    let mut r = 0usize;
                    while r < k_s {
                        let mut sum = s_buf[sb + r];
                        let mut j = 0usize;
                        while j < r {
                            sum -= s_f11[j * f11_stride + r] * s_buf[sb + j];
                            j += 1;
                        }
                        s_buf[sb + r] = sum;
                        r += 1;
                    }
                }
                if comptime!(separate_l21) {
                    // Zero-barrier L_21 solve into dedicated `s_l21` (`s_f11` stays read-only).
                    if tid < m_off {
                        let mut c = 0usize;
                        while c < k_s {
                            let c_safe = if c < max_k { c } else { 0usize };
                            let c_off = c_safe * f11_stride;
                            let mut sum = l_values[l_off + (k_s + tid) + c * m_s];
                            let mut j = 0usize;
                            while j < c {
                                sum -= s_l21[j * LU_SMALL_SMEM_STRIDE + tid] * s_f11[c_off + j];
                                j += 1;
                            }
                            let val = sum * s_f11[c_off + c_safe];
                            s_l21[c_safe * LU_SMALL_SMEM_STRIDE + tid] = val;
                            l_values[l_off + (k_s + tid) + c * m_s] = val;
                            c += 1;
                        }
                    }
                } else {
                    // Solve L_21 in-place into s_f11: col c reads L_21[:, 0..c] & U_11[0..=c, c],
                    // then overwrites s_f11 col c with L_21[:, c] (zero global inner loop & zero reload).
                    let mut c = 0usize;
                    while c < k_s {
                        let c_safe = if c < max_k { c } else { 0usize };
                        let c_off = c_safe * f11_stride;
                        let mut val = zero;
                        if tid < m_off {
                            let mut sum = l_values[l_off + (k_s + tid) + c * m_s];
                            let mut j = 0usize;
                            while j < c {
                                sum -= s_f11[j * f11_stride + tid] * s_f11[c_off + j];
                                j += 1;
                            }
                            val = sum * s_f11[c_off + c_safe];
                        }
                        sync_cube();
                        if tid < m_off {
                            s_f11[c_off + tid] = val;
                            l_values[l_off + (k_s + tid) + c * m_s] = val;
                        }
                        c += 1;
                    }
                }
                sync_cube();

                // Coalesced store of solved U_12 back to global memory.
                let u_elems = k_s * m_off;
                let mut ui = tid;
                while ui < u_elems {
                    u_values[u_off + ui] = s_buf[ui];
                    ui += LU_SMALL_SNODE_COLS;
                }

                if tid < m_off {
                    let mut col = 0usize;
                    while col < m_off {
                        let has1 = col + 1 < m_off;
                        let has2 = col + 2 < m_off;
                        let has3 = col + 3 < m_off;
                        let b0 = col * k_s;
                        let b1 = if has1 { b0 + k_s } else { b0 };
                        let b2 = if has2 { b0 + 2 * k_s } else { b0 };
                        let b3 = if has3 { b0 + 3 * k_s } else { b0 };
                        let mut a0 = zero;
                        let mut a1 = zero;
                        let mut a2 = zero;
                        let mut a3 = zero;
                        let mut kk = 0usize;
                        while kk < k_s {
                            let lv = if comptime!(separate_l21) {
                                s_l21[kk * LU_SMALL_SMEM_STRIDE + tid]
                            } else {
                                s_f11[kk * f11_stride + tid]
                            };
                            a0 += lv * s_buf[b0 + kk];
                            a1 += lv * s_buf[b1 + kk];
                            a2 += lv * s_buf[b2 + kk];
                            a3 += lv * s_buf[b3 + kk];
                            kk += 1;
                        }
                        let dst0 = dst_cb_off + tid + col * m_off;
                        if cb_touched {
                            cb_workspace[dst0] -= a0;
                            if has1 {
                                cb_workspace[dst0 + m_off] -= a1;
                            }
                            if has2 {
                                cb_workspace[dst0 + 2 * m_off] -= a2;
                            }
                            if has3 {
                                cb_workspace[dst0 + 3 * m_off] -= a3;
                            }
                        } else {
                            cb_workspace[dst0] = zero - a0;
                            if has1 {
                                cb_workspace[dst0 + m_off] = zero - a1;
                            }
                            if has2 {
                                cb_workspace[dst0 + 2 * m_off] = zero - a2;
                            }
                            if has3 {
                                cb_workspace[dst0 + 3 * m_off] = zero - a3;
                            }
                        }
                        col += 4usize;
                    }
                }
            } else if comptime!(max_moff > LU_SMALL_SNODE_COLS) {
                // Case B (32 < m_off <= 64): solve U_12 via SMEM column scratch, L_21 into l_values,
                // cache full L_21 across (s_f11, s_buf), and broadcast U_12 from L1 (2x4/thread).
                let mut col_u = tid;
                while col_u < m_off {
                    let base = u_off + col_u * k_s;
                    let sb = tid * LU_SMALL_SMEM_STRIDE;
                    let mut r0 = 0usize;
                    while r0 < k_s {
                        s_buf[sb + r0] = u_values[base + r0];
                        r0 += 1;
                    }
                    if has_swap {
                        let mut step = 0usize;
                        while step < k_s {
                            let pv = s_piv[step] as usize;
                            if pv != step && pv < k_s {
                                let tmp = s_buf[sb + step];
                                s_buf[sb + step] = s_buf[sb + pv];
                                s_buf[sb + pv] = tmp;
                            }
                            step += 1;
                        }
                    }
                    let mut r = 0usize;
                    while r < k_s {
                        let mut sum = s_buf[sb + r];
                        let mut j = 0usize;
                        while j < r {
                            sum -= s_f11[j * f11_stride + r] * s_buf[sb + j];
                            j += 1;
                        }
                        s_buf[sb + r] = sum;
                        u_values[base + r] = sum;
                        r += 1;
                    }
                    col_u += LU_SMALL_SNODE_COLS;
                }
                if comptime!(need_storage_sync) {
                    sync_storage();
                }
                // Solve L_21 in-place into s_f11 (rows 0..32) and s_buf (rows 32..m_off):
                // col c reads L_21[:, 0..c] & U_11[0..=c, c], then writes L_21[:, c] (zero reload!).
                let has_r1 = tid + 32usize < m_off;
                let mut c = 0usize;
                while c < k_s {
                    let c_safe = if c < max_k { c } else { 0usize };
                    let c_off = c_safe * f11_stride;
                    let mut sum0 = l_values[l_off + (k_s + tid) + c * m_s];
                    let mut sum1 = if has_r1 {
                        l_values[l_off + (k_s + tid + 32usize) + c * m_s]
                    } else {
                        zero
                    };
                    let mut j = 0usize;
                    while j < c {
                        let j_off = j * f11_stride;
                        let u_jc = s_f11[c_off + j];
                        sum0 -= s_f11[j_off + tid] * u_jc;
                        if has_r1 {
                            sum1 -= s_buf[j_off + tid] * u_jc;
                        }
                        j += 1;
                    }
                    let inv_u = s_f11[c_off + c_safe];
                    let val0 = sum0 * inv_u;
                    let val1 = sum1 * inv_u;
                    sync_cube();
                    s_f11[c_off + tid] = val0;
                    l_values[l_off + (k_s + tid) + c * m_s] = val0;
                    if has_r1 {
                        s_buf[c_off + tid] = val1;
                        l_values[l_off + (k_s + tid + 32usize) + c * m_s] = val1;
                    }
                    c += 1;
                }
                sync_cube();

                let mut col = 0usize;
                while col < m_off {
                    let has1 = col + 1 < m_off;
                    let has2 = col + 2 < m_off;
                    let has3 = col + 3 < m_off;
                    let u0_b = u_off + col * k_s;
                    let u1_b = if has1 { u0_b + k_s } else { u0_b };
                    let u2_b = if has2 { u0_b + 2 * k_s } else { u0_b };
                    let u3_b = if has3 { u0_b + 3 * k_s } else { u0_b };
                    let mut a00 = zero;
                    let mut a01 = zero;
                    let mut a02 = zero;
                    let mut a03 = zero;
                    let mut a10 = zero;
                    let mut a11 = zero;
                    let mut a12 = zero;
                    let mut a13 = zero;
                    let mut kk = 0usize;
                    while kk < k_s {
                        let kk_safe = if kk < max_k { kk } else { 0usize };
                        let l0 = s_f11[kk_safe * f11_stride + tid];
                        let l1 = if has_r1 {
                            s_buf[kk_safe * f11_stride + tid]
                        } else {
                            zero
                        };
                        let u0 = u_values[u0_b + kk];
                        let u1 = u_values[u1_b + kk];
                        let u2 = u_values[u2_b + kk];
                        let u3 = u_values[u3_b + kk];
                        a00 += l0 * u0;
                        a10 += l1 * u0;
                        a01 += l0 * u1;
                        a11 += l1 * u1;
                        a02 += l0 * u2;
                        a12 += l1 * u2;
                        a03 += l0 * u3;
                        a13 += l1 * u3;
                        kk += 1;
                    }
                    let dst0 = dst_cb_off + tid + col * m_off;
                    let dst1 = dst0 + 32usize;
                    if cb_touched {
                        cb_workspace[dst0] -= a00;
                        if has1 {
                            cb_workspace[dst0 + m_off] -= a01;
                        }
                        if has2 {
                            cb_workspace[dst0 + 2 * m_off] -= a02;
                        }
                        if has3 {
                            cb_workspace[dst0 + 3 * m_off] -= a03;
                        }
                        if has_r1 {
                            cb_workspace[dst1] -= a10;
                            if has1 {
                                cb_workspace[dst1 + m_off] -= a11;
                            }
                            if has2 {
                                cb_workspace[dst1 + 2 * m_off] -= a12;
                            }
                            if has3 {
                                cb_workspace[dst1 + 3 * m_off] -= a13;
                            }
                        }
                    } else {
                        cb_workspace[dst0] = zero - a00;
                        if has1 {
                            cb_workspace[dst0 + m_off] = zero - a01;
                        }
                        if has2 {
                            cb_workspace[dst0 + 2 * m_off] = zero - a02;
                        }
                        if has3 {
                            cb_workspace[dst0 + 3 * m_off] = zero - a03;
                        }
                        if has_r1 {
                            cb_workspace[dst1] = zero - a10;
                            if has1 {
                                cb_workspace[dst1 + m_off] = zero - a11;
                            }
                            if has2 {
                                cb_workspace[dst1 + 2 * m_off] = zero - a12;
                            }
                            if has3 {
                                cb_workspace[dst1 + 3 * m_off] = zero - a13;
                            }
                        }
                    }
                    col += 4usize;
                }
            }
            if comptime!(need_storage_sync) {
                sync_storage();
            }
            sync_cube();
        }

        node_idx += 1;
    }
}

/// Batched all-in-SMEM LU diagonal factorization (`P_s F_11 = L_11 U_11`) for medium supernodes
/// (`32 < k_s <= smem_cols`, where `smem_cols` is `96`/`64` for `f32` or `60` for `f64`,
/// Blocked all-in-SMEM right-looking LU with partial pivoting on `0..n_rem` (`n_rem <= smem_cols`,
/// 256 threads, `use_plane == true`, `smem_cols > 32`).
///
/// Uses `nb = 16` with half-warp TRSM (4 cols/warp) for `smem_cols <= 64`, or `nb = 32` with
/// warp-shuffle TRSM (2 cols/warp) for `smem_cols > 64`, followed by a register-blocked trailing
/// SMEM GEMM (`2x2` for `<= 32`, `3x3` for `<= 48`, `4x4` for `> 48`).
#[cube]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::needless_late_init,
    clippy::if_same_then_else
)]
fn lu_smem_blocked_panel_body<F: Float>(
    s_a: &mut Shared<[F]>,
    s_piv_out: &mut Shared<[u32]>,
    _s_max_v: &mut Shared<[F]>,
    s_max_i: &mut Shared<[u32]>,
    _s_inv: &mut Shared<[F]>,
    pivots: &mut [u32],
    status: &mut [i32],
    c0: usize,
    j0_global: usize,
    n_rem: usize,
    pivot_eps: F,
    #[comptime] smem_cols: usize,
    #[comptime] _write_s_piv_out: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let stride = comptime!(smem_cols + 1);
    let nb = comptime!(if smem_cols > 64 { 32usize } else { 16usize });
    let tx = tid & 15usize;
    let ty = tid >> 4usize;

    let mut j0 = 0usize;
    while j0 < n_rem {
        let rem = n_rem - j0;
        if rem <= 32usize {
            // Fast warp-0 zero-barrier finish for the final <= 32x32 block:
            // lane `lane` exclusively owns row `j0 + lane` of columns `j0..n_rem`,
            // eliminating ~50-65 CTA barriers (`sync_cube`) with zero data races.
            if warp == 0usize {
                let r_my = j0 + lane;
                let has_r = lane < rem;
                let mut any_swap = 0u32;
                let mut sing0 = 0u32;
                let mut kk = 0usize;
                while kk < rem {
                    let k = j0 + kk;
                    let k_safe = if k < smem_cols { k } else { 0usize };
                    let col_k = k_safe * stride;
                    let col_k_val = if has_r { s_a[col_k + r_my] } else { zero };
                    let v = if lane >= kk && has_r {
                        F::abs(col_k_val)
                    } else {
                        F::new(-1.0_f32)
                    };
                    let best = plane_max(v);
                    let cand = if lane >= kk && has_r && v == best {
                        lane as u32
                    } else {
                        rem as u32
                    };
                    let piv_rel_raw = plane_min(cand) as usize;
                    let piv_rel = if piv_rel_raw < rem { piv_rel_raw } else { kk };
                    let piv = j0 + piv_rel;
                    let perturbed = pivot_eps > zero && best < pivot_eps;
                    let diag_raw = plane_shuffle(col_k_val, piv_rel as u32);
                    let diag_pert = if perturbed {
                        if diag_raw >= zero {
                            pivot_eps
                        } else {
                            -pivot_eps
                        }
                    } else {
                        zero
                    };
                    let mut inv0 = zero;
                    if lane == 0usize {
                        if c0 + j0_global + k < pivots.len() {
                            pivots[c0 + j0_global + k] = (j0_global + piv) as u32;
                        }
                        s_piv_out[k_safe] = piv as u32;
                        if piv != k {
                            any_swap = 1u32;
                        }
                        if perturbed {
                            inv0 = one / diag_pert;
                        } else if best == zero {
                            inv0 = zero;
                            if sing0 == 0u32 {
                                sing0 = (c0 + j0_global + k + 1) as u32;
                            }
                        } else {
                            inv0 = one / diag_raw;
                        }
                    }
                    let inv_d = plane_shuffle(inv0, 0u32);
                    if piv != k {
                        let mut c = j0;
                        while c < n_rem {
                            let c_safe = if c < smem_cols { c } else { 0usize };
                            let co = c_safe * stride;
                            let val = if has_r { s_a[co + r_my] } else { zero };
                            let vk = plane_shuffle(val, kk as u32);
                            let vp = plane_shuffle(val, piv_rel as u32);
                            if lane == kk {
                                s_a[co + r_my] = if perturbed && c == k { diag_pert } else { vp };
                            } else if lane == piv_rel {
                                s_a[co + r_my] = vk;
                            }
                            c += 1;
                        }
                    } else if perturbed && lane == kk {
                        s_a[col_k + r_my] = diag_pert;
                    }
                    if inv_d != zero {
                        let a_tk = if lane > kk && has_r {
                            s_a[col_k + r_my]
                        } else {
                            zero
                        };
                        let l_ik = a_tk * inv_d;
                        if lane > kk && has_r {
                            s_a[col_k + r_my] = l_ik;
                        }
                        let mut c = k + 1usize;
                        while c + 4usize <= n_rem {
                            let co0 = c * stride;
                            let co1 = (c + 1usize) * stride;
                            let co2 = (c + 2usize) * stride;
                            let co3 = (c + 3usize) * stride;
                            let v0 = if has_r { s_a[co0 + r_my] } else { zero };
                            let v1 = if has_r { s_a[co1 + r_my] } else { zero };
                            let v2 = if has_r { s_a[co2 + r_my] } else { zero };
                            let v3 = if has_r { s_a[co3 + r_my] } else { zero };
                            let u0 = plane_shuffle(v0, kk as u32);
                            let u1 = plane_shuffle(v1, kk as u32);
                            let u2 = plane_shuffle(v2, kk as u32);
                            let u3 = plane_shuffle(v3, kk as u32);
                            if lane > kk && has_r {
                                s_a[co0 + r_my] = v0 - l_ik * u0;
                                s_a[co1 + r_my] = v1 - l_ik * u1;
                                s_a[co2 + r_my] = v2 - l_ik * u2;
                                s_a[co3 + r_my] = v3 - l_ik * u3;
                            }
                            c += 4usize;
                        }
                        while c < n_rem {
                            let co = c * stride;
                            let cur_val = if has_r { s_a[co + r_my] } else { zero };
                            let u_kc = plane_shuffle(cur_val, kk as u32);
                            if lane > kk && has_r {
                                s_a[co + r_my] = cur_val - l_ik * u_kc;
                            }
                            c += 1;
                        }
                    }
                    kk += 1;
                }
                if lane == 0usize {
                    if sing0 != 0u32 {
                        status[0] = sing0 as i32;
                    }
                    s_max_i[0] = any_swap;
                }
            }
            sync_cube();
            if s_max_i[0] != 0u32 && j0 > 0usize {
                if tid < j0 {
                    let sc = tid * stride;
                    let mut k = j0;
                    while k < n_rem {
                        let k_safe = if k < smem_cols { k } else { 0usize };
                        let piv = s_piv_out[k_safe] as usize;
                        if piv != k && piv < smem_cols {
                            let tmp = s_a[sc + k_safe];
                            s_a[sc + k_safe] = s_a[sc + piv];
                            s_a[sc + piv] = tmp;
                        }
                        k += 1;
                    }
                }
                sync_cube();
            }
            j0 = n_rem;
        } else {
            let mut jb = rem;
            if jb > nb {
                jb = nb;
            }
            let j_end = j0 + jb;

            // a. Zero-barrier warp-0 panel LU on `j0..j_end`, rows `j0..n_rem`, with deferred
            //    parallel row swaps across left (`0..j0`) and right (`j_end..n_rem`) columns.
            if warp == 0usize {
                let mut any_swap = 0u32;
                let mut sing0 = 0u32;
                let r0 = j0 + lane;
                let r1 = j0 + 32usize + lane;
                let has1 = 32usize + lane < rem;
                if comptime!(smem_cols <= 64) {
                    let mut kk = 0usize;
                    while kk < jb {
                        let k = j0 + kk;
                        let k_safe = if k < smem_cols { k } else { 0usize };
                        let col_k = k_safe * stride;
                        let c0_val = s_a[col_k + r0];
                        let c1_val = if has1 { s_a[col_k + r1] } else { zero };
                        let v0 = if lane >= kk {
                            F::abs(c0_val)
                        } else {
                            F::new(-1.0_f32)
                        };
                        let v1 = if has1 {
                            F::abs(c1_val)
                        } else {
                            F::new(-1.0_f32)
                        };
                        let take1 = v1 > v0;
                        let lbest = if take1 { v1 } else { v0 };
                        let lidx = if take1 {
                            (lane + 32usize) as u32
                        } else {
                            lane as u32
                        };
                        let best = plane_max(lbest);
                        let cand = if lbest == best { lidx } else { rem as u32 };
                        let piv_rel_raw = plane_min(cand) as usize;
                        let piv_rel = if piv_rel_raw < rem { piv_rel_raw } else { kk };
                        let piv = j0 + piv_rel;
                        let perturbed = pivot_eps > zero && best < pivot_eps;
                        let piv_lane = (piv_rel & 31usize) as u32;
                        let d_lo = plane_shuffle(c0_val, piv_lane);
                        let d_hi = plane_shuffle(c1_val, piv_lane);
                        let diag_raw = if piv_rel < 32usize { d_lo } else { d_hi };
                        let diag_pert = if perturbed {
                            if diag_raw >= zero {
                                pivot_eps
                            } else {
                                -pivot_eps
                            }
                        } else {
                            zero
                        };
                        let mut inv0 = zero;
                        if lane == 0usize {
                            if c0 + j0_global + k < pivots.len() {
                                pivots[c0 + j0_global + k] = (j0_global + piv) as u32;
                            }
                            s_piv_out[k_safe] = piv as u32;
                            if piv != k {
                                any_swap = 1u32;
                            }
                            if perturbed {
                                inv0 = one / diag_pert;
                            } else if best == zero {
                                inv0 = zero;
                                if sing0 == 0u32 {
                                    sing0 = (c0 + j0_global + k + 1) as u32;
                                }
                            } else {
                                inv0 = one / diag_raw;
                            }
                        }
                        let inv_d = plane_shuffle(inv0, 0u32);
                        if piv != k {
                            let mut c = j0;
                            while c < j_end {
                                let c_safe = if c < smem_cols { c } else { 0usize };
                                let co = c_safe * stride;
                                let s0 = s_a[co + r0];
                                let s1 = if has1 { s_a[co + r1] } else { zero };
                                let vk = plane_shuffle(s0, kk as u32);
                                let vp_lo = plane_shuffle(s0, piv_lane);
                                let vp_hi = plane_shuffle(s1, piv_lane);
                                let vp = if piv_rel < 32usize { vp_lo } else { vp_hi };
                                if lane == kk {
                                    s_a[co + r0] = if perturbed && c == k { diag_pert } else { vp };
                                }
                                if piv_rel < 32usize {
                                    if lane == piv_rel {
                                        s_a[co + r0] = vk;
                                    }
                                } else if lane == (piv_rel - 32usize) && has1 {
                                    s_a[co + r1] = vk;
                                }
                                c += 1;
                            }
                        } else if perturbed && lane == kk {
                            s_a[col_k + r0] = diag_pert;
                        }
                        if inv_d != zero {
                            let l0 = if lane > kk {
                                s_a[col_k + r0] * inv_d
                            } else {
                                zero
                            };
                            let l1 = if has1 { s_a[col_k + r1] * inv_d } else { zero };
                            if lane > kk {
                                s_a[col_k + r0] = l0;
                            }
                            if has1 {
                                s_a[col_k + r1] = l1;
                            }
                            let mut c = k + 1usize;
                            while c + 4usize <= j_end {
                                let co0 = c * stride;
                                let co1 = (c + 1usize) * stride;
                                let co2 = (c + 2usize) * stride;
                                let co3 = (c + 3usize) * stride;
                                let a0 = s_a[co0 + r0];
                                let a1 = s_a[co1 + r0];
                                let a2 = s_a[co2 + r0];
                                let a3 = s_a[co3 + r0];
                                let u0 = plane_shuffle(a0, kk as u32);
                                let u1 = plane_shuffle(a1, kk as u32);
                                let u2 = plane_shuffle(a2, kk as u32);
                                let u3 = plane_shuffle(a3, kk as u32);
                                if lane > kk {
                                    s_a[co0 + r0] = a0 - l0 * u0;
                                    s_a[co1 + r0] = a1 - l0 * u1;
                                    s_a[co2 + r0] = a2 - l0 * u2;
                                    s_a[co3 + r0] = a3 - l0 * u3;
                                }
                                if has1 {
                                    s_a[co0 + r1] -= l1 * u0;
                                    s_a[co1 + r1] -= l1 * u1;
                                    s_a[co2 + r1] -= l1 * u2;
                                    s_a[co3 + r1] -= l1 * u3;
                                }
                                c += 4usize;
                            }
                            while c < j_end {
                                let co = c * stride;
                                let a0 = s_a[co + r0];
                                let u_kc = plane_shuffle(a0, kk as u32);
                                if lane > kk {
                                    s_a[co + r0] = a0 - l0 * u_kc;
                                }
                                if has1 {
                                    s_a[co + r1] -= l1 * u_kc;
                                }
                                c += 1;
                            }
                        }
                        kk += 1;
                    }
                } else if rem <= 64usize {
                    let mut kk = 0usize;
                    while kk < jb {
                        let k = j0 + kk;
                        let k_safe = if k < smem_cols { k } else { 0usize };
                        let col_k = k_safe * stride;
                        let c0_val = s_a[col_k + r0];
                        let c1_val = if has1 { s_a[col_k + r1] } else { zero };
                        let v0 = if lane >= kk {
                            F::abs(c0_val)
                        } else {
                            F::new(-1.0_f32)
                        };
                        let v1 = if has1 {
                            F::abs(c1_val)
                        } else {
                            F::new(-1.0_f32)
                        };
                        let take1 = v1 > v0;
                        let lbest = if take1 { v1 } else { v0 };
                        let lidx = if take1 {
                            (lane + 32usize) as u32
                        } else {
                            lane as u32
                        };
                        let best = plane_max(lbest);
                        let cand = if lbest == best { lidx } else { rem as u32 };
                        let piv_rel_raw = plane_min(cand) as usize;
                        let piv_rel = if piv_rel_raw < rem { piv_rel_raw } else { kk };
                        let piv = j0 + piv_rel;
                        let perturbed = pivot_eps > zero && best < pivot_eps;
                        let piv_lane = (piv_rel & 31usize) as u32;
                        let d_lo = plane_shuffle(c0_val, piv_lane);
                        let d_hi = plane_shuffle(c1_val, piv_lane);
                        let diag_raw = if piv_rel < 32usize { d_lo } else { d_hi };
                        let diag_pert = if perturbed {
                            if diag_raw >= zero {
                                pivot_eps
                            } else {
                                -pivot_eps
                            }
                        } else {
                            zero
                        };
                        let mut inv0 = zero;
                        if lane == 0usize {
                            if c0 + j0_global + k < pivots.len() {
                                pivots[c0 + j0_global + k] = (j0_global + piv) as u32;
                            }
                            s_piv_out[k_safe] = piv as u32;
                            if piv != k {
                                any_swap = 1u32;
                            }
                            if perturbed {
                                inv0 = one / diag_pert;
                            } else if best == zero {
                                inv0 = zero;
                                if sing0 == 0u32 {
                                    sing0 = (c0 + j0_global + k + 1) as u32;
                                }
                            } else {
                                inv0 = one / diag_raw;
                            }
                        }
                        let inv_d = plane_shuffle(inv0, 0u32);
                        if piv != k {
                            let mut c = j0;
                            while c < j_end {
                                let c_safe = if c < smem_cols { c } else { 0usize };
                                let co = c_safe * stride;
                                let s0 = s_a[co + r0];
                                let s1 = if has1 { s_a[co + r1] } else { zero };
                                let vk = plane_shuffle(s0, kk as u32);
                                let vp_lo = plane_shuffle(s0, piv_lane);
                                let vp_hi = plane_shuffle(s1, piv_lane);
                                let vp = if piv_rel < 32usize { vp_lo } else { vp_hi };
                                if lane == kk {
                                    s_a[co + r0] = if perturbed && c == k { diag_pert } else { vp };
                                }
                                if piv_rel < 32usize {
                                    if lane == piv_rel {
                                        s_a[co + r0] = vk;
                                    }
                                } else if lane == (piv_rel - 32usize) && has1 {
                                    s_a[co + r1] = vk;
                                }
                                c += 1;
                            }
                        } else if perturbed && lane == kk {
                            s_a[col_k + r0] = diag_pert;
                        }
                        if inv_d != zero {
                            let l0 = if lane > kk {
                                s_a[col_k + r0] * inv_d
                            } else {
                                zero
                            };
                            let l1 = if has1 { s_a[col_k + r1] * inv_d } else { zero };
                            if lane > kk {
                                s_a[col_k + r0] = l0;
                            }
                            if has1 {
                                s_a[col_k + r1] = l1;
                            }
                            let mut c = k + 1usize;
                            while c + 4usize <= j_end {
                                let co0 = c * stride;
                                let co1 = (c + 1usize) * stride;
                                let co2 = (c + 2usize) * stride;
                                let co3 = (c + 3usize) * stride;
                                let a0 = s_a[co0 + r0];
                                let a1 = s_a[co1 + r0];
                                let a2 = s_a[co2 + r0];
                                let a3 = s_a[co3 + r0];
                                let u0 = plane_shuffle(a0, kk as u32);
                                let u1 = plane_shuffle(a1, kk as u32);
                                let u2 = plane_shuffle(a2, kk as u32);
                                let u3 = plane_shuffle(a3, kk as u32);
                                if lane > kk {
                                    s_a[co0 + r0] = a0 - l0 * u0;
                                    s_a[co1 + r0] = a1 - l0 * u1;
                                    s_a[co2 + r0] = a2 - l0 * u2;
                                    s_a[co3 + r0] = a3 - l0 * u3;
                                }
                                if has1 {
                                    s_a[co0 + r1] -= l1 * u0;
                                    s_a[co1 + r1] -= l1 * u1;
                                    s_a[co2 + r1] -= l1 * u2;
                                    s_a[co3 + r1] -= l1 * u3;
                                }
                                c += 4usize;
                            }
                            while c < j_end {
                                let co = c * stride;
                                let a0 = s_a[co + r0];
                                let u_kc = plane_shuffle(a0, kk as u32);
                                if lane > kk {
                                    s_a[co + r0] = a0 - l0 * u_kc;
                                }
                                if has1 {
                                    s_a[co + r1] -= l1 * u_kc;
                                }
                                c += 1;
                            }
                        }
                        kk += 1;
                    }
                } else {
                    let r2 = j0 + 64usize + lane;
                    let r3 = j0 + 96usize + lane;
                    let has2 = 64usize + lane < rem;
                    let has3 = 96usize + lane < rem;
                    let mut kk = 0usize;
                    while kk < jb {
                        let k = j0 + kk;
                        let k_safe = if k < smem_cols { k } else { 0usize };
                        let col_k = k_safe * stride;
                        let c0_val = s_a[col_k + r0];
                        let c1_val = if has1 { s_a[col_k + r1] } else { zero };
                        let c2_val = if has2 { s_a[col_k + r2] } else { zero };
                        let c3_val = if has3 { s_a[col_k + r3] } else { zero };
                        let v0 = if lane >= kk {
                            F::abs(c0_val)
                        } else {
                            F::new(-1.0_f32)
                        };
                        let v1 = if has1 {
                            F::abs(c1_val)
                        } else {
                            F::new(-1.0_f32)
                        };
                        let v2 = if has2 {
                            F::abs(c2_val)
                        } else {
                            F::new(-1.0_f32)
                        };
                        let v3 = if has3 {
                            F::abs(c3_val)
                        } else {
                            F::new(-1.0_f32)
                        };
                        let mut lbest = v0;
                        let mut lidx = lane as u32;
                        if v1 > lbest {
                            lbest = v1;
                            lidx = (lane + 32usize) as u32;
                        }
                        if v2 > lbest {
                            lbest = v2;
                            lidx = (lane + 64usize) as u32;
                        }
                        if v3 > lbest {
                            lbest = v3;
                            lidx = (lane + 96usize) as u32;
                        }
                        let best = plane_max(lbest);
                        let cand = if lbest == best { lidx } else { rem as u32 };
                        let piv_rel_raw = plane_min(cand) as usize;
                        let piv_rel = if piv_rel_raw < rem { piv_rel_raw } else { kk };
                        let piv = j0 + piv_rel;
                        let perturbed = pivot_eps > zero && best < pivot_eps;
                        let piv_grp = piv_rel >> 5usize;
                        let piv_lane = (piv_rel & 31usize) as u32;
                        let d0 = plane_shuffle(c0_val, piv_lane);
                        let d1 = plane_shuffle(c1_val, piv_lane);
                        let d2 = plane_shuffle(c2_val, piv_lane);
                        let d3 = plane_shuffle(c3_val, piv_lane);
                        let diag_raw = if piv_grp == 0usize {
                            d0
                        } else if piv_grp == 1usize {
                            d1
                        } else if piv_grp == 2usize {
                            d2
                        } else {
                            d3
                        };
                        let diag_pert = if perturbed {
                            if diag_raw >= zero {
                                pivot_eps
                            } else {
                                -pivot_eps
                            }
                        } else {
                            zero
                        };
                        let mut inv0 = zero;
                        if lane == 0usize {
                            if c0 + j0_global + k < pivots.len() {
                                pivots[c0 + j0_global + k] = (j0_global + piv) as u32;
                            }
                            s_piv_out[k_safe] = piv as u32;
                            if piv != k {
                                any_swap = 1u32;
                            }
                            if perturbed {
                                inv0 = one / diag_pert;
                            } else if best == zero {
                                inv0 = zero;
                                if sing0 == 0u32 {
                                    sing0 = (c0 + j0_global + k + 1) as u32;
                                }
                            } else {
                                inv0 = one / diag_raw;
                            }
                        }
                        let inv_d = plane_shuffle(inv0, 0u32);
                        if piv != k {
                            let piv_mod = piv_rel & 31usize;
                            let mut c = j0;
                            while c < j_end {
                                let c_safe = if c < smem_cols { c } else { 0usize };
                                let co = c_safe * stride;
                                let s0 = s_a[co + r0];
                                let s1 = if has1 { s_a[co + r1] } else { zero };
                                let s2 = if has2 { s_a[co + r2] } else { zero };
                                let s3 = if has3 { s_a[co + r3] } else { zero };
                                let vk = plane_shuffle(s0, kk as u32);
                                let vp0 = plane_shuffle(s0, piv_lane);
                                let vp1 = plane_shuffle(s1, piv_lane);
                                let vp2 = plane_shuffle(s2, piv_lane);
                                let vp3 = plane_shuffle(s3, piv_lane);
                                let vp = if piv_grp == 0usize {
                                    vp0
                                } else if piv_grp == 1usize {
                                    vp1
                                } else if piv_grp == 2usize {
                                    vp2
                                } else {
                                    vp3
                                };
                                if lane == kk {
                                    s_a[co + r0] = if perturbed && c == k { diag_pert } else { vp };
                                }
                                if piv_grp == 0usize {
                                    if lane == piv_mod {
                                        s_a[co + r0] = vk;
                                    }
                                } else if piv_grp == 1usize {
                                    if lane == piv_mod && has1 {
                                        s_a[co + r1] = vk;
                                    }
                                } else if piv_grp == 2usize {
                                    if lane == piv_mod && has2 {
                                        s_a[co + r2] = vk;
                                    }
                                } else if lane == piv_mod && has3 {
                                    s_a[co + r3] = vk;
                                }
                                c += 1;
                            }
                        } else if perturbed && lane == kk {
                            s_a[col_k + r0] = diag_pert;
                        }
                        if inv_d != zero {
                            let l0 = if lane > kk {
                                s_a[col_k + r0] * inv_d
                            } else {
                                zero
                            };
                            let l1 = if has1 { s_a[col_k + r1] * inv_d } else { zero };
                            let l2 = if has2 { s_a[col_k + r2] * inv_d } else { zero };
                            let l3 = if has3 { s_a[col_k + r3] * inv_d } else { zero };
                            if lane > kk {
                                s_a[col_k + r0] = l0;
                            }
                            if has1 {
                                s_a[col_k + r1] = l1;
                            }
                            if has2 {
                                s_a[col_k + r2] = l2;
                            }
                            if has3 {
                                s_a[col_k + r3] = l3;
                            }
                            let mut c = k + 1usize;
                            while c + 4usize <= j_end {
                                let co0 = c * stride;
                                let co1 = (c + 1usize) * stride;
                                let co2 = (c + 2usize) * stride;
                                let co3 = (c + 3usize) * stride;
                                let a0 = s_a[co0 + r0];
                                let a1 = s_a[co1 + r0];
                                let a2 = s_a[co2 + r0];
                                let a3 = s_a[co3 + r0];
                                let u0 = plane_shuffle(a0, kk as u32);
                                let u1 = plane_shuffle(a1, kk as u32);
                                let u2 = plane_shuffle(a2, kk as u32);
                                let u3 = plane_shuffle(a3, kk as u32);
                                if lane > kk {
                                    s_a[co0 + r0] = a0 - l0 * u0;
                                    s_a[co1 + r0] = a1 - l0 * u1;
                                    s_a[co2 + r0] = a2 - l0 * u2;
                                    s_a[co3 + r0] = a3 - l0 * u3;
                                }
                                if has1 {
                                    s_a[co0 + r1] -= l1 * u0;
                                    s_a[co1 + r1] -= l1 * u1;
                                    s_a[co2 + r1] -= l1 * u2;
                                    s_a[co3 + r1] -= l1 * u3;
                                }
                                if has2 {
                                    s_a[co0 + r2] -= l2 * u0;
                                    s_a[co1 + r2] -= l2 * u1;
                                    s_a[co2 + r2] -= l2 * u2;
                                    s_a[co3 + r2] -= l2 * u3;
                                }
                                if has3 {
                                    s_a[co0 + r3] -= l3 * u0;
                                    s_a[co1 + r3] -= l3 * u1;
                                    s_a[co2 + r3] -= l3 * u2;
                                    s_a[co3 + r3] -= l3 * u3;
                                }
                                c += 4usize;
                            }
                            while c < j_end {
                                let co = c * stride;
                                let a0 = s_a[co + r0];
                                let u_kc = plane_shuffle(a0, kk as u32);
                                if lane > kk {
                                    s_a[co + r0] = a0 - l0 * u_kc;
                                }
                                if has1 {
                                    s_a[co + r1] -= l1 * u_kc;
                                }
                                if has2 {
                                    s_a[co + r2] -= l2 * u_kc;
                                }
                                if has3 {
                                    s_a[co + r3] -= l3 * u_kc;
                                }
                                c += 1;
                            }
                        }
                        kk += 1;
                    }
                }
                if lane == 0usize {
                    if sing0 != 0u32 {
                        status[0] = sing0 as i32;
                    }
                    s_max_i[0] = any_swap;
                }
            }
            sync_cube();
            if s_max_i[0] != 0u32 {
                if tid < n_rem && (tid < j0 || tid >= j_end) {
                    let sc = tid * stride;
                    let mut k = j0;
                    while k < j_end {
                        let k_safe = if k < smem_cols { k } else { 0usize };
                        let piv = s_piv_out[k_safe] as usize;
                        if piv != k && piv < smem_cols {
                            let tmp = s_a[sc + k_safe];
                            s_a[sc + k_safe] = s_a[sc + piv];
                            s_a[sc + piv] = tmp;
                        }
                        k += 1;
                    }
                }
                sync_cube();
            }

            if j_end < n_rem {
                // b. Trailing TRSM `L_11 * U_12 = A_12` in SMEM (zero barriers).
                if comptime!(smem_cols > 64) {
                    let mut c0_t = j_end + warp * 2usize;
                    while c0_t < n_rem {
                        let c1_t = c0_t + 1usize;
                        let has_c1 = c1_t < n_rem;
                        let sc0 = c0_t * stride;
                        let sc1 = if has_c1 { c1_t * stride } else { 0usize };
                        let mut v0 = s_a[sc0 + j0 + lane];
                        let mut v1 = if has_c1 { s_a[sc1 + j0 + lane] } else { zero };
                        let mut p = 0usize;
                        while p < 32usize {
                            let vp0 = plane_shuffle(v0, p as u32);
                            let vp1 = plane_shuffle(v1, p as u32);
                            if lane > p {
                                let lv = s_a[(j0 + p) * stride + j0 + lane];
                                v0 -= lv * vp0;
                                v1 -= lv * vp1;
                            }
                            p += 1;
                        }
                        s_a[sc0 + j0 + lane] = v0;
                        if has_c1 {
                            s_a[sc1 + j0 + lane] = v1;
                        }
                        c0_t += 16usize;
                    }
                } else {
                    // nb == 16: two half-warps per warp -> 4 cols/warp (32 cols/pass across 8 warps).
                    let half = lane >> 4usize;
                    let hlane = lane & 15usize;
                    let hbase = half * 16usize;
                    let mut c_base_t = j_end + warp * 4usize;
                    while c_base_t < n_rem {
                        let c0_t = c_base_t + half * 2usize;
                        let c1_t = c0_t + 1usize;
                        let has_c0 = c0_t < n_rem;
                        let has_c1 = c1_t < n_rem;
                        let sc0 = if has_c0 { c0_t * stride } else { 0usize };
                        let sc1 = if has_c1 { c1_t * stride } else { 0usize };
                        let mut v0 = if has_c0 { s_a[sc0 + j0 + hlane] } else { zero };
                        let mut v1 = if has_c1 { s_a[sc1 + j0 + hlane] } else { zero };
                        let mut p = 0usize;
                        while p < 16usize {
                            let src = (hbase + p) as u32;
                            let vp0 = plane_shuffle(v0, src);
                            let vp1 = plane_shuffle(v1, src);
                            if hlane > p {
                                let lv = s_a[(j0 + p) * stride + j0 + hlane];
                                v0 -= lv * vp0;
                                v1 -= lv * vp1;
                            }
                            p += 1;
                        }
                        if has_c0 {
                            s_a[sc0 + j0 + hlane] = v0;
                        }
                        if has_c1 {
                            s_a[sc1 + j0 + hlane] = v1;
                        }
                        c_base_t += 32usize;
                    }
                }
                sync_cube();

                // c. Register-blocked trailing GEMM `A_22 -= L_21 * U_12` in SMEM.
                let n_trail = n_rem - j_end;
                if n_trail <= 32usize {
                    let r0 = tx;
                    let r1 = tx + 16usize;
                    let c0_g = ty;
                    let c1_g = ty + 16usize;
                    let has_r0 = r0 < n_trail;
                    let has_r1 = r1 < n_trail;
                    let has_c0 = c0_g < n_trail;
                    let has_c1 = c1_g < n_trail;
                    let sr0 = if has_r0 { j_end + r0 } else { 0usize };
                    let sr1 = if has_r1 { j_end + r1 } else { 0usize };
                    let sc0 = if has_c0 {
                        (j_end + c0_g) * stride
                    } else {
                        0usize
                    };
                    let sc1 = if has_c1 {
                        (j_end + c1_g) * stride
                    } else {
                        0usize
                    };
                    let mut a00 = zero;
                    let mut a10 = zero;
                    let mut a01 = zero;
                    let mut a11 = zero;
                    if comptime!(smem_cols <= 64) {
                        #[unroll]
                        for kp in 0usize..16usize {
                            let po = (j0 + kp) * stride;
                            let l0 = s_a[po + sr0];
                            let l1 = s_a[po + sr1];
                            let u0 = s_a[sc0 + j0 + kp];
                            let u1 = s_a[sc1 + j0 + kp];
                            a00 += l0 * u0;
                            a10 += l1 * u0;
                            a01 += l0 * u1;
                            a11 += l1 * u1;
                        }
                    } else {
                        let mut kp = 0usize;
                        while kp < 32usize {
                            #[unroll]
                            for q in 0usize..4usize {
                                let kq = kp + q;
                                let po = (j0 + kq) * stride;
                                let l0 = s_a[po + sr0];
                                let l1 = s_a[po + sr1];
                                let u0 = s_a[sc0 + j0 + kq];
                                let u1 = s_a[sc1 + j0 + kq];
                                a00 += l0 * u0;
                                a10 += l1 * u0;
                                a01 += l0 * u1;
                                a11 += l1 * u1;
                            }
                            kp += 4usize;
                        }
                    }
                    if has_c0 {
                        if has_r0 {
                            s_a[sc0 + sr0] -= a00;
                        }
                        if has_r1 {
                            s_a[sc0 + sr1] -= a10;
                        }
                    }
                    if has_c1 {
                        if has_r0 {
                            s_a[sc1 + sr0] -= a01;
                        }
                        if has_r1 {
                            s_a[sc1 + sr1] -= a11;
                        }
                    }
                } else if n_trail <= 48usize {
                    let r0 = tx;
                    let r1 = tx + 16usize;
                    let r2 = tx + 32usize;
                    let c0_g = ty;
                    let c1_g = ty + 16usize;
                    let c2_g = ty + 32usize;
                    let has_r0 = r0 < n_trail;
                    let has_r1 = r1 < n_trail;
                    let has_r2 = r2 < n_trail;
                    let has_c0 = c0_g < n_trail;
                    let has_c1 = c1_g < n_trail;
                    let has_c2 = c2_g < n_trail;
                    let sr0 = if has_r0 { j_end + r0 } else { 0usize };
                    let sr1 = if has_r1 { j_end + r1 } else { 0usize };
                    let sr2 = if has_r2 { j_end + r2 } else { 0usize };
                    let sc0 = if has_c0 {
                        (j_end + c0_g) * stride
                    } else {
                        0usize
                    };
                    let sc1 = if has_c1 {
                        (j_end + c1_g) * stride
                    } else {
                        0usize
                    };
                    let sc2 = if has_c2 {
                        (j_end + c2_g) * stride
                    } else {
                        0usize
                    };
                    let mut a00 = zero;
                    let mut a10 = zero;
                    let mut a20 = zero;
                    let mut a01 = zero;
                    let mut a11 = zero;
                    let mut a21 = zero;
                    let mut a02 = zero;
                    let mut a12 = zero;
                    let mut a22 = zero;
                    if comptime!(smem_cols <= 64) {
                        #[unroll]
                        for kp in 0usize..16usize {
                            let po = (j0 + kp) * stride;
                            let l0 = s_a[po + sr0];
                            let l1 = s_a[po + sr1];
                            let l2 = s_a[po + sr2];
                            let u0 = s_a[sc0 + j0 + kp];
                            let u1 = s_a[sc1 + j0 + kp];
                            let u2 = s_a[sc2 + j0 + kp];
                            a00 += l0 * u0;
                            a10 += l1 * u0;
                            a20 += l2 * u0;
                            a01 += l0 * u1;
                            a11 += l1 * u1;
                            a21 += l2 * u1;
                            a02 += l0 * u2;
                            a12 += l1 * u2;
                            a22 += l2 * u2;
                        }
                    } else {
                        let mut kp = 0usize;
                        while kp < 32usize {
                            #[unroll]
                            for q in 0usize..4usize {
                                let kq = kp + q;
                                let po = (j0 + kq) * stride;
                                let l0 = s_a[po + sr0];
                                let l1 = s_a[po + sr1];
                                let l2 = s_a[po + sr2];
                                let u0 = s_a[sc0 + j0 + kq];
                                let u1 = s_a[sc1 + j0 + kq];
                                let u2 = s_a[sc2 + j0 + kq];
                                a00 += l0 * u0;
                                a10 += l1 * u0;
                                a20 += l2 * u0;
                                a01 += l0 * u1;
                                a11 += l1 * u1;
                                a21 += l2 * u1;
                                a02 += l0 * u2;
                                a12 += l1 * u2;
                                a22 += l2 * u2;
                            }
                            kp += 4usize;
                        }
                    }
                    if has_c0 {
                        if has_r0 {
                            s_a[sc0 + sr0] -= a00;
                        }
                        if has_r1 {
                            s_a[sc0 + sr1] -= a10;
                        }
                        if has_r2 {
                            s_a[sc0 + sr2] -= a20;
                        }
                    }
                    if has_c1 {
                        if has_r0 {
                            s_a[sc1 + sr0] -= a01;
                        }
                        if has_r1 {
                            s_a[sc1 + sr1] -= a11;
                        }
                        if has_r2 {
                            s_a[sc1 + sr2] -= a21;
                        }
                    }
                    if has_c2 {
                        if has_r0 {
                            s_a[sc2 + sr0] -= a02;
                        }
                        if has_r1 {
                            s_a[sc2 + sr1] -= a12;
                        }
                        if has_r2 {
                            s_a[sc2 + sr2] -= a22;
                        }
                    }
                } else if comptime!(smem_cols > 80) {
                    let mut c_base = 0usize;
                    while c_base < n_trail {
                        let c0_g = c_base + ty;
                        let c1_g = c0_g + 16usize;
                        let c2_g = c0_g + 32usize;
                        let c3_g = c0_g + 48usize;
                        let has_c0 = c0_g < n_trail;
                        let has_c1 = c1_g < n_trail;
                        let has_c2 = c2_g < n_trail;
                        let has_c3 = c3_g < n_trail;
                        let sc0 = if has_c0 {
                            (j_end + c0_g) * stride
                        } else {
                            0usize
                        };
                        let sc1 = if has_c1 {
                            (j_end + c1_g) * stride
                        } else {
                            0usize
                        };
                        let sc2 = if has_c2 {
                            (j_end + c2_g) * stride
                        } else {
                            0usize
                        };
                        let sc3 = if has_c3 {
                            (j_end + c3_g) * stride
                        } else {
                            0usize
                        };
                        let mut r_base = 0usize;
                        while r_base < n_trail {
                            let r0 = r_base + tx;
                            let r1 = r0 + 16usize;
                            let r2 = r0 + 32usize;
                            let r3 = r0 + 48usize;
                            let has_r0 = r0 < n_trail;
                            let has_r1 = r1 < n_trail;
                            let has_r2 = r2 < n_trail;
                            let has_r3 = r3 < n_trail;
                            let sr0 = if has_r0 { j_end + r0 } else { 0usize };
                            let sr1 = if has_r1 { j_end + r1 } else { 0usize };
                            let sr2 = if has_r2 { j_end + r2 } else { 0usize };
                            let sr3 = if has_r3 { j_end + r3 } else { 0usize };
                            let mut a00 = zero;
                            let mut a10 = zero;
                            let mut a20 = zero;
                            let mut a30 = zero;
                            let mut a01 = zero;
                            let mut a11 = zero;
                            let mut a21 = zero;
                            let mut a31 = zero;
                            let mut a02 = zero;
                            let mut a12 = zero;
                            let mut a22 = zero;
                            let mut a32 = zero;
                            let mut a03 = zero;
                            let mut a13 = zero;
                            let mut a23 = zero;
                            let mut a33 = zero;
                            let mut kp = 0usize;
                            while kp < 32usize {
                                #[unroll]
                                for q in 0usize..4usize {
                                    let kq = kp + q;
                                    let po = (j0 + kq) * stride;
                                    let l0 = s_a[po + sr0];
                                    let l1 = s_a[po + sr1];
                                    let l2 = s_a[po + sr2];
                                    let l3 = s_a[po + sr3];
                                    let u0 = s_a[sc0 + j0 + kq];
                                    let u1 = s_a[sc1 + j0 + kq];
                                    let u2 = s_a[sc2 + j0 + kq];
                                    let u3 = s_a[sc3 + j0 + kq];
                                    a00 += l0 * u0;
                                    a10 += l1 * u0;
                                    a20 += l2 * u0;
                                    a30 += l3 * u0;
                                    a01 += l0 * u1;
                                    a11 += l1 * u1;
                                    a21 += l2 * u1;
                                    a31 += l3 * u1;
                                    a02 += l0 * u2;
                                    a12 += l1 * u2;
                                    a22 += l2 * u2;
                                    a32 += l3 * u2;
                                    a03 += l0 * u3;
                                    a13 += l1 * u3;
                                    a23 += l2 * u3;
                                    a33 += l3 * u3;
                                }
                                kp += 4usize;
                            }
                            if has_c0 {
                                if has_r0 {
                                    s_a[sc0 + sr0] -= a00;
                                }
                                if has_r1 {
                                    s_a[sc0 + sr1] -= a10;
                                }
                                if has_r2 {
                                    s_a[sc0 + sr2] -= a20;
                                }
                                if has_r3 {
                                    s_a[sc0 + sr3] -= a30;
                                }
                            }
                            if has_c1 {
                                if has_r0 {
                                    s_a[sc1 + sr0] -= a01;
                                }
                                if has_r1 {
                                    s_a[sc1 + sr1] -= a11;
                                }
                                if has_r2 {
                                    s_a[sc1 + sr2] -= a21;
                                }
                                if has_r3 {
                                    s_a[sc1 + sr3] -= a31;
                                }
                            }
                            if has_c2 {
                                if has_r0 {
                                    s_a[sc2 + sr0] -= a02;
                                }
                                if has_r1 {
                                    s_a[sc2 + sr1] -= a12;
                                }
                                if has_r2 {
                                    s_a[sc2 + sr2] -= a22;
                                }
                                if has_r3 {
                                    s_a[sc2 + sr3] -= a32;
                                }
                            }
                            if has_c3 {
                                if has_r0 {
                                    s_a[sc3 + sr0] -= a03;
                                }
                                if has_r1 {
                                    s_a[sc3 + sr1] -= a13;
                                }
                                if has_r2 {
                                    s_a[sc3 + sr2] -= a23;
                                }
                                if has_r3 {
                                    s_a[sc3 + sr3] -= a33;
                                }
                            }
                            r_base += 64usize;
                        }
                        c_base += 64usize;
                    }
                }
                sync_cube();
            }
            j0 += nb;
        }
    }
}

/// runtime-gated on `max_shared_memory_size`).
///
/// One 128-thread CTA per supernode loads the entire `k_s x k_s` diagonal block into `s_a` once,
/// factors all `k_s` columns with zero global memory traffic and zero `sync_storage()`, and stores
/// `L_11 \ U_11` back once. Uses 5 storage buffers (`<= 8` WebGPU limit).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_lu_smem_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    pivots: &mut [u32],
    status: &mut [i32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    j0_u32: u32,
    num_snodes: u32,
    pivot_eps: InputScalar,
    #[comptime] smem_cols: usize,
    #[comptime] use_plane: bool,
    #[comptime] red_len: usize,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize; // 0..8
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let stride = comptime!(smem_cols + 1);

    let s = snode_ids[idx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let j0 = j0_u32 as usize;
    let n_rem = k_s - j0;

    let mut s_a = Shared::<[F]>::new_slice(comptime!(smem_cols * (smem_cols + 1)));
    let mut s_piv_all = Shared::<[u32]>::new_slice(comptime!(smem_cols));
    let mut s_max_v = Shared::<[F]>::new_slice(red_len);
    let mut s_max_i = Shared::<[u32]>::new_slice(red_len);
    let mut s_piv = Shared::<[u32]>::new_slice(1usize);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    // 1. Coalesced load of F_11[j0..k_s, j0..k_s] into s_a (column-major, padded stride).
    let mut lc = warp;
    while lc < n_rem {
        let g_col = l_off + (j0 + lc) * m_s;
        let s_col = lc * stride;
        let mut r = lane;
        while r < n_rem {
            s_a[s_col + r] = l_values[g_col + j0 + r];
            r += 32usize;
        }
        lc += 8usize;
    }
    sync_cube();

    // 2. All-in-SMEM right-looking LU with partial pivoting on `0..n_rem`.
    if comptime!(smem_cols > 32 && use_plane) {
        lu_smem_blocked_panel_body::<F>(
            &mut s_a,
            &mut s_piv_all,
            &mut s_max_v,
            &mut s_max_i,
            &mut s_inv,
            pivots,
            status,
            c0,
            j0,
            n_rem,
            pivot_eps,
            smem_cols,
            true,
        );
    } else {
        let mut k = 0usize;
        while k < n_rem {
            let k_safe = if k < smem_cols { k } else { 0usize };
            let col_k = k_safe * stride;

            // 2a. Parallel argmax over rows k..n_rem in column k (`n_rem <= 108 < 128`, 1 elem/thread in warps 0..4).
            let r_arg = k + tid;
            let local_best = if r_arg < n_rem {
                F::abs(s_a[col_k + r_arg])
            } else {
                F::new(-1.0_f32)
            };
            let local_idx = if r_arg < n_rem {
                r_arg as u32
            } else {
                n_rem as u32
            };

            let piv: usize;
            let inv_d: F;

            if comptime!(use_plane) {
                let wmax = plane_max(local_best);
                let cand = if local_best == wmax {
                    local_idx
                } else {
                    n_rem as u32
                };
                let widx = plane_min(cand);
                if warp < 4usize && lane == 0 {
                    s_max_v[warp] = wmax;
                    s_max_i[warp] = widx;
                }
                if tid == 0 {
                    let d0 = s_a[col_k + k_safe];
                    s_inv[0] = if d0 != zero { one / d0 } else { zero };
                }
                sync_cube();

                // All 256 threads reduce the 4 warp winners in registers -> eliminates 1 barrier/col!
                let mut best = s_max_v[0];
                let mut piv_u32 = s_max_i[0];
                #[unroll]
                for w in 1usize..4usize {
                    let wv = s_max_v[w];
                    let wi = s_max_i[w];
                    if wv > best || (wv == best && wi < piv_u32) {
                        best = wv;
                        piv_u32 = wi;
                    }
                }
                piv = if (piv_u32 as usize) < n_rem {
                    piv_u32 as usize
                } else {
                    k
                };
                let perturbed = pivot_eps > zero && best < pivot_eps;
                if tid == 0 {
                    s_piv_all[k_safe] = piv as u32;
                    if c0 + j0 + k < pivots.len() {
                        pivots[c0 + j0 + k] = (j0 + piv) as u32;
                    }
                    if !perturbed && best == zero {
                        status[0] = (c0 + j0 + k + 1) as i32;
                    }
                }

                // 2b. Parallel full-width row swap across all n_rem columns + single-thread 1/diag.
                if piv != k {
                    if tid < n_rem {
                        let piv_safe = if piv < smem_cols { piv } else { 0usize };
                        let sc = tid * stride;
                        let tmp = s_a[sc + k_safe];
                        let raw = s_a[sc + piv_safe];
                        if tid == k {
                            let diag = if perturbed {
                                if raw >= zero { pivot_eps } else { -pivot_eps }
                            } else {
                                raw
                            };
                            s_a[sc + k_safe] = diag;
                            s_inv[0] = if perturbed || best > zero {
                                one / diag
                            } else {
                                zero
                            };
                        } else {
                            s_a[sc + k_safe] = raw;
                        }
                        s_a[sc + piv_safe] = tmp;
                    }
                    sync_cube();
                    inv_d = s_inv[0];
                } else if perturbed {
                    if tid == 0 {
                        let raw = s_a[col_k + k_safe];
                        let diag = if raw >= zero { pivot_eps } else { -pivot_eps };
                        s_a[col_k + k_safe] = diag;
                        s_inv[0] = one / diag;
                    }
                    sync_cube();
                    inv_d = s_inv[0];
                } else {
                    inv_d = if best > zero { s_inv[0] } else { zero };
                }
            } else {
                if tid < 128usize {
                    s_max_v[tid] = local_best;
                    s_max_i[tid] = local_idx;
                }
                sync_cube();
                let mut step = 64usize;
                while step > 0 {
                    if tid < step {
                        let vo = s_max_v[tid + step];
                        let io = s_max_i[tid + step];
                        let vs = s_max_v[tid];
                        let is = s_max_i[tid];
                        if vo > vs || (vo == vs && io < is) {
                            s_max_v[tid] = vo;
                            s_max_i[tid] = io;
                        }
                    }
                    sync_cube();
                    step >>= 1;
                }
                if tid == 0 {
                    let piv_u32 = s_max_i[0];
                    let best = s_max_v[0];
                    let p_loc = if (piv_u32 as usize) < n_rem {
                        piv_u32 as usize
                    } else {
                        k
                    };
                    let piv_safe = if p_loc < smem_cols { p_loc } else { 0usize };
                    s_piv[0] = p_loc as u32;
                    s_piv_all[k_safe] = p_loc as u32;
                    if c0 + j0 + k < pivots.len() {
                        pivots[c0 + j0 + k] = (j0 + p_loc) as u32;
                    }
                    let mut diag = s_a[col_k + piv_safe];
                    if pivot_eps > zero && best < pivot_eps {
                        diag = if diag >= zero { pivot_eps } else { -pivot_eps };
                        s_a[col_k + piv_safe] = diag;
                        s_inv[0] = one / diag;
                    } else if best == zero {
                        s_inv[0] = zero;
                        status[0] = (c0 + j0 + k + 1) as i32;
                    } else {
                        s_inv[0] = one / diag;
                    }
                }
                sync_cube();
                piv = s_piv[0] as usize;
                inv_d = s_inv[0];

                // 2b. Parallel full-width row swap across all n_rem columns (`n_rem <= 108 < 128`).
                if piv != k && tid < n_rem {
                    let piv_safe = if piv < smem_cols { piv } else { 0usize };
                    let sc = tid * stride;
                    let tmp = s_a[sc + k_safe];
                    s_a[sc + k_safe] = s_a[sc + piv_safe];
                    s_a[sc + piv_safe] = tmp;
                }
                sync_cube();
            }

            // 2c. Fused column-k scale (in registers) + trailing rank-1 update in SMEM.
            let r0 = k + 1 + lane;
            let r1 = r0 + 32usize;
            let has0 = inv_d != zero && r0 < n_rem;
            let has1 = inv_d != zero && r1 < n_rem;
            let lv0 = if has0 { s_a[col_k + r0] * inv_d } else { zero };
            let lv1 = if has1 { s_a[col_k + r1] * inv_d } else { zero };

            if comptime!(smem_cols > 96) {
                let r2 = r0 + 64usize;
                let r3 = r0 + 96usize;
                let has2 = inv_d != zero && r2 < n_rem;
                let has3 = inv_d != zero && r3 < n_rem;
                let lv2 = if has2 { s_a[col_k + r2] * inv_d } else { zero };
                let lv3 = if has3 { s_a[col_k + r3] * inv_d } else { zero };
                if inv_d != zero && k + 1 < n_rem {
                    let mut c = k + 1 + warp;
                    while c < n_rem {
                        let co = c * stride;
                        let u_kc = s_a[co + k_safe];
                        if has0 {
                            s_a[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_a[co + r1] -= lv1 * u_kc;
                        }
                        if has2 {
                            s_a[co + r2] -= lv2 * u_kc;
                        }
                        if has3 {
                            s_a[co + r3] -= lv3 * u_kc;
                        }
                        c += 8usize;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_a[col_k + r0] = lv0;
                    }
                    if has1 {
                        s_a[col_k + r1] = lv1;
                    }
                    if has2 {
                        s_a[col_k + r2] = lv2;
                    }
                    if has3 {
                        s_a[col_k + r3] = lv3;
                    }
                }
            } else if comptime!(smem_cols > 64) {
                let r2 = r0 + 64usize;
                let has2 = inv_d != zero && r2 < n_rem;
                let lv2 = if has2 { s_a[col_k + r2] * inv_d } else { zero };
                if inv_d != zero && k + 1 < n_rem {
                    let mut c = k + 1 + warp;
                    while c < n_rem {
                        let co = c * stride;
                        let u_kc = s_a[co + k_safe];
                        if has0 {
                            s_a[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_a[co + r1] -= lv1 * u_kc;
                        }
                        if has2 {
                            s_a[co + r2] -= lv2 * u_kc;
                        }
                        c += 8usize;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_a[col_k + r0] = lv0;
                    }
                    if has1 {
                        s_a[col_k + r1] = lv1;
                    }
                    if has2 {
                        s_a[col_k + r2] = lv2;
                    }
                }
            } else {
                if inv_d != zero && k + 1 < n_rem {
                    let mut c = k + 1 + warp;
                    while c < n_rem {
                        let co = c * stride;
                        let u_kc = s_a[co + k_safe];
                        if has0 {
                            s_a[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_a[co + r1] -= lv1 * u_kc;
                        }
                        c += 8usize;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_a[col_k + r0] = lv0;
                    }
                    if has1 {
                        s_a[col_k + r1] = lv1;
                    }
                }
            }
            k += 1;
        }
    }

    // Ensure final writes to s_a and s_piv_all are visible before storing back to global memory.
    sync_cube();

    // 3. Coalesced store of factored L_11 \ U_11 back to l_values.
    let mut wc = warp;
    while wc < n_rem {
        let g_col = l_off + (j0 + wc) * m_s;
        let s_col = wc * stride;
        let mut r = lane;
        while r < n_rem {
            l_values[g_col + j0 + r] = s_a[s_col + r];
            r += 32usize;
        }
        wc += 8usize;
    }

    // 4. When finishing a multi-CTA blocked panel (`j0 > 0`), fuse left-column row swaps `0..j0`
    //    directly into this launch (zero extra kernel launch, disjoint columns from `j0..k_s`).
    if j0 > 0usize {
        let mut lc_swp = tid;
        while lc_swp < j0 {
            let col_off = l_off + lc_swp * m_s;
            let mut p = 0usize;
            while p < n_rem {
                let p_safe = if p < smem_cols { p } else { 0usize };
                let p_dst = s_piv_all[p_safe] as usize;
                if p_dst != p {
                    let tmp = l_values[col_off + j0 + p];
                    l_values[col_off + j0 + p] = l_values[col_off + j0 + p_dst];
                    l_values[col_off + j0 + p_dst] = tmp;
                }
                p += 1;
            }
            lc_swp += 256usize;
        }
    }
}

/// Fused CB zero + parent-centric small-child extend-add + all-in-SMEM diagonal LU panel
/// (`k_s <= smem_cols`).
///
/// Packs `[parent_meta (3*S) | child_pairs (2*K) | rel_maps]` into `ext_tables` (7 storage
/// buffers `<= 8` WebGPU limit) and streams `rel_maps` from L1 cache so the SMEM footprint
/// matches `batched_snode_lu_smem_panel_kernel` identically (`<= 32 KB` on Metal, `<= 48 KB`
/// on CUDA).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_lu_ext_smem_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    u_values: &mut [F],
    cb: &mut [F],
    pivots: &mut [u32],
    status: &mut [i32],
    snode_meta: &[u32],
    ext_tables: &[u32], // [parent_meta (3*S) | child_pairs (2*K) | rel_maps]
    num_snodes: u32,
    children_base_u32: u32,
    pivot_eps: InputScalar,
    #[comptime] smem_cols: usize,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
    #[comptime] red_len: usize,
    #[comptime] fuse_offdiag: bool,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let stride = comptime!(smem_cols + 1);
    let children_base = children_base_u32 as usize;

    let w0 = ext_tables[idx * 3];
    let cb_touched = (w0 & 0x8000_0000u32) != 0u32;
    let s = (w0 & 0x7fff_ffffu32) as usize;
    let c_start = ext_tables[idx * 3 + 1] as usize;
    let c_end = ext_tables[idx * 3 + 2] as usize;

    let sbase = if s * 8 + 7 < snode_meta.len() {
        s * 8
    } else {
        0usize
    };
    let c0 = snode_meta[sbase] as usize;
    let k_s = snode_meta[sbase + 1] as usize;
    let m_s = snode_meta[sbase + 2] as usize;
    let l_off = snode_meta[sbase + 3] as usize;
    let u_off = snode_meta[sbase + 4] as usize;
    let cb_off = snode_meta[sbase + 5] as usize;
    let m_off = m_s - k_s;

    let mut s_a = Shared::<[F]>::new_slice(comptime!(smem_cols * (smem_cols + 1)));
    let mut s_rel = Shared::<[u32]>::new_slice(comptime!(LU_PARENT_EXTEND_MAX_MOFF));
    let mut s_max_v = Shared::<[F]>::new_slice(red_len);
    let mut s_max_i = Shared::<[u32]>::new_slice(red_len);
    let mut s_piv = Shared::<[u32]>::new_slice(1usize);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);
    let mut s_tile = Shared::<[F]>::new_slice(comptime!(if fuse_offdiag && use_plane {
        64usize * 17usize
    } else {
        1usize
    }));

    // 0. Preload F_11[0..k_s, 0..k_s] into SMEM and zero CB_s when touched.
    let mut lc = warp;
    while lc < k_s {
        let g_col = l_off + lc * m_s;
        let s_col = lc * stride;
        let mut r = lane;
        while r < k_s {
            s_a[s_col + r] = l_values[g_col + r];
            r += 32usize;
        }
        lc += 8usize;
    }
    if cb_touched && m_off > 0usize {
        let total = m_off * m_off;
        let mut zi = tid;
        while zi < total {
            cb[cb_off + zi] = zero;
            zi += 256usize;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
    }
    sync_cube();

    // 1. Extend-add all children (`m_off_c <= LU_PARENT_EXTEND_MAX_MOFF`):
    //    F_11 entries (`c_p < k_s && r_p < k_s`) accumulate directly in SMEM `s_a`,
    //    eliminating global RMWs and the subsequent reload pass.
    let ext_len = ext_tables.len();
    let mut e = c_start;
    while e < c_end {
        let p_raw = children_base + e * 2;
        let p_safe = if p_raw + 1 < ext_len { p_raw } else { 0usize };
        let child = ext_tables[p_safe] as usize;
        let rel_off = ext_tables[p_safe + 1] as usize;
        let cbase = if child * 8 + 7 < snode_meta.len() {
            child * 8
        } else {
            0usize
        };
        let c_ncols = snode_meta[cbase + 1] as usize;
        let c_nrows = snode_meta[cbase + 2] as usize;
        let c_cb_off = snode_meta[cbase + 5] as usize;
        let m_off_c = c_nrows - c_ncols;

        if tid < m_off_c && tid < LU_PARENT_EXTEND_MAX_MOFF {
            let ri_g = if rel_off + tid < ext_len {
                rel_off + tid
            } else {
                0usize
            };
            s_rel[tid] = ext_tables[ri_g];
        }
        sync_cube();

        let mut q = warp;
        while q < m_off_c {
            let q_safe = if q < LU_PARENT_EXTEND_MAX_MOFF {
                q
            } else {
                0usize
            };
            let c_p = s_rel[q_safe] as usize;
            let c_col = c_cb_off + q * m_off_c;
            let mut p = lane;
            if c_p < k_s {
                let s_col = c_p * stride;
                let dst_col = l_off + c_p * m_s;
                while p < m_off_c {
                    let p_safe = if p < LU_PARENT_EXTEND_MAX_MOFF {
                        p
                    } else {
                        0usize
                    };
                    let r_p = s_rel[p_safe] as usize;
                    let val = cb[c_col + p];
                    if r_p < k_s {
                        s_a[s_col + r_p] += val;
                    } else {
                        l_values[dst_col + r_p] += val;
                    }
                    p += 32usize;
                }
            } else {
                let u_col = u_off + (c_p - k_s) * k_s;
                let cb_col = cb_off + (c_p - k_s) * m_off;
                while p < m_off_c {
                    let p_safe = if p < LU_PARENT_EXTEND_MAX_MOFF {
                        p
                    } else {
                        0usize
                    };
                    let r_p = s_rel[p_safe] as usize;
                    let val = cb[c_col + p];
                    if r_p < k_s {
                        u_values[u_col + r_p] += val;
                    } else {
                        cb[cb_col + (r_p - k_s)] += val;
                    }
                    p += 32usize;
                }
            }
            q += 8usize;
        }
        if comptime!(need_storage_sync) {
            if m_off > 0usize {
                sync_storage();
            }
        }
        sync_cube();
        e += 1;
    }

    // 2. All-in-SMEM right-looking LU with partial pivoting on `0..k_s`.
    if comptime!(smem_cols > 32 && use_plane) {
        lu_smem_blocked_panel_body::<F>(
            &mut s_a,
            &mut s_rel,
            &mut s_max_v,
            &mut s_max_i,
            &mut s_inv,
            pivots,
            status,
            c0,
            0usize,
            k_s,
            pivot_eps,
            smem_cols,
            fuse_offdiag,
        );
    } else {
        let mut k = 0usize;
        while k < k_s {
            let k_safe = if k < smem_cols { k } else { 0usize };
            let col_k = k_safe * stride;

            let r_arg = k + tid;
            let local_best = if r_arg < k_s {
                F::abs(s_a[col_k + r_arg])
            } else {
                F::new(-1.0_f32)
            };
            let local_idx = if r_arg < k_s {
                r_arg as u32
            } else {
                k_s as u32
            };

            let piv: usize;
            let inv_d: F;

            if comptime!(use_plane) {
                let wmax = plane_max(local_best);
                let cand = if local_best == wmax {
                    local_idx
                } else {
                    k_s as u32
                };
                let widx = plane_min(cand);
                if warp < 4usize && lane == 0 {
                    s_max_v[warp] = wmax;
                    s_max_i[warp] = widx;
                }
                if tid == 0 {
                    let d0 = s_a[col_k + k_safe];
                    s_inv[0] = if d0 != zero { one / d0 } else { zero };
                }
                sync_cube();

                let mut best = s_max_v[0];
                let mut piv_u32 = s_max_i[0];
                #[unroll]
                for w in 1usize..4usize {
                    let wv = s_max_v[w];
                    let wi = s_max_i[w];
                    if wv > best || (wv == best && wi < piv_u32) {
                        best = wv;
                        piv_u32 = wi;
                    }
                }
                piv = if (piv_u32 as usize) < k_s {
                    piv_u32 as usize
                } else {
                    k
                };
                let perturbed = pivot_eps > zero && best < pivot_eps;
                if tid == 0 {
                    if c0 + k < pivots.len() {
                        pivots[c0 + k] = piv as u32;
                    }
                    if comptime!(fuse_offdiag) {
                        s_rel[k_safe] = piv as u32;
                    }
                    if !perturbed && best == zero {
                        status[0] = (c0 + k + 1) as i32;
                    }
                }

                if piv != k {
                    if tid < k_s {
                        let piv_safe = if piv < smem_cols { piv } else { 0usize };
                        let sc = tid * stride;
                        let tmp = s_a[sc + k_safe];
                        let raw = s_a[sc + piv_safe];
                        if tid == k {
                            let diag = if perturbed {
                                if raw >= zero { pivot_eps } else { -pivot_eps }
                            } else {
                                raw
                            };
                            s_a[sc + k_safe] = diag;
                            s_inv[0] = if perturbed || best > zero {
                                one / diag
                            } else {
                                zero
                            };
                        } else {
                            s_a[sc + k_safe] = raw;
                        }
                        s_a[sc + piv_safe] = tmp;
                    }
                    sync_cube();
                    inv_d = s_inv[0];
                } else if perturbed {
                    if tid == 0 {
                        let raw = s_a[col_k + k_safe];
                        let diag = if raw >= zero { pivot_eps } else { -pivot_eps };
                        s_a[col_k + k_safe] = diag;
                        s_inv[0] = one / diag;
                    }
                    sync_cube();
                    inv_d = s_inv[0];
                } else {
                    inv_d = if best > zero { s_inv[0] } else { zero };
                }
            } else {
                if tid < 128usize {
                    s_max_v[tid] = local_best;
                    s_max_i[tid] = local_idx;
                }
                sync_cube();
                let mut step = 64usize;
                while step > 0 {
                    if tid < step {
                        let vo = s_max_v[tid + step];
                        let io = s_max_i[tid + step];
                        let vs = s_max_v[tid];
                        let is = s_max_i[tid];
                        if vo > vs || (vo == vs && io < is) {
                            s_max_v[tid] = vo;
                            s_max_i[tid] = io;
                        }
                    }
                    sync_cube();
                    step >>= 1;
                }
                if tid == 0 {
                    let piv_u32 = s_max_i[0];
                    let best = s_max_v[0];
                    let p_loc = if (piv_u32 as usize) < k_s {
                        piv_u32 as usize
                    } else {
                        k
                    };
                    let piv_safe = if p_loc < smem_cols { p_loc } else { 0usize };
                    s_piv[0] = p_loc as u32;
                    if c0 + k < pivots.len() {
                        pivots[c0 + k] = p_loc as u32;
                    }
                    let mut diag = s_a[col_k + piv_safe];
                    if pivot_eps > zero && best < pivot_eps {
                        diag = if diag >= zero { pivot_eps } else { -pivot_eps };
                        s_a[col_k + piv_safe] = diag;
                        s_inv[0] = one / diag;
                    } else if best == zero {
                        s_inv[0] = zero;
                        status[0] = (c0 + k + 1) as i32;
                    } else {
                        s_inv[0] = one / diag;
                    }
                }
                sync_cube();
                piv = s_piv[0] as usize;
                inv_d = s_inv[0];

                if piv != k && tid < k_s {
                    let piv_safe = if piv < smem_cols { piv } else { 0usize };
                    let sc = tid * stride;
                    let tmp = s_a[sc + k_safe];
                    s_a[sc + k_safe] = s_a[sc + piv_safe];
                    s_a[sc + piv_safe] = tmp;
                }
                sync_cube();
            }

            let r0 = k + 1 + lane;
            let r1 = r0 + 32usize;
            let has0 = inv_d != zero && r0 < k_s;
            let has1 = inv_d != zero && r1 < k_s;
            let lv0 = if has0 { s_a[col_k + r0] * inv_d } else { zero };
            let lv1 = if has1 { s_a[col_k + r1] * inv_d } else { zero };

            if comptime!(smem_cols > 96) {
                let r2 = r0 + 64usize;
                let r3 = r0 + 96usize;
                let has2 = inv_d != zero && r2 < k_s;
                let has3 = inv_d != zero && r3 < k_s;
                let lv2 = if has2 { s_a[col_k + r2] * inv_d } else { zero };
                let lv3 = if has3 { s_a[col_k + r3] * inv_d } else { zero };
                if inv_d != zero && k + 1 < k_s {
                    let mut c = k + 1 + warp;
                    while c < k_s {
                        let co = c * stride;
                        let u_kc = s_a[co + k_safe];
                        if has0 {
                            s_a[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_a[co + r1] -= lv1 * u_kc;
                        }
                        if has2 {
                            s_a[co + r2] -= lv2 * u_kc;
                        }
                        if has3 {
                            s_a[co + r3] -= lv3 * u_kc;
                        }
                        c += 8usize;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_a[col_k + r0] = lv0;
                    }
                    if has1 {
                        s_a[col_k + r1] = lv1;
                    }
                    if has2 {
                        s_a[col_k + r2] = lv2;
                    }
                    if has3 {
                        s_a[col_k + r3] = lv3;
                    }
                }
            } else if comptime!(smem_cols > 64) {
                let r2 = r0 + 64usize;
                let has2 = inv_d != zero && r2 < k_s;
                let lv2 = if has2 { s_a[col_k + r2] * inv_d } else { zero };
                if inv_d != zero && k + 1 < k_s {
                    let mut c = k + 1 + warp;
                    while c < k_s {
                        let co = c * stride;
                        let u_kc = s_a[co + k_safe];
                        if has0 {
                            s_a[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_a[co + r1] -= lv1 * u_kc;
                        }
                        if has2 {
                            s_a[co + r2] -= lv2 * u_kc;
                        }
                        c += 8usize;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_a[col_k + r0] = lv0;
                    }
                    if has1 {
                        s_a[col_k + r1] = lv1;
                    }
                    if has2 {
                        s_a[col_k + r2] = lv2;
                    }
                }
            } else {
                if inv_d != zero && k + 1 < k_s {
                    let mut c = k + 1 + warp;
                    while c < k_s {
                        let co = c * stride;
                        let u_kc = s_a[co + k_safe];
                        if has0 {
                            s_a[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_a[co + r1] -= lv1 * u_kc;
                        }
                        c += 8usize;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_a[col_k + r0] = lv0;
                    }
                    if has1 {
                        s_a[col_k + r1] = lv1;
                    }
                }
            }
            k += 1;
        }
        sync_cube();
    }

    // 4. Coalesced store of factored L_11 \ U_11 back to l_values.
    let mut wc = warp;
    while wc < k_s {
        let g_col = l_off + wc * m_s;
        let s_col = wc * stride;
        let mut r = lane;
        while r < k_s {
            l_values[g_col + r] = s_a[s_col + r];
            r += 32usize;
        }
        wc += 8usize;
    }

    if comptime!(fuse_offdiag && use_plane) {
        if m_off > 0usize {
            // 5a. Build P_s row gather map in dead s_rel[64..64+k_s] and pre-invert diag(U_11)
            //     in s_a (5b only reads strict lower triangle r > j, saving 2 barriers before 5c).
            if tid < k_s {
                s_rel[64usize + tid] = tid as u32;
            }
            sync_cube();
            if tid == 0usize {
                let mut st = 0usize;
                while st < k_s {
                    let p = s_rel[st] as usize;
                    if p != st && p < k_s {
                        let tmp = s_rel[64usize + st];
                        s_rel[64usize + st] = s_rel[64usize + p];
                        s_rel[64usize + p] = tmp;
                    }
                    st += 1;
                }
            }
            if tid < k_s {
                let d_idx = tid * stride + tid;
                let d = s_a[d_idx];
                s_a[d_idx] = if d != zero { one / d } else { zero };
            }
            sync_cube();

            // 5b. Solve L_11 * U_12 = P_s * F_12 in registers + SMEM (L_11 hot in s_a).
            //     8 warps stream 2 columns/warp simultaneously; 32 lanes x 2 rows/lane cover k_s <= 64.
            let r0 = lane;
            let r1 = lane + 32usize;
            let has_r0 = r0 < k_s;
            let has_r1 = r1 < k_s;
            let sr0 = if has_r0 {
                s_rel[64usize + r0] as usize
            } else {
                0usize
            };
            let sr1 = if has_r1 {
                s_rel[64usize + r1] as usize
            } else {
                0usize
            };
            let mut col0 = warp * 2usize;
            while col0 < m_off {
                let col1 = col0 + 1usize;
                let has_c1 = col1 < m_off;
                let u_col0 = u_off + col0 * k_s;
                let u_col1 = if has_c1 { u_off + col1 * k_s } else { 0usize };
                let mut v00 = if has_r0 { u_values[u_col0 + sr0] } else { zero };
                let mut v10 = if has_r1 { u_values[u_col0 + sr1] } else { zero };
                let mut v01 = if has_c1 && has_r0 {
                    u_values[u_col1 + sr0]
                } else {
                    zero
                };
                let mut v11 = if has_c1 && has_r1 {
                    u_values[u_col1 + sr1]
                } else {
                    zero
                };
                let mut j = 0usize;
                while j < k_s {
                    let j_col = j * stride;
                    if j < 32usize {
                        let vj0 = plane_shuffle(v00, j as u32);
                        let vj1 = plane_shuffle(v01, j as u32);
                        if r0 > j && has_r0 {
                            let l0 = s_a[j_col + r0];
                            v00 -= l0 * vj0;
                            v01 -= l0 * vj1;
                        }
                        if has_r1 {
                            let l1 = s_a[j_col + r1];
                            v10 -= l1 * vj0;
                            v11 -= l1 * vj1;
                        }
                    } else {
                        let vj0 = plane_shuffle(v10, (j - 32usize) as u32);
                        let vj1 = plane_shuffle(v11, (j - 32usize) as u32);
                        if r1 > j && has_r1 {
                            let l1 = s_a[j_col + r1];
                            v10 -= l1 * vj0;
                            v11 -= l1 * vj1;
                        }
                    }
                    j += 1;
                }
                if has_r0 {
                    u_values[u_col0 + r0] = v00;
                    if has_c1 {
                        u_values[u_col1 + r0] = v01;
                    }
                }
                if has_r1 {
                    u_values[u_col0 + r1] = v10;
                    if has_c1 {
                        u_values[u_col1 + r1] = v11;
                    }
                }
                col0 += 16usize;
            }

            // 5c. Solve L_21 * U_11 = F_21 in 16-row coalesced SMEM strips using 8 warps x 2
            //     rows/warp register + plane_shuffle solve (zero sync_cube inside the k_s loop).

            let lr = tid & 15usize;
            let c_grp = tid >> 4usize;
            let lr0 = warp * 2usize;
            let lr1 = lr0 + 1usize;
            let c0_l = lane;
            let c1_l = lane + 32usize;
            let has_c0 = c0_l < k_s;
            let has_c1 = c1_l < k_s;
            let inv0 = if has_c0 {
                s_a[c0_l * stride + c0_l]
            } else {
                zero
            };
            let inv1 = if has_c1 {
                s_a[c1_l * stride + c1_l]
            } else {
                zero
            };

            let mut r_base = 0usize;
            while r_base < m_off {
                let row = r_base + lr;
                let in_r = row < m_off;
                let mut lc = c_grp;
                while lc < k_s {
                    s_tile[lc * 17usize + lr] = if in_r {
                        l_values[l_off + k_s + row + lc * m_s]
                    } else {
                        zero
                    };
                    lc += 16usize;
                }
                sync_cube();

                let mut l00 = if has_c0 {
                    s_tile[c0_l * 17usize + lr0]
                } else {
                    zero
                };
                let mut l01 = if has_c0 {
                    s_tile[c0_l * 17usize + lr1]
                } else {
                    zero
                };
                let mut l10 = if has_c1 {
                    s_tile[c1_l * 17usize + lr0]
                } else {
                    zero
                };
                let mut l11 = if has_c1 {
                    s_tile[c1_l * 17usize + lr1]
                } else {
                    zero
                };

                let mut j = 0usize;
                while j < k_s {
                    if j < 32usize {
                        if c0_l == j {
                            l00 *= inv0;
                            l01 *= inv0;
                        }
                        let lj0 = plane_shuffle(l00, j as u32);
                        let lj1 = plane_shuffle(l01, j as u32);
                        if c0_l > j && has_c0 {
                            let u_jc = s_a[c0_l * stride + j];
                            l00 -= lj0 * u_jc;
                            l01 -= lj1 * u_jc;
                        }
                        if has_c1 {
                            let u_jc = s_a[c1_l * stride + j];
                            l10 -= lj0 * u_jc;
                            l11 -= lj1 * u_jc;
                        }
                    } else {
                        if c1_l == j {
                            l10 *= inv1;
                            l11 *= inv1;
                        }
                        let lj0 = plane_shuffle(l10, (j - 32usize) as u32);
                        let lj1 = plane_shuffle(l11, (j - 32usize) as u32);
                        if c1_l > j && has_c1 {
                            let u_jc = s_a[c1_l * stride + j];
                            l10 -= lj0 * u_jc;
                            l11 -= lj1 * u_jc;
                        }
                    }
                    j += 1usize;
                }

                if has_c0 {
                    s_tile[c0_l * 17usize + lr0] = l00;
                    s_tile[c0_l * 17usize + lr1] = l01;
                }
                if has_c1 {
                    s_tile[c1_l * 17usize + lr0] = l10;
                    s_tile[c1_l * 17usize + lr1] = l11;
                }
                sync_cube();

                let mut sc_w = c_grp;
                while sc_w < k_s {
                    if in_r {
                        l_values[l_off + k_s + row + sc_w * m_s] = s_tile[sc_w * 17usize + lr];
                    }
                    sc_w += 16usize;
                }
                r_base += 16usize;
                if r_base < m_off {
                    sync_cube();
                }
            }
        }
    }
}

/// Single-launch fused parent-centric extend-add + blocked in-SMEM LU panel + trailing TRSM/GEMM +
/// all-in-SMEM finish for root supernodes (`smem_panel_cols < k_s <= 128`, `m_off == 0`).
///
/// Reuses `s_a` (`4160` elems: `32 x 129` panel during `nb = 32` outer steps, then `64 x 65`
/// trailing block for the final all-in-SMEM finish) plus `s_u` (`16 x 33 = 528` elems) for
/// `37.7 KB` total SMEM in `f64` (`19.3 KB` in `f32`) and 6 storage buffers. Requires 32-lane
/// plane operations (`use_plane_32 == true`, 256 threads / 8 warps).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::needless_late_init
)]
fn batched_snode_lu_ext_root_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    cb: &[F],
    pivots: &mut [u32],
    status: &mut [i32],
    snode_meta: &[u32],
    ext_tables: &[u32], // [parent_meta (3*S) | child_pairs (2*K) | rel_maps]
    num_snodes: u32,
    children_base_u32: u32,
    pivot_eps: InputScalar,
    #[comptime] need_storage_sync: bool,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let children_base = children_base_u32 as usize;

    let w0 = ext_tables[idx * 3];
    let s = (w0 & 0x7fff_ffffu32) as usize;
    let c_start = ext_tables[idx * 3 + 1] as usize;
    let c_end = ext_tables[idx * 3 + 2] as usize;

    let sbase = if s * 8 + 7 < snode_meta.len() {
        s * 8
    } else {
        0usize
    };
    let c0 = snode_meta[sbase] as usize;
    let k_s = snode_meta[sbase + 1] as usize;
    let m_s = snode_meta[sbase + 2] as usize;
    let l_off = snode_meta[sbase + 3] as usize;

    let mut s_a = Shared::<[F]>::new_slice(comptime!(LU_EXT_ROOT_SA_ELEMS));
    let mut s_rel = Shared::<[u32]>::new_slice(comptime!(LU_PARENT_EXTEND_MAX_MOFF));
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(LU_EXT_ROOT_FIN_K));
    let mut s_max_v = Shared::<[F]>::new_slice(4usize);
    let mut s_max_i = Shared::<[u32]>::new_slice(4usize);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    // 0. Extend-add all children (`m_off_c <= LU_PARENT_EXTEND_MAX_MOFF`) into F_11 (`m_off == 0`).
    let ext_len = ext_tables.len();
    let mut e = c_start;
    while e < c_end {
        let p_raw = children_base + e * 2;
        let p_safe = if p_raw + 1 < ext_len { p_raw } else { 0usize };
        let child = ext_tables[p_safe] as usize;
        let rel_off = ext_tables[p_safe + 1] as usize;
        let cbase = if child * 8 + 7 < snode_meta.len() {
            child * 8
        } else {
            0usize
        };
        let c_ncols = snode_meta[cbase + 1] as usize;
        let c_nrows = snode_meta[cbase + 2] as usize;
        let c_cb_off = snode_meta[cbase + 5] as usize;
        let m_off_c = c_nrows - c_ncols;

        if tid < m_off_c && tid < LU_PARENT_EXTEND_MAX_MOFF {
            let ri_g = if rel_off + tid < ext_len {
                rel_off + tid
            } else {
                0usize
            };
            s_rel[tid] = ext_tables[ri_g];
        }
        sync_cube();

        let mut q = warp;
        while q < m_off_c {
            let q_safe = if q < LU_PARENT_EXTEND_MAX_MOFF {
                q
            } else {
                0usize
            };
            let c_p = s_rel[q_safe] as usize;
            let c_col = c_cb_off + q * m_off_c;
            if c_p < k_s {
                let dst_col = l_off + c_p * m_s;
                let mut p = lane;
                while p < m_off_c {
                    let p_safe = if p < LU_PARENT_EXTEND_MAX_MOFF {
                        p
                    } else {
                        0usize
                    };
                    let r_p = s_rel[p_safe] as usize;
                    if r_p < k_s {
                        l_values[dst_col + r_p] += cb[c_col + p];
                    }
                    p += 32usize;
                }
            }
            q += 8usize;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        e += 1;
    }

    // 1. Blocked nb=32 outer steps while `k_s - j0 > 64`.
    let mut j0 = 0usize;
    while k_s > j0 + LU_EXT_ROOT_FIN_K {
        let n_rem = k_s - j0;
        let p_stride = LU_EXT_ROOT_PANEL_STRIDE;

        // 1a. Load `n_rem x 32` panel into `s_a`.
        let mut lc = warp;
        while lc < LU_EXT_ROOT_NB {
            let g_col = l_off + (j0 + lc) * m_s;
            let s_col = lc * p_stride;
            let mut r = lane;
            while r < n_rem {
                s_a[s_col + r] = l_values[g_col + j0 + r];
                r += 32usize;
            }
            lc += 8usize;
        }
        sync_cube();

        // 1b. Factor `n_rem x 32` panel all-in-SMEM with partial pivoting.
        let mut panel_swapped = false;
        let mut loc_k = 0usize;
        while loc_k < LU_EXT_ROOT_NB {
            let col_k = loc_k * p_stride;
            let r_arg = loc_k + tid;
            let local_best = if r_arg < n_rem {
                F::abs(s_a[col_k + r_arg])
            } else {
                F::new(-1.0_f32)
            };
            let local_idx = if r_arg < n_rem {
                r_arg as u32
            } else {
                n_rem as u32
            };

            let wmax = plane_max(local_best);
            let cand = if local_best == wmax {
                local_idx
            } else {
                n_rem as u32
            };
            let widx = plane_min(cand);
            if warp < 4usize && lane == 0 {
                s_max_v[warp] = wmax;
                s_max_i[warp] = widx;
            }
            if tid == 0 {
                let d0 = s_a[col_k + loc_k];
                s_inv[0] = if d0 != zero { one / d0 } else { zero };
            }
            sync_cube();

            let mut best = s_max_v[0];
            let mut piv_u32 = s_max_i[0];
            #[unroll]
            for w in 1usize..4usize {
                let wv = s_max_v[w];
                let wi = s_max_i[w];
                if wv > best || (wv == best && wi < piv_u32) {
                    best = wv;
                    piv_u32 = wi;
                }
            }
            let piv = if (piv_u32 as usize) < n_rem {
                piv_u32 as usize
            } else {
                loc_k
            };
            let piv_safe = if piv < LU_EXT_ROOT_MAX_K { piv } else { 0usize };
            let perturbed = pivot_eps > zero && best < pivot_eps;
            if tid == 0 {
                s_piv[loc_k] = piv as u32;
                if c0 + j0 + loc_k < pivots.len() {
                    pivots[c0 + j0 + loc_k] = (j0 + piv) as u32;
                }
                if !perturbed && best == zero {
                    status[0] = (c0 + j0 + loc_k + 1) as i32;
                }
            }

            let inv_d: F;
            if piv != loc_k {
                panel_swapped = true;
                if tid < LU_EXT_ROOT_NB {
                    let sc = tid * p_stride;
                    let tmp = s_a[sc + loc_k];
                    let raw = s_a[sc + piv_safe];
                    if tid == loc_k {
                        let diag = if perturbed {
                            if raw >= zero { pivot_eps } else { -pivot_eps }
                        } else {
                            raw
                        };
                        s_a[sc + loc_k] = diag;
                        s_inv[0] = if perturbed || best > zero {
                            one / diag
                        } else {
                            zero
                        };
                    } else {
                        s_a[sc + loc_k] = raw;
                    }
                    s_a[sc + piv_safe] = tmp;
                }
                sync_cube();
                inv_d = s_inv[0];
            } else if perturbed {
                if tid == 0 {
                    let raw = s_a[col_k + loc_k];
                    let diag = if raw >= zero { pivot_eps } else { -pivot_eps };
                    s_a[col_k + loc_k] = diag;
                    s_inv[0] = one / diag;
                }
                sync_cube();
                inv_d = s_inv[0];
            } else {
                inv_d = if best > zero { s_inv[0] } else { zero };
            }

            let r0 = loc_k + 1 + lane;
            let r1 = r0 + 32usize;
            let r2 = r0 + 64usize;
            let r3 = r0 + 96usize;
            let has0 = inv_d != zero && r0 < n_rem;
            let has1 = inv_d != zero && r1 < n_rem;
            let has2 = inv_d != zero && r2 < n_rem;
            let has3 = inv_d != zero && r3 < n_rem;
            let lv0 = if has0 { s_a[col_k + r0] * inv_d } else { zero };
            let lv1 = if has1 { s_a[col_k + r1] * inv_d } else { zero };
            let lv2 = if has2 { s_a[col_k + r2] * inv_d } else { zero };
            let lv3 = if has3 { s_a[col_k + r3] * inv_d } else { zero };
            if inv_d != zero && loc_k + 1 < LU_EXT_ROOT_NB {
                let mut c = loc_k + 1 + warp;
                while c < LU_EXT_ROOT_NB {
                    let co = c * p_stride;
                    let u_kc = s_a[co + loc_k];
                    if has0 {
                        s_a[co + r0] -= lv0 * u_kc;
                    }
                    if has1 {
                        s_a[co + r1] -= lv1 * u_kc;
                    }
                    if has2 {
                        s_a[co + r2] -= lv2 * u_kc;
                    }
                    if has3 {
                        s_a[co + r3] -= lv3 * u_kc;
                    }
                    c += 8usize;
                }
            }
            sync_cube();
            if warp == 0 {
                if has0 {
                    s_a[col_k + r0] = lv0;
                }
                if has1 {
                    s_a[col_k + r1] = lv1;
                }
                if has2 {
                    s_a[col_k + r2] = lv2;
                }
                if has3 {
                    s_a[col_k + r3] = lv3;
                }
            }
            loc_k += 1;
        }
        sync_cube();

        // 1c. Store factored panel `s_a` back to `l_values` and apply panel row swaps to all
        //     disjoint columns (`0..j0` and `j0+32..k_s`) in parallel.
        let mut wc = warp;
        while wc < LU_EXT_ROOT_NB {
            let g_col = l_off + (j0 + wc) * m_s;
            let s_col = wc * p_stride;
            let mut r = lane;
            while r < n_rem {
                l_values[g_col + j0 + r] = s_a[s_col + r];
                r += 32usize;
            }
            wc += 8usize;
        }
        if panel_swapped && tid < k_s && (tid < j0 || tid >= j0 + LU_EXT_ROOT_NB) {
            let col_off = l_off + tid * m_s;
            let mut p = 0usize;
            while p < LU_EXT_ROOT_NB {
                let p_dst = s_piv[p] as usize;
                if p_dst != p && p_dst < n_rem {
                    let tmp = l_values[col_off + j0 + p];
                    l_values[col_off + j0 + p] = l_values[col_off + j0 + p_dst];
                    l_values[col_off + j0 + p_dst] = tmp;
                }
                p += 1;
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();

        // 1d. Trailing TRSM (`L_11 * U_12 = A_12`) + trailing GEMM (`A_22 -= L_21 * U_12`) in
        //     32-column tiles (4 cols/warp across 8 warps, zero barriers, register plane_shuffle).
        let n_trail = n_rem - LU_EXT_ROOT_NB;
        let mut c_tile = j0 + LU_EXT_ROOT_NB;
        while c_tile < k_s {
            let rem_c = k_s - c_tile;
            let tc_n = if rem_c < 32usize { rem_c } else { 32usize };

            // Warp-shuffle TRSM on up to 32 columns (4 cols per warp across 8 warps, zero barriers).
            let c0_t = warp * 4usize;
            let c1_t = c0_t + 1usize;
            let c2_t = c0_t + 2usize;
            let c3_t = c0_t + 3usize;
            let has_c0 = c0_t < tc_n;
            let has_c1 = c1_t < tc_n;
            let has_c2 = c2_t < tc_n;
            let has_c3 = c3_t < tc_n;
            if has_c0 {
                let g_c0 = l_off + (c_tile + c0_t) * m_s + j0;
                let g_c1 = if has_c1 {
                    l_off + (c_tile + c1_t) * m_s + j0
                } else {
                    0usize
                };
                let g_c2 = if has_c2 {
                    l_off + (c_tile + c2_t) * m_s + j0
                } else {
                    0usize
                };
                let g_c3 = if has_c3 {
                    l_off + (c_tile + c3_t) * m_s + j0
                } else {
                    0usize
                };
                let mut v0 = l_values[g_c0 + lane];
                let mut v1 = if has_c1 { l_values[g_c1 + lane] } else { zero };
                let mut v2 = if has_c2 { l_values[g_c2 + lane] } else { zero };
                let mut v3 = if has_c3 { l_values[g_c3 + lane] } else { zero };
                let mut p = 0usize;
                while p < LU_EXT_ROOT_NB {
                    let vp0 = plane_shuffle(v0, p as u32);
                    let vp1 = plane_shuffle(v1, p as u32);
                    let vp2 = plane_shuffle(v2, p as u32);
                    let vp3 = plane_shuffle(v3, p as u32);
                    if lane > p {
                        let lv = s_a[p * p_stride + lane];
                        v0 -= lv * vp0;
                        v1 -= lv * vp1;
                        v2 -= lv * vp2;
                        v3 -= lv * vp3;
                    }
                    p += 1;
                }
                l_values[g_c0 + lane] = v0;
                if has_c1 {
                    l_values[g_c1 + lane] = v1;
                }
                if has_c2 {
                    l_values[g_c2 + lane] = v2;
                }
                if has_c3 {
                    l_values[g_c3 + lane] = v3;
                }

                // Coalesced 32-lane x 2-row x 4-col register-blocked trailing GEMM: A_22 -= L_21 * U_12.
                let g_col0 = g_c0 + LU_EXT_ROOT_NB;
                let g_col1 = if has_c1 {
                    g_c1 + LU_EXT_ROOT_NB
                } else {
                    0usize
                };
                let g_col2 = if has_c2 {
                    g_c2 + LU_EXT_ROOT_NB
                } else {
                    0usize
                };
                let g_col3 = if has_c3 {
                    g_c3 + LU_EXT_ROOT_NB
                } else {
                    0usize
                };
                let mut r_base = 0usize;
                while r_base < n_trail {
                    let r0 = r_base + lane;
                    let r1 = r0 + 32usize;
                    let has0 = r0 < n_trail;
                    let has1 = r1 < n_trail;
                    let r0_s = if has0 {
                        LU_EXT_ROOT_NB + r0
                    } else {
                        LU_EXT_ROOT_NB
                    };
                    let r1_s = if has1 {
                        LU_EXT_ROOT_NB + r1
                    } else {
                        LU_EXT_ROOT_NB
                    };
                    let mut a00 = zero;
                    let mut a10 = zero;
                    let mut a01 = zero;
                    let mut a11 = zero;
                    let mut a02 = zero;
                    let mut a12 = zero;
                    let mut a03 = zero;
                    let mut a13 = zero;
                    let mut kp = 0usize;
                    while kp < LU_EXT_ROOT_NB {
                        let po = kp * p_stride;
                        let l0 = s_a[po + r0_s];
                        let l1 = s_a[po + r1_s];
                        let u0 = plane_shuffle(v0, kp as u32);
                        let u1 = plane_shuffle(v1, kp as u32);
                        let u2 = plane_shuffle(v2, kp as u32);
                        let u3 = plane_shuffle(v3, kp as u32);
                        a00 += l0 * u0;
                        a10 += l1 * u0;
                        a01 += l0 * u1;
                        a11 += l1 * u1;
                        a02 += l0 * u2;
                        a12 += l1 * u2;
                        a03 += l0 * u3;
                        a13 += l1 * u3;
                        kp += 1;
                    }
                    if has0 {
                        l_values[g_col0 + r0] -= a00;
                    }
                    if has1 {
                        l_values[g_col0 + r1] -= a10;
                    }
                    if has_c1 {
                        if has0 {
                            l_values[g_col1 + r0] -= a01;
                        }
                        if has1 {
                            l_values[g_col1 + r1] -= a11;
                        }
                    }
                    if has_c2 {
                        if has0 {
                            l_values[g_col2 + r0] -= a02;
                        }
                        if has1 {
                            l_values[g_col2 + r1] -= a12;
                        }
                    }
                    if has_c3 {
                        if has0 {
                            l_values[g_col3 + r0] -= a03;
                        }
                        if has1 {
                            l_values[g_col3 + r1] -= a13;
                        }
                    }
                    r_base += 64usize;
                }
            }
            c_tile += 32usize;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        j0 += LU_EXT_ROOT_NB;
    }

    // 2. Final all-in-SMEM blocked LU finish on `j0..k_s` (`n_fin <= 64`, stride 65, nb = 16).
    let n_fin = k_s - j0;
    let f_stride = LU_EXT_ROOT_FIN_STRIDE;
    let mut lc_f = warp;
    while lc_f < n_fin {
        let g_col = l_off + (j0 + lc_f) * m_s;
        let s_col = lc_f * f_stride;
        let mut r = lane;
        while r < n_fin {
            s_a[s_col + r] = l_values[g_col + j0 + r];
            r += 32usize;
        }
        lc_f += 8usize;
    }
    sync_cube();

    let tx = tid & 15usize;
    let ty = tid >> 4usize;
    let half = lane >> 4usize;
    let hlane = lane & 15usize;
    let hbase = half * 16usize;
    let mut fin_swapped = false;
    let mut f0 = 0usize;
    while f0 < n_fin {
        let mut fb = n_fin - f0;
        if fb > 16usize {
            fb = 16usize;
        }
        let f_end = f0 + fb;

        let mut fk = f0;
        while fk < f_end {
            let fk_safe = if fk < LU_EXT_ROOT_FIN_K { fk } else { 0usize };
            let col_k = fk_safe * f_stride;
            let r_arg = fk + tid;
            let local_best = if r_arg < n_fin {
                F::abs(s_a[col_k + r_arg])
            } else {
                F::new(-1.0_f32)
            };
            let local_idx = if r_arg < n_fin {
                r_arg as u32
            } else {
                n_fin as u32
            };
            let wmax = plane_max(local_best);
            let cand = if local_best == wmax {
                local_idx
            } else {
                n_fin as u32
            };
            let widx = plane_min(cand);
            if warp < 2usize && lane == 0 {
                s_max_v[warp] = wmax;
                s_max_i[warp] = widx;
            }
            if tid == 0 {
                let d0 = s_a[col_k + fk_safe];
                s_inv[0] = if d0 != zero { one / d0 } else { zero };
            }
            sync_cube();

            let mut best = s_max_v[0];
            let mut piv_u32 = s_max_i[0];
            let wv1 = s_max_v[1];
            let wi1 = s_max_i[1];
            if wv1 > best || (wv1 == best && wi1 < piv_u32) {
                best = wv1;
                piv_u32 = wi1;
            }
            let piv = if (piv_u32 as usize) < n_fin {
                piv_u32 as usize
            } else {
                fk
            };
            let piv_safe = if piv < LU_EXT_ROOT_FIN_K { piv } else { 0usize };
            let perturbed = pivot_eps > zero && best < pivot_eps;
            if tid == 0 {
                s_piv[fk_safe] = piv as u32;
                if c0 + j0 + fk < pivots.len() {
                    pivots[c0 + j0 + fk] = (j0 + piv) as u32;
                }
                if !perturbed && best == zero {
                    status[0] = (c0 + j0 + fk + 1) as i32;
                }
            }

            let inv_d: F;
            if piv != fk {
                fin_swapped = true;
                if tid < n_fin {
                    let sc = tid * f_stride;
                    let tmp = s_a[sc + fk_safe];
                    let raw = s_a[sc + piv_safe];
                    if tid == fk {
                        let diag = if perturbed {
                            if raw >= zero { pivot_eps } else { -pivot_eps }
                        } else {
                            raw
                        };
                        s_a[sc + fk_safe] = diag;
                        s_inv[0] = if perturbed || best > zero {
                            one / diag
                        } else {
                            zero
                        };
                    } else {
                        s_a[sc + fk_safe] = raw;
                    }
                    s_a[sc + piv_safe] = tmp;
                }
                sync_cube();
                inv_d = s_inv[0];
            } else if perturbed {
                if tid == 0 {
                    let raw = s_a[col_k + fk_safe];
                    let diag = if raw >= zero { pivot_eps } else { -pivot_eps };
                    s_a[col_k + fk_safe] = diag;
                    s_inv[0] = one / diag;
                }
                sync_cube();
                inv_d = s_inv[0];
            } else {
                inv_d = if best > zero { s_inv[0] } else { zero };
            }

            let r0 = fk + 1 + lane;
            let r1 = r0 + 32usize;
            let has0 = inv_d != zero && r0 < n_fin;
            let has1 = inv_d != zero && r1 < n_fin;
            let lv0 = if has0 { s_a[col_k + r0] * inv_d } else { zero };
            let lv1 = if has1 { s_a[col_k + r1] * inv_d } else { zero };
            if inv_d != zero && fk + 1 < f_end {
                let mut c = fk + 1 + warp;
                while c < f_end {
                    let co = c * f_stride;
                    let u_kc = s_a[co + fk_safe];
                    if has0 {
                        s_a[co + r0] -= lv0 * u_kc;
                    }
                    if has1 {
                        s_a[co + r1] -= lv1 * u_kc;
                    }
                    c += 8usize;
                }
            }
            sync_cube();
            if warp == 0 {
                if has0 {
                    s_a[col_k + r0] = lv0;
                }
                if has1 {
                    s_a[col_k + r1] = lv1;
                }
            }
            fk += 1;
        }
        sync_cube();

        if f_end < n_fin {
            // Half-warp TRSM (4 cols/warp = 32 cols/pass, zero barriers).
            let mut c_base_t = f_end + warp * 4usize;
            while c_base_t < n_fin {
                let c0_t = c_base_t + half * 2usize;
                let c1_t = c0_t + 1usize;
                let has_c0 = c0_t < n_fin;
                let has_c1 = c1_t < n_fin;
                let sc0 = if has_c0 { c0_t * f_stride } else { 0usize };
                let sc1 = if has_c1 { c1_t * f_stride } else { 0usize };
                let mut v0 = if has_c0 { s_a[sc0 + f0 + hlane] } else { zero };
                let mut v1 = if has_c1 { s_a[sc1 + f0 + hlane] } else { zero };
                let mut p = 0usize;
                while p < 16usize {
                    let src = (hbase + p) as u32;
                    let vp0 = plane_shuffle(v0, src);
                    let vp1 = plane_shuffle(v1, src);
                    if hlane > p {
                        let lv = s_a[(f0 + p) * f_stride + f0 + hlane];
                        v0 -= lv * vp0;
                        v1 -= lv * vp1;
                    }
                    p += 1;
                }
                if has_c0 {
                    s_a[sc0 + f0 + hlane] = v0;
                }
                if has_c1 {
                    s_a[sc1 + f0 + hlane] = v1;
                }
                c_base_t += 32usize;
            }
            sync_cube();

            // Register-blocked trailing SMEM GEMM (2x2 for <=32, 3x3/4x4 for <=48).
            let f_trail = n_fin - f_end;
            if f_trail <= 32usize {
                let r0 = tx;
                let r1 = tx + 16usize;
                let c0_g = ty;
                let c1_g = ty + 16usize;
                let has_r0 = r0 < f_trail;
                let has_r1 = r1 < f_trail;
                let has_c0 = c0_g < f_trail;
                let has_c1 = c1_g < f_trail;
                let sr0 = if has_r0 { f_end + r0 } else { 0usize };
                let sr1 = if has_r1 { f_end + r1 } else { 0usize };
                let sc0 = if has_c0 {
                    (f_end + c0_g) * f_stride
                } else {
                    0usize
                };
                let sc1 = if has_c1 {
                    (f_end + c1_g) * f_stride
                } else {
                    0usize
                };
                let mut a00 = zero;
                let mut a10 = zero;
                let mut a01 = zero;
                let mut a11 = zero;
                let mut kp = 0usize;
                while kp < 16usize {
                    let po = (f0 + kp) * f_stride;
                    let l0 = s_a[po + sr0];
                    let l1 = s_a[po + sr1];
                    let u0 = s_a[sc0 + f0 + kp];
                    let u1 = s_a[sc1 + f0 + kp];
                    a00 += l0 * u0;
                    a10 += l1 * u0;
                    a01 += l0 * u1;
                    a11 += l1 * u1;
                    kp += 1;
                }
                if has_c0 {
                    if has_r0 {
                        s_a[sc0 + sr0] -= a00;
                    }
                    if has_r1 {
                        s_a[sc0 + sr1] -= a10;
                    }
                }
                if has_c1 {
                    if has_r0 {
                        s_a[sc1 + sr0] -= a01;
                    }
                    if has_r1 {
                        s_a[sc1 + sr1] -= a11;
                    }
                }
            } else {
                // 32 < f_trail <= 48: 3x3 register-blocked across 16x16 threads (1 pass).
                let r0 = tx;
                let r1 = tx + 16usize;
                let r2 = tx + 32usize;
                let c0_g = ty;
                let c1_g = ty + 16usize;
                let c2_g = ty + 32usize;
                let has_r0 = r0 < f_trail;
                let has_r1 = r1 < f_trail;
                let has_r2 = r2 < f_trail;
                let has_c0 = c0_g < f_trail;
                let has_c1 = c1_g < f_trail;
                let has_c2 = c2_g < f_trail;
                let sr0 = if has_r0 { f_end + r0 } else { 0usize };
                let sr1 = if has_r1 { f_end + r1 } else { 0usize };
                let sr2 = if has_r2 { f_end + r2 } else { 0usize };
                let sc0 = if has_c0 {
                    (f_end + c0_g) * f_stride
                } else {
                    0usize
                };
                let sc1 = if has_c1 {
                    (f_end + c1_g) * f_stride
                } else {
                    0usize
                };
                let sc2 = if has_c2 {
                    (f_end + c2_g) * f_stride
                } else {
                    0usize
                };
                let mut a00 = zero;
                let mut a10 = zero;
                let mut a20 = zero;
                let mut a01 = zero;
                let mut a11 = zero;
                let mut a21 = zero;
                let mut a02 = zero;
                let mut a12 = zero;
                let mut a22 = zero;
                let mut kp = 0usize;
                while kp < 16usize {
                    let po = (f0 + kp) * f_stride;
                    let l0 = s_a[po + sr0];
                    let l1 = s_a[po + sr1];
                    let l2 = s_a[po + sr2];
                    let u0 = s_a[sc0 + f0 + kp];
                    let u1 = s_a[sc1 + f0 + kp];
                    let u2 = s_a[sc2 + f0 + kp];
                    a00 += l0 * u0;
                    a10 += l1 * u0;
                    a20 += l2 * u0;
                    a01 += l0 * u1;
                    a11 += l1 * u1;
                    a21 += l2 * u1;
                    a02 += l0 * u2;
                    a12 += l1 * u2;
                    a22 += l2 * u2;
                    kp += 1;
                }
                if has_c0 {
                    if has_r0 {
                        s_a[sc0 + sr0] -= a00;
                    }
                    if has_r1 {
                        s_a[sc0 + sr1] -= a10;
                    }
                    if has_r2 {
                        s_a[sc0 + sr2] -= a20;
                    }
                }
                if has_c1 {
                    if has_r0 {
                        s_a[sc1 + sr0] -= a01;
                    }
                    if has_r1 {
                        s_a[sc1 + sr1] -= a11;
                    }
                    if has_r2 {
                        s_a[sc1 + sr2] -= a21;
                    }
                }
                if has_c2 {
                    if has_r0 {
                        s_a[sc2 + sr0] -= a02;
                    }
                    if has_r1 {
                        s_a[sc2 + sr1] -= a12;
                    }
                    if has_r2 {
                        s_a[sc2 + sr2] -= a22;
                    }
                }
            }
            sync_cube();
        }
        f0 += 16usize;
    }

    // 3. Coalesced store of final block back to `l_values` and swap left columns `0..j0`.
    let mut wc_f = warp;
    while wc_f < n_fin {
        let g_col = l_off + (j0 + wc_f) * m_s;
        let s_col = wc_f * f_stride;
        let mut r = lane;
        while r < n_fin {
            l_values[g_col + j0 + r] = s_a[s_col + r];
            r += 32usize;
        }
        wc_f += 8usize;
    }
    if fin_swapped && j0 > 0usize && tid < j0 {
        let col_off = l_off + tid * m_s;
        let mut p = 0usize;
        while p < n_fin {
            let p_safe = if p < LU_EXT_ROOT_FIN_K { p } else { 0usize };
            let p_dst = s_piv[p_safe] as usize;
            if p_dst != p && p_dst < n_fin {
                let tmp = l_values[col_off + j0 + p];
                l_values[col_off + j0 + p] = l_values[col_off + j0 + p_dst];
                l_values[col_off + j0 + p_dst] = tmp;
            }
            p += 1;
        }
    }
}

/// Zero-barrier warp-0 SMEM panel LU with partial pivoting for `batched_lu_step_panel_kernel`
/// and `batched_lu_ext_step_panel_kernel` when `use_plane == true`, `step_nb <= 32`, and
/// `panel_stride <= LU_STEP_PANEL_STRIDE_96` (`rem <= 96`).
///
/// Warp 0 owns all `rem = k_s - j0` rows of columns `0..jb` (2 rows/lane for `rem <= 64`,
/// 3 rows/lane for `64 < rem <= 96`), eliminating 64–96 CTA `sync_cube()` barriers.
/// Caller must call `sync_cube()` before reading `s_l` across warps.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn lu_step_panel_warp0_body<F: Float>(
    s_l: &mut Shared<[F]>,
    pivots: &mut [u32],
    status: &mut [i32],
    c0: usize,
    j0: usize,
    k_s: usize,
    jb: usize,
    pivot_eps: F,
    #[comptime] step_nb: usize,
    #[comptime] panel_stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    if warp == 0usize {
        let rem = k_s - j0;
        let r0 = j0 + lane;
        let r1 = j0 + 32usize + lane;
        let has0 = lane < rem;
        let has1 = 32usize + lane < rem;
        let mut sing0 = 0u32;

        if rem <= 64usize {
            let mut jj = 0usize;
            while jj < jb {
                let k = j0 + jj;
                let jj_safe = if jj < step_nb { jj } else { 0usize };
                let sl_base = jj_safe * panel_stride;
                let c0_val = if has0 { s_l[sl_base + r0] } else { zero };
                let c1_val = if has1 { s_l[sl_base + r1] } else { zero };
                let v0 = if lane >= jj && has0 {
                    F::abs(c0_val)
                } else {
                    F::new(-1.0_f32)
                };
                let v1 = if has1 {
                    F::abs(c1_val)
                } else {
                    F::new(-1.0_f32)
                };
                let take1 = v1 > v0;
                let lbest = if take1 { v1 } else { v0 };
                let lidx = if take1 {
                    (lane + 32usize) as u32
                } else {
                    lane as u32
                };
                let best = plane_max(lbest);
                let cand = if lbest == best { lidx } else { rem as u32 };
                let piv_rel_raw = plane_min(cand) as usize;
                let piv_rel = if piv_rel_raw < rem { piv_rel_raw } else { jj };
                let piv = j0 + piv_rel;
                let perturbed = pivot_eps > zero && best < pivot_eps;
                let piv_lane = (piv_rel & 31usize) as u32;
                let d0 = plane_shuffle(c0_val, piv_lane);
                let d1 = plane_shuffle(c1_val, piv_lane);
                let diag_raw = if piv_rel < 32usize { d0 } else { d1 };
                let diag_pert = if perturbed {
                    if diag_raw >= zero {
                        pivot_eps
                    } else {
                        -pivot_eps
                    }
                } else {
                    zero
                };
                let mut inv0 = zero;
                if lane == 0usize {
                    if c0 + k < pivots.len() {
                        pivots[c0 + k] = piv as u32;
                    }
                    if perturbed {
                        inv0 = one / diag_pert;
                    } else if best == zero {
                        inv0 = zero;
                        if sing0 == 0u32 {
                            sing0 = (c0 + k + 1) as u32;
                        }
                    } else {
                        inv0 = one / diag_raw;
                    }
                }
                let inv_d = plane_shuffle(inv0, 0u32);
                if piv != k {
                    let piv_mod = piv_rel & 31usize;
                    let mut c = 0usize;
                    while c < jb {
                        let c_safe = if c < step_nb { c } else { 0usize };
                        let co = c_safe * panel_stride;
                        let s0 = if has0 { s_l[co + r0] } else { zero };
                        let s1 = if has1 { s_l[co + r1] } else { zero };
                        let vk = plane_shuffle(s0, jj as u32);
                        let vp0 = plane_shuffle(s0, piv_lane);
                        let vp1 = plane_shuffle(s1, piv_lane);
                        let vp = if piv_rel < 32usize { vp0 } else { vp1 };
                        if lane == jj && has0 {
                            s_l[co + r0] = if perturbed && c == jj { diag_pert } else { vp };
                        }
                        if piv_rel < 32usize {
                            if lane == piv_mod && has0 {
                                s_l[co + r0] = vk;
                            }
                        } else if lane == piv_mod && has1 {
                            s_l[co + r1] = vk;
                        }
                        c += 1;
                    }
                } else if perturbed && lane == jj && has0 {
                    s_l[sl_base + r0] = diag_pert;
                }
                if inv_d != zero {
                    let l0 = if lane > jj && has0 {
                        s_l[sl_base + r0] * inv_d
                    } else {
                        zero
                    };
                    let l1 = if has1 {
                        s_l[sl_base + r1] * inv_d
                    } else {
                        zero
                    };
                    if lane > jj && has0 {
                        s_l[sl_base + r0] = l0;
                    }
                    if has1 {
                        s_l[sl_base + r1] = l1;
                    }
                    let mut c = jj + 1usize;
                    while c + 4usize <= jb {
                        let co0 = c * panel_stride;
                        let co1 = (c + 1usize) * panel_stride;
                        let co2 = (c + 2usize) * panel_stride;
                        let co3 = (c + 3usize) * panel_stride;
                        let a0 = if has0 { s_l[co0 + r0] } else { zero };
                        let a1 = if has0 { s_l[co1 + r0] } else { zero };
                        let a2 = if has0 { s_l[co2 + r0] } else { zero };
                        let a3 = if has0 { s_l[co3 + r0] } else { zero };
                        let u0 = plane_shuffle(a0, jj as u32);
                        let u1 = plane_shuffle(a1, jj as u32);
                        let u2 = plane_shuffle(a2, jj as u32);
                        let u3 = plane_shuffle(a3, jj as u32);
                        if lane > jj && has0 {
                            s_l[co0 + r0] = a0 - l0 * u0;
                            s_l[co1 + r0] = a1 - l0 * u1;
                            s_l[co2 + r0] = a2 - l0 * u2;
                            s_l[co3 + r0] = a3 - l0 * u3;
                        }
                        if has1 {
                            s_l[co0 + r1] -= l1 * u0;
                            s_l[co1 + r1] -= l1 * u1;
                            s_l[co2 + r1] -= l1 * u2;
                            s_l[co3 + r1] -= l1 * u3;
                        }
                        c += 4usize;
                    }
                    while c < jb {
                        let co = c * panel_stride;
                        let a0 = if has0 { s_l[co + r0] } else { zero };
                        let u_kc = plane_shuffle(a0, jj as u32);
                        if lane > jj && has0 {
                            s_l[co + r0] = a0 - l0 * u_kc;
                        }
                        if has1 {
                            s_l[co + r1] -= l1 * u_kc;
                        }
                        c += 1;
                    }
                }
                jj += 1;
            }
        } else {
            let r2 = j0 + 64usize + lane;
            let has2 = 64usize + lane < rem;
            let mut jj = 0usize;
            while jj < jb {
                let k = j0 + jj;
                let jj_safe = if jj < step_nb { jj } else { 0usize };
                let sl_base = jj_safe * panel_stride;
                let c0_val = if has0 { s_l[sl_base + r0] } else { zero };
                let c1_val = if has1 { s_l[sl_base + r1] } else { zero };
                let c2_val = if has2 { s_l[sl_base + r2] } else { zero };
                let v0 = if lane >= jj && has0 {
                    F::abs(c0_val)
                } else {
                    F::new(-1.0_f32)
                };
                let v1 = if has1 {
                    F::abs(c1_val)
                } else {
                    F::new(-1.0_f32)
                };
                let v2 = if has2 {
                    F::abs(c2_val)
                } else {
                    F::new(-1.0_f32)
                };
                let mut lbest = v0;
                let mut lidx = lane as u32;
                if v1 > lbest {
                    lbest = v1;
                    lidx = (lane + 32usize) as u32;
                }
                if v2 > lbest {
                    lbest = v2;
                    lidx = (lane + 64usize) as u32;
                }
                let best = plane_max(lbest);
                let cand = if lbest == best { lidx } else { rem as u32 };
                let piv_rel_raw = plane_min(cand) as usize;
                let piv_rel = if piv_rel_raw < rem { piv_rel_raw } else { jj };
                let piv = j0 + piv_rel;
                let perturbed = pivot_eps > zero && best < pivot_eps;
                let piv_grp = piv_rel >> 5usize;
                let piv_lane = (piv_rel & 31usize) as u32;
                let d0 = plane_shuffle(c0_val, piv_lane);
                let d1 = plane_shuffle(c1_val, piv_lane);
                let d2 = plane_shuffle(c2_val, piv_lane);
                let diag_raw = if piv_grp == 0usize {
                    d0
                } else if piv_grp == 1usize {
                    d1
                } else {
                    d2
                };
                let diag_pert = if perturbed {
                    if diag_raw >= zero {
                        pivot_eps
                    } else {
                        -pivot_eps
                    }
                } else {
                    zero
                };
                let mut inv0 = zero;
                if lane == 0usize {
                    if c0 + k < pivots.len() {
                        pivots[c0 + k] = piv as u32;
                    }
                    if perturbed {
                        inv0 = one / diag_pert;
                    } else if best == zero {
                        inv0 = zero;
                        if sing0 == 0u32 {
                            sing0 = (c0 + k + 1) as u32;
                        }
                    } else {
                        inv0 = one / diag_raw;
                    }
                }
                let inv_d = plane_shuffle(inv0, 0u32);
                if piv != k {
                    let piv_mod = piv_rel & 31usize;
                    let mut c = 0usize;
                    while c < jb {
                        let c_safe = if c < step_nb { c } else { 0usize };
                        let co = c_safe * panel_stride;
                        let s0 = if has0 { s_l[co + r0] } else { zero };
                        let s1 = if has1 { s_l[co + r1] } else { zero };
                        let s2 = if has2 { s_l[co + r2] } else { zero };
                        let vk = plane_shuffle(s0, jj as u32);
                        let vp0 = plane_shuffle(s0, piv_lane);
                        let vp1 = plane_shuffle(s1, piv_lane);
                        let vp2 = plane_shuffle(s2, piv_lane);
                        let vp = if piv_grp == 0usize {
                            vp0
                        } else if piv_grp == 1usize {
                            vp1
                        } else {
                            vp2
                        };
                        if lane == jj && has0 {
                            s_l[co + r0] = if perturbed && c == jj { diag_pert } else { vp };
                        }
                        if piv_grp == 0usize {
                            if lane == piv_mod && has0 {
                                s_l[co + r0] = vk;
                            }
                        } else if piv_grp == 1usize {
                            if lane == piv_mod && has1 {
                                s_l[co + r1] = vk;
                            }
                        } else if lane == piv_mod && has2 {
                            s_l[co + r2] = vk;
                        }
                        c += 1;
                    }
                } else if perturbed && lane == jj && has0 {
                    s_l[sl_base + r0] = diag_pert;
                }
                if inv_d != zero {
                    let l0 = if lane > jj && has0 {
                        s_l[sl_base + r0] * inv_d
                    } else {
                        zero
                    };
                    let l1 = if has1 {
                        s_l[sl_base + r1] * inv_d
                    } else {
                        zero
                    };
                    let l2 = if has2 {
                        s_l[sl_base + r2] * inv_d
                    } else {
                        zero
                    };
                    if lane > jj && has0 {
                        s_l[sl_base + r0] = l0;
                    }
                    if has1 {
                        s_l[sl_base + r1] = l1;
                    }
                    if has2 {
                        s_l[sl_base + r2] = l2;
                    }
                    let mut c = jj + 1usize;
                    while c + 4usize <= jb {
                        let co0 = c * panel_stride;
                        let co1 = (c + 1usize) * panel_stride;
                        let co2 = (c + 2usize) * panel_stride;
                        let co3 = (c + 3usize) * panel_stride;
                        let a0 = if has0 { s_l[co0 + r0] } else { zero };
                        let a1 = if has0 { s_l[co1 + r0] } else { zero };
                        let a2 = if has0 { s_l[co2 + r0] } else { zero };
                        let a3 = if has0 { s_l[co3 + r0] } else { zero };
                        let u0 = plane_shuffle(a0, jj as u32);
                        let u1 = plane_shuffle(a1, jj as u32);
                        let u2 = plane_shuffle(a2, jj as u32);
                        let u3 = plane_shuffle(a3, jj as u32);
                        if lane > jj && has0 {
                            s_l[co0 + r0] = a0 - l0 * u0;
                            s_l[co1 + r0] = a1 - l0 * u1;
                            s_l[co2 + r0] = a2 - l0 * u2;
                            s_l[co3 + r0] = a3 - l0 * u3;
                        }
                        if has1 {
                            s_l[co0 + r1] -= l1 * u0;
                            s_l[co1 + r1] -= l1 * u1;
                            s_l[co2 + r1] -= l1 * u2;
                            s_l[co3 + r1] -= l1 * u3;
                        }
                        if has2 {
                            s_l[co0 + r2] -= l2 * u0;
                            s_l[co1 + r2] -= l2 * u1;
                            s_l[co2 + r2] -= l2 * u2;
                            s_l[co3 + r2] -= l2 * u3;
                        }
                        c += 4usize;
                    }
                    while c < jb {
                        let co = c * panel_stride;
                        let a0 = if has0 { s_l[co + r0] } else { zero };
                        let u_kc = plane_shuffle(a0, jj as u32);
                        if lane > jj && has0 {
                            s_l[co + r0] = a0 - l0 * u_kc;
                        }
                        if has1 {
                            s_l[co + r1] -= l1 * u_kc;
                        }
                        if has2 {
                            s_l[co + r2] -= l2 * u_kc;
                        }
                        c += 1;
                    }
                }
                jj += 1;
            }
        }
        if lane == 0usize && sing0 != 0u32 {
            status[0] = sing0 as i32;
        }
    }
}

/// Level-batched SMEM panel LU step for multi-CTA blocked medium supernodes
/// (`smem_panel_cols < k_s <= LU_BLOCKED_MAX_COLS = 192`): factors `jb = min(k_s - j0, step_nb)`
/// columns of `F_11[j0..k_s, j0..j0+jb]` 100% in SMEM (128 threads/CTA, zero trailing global traffic).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_lu_step_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    pivots: &mut [u32],
    status: &mut [i32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    j0_u32: u32,
    num_snodes: u32,
    pivot_eps: InputScalar,
    #[comptime] step_nb: usize,
    #[comptime] panel_stride: usize,
    #[comptime] use_plane: bool,
    #[comptime] red_len: usize,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let max_k = comptime!(panel_stride - 1);

    let s = snode_ids[idx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let j0 = j0_u32 as usize;
    let mut jb = k_s - j0;
    if jb > step_nb {
        jb = step_nb;
    }

    let mut s_l = Shared::<[F]>::new_slice(comptime!(step_nb * panel_stride));
    let mut s_max_v = Shared::<[F]>::new_slice(red_len);
    let mut s_max_i = Shared::<[u32]>::new_slice(red_len);
    let mut s_piv = Shared::<[u32]>::new_slice(1usize);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    let nthreads = comptime!(if use_plane { 256usize } else { 128usize });
    let nwarps = comptime!(if use_plane { 8usize } else { 4usize });
    let n_piv_warps = comptime!(if panel_stride <= LU_STEP_PANEL_STRIDE_96 {
        3usize
    } else if panel_stride <= LU_STEP_PANEL_STRIDE_160 {
        5usize
    } else {
        6usize
    });

    // 1. Coalesced load of panel A[j0..k_s, j0..j0+jb] into SMEM.
    let mut pc = warp;
    while pc < jb {
        let col_off = l_off + (j0 + pc) * m_s;
        let sl_col = pc * panel_stride;
        let mut r = j0 + lane;
        while r < k_s {
            s_l[sl_col + r] = l_values[col_off + r];
            r += 32usize;
        }
        pc += nwarps;
    }
    sync_cube();

    // 2. Factor all `jb` columns 100% in SMEM.
    if comptime!(use_plane && panel_stride <= LU_STEP_PANEL_STRIDE_96 && step_nb <= 32) {
        lu_step_panel_warp0_body::<F>(
            &mut s_l,
            pivots,
            status,
            c0,
            j0,
            k_s,
            jb,
            pivot_eps,
            step_nb,
            panel_stride,
        );
    } else {
        let mut jj = 0usize;
        while jj < jb {
            let k = j0 + jj;
            let jj_safe = if jj < step_nb { jj } else { 0usize };
            let sl_base = jj_safe * panel_stride;

            let mut local_best = F::new(-1.0_f32);
            let mut local_idx = k as u32;
            if comptime!(use_plane) {
                let r = k + tid;
                if r < k_s {
                    local_best = F::abs(s_l[sl_base + r]);
                    local_idx = r as u32;
                }
            } else {
                let mut r = k + tid;
                while r < k_s {
                    let v = F::abs(s_l[sl_base + r]);
                    if v > local_best {
                        local_best = v;
                        local_idx = r as u32;
                    }
                    r += nthreads;
                }
            }

            let piv: usize;
            let inv_d: F;
            let k_safe = if k < max_k { k } else { 0usize };

            if comptime!(use_plane) {
                let wmax = plane_max(local_best);
                let cand = if local_best == wmax {
                    local_idx
                } else {
                    k_s as u32
                };
                let widx = plane_min(cand);
                if warp < n_piv_warps && lane == 0 {
                    s_max_v[warp] = wmax;
                    s_max_i[warp] = widx;
                }
                if tid == 0 {
                    let d0 = s_l[sl_base + k_safe];
                    s_inv[0] = if d0 != zero { one / d0 } else { zero };
                }
                sync_cube();

                let mut best = s_max_v[0];
                let mut piv_u32 = s_max_i[0];
                if comptime!(panel_stride <= LU_STEP_PANEL_STRIDE_96) {
                    #[unroll]
                    for w in 1usize..3usize {
                        let wv = s_max_v[w];
                        let wi = s_max_i[w];
                        if wv > best || (wv == best && wi < piv_u32) {
                            best = wv;
                            piv_u32 = wi;
                        }
                    }
                } else if comptime!(panel_stride <= LU_STEP_PANEL_STRIDE_160) {
                    #[unroll]
                    for w in 1usize..5usize {
                        let wv = s_max_v[w];
                        let wi = s_max_i[w];
                        if wv > best || (wv == best && wi < piv_u32) {
                            best = wv;
                            piv_u32 = wi;
                        }
                    }
                } else {
                    #[unroll]
                    for w in 1usize..6usize {
                        let wv = s_max_v[w];
                        let wi = s_max_i[w];
                        if wv > best || (wv == best && wi < piv_u32) {
                            best = wv;
                            piv_u32 = wi;
                        }
                    }
                }
                piv = if (piv_u32 as usize) < k_s {
                    piv_u32 as usize
                } else {
                    k
                };
                let perturbed = pivot_eps > zero && best < pivot_eps;
                if tid == 0 {
                    if c0 + k < pivots.len() {
                        pivots[c0 + k] = piv as u32;
                    }
                    if !perturbed && best == zero {
                        status[0] = (c0 + k + 1) as i32;
                    }
                }

                if piv != k {
                    if tid < jb {
                        let piv_safe = if piv < max_k { piv } else { 0usize };
                        let lo = tid * panel_stride;
                        let tmp = s_l[lo + k_safe];
                        let raw = s_l[lo + piv_safe];
                        if tid == jj {
                            let diag = if perturbed {
                                if raw >= zero { pivot_eps } else { -pivot_eps }
                            } else {
                                raw
                            };
                            s_l[lo + k_safe] = diag;
                            s_inv[0] = if perturbed || best > zero {
                                one / diag
                            } else {
                                zero
                            };
                        } else {
                            s_l[lo + k_safe] = raw;
                        }
                        s_l[lo + piv_safe] = tmp;
                    }
                    sync_cube();
                    inv_d = s_inv[0];
                } else if perturbed {
                    if tid == 0 {
                        let raw = s_l[sl_base + k_safe];
                        let diag = if raw >= zero { pivot_eps } else { -pivot_eps };
                        s_l[sl_base + k_safe] = diag;
                        s_inv[0] = one / diag;
                    }
                    sync_cube();
                    inv_d = s_inv[0];
                } else {
                    inv_d = if best > zero { s_inv[0] } else { zero };
                }
            } else {
                s_max_v[tid] = local_best;
                s_max_i[tid] = local_idx;
                sync_cube();
                let mut step = 64usize;
                while step > 0 {
                    if tid < step {
                        let vo = s_max_v[tid + step];
                        let io = s_max_i[tid + step];
                        let vs = s_max_v[tid];
                        let is = s_max_i[tid];
                        if vo > vs || (vo == vs && io < is) {
                            s_max_v[tid] = vo;
                            s_max_i[tid] = io;
                        }
                    }
                    sync_cube();
                    step >>= 1;
                }
                if tid == 0 {
                    let piv_u32 = s_max_i[0];
                    let best = s_max_v[0];
                    let p_loc = if (piv_u32 as usize) < k_s {
                        piv_u32 as usize
                    } else {
                        k
                    };
                    let piv_safe = if p_loc < max_k { p_loc } else { 0usize };
                    s_piv[0] = p_loc as u32;
                    if c0 + k < pivots.len() {
                        pivots[c0 + k] = p_loc as u32;
                    }
                    let mut diag = s_l[sl_base + piv_safe];
                    if pivot_eps > zero && best < pivot_eps {
                        diag = if diag >= zero { pivot_eps } else { -pivot_eps };
                        s_l[sl_base + piv_safe] = diag;
                        s_inv[0] = one / diag;
                    } else if best == zero {
                        s_inv[0] = zero;
                        status[0] = (c0 + k + 1) as i32;
                    } else {
                        s_inv[0] = one / diag;
                    }
                }
                sync_cube();
                piv = s_piv[0] as usize;
                inv_d = s_inv[0];

                if piv != k && tid < jb {
                    let piv_safe = if piv < max_k { piv } else { 0usize };
                    let lo = tid * panel_stride;
                    let tmp = s_l[lo + k_safe];
                    s_l[lo + k_safe] = s_l[lo + piv_safe];
                    s_l[lo + piv_safe] = tmp;
                }
                sync_cube();
            }

            let k_safe = if k < max_k { k } else { 0usize };
            let r0 = k + 1 + lane;
            let r1 = r0 + 32usize;
            let r2 = r0 + 64usize;
            let has0 = inv_d != zero && r0 < k_s;
            let has1 = inv_d != zero && r1 < k_s;
            let has2 = inv_d != zero && r2 < k_s;
            let lv0 = if has0 {
                s_l[sl_base + r0] * inv_d
            } else {
                zero
            };
            let lv1 = if has1 {
                s_l[sl_base + r1] * inv_d
            } else {
                zero
            };
            let lv2 = if has2 {
                s_l[sl_base + r2] * inv_d
            } else {
                zero
            };
            if comptime!(panel_stride <= LU_STEP_PANEL_STRIDE_96) {
                if inv_d != zero && jj + 1 < jb {
                    let mut c = jj + 1 + warp;
                    while c < jb {
                        let co = c * panel_stride;
                        let u_kc = s_l[co + k_safe];
                        if has0 {
                            s_l[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_l[co + r1] -= lv1 * u_kc;
                        }
                        if has2 {
                            s_l[co + r2] -= lv2 * u_kc;
                        }
                        c += nwarps;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_l[sl_base + r0] = lv0;
                    }
                    if has1 {
                        s_l[sl_base + r1] = lv1;
                    }
                    if has2 {
                        s_l[sl_base + r2] = lv2;
                    }
                }
            } else if comptime!(panel_stride <= LU_STEP_PANEL_STRIDE_160) {
                let r3 = r0 + 96usize;
                let r4 = r0 + 128usize;
                let has3 = inv_d != zero && r3 < k_s;
                let has4 = inv_d != zero && r4 < k_s;
                let lv3 = if has3 {
                    s_l[sl_base + r3] * inv_d
                } else {
                    zero
                };
                let lv4 = if has4 {
                    s_l[sl_base + r4] * inv_d
                } else {
                    zero
                };
                if inv_d != zero && jj + 1 < jb {
                    let mut c = jj + 1 + warp;
                    while c < jb {
                        let co = c * panel_stride;
                        let u_kc = s_l[co + k_safe];
                        if has0 {
                            s_l[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_l[co + r1] -= lv1 * u_kc;
                        }
                        if has2 {
                            s_l[co + r2] -= lv2 * u_kc;
                        }
                        if has3 {
                            s_l[co + r3] -= lv3 * u_kc;
                        }
                        if has4 {
                            s_l[co + r4] -= lv4 * u_kc;
                        }
                        c += nwarps;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_l[sl_base + r0] = lv0;
                    }
                    if has1 {
                        s_l[sl_base + r1] = lv1;
                    }
                    if has2 {
                        s_l[sl_base + r2] = lv2;
                    }
                    if has3 {
                        s_l[sl_base + r3] = lv3;
                    }
                    if has4 {
                        s_l[sl_base + r4] = lv4;
                    }
                }
            } else {
                let r3 = r0 + 96usize;
                let r4 = r0 + 128usize;
                let r5 = r0 + 160usize;
                let has3 = inv_d != zero && r3 < k_s;
                let has4 = inv_d != zero && r4 < k_s;
                let has5 = inv_d != zero && r5 < k_s;
                let lv3 = if has3 {
                    s_l[sl_base + r3] * inv_d
                } else {
                    zero
                };
                let lv4 = if has4 {
                    s_l[sl_base + r4] * inv_d
                } else {
                    zero
                };
                let lv5 = if has5 {
                    s_l[sl_base + r5] * inv_d
                } else {
                    zero
                };
                if inv_d != zero && jj + 1 < jb {
                    let mut c = jj + 1 + warp;
                    while c < jb {
                        let co = c * panel_stride;
                        let u_kc = s_l[co + k_safe];
                        if has0 {
                            s_l[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_l[co + r1] -= lv1 * u_kc;
                        }
                        if has2 {
                            s_l[co + r2] -= lv2 * u_kc;
                        }
                        if has3 {
                            s_l[co + r3] -= lv3 * u_kc;
                        }
                        if has4 {
                            s_l[co + r4] -= lv4 * u_kc;
                        }
                        if has5 {
                            s_l[co + r5] -= lv5 * u_kc;
                        }
                        c += nwarps;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_l[sl_base + r0] = lv0;
                    }
                    if has1 {
                        s_l[sl_base + r1] = lv1;
                    }
                    if has2 {
                        s_l[sl_base + r2] = lv2;
                    }
                    if has3 {
                        s_l[sl_base + r3] = lv3;
                    }
                    if has4 {
                        s_l[sl_base + r4] = lv4;
                    }
                    if has5 {
                        s_l[sl_base + r5] = lv5;
                    }
                }
            }
            jj += 1;
        }
    }
    sync_cube();

    // 3. Coalesced store of factored panel back to l_values.
    let mut wc = warp;
    while wc < jb {
        let col_off = l_off + (j0 + wc) * m_s;
        let sl_col = wc * panel_stride;
        let mut r = j0 + lane;
        while r < k_s {
            l_values[col_off + r] = s_l[sl_col + r];
            r += 32usize;
        }
        wc += nwarps;
    }
}

/// Fused parent-centric extend-add + CB zero + Step-0 (`j0 == 0`) SMEM panel LU step for
/// stepped medium supernodes (`smem_panel_cols < k_s <= LU_BLOCKED_MAX_COLS = 192`).
///
/// Packs `[parent_meta (3*S) | child_pairs (2*K) | rel_maps]` into `ext_tables` (7 storage
/// buffers `<= 8` WebGPU limit) and streams `rel_maps` from L1 cache (`<= 46.5 KB` SMEM at
/// `step_nb = 36, panel_stride = 161` in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_lu_ext_step_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    u_values: &mut [F],
    cb: &mut [F],
    pivots: &mut [u32],
    status: &mut [i32],
    snode_meta: &[u32],
    ext_tables: &[u32], // [parent_meta (3*S) | child_pairs (2*K) | rel_maps]
    num_snodes: u32,
    children_base_u32: u32,
    pivot_eps: InputScalar,
    #[comptime] step_nb: usize,
    #[comptime] panel_stride: usize,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
    #[comptime] red_len: usize,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let max_k = comptime!(panel_stride - 1);
    let children_base = children_base_u32 as usize;

    let w0 = ext_tables[idx * 3];
    let cb_touched = (w0 & 0x8000_0000u32) != 0u32;
    let s = (w0 & 0x7fff_ffffu32) as usize;
    let c_start = ext_tables[idx * 3 + 1] as usize;
    let c_end = ext_tables[idx * 3 + 2] as usize;

    let sbase = if s * 8 + 7 < snode_meta.len() {
        s * 8
    } else {
        0usize
    };
    let c0 = snode_meta[sbase] as usize;
    let k_s = snode_meta[sbase + 1] as usize;
    let m_s = snode_meta[sbase + 2] as usize;
    let l_off = snode_meta[sbase + 3] as usize;
    let u_off = snode_meta[sbase + 4] as usize;
    let cb_off = snode_meta[sbase + 5] as usize;
    let m_off = m_s - k_s;
    let mut jb = k_s;
    if jb > step_nb {
        jb = step_nb;
    }

    let mut s_l = Shared::<[F]>::new_slice(comptime!(step_nb * panel_stride));
    let mut s_rel = Shared::<[u32]>::new_slice(comptime!(LU_PARENT_EXTEND_MAX_MOFF));
    let mut s_max_v = Shared::<[F]>::new_slice(red_len);
    let mut s_max_i = Shared::<[u32]>::new_slice(red_len);
    let mut s_piv = Shared::<[u32]>::new_slice(1usize);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    let nthreads = comptime!(if use_plane { 256usize } else { 128usize });
    let nwarps = comptime!(if use_plane { 8usize } else { 4usize });
    let n_piv_warps = comptime!(if panel_stride <= LU_STEP_PANEL_STRIDE_96 {
        3usize
    } else if panel_stride <= LU_STEP_PANEL_STRIDE_160 {
        5usize
    } else {
        6usize
    });

    // 0. Preload panel A[0..k_s, 0..jb] into SMEM and zero CB_s when touched.
    let mut pc = warp;
    while pc < jb {
        let col_off = l_off + pc * m_s;
        let sl_col = pc * panel_stride;
        let mut r = lane;
        while r < k_s {
            s_l[sl_col + r] = l_values[col_off + r];
            r += 32usize;
        }
        pc += nwarps;
    }
    if cb_touched && m_off > 0usize {
        let total = m_off * m_off;
        let mut zi = tid;
        while zi < total {
            cb[cb_off + zi] = zero;
            zi += nthreads;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
    }
    sync_cube();

    // 1. Extend-add all children (`m_off_c <= LU_PARENT_EXTEND_MAX_MOFF`):
    //    panel entries (`c_p < jb && r_p < k_s`) accumulate directly in SMEM `s_l`,
    //    eliminating global RMWs and the subsequent reload pass.
    let ext_len = ext_tables.len();
    let mut e = c_start;
    while e < c_end {
        let p_raw = children_base + e * 2;
        let p_safe = if p_raw + 1 < ext_len { p_raw } else { 0usize };
        let child = ext_tables[p_safe] as usize;
        let rel_off = ext_tables[p_safe + 1] as usize;
        let cbase = if child * 8 + 7 < snode_meta.len() {
            child * 8
        } else {
            0usize
        };
        let c_ncols = snode_meta[cbase + 1] as usize;
        let c_nrows = snode_meta[cbase + 2] as usize;
        let c_cb_off = snode_meta[cbase + 5] as usize;
        let m_off_c = c_nrows - c_ncols;

        let mut ri = tid;
        while ri < m_off_c && ri < LU_PARENT_EXTEND_MAX_MOFF {
            let ri_g = if rel_off + ri < ext_len {
                rel_off + ri
            } else {
                0usize
            };
            s_rel[ri] = ext_tables[ri_g];
            ri += nthreads;
        }
        sync_cube();

        let mut q = warp;
        while q < m_off_c {
            let q_safe = if q < LU_PARENT_EXTEND_MAX_MOFF {
                q
            } else {
                0usize
            };
            let c_p = s_rel[q_safe] as usize;
            let c_col = c_cb_off + q * m_off_c;
            let mut p = lane;
            if c_p < jb {
                let sl_col = c_p * panel_stride;
                let dst_col = l_off + c_p * m_s;
                while p < m_off_c {
                    let p_safe = if p < LU_PARENT_EXTEND_MAX_MOFF {
                        p
                    } else {
                        0usize
                    };
                    let r_p = s_rel[p_safe] as usize;
                    let val = cb[c_col + p];
                    if r_p < k_s {
                        s_l[sl_col + r_p] += val;
                    } else {
                        l_values[dst_col + r_p] += val;
                    }
                    p += 32usize;
                }
            } else if c_p < k_s {
                let dst_col = l_off + c_p * m_s;
                while p < m_off_c {
                    let p_safe = if p < LU_PARENT_EXTEND_MAX_MOFF {
                        p
                    } else {
                        0usize
                    };
                    let r_p = s_rel[p_safe] as usize;
                    l_values[dst_col + r_p] += cb[c_col + p];
                    p += 32usize;
                }
            } else {
                let u_col = u_off + (c_p - k_s) * k_s;
                let cb_col = cb_off + (c_p - k_s) * m_off;
                while p < m_off_c {
                    let p_safe = if p < LU_PARENT_EXTEND_MAX_MOFF {
                        p
                    } else {
                        0usize
                    };
                    let r_p = s_rel[p_safe] as usize;
                    let val = cb[c_col + p];
                    if r_p < k_s {
                        u_values[u_col + r_p] += val;
                    } else {
                        cb[cb_col + (r_p - k_s)] += val;
                    }
                    p += 32usize;
                }
            }
            q += nwarps;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        e += 1;
    }

    // 2. Factor all `jb` columns 100% in SMEM.
    if comptime!(use_plane && panel_stride <= LU_STEP_PANEL_STRIDE_96 && step_nb <= 32) {
        lu_step_panel_warp0_body::<F>(
            &mut s_l,
            pivots,
            status,
            c0,
            0usize,
            k_s,
            jb,
            pivot_eps,
            step_nb,
            panel_stride,
        );
    } else {
        let mut jj = 0usize;
        while jj < jb {
            let k = jj;
            let jj_safe = if jj < step_nb { jj } else { 0usize };
            let sl_base = jj_safe * panel_stride;

            let mut local_best = F::new(-1.0_f32);
            let mut local_idx = k as u32;
            if comptime!(use_plane) {
                let r = k + tid;
                if r < k_s {
                    local_best = F::abs(s_l[sl_base + r]);
                    local_idx = r as u32;
                }
            } else {
                let mut r = k + tid;
                while r < k_s {
                    let v = F::abs(s_l[sl_base + r]);
                    if v > local_best {
                        local_best = v;
                        local_idx = r as u32;
                    }
                    r += nthreads;
                }
            }

            let piv: usize;
            let inv_d: F;
            let k_safe = if k < max_k { k } else { 0usize };

            if comptime!(use_plane) {
                let wmax = plane_max(local_best);
                let cand = if local_best == wmax {
                    local_idx
                } else {
                    k_s as u32
                };
                let widx = plane_min(cand);
                if warp < n_piv_warps && lane == 0 {
                    s_max_v[warp] = wmax;
                    s_max_i[warp] = widx;
                }
                if tid == 0 {
                    let d0 = s_l[sl_base + k_safe];
                    s_inv[0] = if d0 != zero { one / d0 } else { zero };
                }
                sync_cube();

                let mut best = s_max_v[0];
                let mut piv_u32 = s_max_i[0];
                if comptime!(panel_stride <= LU_STEP_PANEL_STRIDE_96) {
                    #[unroll]
                    for w in 1usize..3usize {
                        let wv = s_max_v[w];
                        let wi = s_max_i[w];
                        if wv > best || (wv == best && wi < piv_u32) {
                            best = wv;
                            piv_u32 = wi;
                        }
                    }
                } else if comptime!(panel_stride <= LU_STEP_PANEL_STRIDE_160) {
                    #[unroll]
                    for w in 1usize..5usize {
                        let wv = s_max_v[w];
                        let wi = s_max_i[w];
                        if wv > best || (wv == best && wi < piv_u32) {
                            best = wv;
                            piv_u32 = wi;
                        }
                    }
                } else {
                    #[unroll]
                    for w in 1usize..6usize {
                        let wv = s_max_v[w];
                        let wi = s_max_i[w];
                        if wv > best || (wv == best && wi < piv_u32) {
                            best = wv;
                            piv_u32 = wi;
                        }
                    }
                }
                piv = if (piv_u32 as usize) < k_s {
                    piv_u32 as usize
                } else {
                    k
                };
                let perturbed = pivot_eps > zero && best < pivot_eps;
                if tid == 0 {
                    if c0 + k < pivots.len() {
                        pivots[c0 + k] = piv as u32;
                    }
                    if !perturbed && best == zero {
                        status[0] = (c0 + k + 1) as i32;
                    }
                }

                if piv != k {
                    if tid < jb {
                        let piv_safe = if piv < max_k { piv } else { 0usize };
                        let lo = tid * panel_stride;
                        let tmp = s_l[lo + k_safe];
                        let raw = s_l[lo + piv_safe];
                        if tid == jj {
                            let diag = if perturbed {
                                if raw >= zero { pivot_eps } else { -pivot_eps }
                            } else {
                                raw
                            };
                            s_l[lo + k_safe] = diag;
                            s_inv[0] = if perturbed || best > zero {
                                one / diag
                            } else {
                                zero
                            };
                        } else {
                            s_l[lo + k_safe] = raw;
                        }
                        s_l[lo + piv_safe] = tmp;
                    }
                    sync_cube();
                    inv_d = s_inv[0];
                } else if perturbed {
                    if tid == 0 {
                        let raw = s_l[sl_base + k_safe];
                        let diag = if raw >= zero { pivot_eps } else { -pivot_eps };
                        s_l[sl_base + k_safe] = diag;
                        s_inv[0] = one / diag;
                    }
                    sync_cube();
                    inv_d = s_inv[0];
                } else {
                    inv_d = if best > zero { s_inv[0] } else { zero };
                }
            } else {
                s_max_v[tid] = local_best;
                s_max_i[tid] = local_idx;
                sync_cube();
                let mut step = 64usize;
                while step > 0 {
                    if tid < step {
                        let vo = s_max_v[tid + step];
                        let io = s_max_i[tid + step];
                        let vs = s_max_v[tid];
                        let is = s_max_i[tid];
                        if vo > vs || (vo == vs && io < is) {
                            s_max_v[tid] = vo;
                            s_max_i[tid] = io;
                        }
                    }
                    sync_cube();
                    step >>= 1;
                }
                if tid == 0 {
                    let piv_u32 = s_max_i[0];
                    let best = s_max_v[0];
                    let p_loc = if (piv_u32 as usize) < k_s {
                        piv_u32 as usize
                    } else {
                        k
                    };
                    let piv_safe = if p_loc < max_k { p_loc } else { 0usize };
                    s_piv[0] = p_loc as u32;
                    if c0 + k < pivots.len() {
                        pivots[c0 + k] = p_loc as u32;
                    }
                    let mut diag = s_l[sl_base + piv_safe];
                    if pivot_eps > zero && best < pivot_eps {
                        diag = if diag >= zero { pivot_eps } else { -pivot_eps };
                        s_l[sl_base + piv_safe] = diag;
                        s_inv[0] = one / diag;
                    } else if best == zero {
                        s_inv[0] = zero;
                        status[0] = (c0 + k + 1) as i32;
                    } else {
                        s_inv[0] = one / diag;
                    }
                }
                sync_cube();
                piv = s_piv[0] as usize;
                inv_d = s_inv[0];

                if piv != k && tid < jb {
                    let piv_safe = if piv < max_k { piv } else { 0usize };
                    let lo = tid * panel_stride;
                    let tmp = s_l[lo + k_safe];
                    s_l[lo + k_safe] = s_l[lo + piv_safe];
                    s_l[lo + piv_safe] = tmp;
                }
                sync_cube();
            }

            let k_safe = if k < max_k { k } else { 0usize };
            let r0 = k + 1 + lane;
            let r1 = r0 + 32usize;
            let r2 = r0 + 64usize;
            let has0 = inv_d != zero && r0 < k_s;
            let has1 = inv_d != zero && r1 < k_s;
            let has2 = inv_d != zero && r2 < k_s;
            let lv0 = if has0 {
                s_l[sl_base + r0] * inv_d
            } else {
                zero
            };
            let lv1 = if has1 {
                s_l[sl_base + r1] * inv_d
            } else {
                zero
            };
            let lv2 = if has2 {
                s_l[sl_base + r2] * inv_d
            } else {
                zero
            };
            if comptime!(panel_stride <= LU_STEP_PANEL_STRIDE_96) {
                if inv_d != zero && jj + 1 < jb {
                    let mut c = jj + 1 + warp;
                    while c < jb {
                        let co = c * panel_stride;
                        let u_kc = s_l[co + k_safe];
                        if has0 {
                            s_l[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_l[co + r1] -= lv1 * u_kc;
                        }
                        if has2 {
                            s_l[co + r2] -= lv2 * u_kc;
                        }
                        c += nwarps;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_l[sl_base + r0] = lv0;
                    }
                    if has1 {
                        s_l[sl_base + r1] = lv1;
                    }
                    if has2 {
                        s_l[sl_base + r2] = lv2;
                    }
                }
            } else if comptime!(panel_stride <= LU_STEP_PANEL_STRIDE_160) {
                let r3 = r0 + 96usize;
                let r4 = r0 + 128usize;
                let has3 = inv_d != zero && r3 < k_s;
                let has4 = inv_d != zero && r4 < k_s;
                let lv3 = if has3 {
                    s_l[sl_base + r3] * inv_d
                } else {
                    zero
                };
                let lv4 = if has4 {
                    s_l[sl_base + r4] * inv_d
                } else {
                    zero
                };
                if inv_d != zero && jj + 1 < jb {
                    let mut c = jj + 1 + warp;
                    while c < jb {
                        let co = c * panel_stride;
                        let u_kc = s_l[co + k_safe];
                        if has0 {
                            s_l[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_l[co + r1] -= lv1 * u_kc;
                        }
                        if has2 {
                            s_l[co + r2] -= lv2 * u_kc;
                        }
                        if has3 {
                            s_l[co + r3] -= lv3 * u_kc;
                        }
                        if has4 {
                            s_l[co + r4] -= lv4 * u_kc;
                        }
                        c += nwarps;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_l[sl_base + r0] = lv0;
                    }
                    if has1 {
                        s_l[sl_base + r1] = lv1;
                    }
                    if has2 {
                        s_l[sl_base + r2] = lv2;
                    }
                    if has3 {
                        s_l[sl_base + r3] = lv3;
                    }
                    if has4 {
                        s_l[sl_base + r4] = lv4;
                    }
                }
            } else {
                let r3 = r0 + 96usize;
                let r4 = r0 + 128usize;
                let r5 = r0 + 160usize;
                let has3 = inv_d != zero && r3 < k_s;
                let has4 = inv_d != zero && r4 < k_s;
                let has5 = inv_d != zero && r5 < k_s;
                let lv3 = if has3 {
                    s_l[sl_base + r3] * inv_d
                } else {
                    zero
                };
                let lv4 = if has4 {
                    s_l[sl_base + r4] * inv_d
                } else {
                    zero
                };
                let lv5 = if has5 {
                    s_l[sl_base + r5] * inv_d
                } else {
                    zero
                };
                if inv_d != zero && jj + 1 < jb {
                    let mut c = jj + 1 + warp;
                    while c < jb {
                        let co = c * panel_stride;
                        let u_kc = s_l[co + k_safe];
                        if has0 {
                            s_l[co + r0] -= lv0 * u_kc;
                        }
                        if has1 {
                            s_l[co + r1] -= lv1 * u_kc;
                        }
                        if has2 {
                            s_l[co + r2] -= lv2 * u_kc;
                        }
                        if has3 {
                            s_l[co + r3] -= lv3 * u_kc;
                        }
                        if has4 {
                            s_l[co + r4] -= lv4 * u_kc;
                        }
                        if has5 {
                            s_l[co + r5] -= lv5 * u_kc;
                        }
                        c += nwarps;
                    }
                }
                sync_cube();
                if warp == 0 {
                    if has0 {
                        s_l[sl_base + r0] = lv0;
                    }
                    if has1 {
                        s_l[sl_base + r1] = lv1;
                    }
                    if has2 {
                        s_l[sl_base + r2] = lv2;
                    }
                    if has3 {
                        s_l[sl_base + r3] = lv3;
                    }
                    if has4 {
                        s_l[sl_base + r4] = lv4;
                    }
                    if has5 {
                        s_l[sl_base + r5] = lv5;
                    }
                }
            }
            jj += 1;
        }
    }
    sync_cube();

    // 4. Coalesced store of factored panel back to l_values.
    let mut wc = warp;
    while wc < jb {
        let col_off = l_off + wc * m_s;
        let sl_col = wc * panel_stride;
        let mut r = lane;
        while r < k_s {
            l_values[col_off + r] = s_l[sl_col + r];
            r += 32usize;
        }
        wc += nwarps;
    }
}

/// Multi-CTA fused left-LASWP + right-LASWP/TRSM + trailing GEMM for blocked medium supernodes.
///
/// Replaces separate `swp_trsm` and `gemm16` launches with a single launch:
/// - Left tiles (`bit 31` set): 128 threads swap `col_base..min(col_base+128, j0)`.
/// - Right tiles (`bit 31` clear): swap and 4-warp `plane_shuffle` TRSM `U_12[:, col_base..+strip_w]`
///   into SMEM `s_u`, then all 128 threads perform coalesced trailing GEMM
///   `A_22[trail..k_s, col_base..+strip_w] -= L_21 * s_u`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_lu_step_swp_trsm_gemm_kernel<F: Float>(
    l_values: &mut [F],
    pivots: &[u32],
    snode_meta: &[u32],
    tiles: &[u32], // [s_word, col_base]
    j0_u32: u32,
    num_tiles: u32,
    #[comptime] step_nb: usize,
    #[comptime] strip_w: usize,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let s_word = tiles[bidx * 2];
    let is_left = (s_word & 0x8000_0000u32) != 0u32;
    let s = (s_word & 0x7fff_ffffu32) as usize;
    let col_base = tiles[bidx * 2 + 1] as usize;

    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let j0 = j0_u32 as usize;
    let trail = j0 + step_nb;
    let stride = comptime!(step_nb + 1);
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);

    let mut s_l = Shared::<[F]>::new_slice(comptime!(step_nb * (step_nb + 1)));
    let mut s_u = Shared::<[F]>::new_slice(comptime!(strip_w * (step_nb + 1)));
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(step_nb));
    let mut s_has_swap = Shared::<[u32]>::new_slice(2usize);

    let mut local_sw = 0u32;
    if tid < step_nb {
        let pv = pivots[c0 + j0 + tid];
        s_piv[tid] = pv;
        if pv != (j0 + tid) as u32 {
            local_sw = 1u32;
        }
    }
    if comptime!(use_plane) {
        let w_sw = plane_max(local_sw);
        if warp < 2usize && lane == 0usize {
            s_has_swap[warp] = w_sw;
        }
    }
    if !is_left {
        let mut c = warp;
        while c < step_nb {
            let g_col = l_off + (j0 + c) * m_s;
            let sl_col = c * stride;
            let mut r = lane;
            while r < step_nb {
                s_l[sl_col + r] = l_values[g_col + j0 + r];
                r += 32usize;
            }
            c += 4usize;
        }
    }
    sync_cube();

    if comptime!(use_plane) {
        let has_swap = (s_has_swap[0] | s_has_swap[1]) != 0u32;
        if has_swap {
            if is_left {
                let col = col_base + tid;
                if col < j0 {
                    let col_off = l_off + col * m_s;
                    let mut p = 0usize;
                    while p < step_nb {
                        let piv = s_piv[p] as usize;
                        let row_k = j0 + p;
                        if piv != row_k {
                            let tmp = l_values[col_off + row_k];
                            l_values[col_off + row_k] = l_values[col_off + piv];
                            l_values[col_off + piv] = tmp;
                        }
                        p += 1;
                    }
                }
            } else if tid < strip_w {
                let col = col_base + tid;
                if col < k_s {
                    let col_off = l_off + col * m_s;
                    let mut p = 0usize;
                    while p < step_nb {
                        let piv = s_piv[p] as usize;
                        let row_k = j0 + p;
                        if piv != row_k {
                            let tmp = l_values[col_off + row_k];
                            l_values[col_off + row_k] = l_values[col_off + piv];
                            l_values[col_off + piv] = tmp;
                        }
                        p += 1;
                    }
                }
            }
            if comptime!(need_storage_sync) {
                sync_storage();
            }
            sync_cube();
        }

        if !is_left {
            let r0 = lane;
            let r1 = lane + 32usize;
            let mut ci = warp;
            while ci < strip_w {
                let col = col_base + ci;
                if col < k_s {
                    let col_off = l_off + col * m_s;
                    let su_base = ci * stride;
                    let mut v0 = if r0 < step_nb {
                        l_values[col_off + j0 + r0]
                    } else {
                        zero
                    };
                    let mut v1 = if r1 < step_nb {
                        l_values[col_off + j0 + r1]
                    } else {
                        zero
                    };
                    let mut q = 0usize;
                    while q < step_nb {
                        let sl_q = q * stride;
                        if q < 32usize {
                            let uq = plane_shuffle(v0, q as u32);
                            if r0 > q && r0 < step_nb {
                                v0 -= s_l[sl_q + r0] * uq;
                            }
                            if r1 < step_nb {
                                v1 -= s_l[sl_q + r1] * uq;
                            }
                        } else {
                            let uq = plane_shuffle(v1, (q - 32usize) as u32);
                            if r1 > q && r1 < step_nb {
                                v1 -= s_l[sl_q + r1] * uq;
                            }
                        }
                        q += 1;
                    }
                    if r0 < step_nb {
                        s_u[su_base + r0] = v0;
                        l_values[col_off + j0 + r0] = v0;
                    }
                    if r1 < step_nb {
                        s_u[su_base + r1] = v1;
                        l_values[col_off + j0 + r1] = v1;
                    }
                }
                ci += 4usize;
            }
        }
        sync_cube();
    } else {
        if is_left {
            let col = col_base + tid;
            if col < j0 {
                let col_off = l_off + col * m_s;
                let mut p = 0usize;
                while p < step_nb {
                    let piv = s_piv[p] as usize;
                    let row_k = j0 + p;
                    if piv != row_k {
                        let tmp = l_values[col_off + row_k];
                        l_values[col_off + row_k] = l_values[col_off + piv];
                        l_values[col_off + piv] = tmp;
                    }
                    p += 1;
                }
            }
        } else if tid < strip_w {
            let col = col_base + tid;
            if col < k_s {
                let col_off = l_off + col * m_s;
                let mut p = 0usize;
                while p < step_nb {
                    let piv = s_piv[p] as usize;
                    let row_k = j0 + p;
                    if piv != row_k {
                        let tmp = l_values[col_off + row_k];
                        l_values[col_off + row_k] = l_values[col_off + piv];
                        l_values[col_off + piv] = tmp;
                    }
                    p += 1;
                }
                let su_base = tid * stride;
                let mut r0 = 0usize;
                while r0 < step_nb {
                    s_u[su_base + r0] = l_values[col_off + j0 + r0];
                    r0 += 1;
                }
                let mut r = 0usize;
                while r < step_nb {
                    let mut sum = s_u[su_base + r];
                    let mut q = 0usize;
                    while q < r {
                        sum -= s_l[q * stride + r] * s_u[su_base + q];
                        q += 1;
                    }
                    s_u[su_base + r] = sum;
                    l_values[col_off + j0 + r] = sum;
                    r += 1;
                }
            }
        }
        sync_cube();
    }

    if !is_left {
        let rem = k_s - trail;
        let mut r_off = tid;
        while r_off < rem {
            let row = trail + r_off;
            let l_row = l_off + row + j0 * m_s;
            if comptime!(strip_w == 8) {
                let mut a0 = zero;
                let mut a1 = zero;
                let mut a2 = zero;
                let mut a3 = zero;
                let mut a4 = zero;
                let mut a5 = zero;
                let mut a6 = zero;
                let mut a7 = zero;
                let mut p = 0usize;
                while p < step_nb {
                    let lv = l_values[l_row + p * m_s];
                    a0 += lv * s_u[p];
                    a1 += lv * s_u[stride + p];
                    a2 += lv * s_u[2 * stride + p];
                    a3 += lv * s_u[3 * stride + p];
                    a4 += lv * s_u[4 * stride + p];
                    a5 += lv * s_u[5 * stride + p];
                    a6 += lv * s_u[6 * stride + p];
                    a7 += lv * s_u[7 * stride + p];
                    p += 1;
                }
                let base_dst = l_off + row + col_base * m_s;
                if col_base < k_s {
                    l_values[base_dst] -= a0;
                }
                if col_base + 1 < k_s {
                    l_values[base_dst + m_s] -= a1;
                }
                if col_base + 2 < k_s {
                    l_values[base_dst + 2 * m_s] -= a2;
                }
                if col_base + 3 < k_s {
                    l_values[base_dst + 3 * m_s] -= a3;
                }
                if col_base + 4 < k_s {
                    l_values[base_dst + 4 * m_s] -= a4;
                }
                if col_base + 5 < k_s {
                    l_values[base_dst + 5 * m_s] -= a5;
                }
                if col_base + 6 < k_s {
                    l_values[base_dst + 6 * m_s] -= a6;
                }
                if col_base + 7 < k_s {
                    l_values[base_dst + 7 * m_s] -= a7;
                }
            } else {
                let mut a0 = zero;
                let mut a1 = zero;
                let mut a2 = zero;
                let mut a3 = zero;
                let mut p = 0usize;
                while p < step_nb {
                    let lv = l_values[l_row + p * m_s];
                    a0 += lv * s_u[p];
                    a1 += lv * s_u[stride + p];
                    a2 += lv * s_u[2 * stride + p];
                    a3 += lv * s_u[3 * stride + p];
                    p += 1;
                }
                let base_dst = l_off + row + col_base * m_s;
                if col_base < k_s {
                    l_values[base_dst] -= a0;
                }
                if col_base + 1 < k_s {
                    l_values[base_dst + m_s] -= a1;
                }
                if col_base + 2 < k_s {
                    l_values[base_dst + 2 * m_s] -= a2;
                }
                if col_base + 3 < k_s {
                    l_values[base_dst + 3 * m_s] -= a3;
                }
            }
            r_off += 128usize;
        }
    }
}

/// Batched blocked right-looking LU diagonal factorization for medium supernodes
/// (`smem_cols < k_s <= LU_BLOCKED_MAX_COLS = 192`).
///
/// Fallback path when `smem_panel_cols == 0` (devices with `< 20 KB` / `< 32 KB` SMEM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_lu_blocked_panel_kernel<F: Float + CubeElement>(
    l_values: &mut [F],
    pivots: &mut [u32],
    status: &mut [i32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    pivot_eps: InputScalar,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
) {
    let pivot_eps = pivot_eps.get::<F>();
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let s = snode_ids[idx] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;

    let mut s_l = Shared::<[F]>::new_slice(comptime!(LU_BLOCKED_NB * LU_BLOCKED_MAX_COLS));
    let mut s_u = Shared::<[F]>::new_slice(comptime!(LU_BLOCKED_NB * LU_BLOCKED_MAX_COLS));
    let mut s_max_v = Shared::<[F]>::new_slice(128usize);
    let mut s_max_i = Shared::<[u32]>::new_slice(128usize);
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(LU_BLOCKED_NB));
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    let mut j0 = 0usize;
    while j0 < k_s {
        let mut jb = k_s - j0;
        if jb > LU_BLOCKED_NB {
            jb = LU_BLOCKED_NB;
        }

        // 1. Load the `jb`-column mini-panel A[j0..k_s, j0..j0+jb] into SMEM (`s_l`).
        let mut pc = warp;
        while pc < jb {
            let col_off = l_off + (j0 + pc) * m_s;
            let sl_col = pc * LU_BLOCKED_MAX_COLS;
            let mut r = j0 + lane;
            while r < k_s {
                s_l[sl_col + r] = l_values[col_off + r];
                r += 32usize;
            }
            pc += 4usize;
        }
        sync_cube();

        // 2. Factor all `jb` columns of the mini-panel 100% in SMEM (zero global traffic/fences).
        let mut jj = 0usize;
        while jj < jb {
            let k = j0 + jj;
            let jj_safe = if jj < LU_BLOCKED_NB { jj } else { 0usize };
            let sl_base = jj_safe * LU_BLOCKED_MAX_COLS;

            // Parallel argmax over rows k..k_s in SMEM column `jj`.
            let mut local_best = F::new(-1.0_f32);
            let mut local_idx = k as u32;
            let mut r = k + tid;
            while r < k_s {
                let v = F::abs(s_l[sl_base + r]);
                if v > local_best {
                    local_best = v;
                    local_idx = r as u32;
                }
                r += 128usize;
            }

            if comptime!(use_plane) {
                let wmax = plane_max(local_best);
                let cand = if local_best == wmax {
                    local_idx
                } else {
                    k_s as u32
                };
                let widx = plane_min(cand);
                if lane == 0 {
                    s_max_v[warp] = wmax;
                    s_max_i[warp] = widx;
                }
                sync_cube();
                if tid == 0 {
                    let mut best = s_max_v[0];
                    let mut piv_u32 = s_max_i[0];
                    let mut w = 1usize;
                    while w < 4usize {
                        let wv = s_max_v[w];
                        let wi = s_max_i[w];
                        if wv > best || (wv == best && wi < piv_u32) {
                            best = wv;
                            piv_u32 = wi;
                        }
                        w += 1;
                    }
                    let piv = if (piv_u32 as usize) < k_s {
                        piv_u32 as usize
                    } else {
                        k
                    };
                    let piv_safe = if piv < LU_BLOCKED_MAX_COLS {
                        piv
                    } else {
                        0usize
                    };
                    s_piv[jj_safe] = piv as u32;
                    if c0 + k < pivots.len() {
                        pivots[c0 + k] = piv as u32;
                    }
                    let mut diag = s_l[sl_base + piv_safe];
                    if pivot_eps > zero && best < pivot_eps {
                        diag = if diag >= zero { pivot_eps } else { -pivot_eps };
                        s_l[sl_base + piv_safe] = diag;
                        s_inv[0] = one / diag;
                    } else if best == zero {
                        s_inv[0] = zero;
                        status[0] = (c0 + k + 1) as i32;
                    } else {
                        s_inv[0] = one / diag;
                    }
                }
                sync_cube();
            } else {
                s_max_v[tid] = local_best;
                s_max_i[tid] = local_idx;
                sync_cube();
                let mut step = 64usize;
                while step > 0 {
                    if tid < step {
                        let vo = s_max_v[tid + step];
                        let io = s_max_i[tid + step];
                        let vs = s_max_v[tid];
                        let is = s_max_i[tid];
                        if vo > vs || (vo == vs && io < is) {
                            s_max_v[tid] = vo;
                            s_max_i[tid] = io;
                        }
                    }
                    sync_cube();
                    step >>= 1;
                }
                if tid == 0 {
                    let piv_u32 = s_max_i[0];
                    let best = s_max_v[0];
                    let piv = if (piv_u32 as usize) < k_s {
                        piv_u32 as usize
                    } else {
                        k
                    };
                    let piv_safe = if piv < LU_BLOCKED_MAX_COLS {
                        piv
                    } else {
                        0usize
                    };
                    s_piv[jj_safe] = piv as u32;
                    if c0 + k < pivots.len() {
                        pivots[c0 + k] = piv as u32;
                    }
                    let mut diag = s_l[sl_base + piv_safe];
                    if pivot_eps > zero && best < pivot_eps {
                        diag = if diag >= zero { pivot_eps } else { -pivot_eps };
                        s_l[sl_base + piv_safe] = diag;
                        s_inv[0] = one / diag;
                    } else if best == zero {
                        s_inv[0] = zero;
                        status[0] = (c0 + k + 1) as i32;
                    } else {
                        s_inv[0] = one / diag;
                    }
                }
                sync_cube();
            }

            let piv = s_piv[jj_safe] as usize;
            let inv_d = s_inv[0];

            // Swap rows k and piv across all `jb` columns resident in SMEM.
            if piv != k {
                if tid < jb {
                    let lo = tid * LU_BLOCKED_MAX_COLS;
                    let tmp = s_l[lo + k];
                    s_l[lo + k] = s_l[lo + piv];
                    s_l[lo + piv] = tmp;
                }
                sync_cube();
            }

            // Fused SMEM column scale + inner mini-panel update for rows (k+1)..k_s.
            if inv_d != zero {
                let mut r2 = k + 1 + tid;
                while r2 < k_s {
                    let lv = s_l[sl_base + r2] * inv_d;
                    s_l[sl_base + r2] = lv;
                    let mut c = jj + 1;
                    while c < jb {
                        let co = c * LU_BLOCKED_MAX_COLS;
                        let u_kc = s_l[co + k];
                        s_l[co + r2] -= lv * u_kc;
                        c += 1;
                    }
                    r2 += 128usize;
                }
            }
            sync_cube();
            jj += 1;
        }

        // 3. Write factored mini-panel back to `l_values` and apply deferred row swaps to left
        //    columns `0..j0` (disjoint from both the mini-panel and trailing columns).
        let mut wc = warp;
        while wc < jb {
            let col_off = l_off + (j0 + wc) * m_s;
            let sl_col = wc * LU_BLOCKED_MAX_COLS;
            let mut r = j0 + lane;
            while r < k_s {
                l_values[col_off + r] = s_l[sl_col + r];
                r += 32usize;
            }
            wc += 4usize;
        }
        if j0 > 0usize {
            let mut lc = tid;
            while lc < j0 {
                let col_off = l_off + lc * m_s;
                let mut p = 0usize;
                while p < jb {
                    let k = j0 + p;
                    let piv = s_piv[p] as usize;
                    if piv != k {
                        let tmp = l_values[col_off + k];
                        l_values[col_off + k] = l_values[col_off + piv];
                        l_values[col_off + piv] = tmp;
                    }
                    p += 1;
                }
                lc += 128usize;
            }
        }

        // 4. Trailing update on F_11[:, trail..k_s]: fused deferred row swaps + mini-TRSM for U_12,
        //    followed by rank-jb GEMM for A_22.
        let trail = j0 + jb;
        if trail < k_s {
            // 4a. Per-column deferred row swaps + mini-TRSM (same thread owns column `c`).
            let mut c = trail + tid;
            while c < k_s {
                let col_off = l_off + c * m_s;
                let mut p = 0usize;
                while p < jb {
                    let k = j0 + p;
                    let piv = s_piv[p] as usize;
                    if piv != k {
                        let tmp = l_values[col_off + k];
                        l_values[col_off + k] = l_values[col_off + piv];
                        l_values[col_off + piv] = tmp;
                    }
                    p += 1;
                }
                let mut p2 = 0usize;
                while p2 < jb {
                    let mut sum = l_values[col_off + (j0 + p2)];
                    let mut q = 0usize;
                    while q < p2 {
                        sum -= s_l[q * LU_BLOCKED_MAX_COLS + (j0 + p2)]
                            * s_u[q * LU_BLOCKED_MAX_COLS + c];
                        q += 1;
                    }
                    s_u[p2 * LU_BLOCKED_MAX_COLS + c] = sum;
                    l_values[col_off + (j0 + p2)] = sum;
                    p2 += 1;
                }
                c += 128usize;
            }
            if comptime!(need_storage_sync) {
                sync_storage();
            }
            sync_cube();

            // 4b. Rank-jb GEMM: A[trail..k_s, trail..k_s] -= L_panel * U_panel.
            let mut col = trail + warp;
            while col < k_s {
                let col_off = l_off + col * m_s;
                if jb == LU_BLOCKED_NB {
                    let u0 = s_u[col];
                    let u1 = s_u[LU_BLOCKED_MAX_COLS + col];
                    let u2 = s_u[2 * LU_BLOCKED_MAX_COLS + col];
                    let u3 = s_u[3 * LU_BLOCKED_MAX_COLS + col];
                    let u4 = s_u[4 * LU_BLOCKED_MAX_COLS + col];
                    let u5 = s_u[5 * LU_BLOCKED_MAX_COLS + col];
                    let u6 = s_u[6 * LU_BLOCKED_MAX_COLS + col];
                    let u7 = s_u[7 * LU_BLOCKED_MAX_COLS + col];
                    let mut r = trail + lane;
                    while r < k_s {
                        let mut acc = l_values[col_off + r];
                        acc -= s_l[r] * u0
                            + s_l[LU_BLOCKED_MAX_COLS + r] * u1
                            + s_l[2 * LU_BLOCKED_MAX_COLS + r] * u2
                            + s_l[3 * LU_BLOCKED_MAX_COLS + r] * u3
                            + s_l[4 * LU_BLOCKED_MAX_COLS + r] * u4
                            + s_l[5 * LU_BLOCKED_MAX_COLS + r] * u5
                            + s_l[6 * LU_BLOCKED_MAX_COLS + r] * u6
                            + s_l[7 * LU_BLOCKED_MAX_COLS + r] * u7;
                        l_values[col_off + r] = acc;
                        r += 32usize;
                    }
                } else {
                    let mut r = trail + lane;
                    while r < k_s {
                        let mut acc = l_values[col_off + r];
                        let mut p = 0usize;
                        while p < jb {
                            acc -= s_l[p * LU_BLOCKED_MAX_COLS + r]
                                * s_u[p * LU_BLOCKED_MAX_COLS + col];
                            p += 1;
                        }
                        l_values[col_off + r] = acc;
                        r += 32usize;
                    }
                }
                col += 4usize;
            }
            if comptime!(need_storage_sync) {
                sync_storage();
            }
            sync_cube();
        }

        j0 += jb;
    }
}

/// Unified batched K-blocked off-diagonal TRSM for medium supernodes (`32 < k_s <= 192`):
/// solves BOTH `U_12 = L_11^{-1} (P_s F_12)` (bit 31 of `tiles[tidx*2]` == 0) and
/// `L_21 = F_21 U_11^{-1}` (bit 31 == 1) in a single launch.
///
/// Each 256-thread CTA handles one 16-column (`U_12`) or 16-row (`L_21`) strip of a medium
/// supernode (`k_s <= LU_BLOCKED_MAX_COLS = 192`) **100% in shared memory** (`s_strip[3264]` +
/// `s_diag[272]` + `s_row_map[192]` = `28.4 KB` in `f64 <= 32 KB` Metal limit, `14.6 KB` in
/// `f32 <= 16 KB` WebGPU limit; 5 storage buffers `<= 8` WebGPU limit).
///
/// Key optimizations over the 128-thread 32-tile right-looking global-RMW kernel:
/// - **2× more CTAs** (`16`-col/row tiles) for higher SM utilization on upper levels.
/// - **Zero global row swaps** for `U_12` (applies `P_s` via SMEM `s_row_map` on coalesced load).
/// - **Zero intermediate global RMWs** (each off-diagonal element is read once and written once).
/// - **All 8 warps (256 threads) active during diagonal `16×16` TRSM** via `plane_shuffle`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_lu_blocked_offdiag_kernel<F: Float>(
    l_values: &mut [F],
    u_values: &mut [F],
    pivots: &[u32],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    #[comptime] use_plane: bool,
    #[comptime] max_k: usize,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let tx = tid & 15usize; // 0..16
    let ty = tid >> 4usize; // 0..16
    let lane = tid & 31usize; // 0..32
    let warp = tid >> 5usize; // 0..8
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let tile_word = tiles[tidx * 2];
    let is_l21 = (tile_word & 0x8000_0000u32) != 0u32;
    let s = (tile_word & 0x7fff_ffffu32) as usize;
    let off0 = tiles[tidx * 2 + 1] as usize;
    let c0 = snode_meta[s * 8] as usize;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let u_off = snode_meta[s * 8 + 4] as usize;
    let m_off = m_s - k_s;

    let mut nt = m_off - off0;
    if nt > LU_OFFDIAG_TILE {
        nt = LU_OFFDIAG_TILE;
    }

    let u_stride = comptime!(max_k + 1usize);
    let strip_elems = comptime!(max_k * LU_OFFDIAG_TILE_STRIDE);
    let mut s_strip = Shared::<[F]>::new_slice(strip_elems);
    let mut s_diag = Shared::<[F]>::new_slice(comptime!(if use_plane {
        32usize * 33usize
    } else {
        LU_OFFDIAG_TILE * LU_OFFDIAG_TILE_STRIDE
    }));
    let mut s_row_map = Shared::<[u32]>::new_slice(max_k);
    let mut s_piv_in = Shared::<[u32]>::new_slice(max_k);
    let mut s_has_swap = Shared::<[u32]>::new_slice(8usize);

    if !is_l21 {
        // ---- U_12 tile: solve L_11 * U_12[:, off0..off0+nt] = P_s * F_12[:, off0..off0+nt] ----
        // 1. Coalesced load of pivots into SMEM and build P_s row gather map (zero global swaps).
        let mut local_sw = 0u32;
        if tid < k_s {
            s_row_map[tid] = tid as u32;
            let p_raw = c0 + tid;
            let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
            let pv = pivots[p_idx];
            s_piv_in[tid] = pv;
            if pv != tid as u32 {
                local_sw = 1u32;
            }
        }
        if comptime!(use_plane) {
            let w_sw = plane_max(local_sw);
            if lane == 0 {
                s_has_swap[warp] = w_sw;
            }
        }
        sync_cube();
        let mut has_swap = true;
        if comptime!(use_plane) {
            let mut sw = 0u32;
            #[unroll]
            for w in 0usize..8usize {
                sw |= s_has_swap[w];
            }
            has_swap = sw != 0u32;
        }
        if has_swap {
            if tid == 0 {
                let mut step = 0usize;
                while step < k_s {
                    let p = s_piv_in[step] as usize;
                    if p != step && step < max_k && p < max_k {
                        let tmp = s_row_map[step];
                        s_row_map[step] = s_row_map[p];
                        s_row_map[p] = tmp;
                    }
                    step += 1;
                }
            }
            sync_cube();
        }

        // 2. Load permuted U_12[0..k_s, off0..off0+nt] into s_strip[col * u_stride + row].
        let mut col = warp;
        while col < nt {
            let u_col = u_off + (off0 + col) * k_s;
            let s_col = col * u_stride;
            let mut r = lane;
            if has_swap {
                while r < k_s {
                    let src_r = s_row_map[r] as usize;
                    s_strip[s_col + r] = u_values[u_col + src_r];
                    r += 32usize;
                }
            } else {
                while r < k_s {
                    s_strip[s_col + r] = u_values[u_col + r];
                    r += 32usize;
                }
            }
            col += 8usize;
        }
        sync_cube();

        // 3. Blocked unit-lower TRSM 100% in SMEM (`B = 32` when `use_plane`, `B = 16` otherwise).
        if comptime!(use_plane) {
            let mut b0 = 0usize;
            while b0 < k_s {
                let mut bb = k_s - b0;
                if bb > 32usize {
                    bb = 32usize;
                }

                if lane < bb {
                    let mut c = warp;
                    while c < bb {
                        if lane > c {
                            s_diag[c * 33usize + lane] =
                                l_values[l_off + (b0 + lane) + (b0 + c) * m_s];
                        }
                        c += 8usize;
                    }
                }
                sync_cube();

                let col0 = warp * 2usize;
                let col1 = col0 + 1usize;
                let has_c0 = col0 < nt && lane < bb;
                let has_c1 = col1 < nt && lane < bb;
                let mut v0 = if has_c0 {
                    s_strip[col0 * u_stride + b0 + lane]
                } else {
                    zero
                };
                let mut v1 = if has_c1 {
                    s_strip[col1 * u_stride + b0 + lane]
                } else {
                    zero
                };
                let mut k = 0usize;
                while k < bb {
                    let vk0 = plane_shuffle(v0, k as u32);
                    let vk1 = plane_shuffle(v1, k as u32);
                    if lane > k && lane < bb {
                        let lv = s_diag[k * 33usize + lane];
                        v0 -= lv * vk0;
                        v1 -= lv * vk1;
                    }
                    k += 1;
                }
                if has_c0 {
                    s_strip[col0 * u_stride + b0 + lane] = v0;
                }
                if has_c1 {
                    s_strip[col1 * u_stride + b0 + lane] = v1;
                }
                sync_cube();

                let mut rb = b0 + 32usize;
                while rb < k_s {
                    let mut rm = k_s - rb;
                    if rm > 32usize {
                        rm = 32usize;
                    }
                    if lane < rm {
                        let mut c = warp;
                        while c < bb {
                            s_diag[c * 33usize + lane] =
                                l_values[l_off + (rb + lane) + (b0 + c) * m_s];
                            c += 8usize;
                        }
                    }
                    sync_cube();

                    let r0 = tx;
                    let r1 = tx + 16usize;
                    if ty < nt && r0 < rm {
                        let ub = ty * u_stride + b0;
                        if rm > 16usize {
                            let has_r1 = r1 < rm;
                            let r1_s = if has_r1 { r1 } else { 0usize };
                            let mut acc0 = zero;
                            let mut acc1 = zero;
                            if bb == 32usize {
                                #[unroll]
                                for p in 0usize..32usize {
                                    let uv = s_strip[ub + p];
                                    let po = p * 33usize;
                                    acc0 += s_diag[po + r0] * uv;
                                    acc1 += s_diag[po + r1_s] * uv;
                                }
                            } else {
                                let mut p = 0usize;
                                while p < bb {
                                    let uv = s_strip[ub + p];
                                    let po = p * 33usize;
                                    acc0 += s_diag[po + r0] * uv;
                                    acc1 += s_diag[po + r1_s] * uv;
                                    p += 1;
                                }
                            }
                            s_strip[ty * u_stride + rb + r0] -= acc0;
                            if has_r1 {
                                s_strip[ty * u_stride + rb + r1] -= acc1;
                            }
                        } else {
                            let mut acc0 = zero;
                            if bb == 32usize {
                                #[unroll]
                                for p in 0usize..32usize {
                                    acc0 += s_diag[p * 33usize + r0] * s_strip[ub + p];
                                }
                            } else {
                                let mut p = 0usize;
                                while p < bb {
                                    acc0 += s_diag[p * 33usize + r0] * s_strip[ub + p];
                                    p += 1;
                                }
                            }
                            s_strip[ty * u_stride + rb + r0] -= acc0;
                        }
                    }
                    sync_cube();
                    rb += 32usize;
                }
                b0 += 32usize;
            }
        } else {
            let mut b0 = 0usize;
            while b0 < k_s {
                let mut bb = k_s - b0;
                if bb > LU_OFFDIAG_TILE {
                    bb = LU_OFFDIAG_TILE;
                }

                if tx < bb && ty < bb {
                    s_diag[ty * LU_OFFDIAG_TILE_STRIDE + tx] =
                        l_values[l_off + (b0 + tx) + (b0 + ty) * m_s];
                }
                sync_cube();

                if tid < nt {
                    let ub = tid * u_stride + b0;
                    let mut r = 0usize;
                    while r < bb {
                        let mut sum = s_strip[ub + r];
                        let mut j = 0usize;
                        while j < r {
                            sum -= s_diag[j * LU_OFFDIAG_TILE_STRIDE + r] * s_strip[ub + j];
                            j += 1;
                        }
                        s_strip[ub + r] = sum;
                        r += 1;
                    }
                }
                sync_cube();

                let mut rb = b0 + LU_OFFDIAG_TILE;
                while rb < k_s {
                    let mut rm = k_s - rb;
                    if rm > LU_OFFDIAG_TILE {
                        rm = LU_OFFDIAG_TILE;
                    }
                    if tx < rm && ty < bb {
                        s_diag[ty * LU_OFFDIAG_TILE_STRIDE + tx] =
                            l_values[l_off + (rb + tx) + (b0 + ty) * m_s];
                    }
                    sync_cube();

                    if tx < rm && ty < nt {
                        let ub = ty * u_stride + b0;
                        let mut acc = zero;
                        if bb == LU_OFFDIAG_TILE {
                            #[unroll]
                            for p in 0usize..LU_OFFDIAG_TILE {
                                acc += s_diag[p * LU_OFFDIAG_TILE_STRIDE + tx] * s_strip[ub + p];
                            }
                        } else {
                            let mut p = 0usize;
                            while p < bb {
                                acc += s_diag[p * LU_OFFDIAG_TILE_STRIDE + tx] * s_strip[ub + p];
                                p += 1;
                            }
                        }
                        s_strip[ty * u_stride + rb + tx] -= acc;
                    }
                    sync_cube();
                    rb += LU_OFFDIAG_TILE;
                }
                b0 += LU_OFFDIAG_TILE;
            }
        }

        // 4. Coalesced store of solved U_12 strip back to u_values once.
        let mut wcol = warp;
        while wcol < nt {
            let u_col = u_off + (off0 + wcol) * k_s;
            let s_col = wcol * u_stride;
            let mut r = lane;
            while r < k_s {
                u_values[u_col + r] = s_strip[s_col + r];
                r += 32usize;
            }
            wcol += 8usize;
        }
    } else {
        // ---- L_21 tile: solve L_21[off0..off0+nt, :] * U_11 = F_21[off0..off0+nt, :] ----
        // 1. Coalesced load of L_21[off0..off0+nt, 0..k_s] into s_strip[col * 17 + row].
        if tx < nt {
            let mut c = ty;
            while c < k_s {
                s_strip[c * LU_OFFDIAG_TILE_STRIDE + tx] =
                    l_values[l_off + (k_s + off0 + tx) + c * m_s];
                c += 16usize;
            }
        }
        sync_cube();

        // 2. Blocked upper TRSM 100% in SMEM (`B = 32` when `use_plane`, `B = 16` otherwise).
        if comptime!(use_plane) {
            let mut b0 = 0usize;
            while b0 < k_s {
                let mut bb = k_s - b0;
                if bb > 32usize {
                    bb = 32usize;
                }

                if lane < bb {
                    let mut c = warp;
                    while c < bb {
                        if lane <= c {
                            let v = l_values[l_off + (b0 + lane) + (b0 + c) * m_s];
                            s_diag[c * 33usize + lane] = if lane == c {
                                if v != zero { one / v } else { zero }
                            } else {
                                v
                            };
                        }
                        c += 8usize;
                    }
                }
                sync_cube();

                let row0 = warp * 2usize;
                let row1 = row0 + 1usize;
                let has_r0 = row0 < nt && lane < bb;
                let has_r1 = row1 < nt && lane < bb;
                let mut v0 = if has_r0 {
                    s_strip[(b0 + lane) * LU_OFFDIAG_TILE_STRIDE + row0]
                } else {
                    zero
                };
                let mut v1 = if has_r1 {
                    s_strip[(b0 + lane) * LU_OFFDIAG_TILE_STRIDE + row1]
                } else {
                    zero
                };
                let mut k = 0usize;
                while k < bb {
                    if lane == k {
                        let inv_d = s_diag[k * 33usize + k];
                        v0 *= inv_d;
                        v1 *= inv_d;
                    }
                    let vk0 = plane_shuffle(v0, k as u32);
                    let vk1 = plane_shuffle(v1, k as u32);
                    if lane > k && lane < bb {
                        let uv = s_diag[lane * 33usize + k];
                        v0 -= vk0 * uv;
                        v1 -= vk1 * uv;
                    }
                    k += 1;
                }
                if has_r0 {
                    s_strip[(b0 + lane) * LU_OFFDIAG_TILE_STRIDE + row0] = v0;
                }
                if has_r1 {
                    s_strip[(b0 + lane) * LU_OFFDIAG_TILE_STRIDE + row1] = v1;
                }
                sync_cube();

                let mut cb_col = b0 + 32usize;
                while cb_col < k_s {
                    let mut cm = k_s - cb_col;
                    if cm > 32usize {
                        cm = 32usize;
                    }
                    if lane < bb {
                        let mut c = warp;
                        while c < cm {
                            s_diag[c * 33usize + lane] =
                                l_values[l_off + (b0 + lane) + (cb_col + c) * m_s];
                            c += 8usize;
                        }
                    }
                    sync_cube();

                    let c0_g = ty;
                    let c1_g = ty + 16usize;
                    if tx < nt && c0_g < cm {
                        if cm > 16usize {
                            let has_c1 = c1_g < cm;
                            let c1_s = if has_c1 { c1_g } else { 0usize };
                            let mut acc0 = zero;
                            let mut acc1 = zero;
                            if bb == 32usize {
                                #[unroll]
                                for p in 0usize..32usize {
                                    let lv = s_strip[(b0 + p) * LU_OFFDIAG_TILE_STRIDE + tx];
                                    acc0 += lv * s_diag[c0_g * 33usize + p];
                                    acc1 += lv * s_diag[c1_s * 33usize + p];
                                }
                            } else {
                                let mut p = 0usize;
                                while p < bb {
                                    let lv = s_strip[(b0 + p) * LU_OFFDIAG_TILE_STRIDE + tx];
                                    acc0 += lv * s_diag[c0_g * 33usize + p];
                                    acc1 += lv * s_diag[c1_s * 33usize + p];
                                    p += 1;
                                }
                            }
                            s_strip[(cb_col + c0_g) * LU_OFFDIAG_TILE_STRIDE + tx] -= acc0;
                            if has_c1 {
                                s_strip[(cb_col + c1_g) * LU_OFFDIAG_TILE_STRIDE + tx] -= acc1;
                            }
                        } else {
                            let mut acc0 = zero;
                            if bb == 32usize {
                                #[unroll]
                                for p in 0usize..32usize {
                                    acc0 += s_strip[(b0 + p) * LU_OFFDIAG_TILE_STRIDE + tx]
                                        * s_diag[c0_g * 33usize + p];
                                }
                            } else {
                                let mut p = 0usize;
                                while p < bb {
                                    acc0 += s_strip[(b0 + p) * LU_OFFDIAG_TILE_STRIDE + tx]
                                        * s_diag[c0_g * 33usize + p];
                                    p += 1;
                                }
                            }
                            s_strip[(cb_col + c0_g) * LU_OFFDIAG_TILE_STRIDE + tx] -= acc0;
                        }
                    }
                    sync_cube();
                    cb_col += 32usize;
                }
                b0 += 32usize;
            }
        } else {
            let mut b0 = 0usize;
            while b0 < k_s {
                let mut bb = k_s - b0;
                if bb > LU_OFFDIAG_TILE {
                    bb = LU_OFFDIAG_TILE;
                }

                if tx < bb && ty < bb && tx <= ty {
                    let v = l_values[l_off + (b0 + tx) + (b0 + ty) * m_s];
                    s_diag[ty * LU_OFFDIAG_TILE_STRIDE + tx] = if tx == ty {
                        if v != zero { one / v } else { zero }
                    } else {
                        v
                    };
                }
                sync_cube();

                if tid < nt {
                    let mut c = 0usize;
                    while c < bb {
                        let mut sum = s_strip[(b0 + c) * LU_OFFDIAG_TILE_STRIDE + tid];
                        let mut j = 0usize;
                        while j < c {
                            sum -= s_strip[(b0 + j) * LU_OFFDIAG_TILE_STRIDE + tid]
                                * s_diag[c * LU_OFFDIAG_TILE_STRIDE + j];
                            j += 1;
                        }
                        s_strip[(b0 + c) * LU_OFFDIAG_TILE_STRIDE + tid] =
                            sum * s_diag[c * LU_OFFDIAG_TILE_STRIDE + c];
                        c += 1;
                    }
                }
                sync_cube();

                let mut cb_col = b0 + LU_OFFDIAG_TILE;
                while cb_col < k_s {
                    let mut cm = k_s - cb_col;
                    if cm > LU_OFFDIAG_TILE {
                        cm = LU_OFFDIAG_TILE;
                    }
                    if tx < bb && ty < cm {
                        s_diag[ty * LU_OFFDIAG_TILE_STRIDE + tx] =
                            l_values[l_off + (b0 + tx) + (cb_col + ty) * m_s];
                    }
                    sync_cube();

                    if tx < nt && ty < cm {
                        let mut acc = zero;
                        if bb == LU_OFFDIAG_TILE {
                            #[unroll]
                            for p in 0usize..LU_OFFDIAG_TILE {
                                acc += s_strip[(b0 + p) * LU_OFFDIAG_TILE_STRIDE + tx]
                                    * s_diag[ty * LU_OFFDIAG_TILE_STRIDE + p];
                            }
                        } else {
                            let mut p = 0usize;
                            while p < bb {
                                acc += s_strip[(b0 + p) * LU_OFFDIAG_TILE_STRIDE + tx]
                                    * s_diag[ty * LU_OFFDIAG_TILE_STRIDE + p];
                                p += 1;
                            }
                        }
                        s_strip[(cb_col + ty) * LU_OFFDIAG_TILE_STRIDE + tx] -= acc;
                    }
                    sync_cube();
                    cb_col += LU_OFFDIAG_TILE;
                }
                b0 += LU_OFFDIAG_TILE;
            }
        }

        // 3. Coalesced store of solved L_21 strip back to l_values once.
        if tx < nt {
            let mut c = ty;
            while c < k_s {
                l_values[l_off + (k_s + off0 + tx) + c * m_s] =
                    s_strip[c * LU_OFFDIAG_TILE_STRIDE + tx];
                c += 16usize;
            }
        }
    }
}

/// Batched tiled `16 x 16` (`2 x 2` per thread in `8 x 8` CTA, K-block `16`) Schur-complement
/// update `C_s -= L_21 * U_12` (or overwrite `C_s = -L_21 * U_12` when bit 31 of `tasks[tidx*3]`
/// is set) for upper levels where `32 x 32` tiles under-utilize the GPU's SMs.
/// Uses 5 storage buffers (`<= 8` WebGPU limit) and `4.4 KB` SMEM in `f64`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_lu_schur_16_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    cb: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 8usize + tx;

    let s_word = tasks[tidx * 3];
    let overwrite = (s_word & 0x8000_0000u32) != 0u32;
    let s = (s_word & 0x7fff_ffffu32) as usize;
    let r0 = (tasks[tidx * 3 + 1] as usize) * LU_SCHUR16_TILE;
    let c0 = (tasks[tidx * 3 + 2] as usize) * LU_SCHUR16_TILE;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let u_off = snode_meta[s * 8 + 4] as usize;
    let cb_off = snode_meta[s * 8 + 5] as usize;
    let m_off = m_s - k_s;

    // s_l: 16 x 17 (k in 0..16, row in 0..16); s_u: 16 x 17 (col in 0..16, k in 0..16).
    let mut s_l = Shared::<[F]>::new_slice(comptime!(16usize * 17usize));
    let mut s_u = Shared::<[F]>::new_slice(comptime!(16usize * 17usize));

    let ra = r0 + tx;
    let rb = r0 + tx + 8usize;
    let ca = c0 + ty;
    let cb_c = c0 + ty + 8usize;

    let lr = tid & 15usize;
    let p_base = tid >> 4usize; // 0..4
    let gr = r0 + lr;

    let zero = F::new(0.0_f32);
    let mut acc00 = zero;
    let mut acc10 = zero;
    let mut acc01 = zero;
    let mut acc11 = zero;

    let mut kk = 0usize;
    while kk < k_s {
        #[unroll]
        for j in 0usize..4usize {
            let p_loc = p_base + j * 4usize;
            let k_l = kk + p_loc;
            s_l[p_loc * 17usize + lr] = if gr < m_off && k_l < k_s {
                l_values[l_off + (k_s + gr) + k_l * m_s]
            } else {
                zero
            };

            let c_loc = p_base + j * 4usize;
            let gc = c0 + c_loc;
            let k_u = kk + lr;
            s_u[c_loc * 17usize + lr] = if gc < m_off && k_u < k_s {
                u_values[u_off + k_u + gc * k_s]
            } else {
                zero
            };
        }
        sync_cube();

        let rem = k_s - kk;
        if rem >= 16usize {
            #[unroll]
            for p in 0usize..16usize {
                let l0 = s_l[p * 17usize + tx];
                let l1 = s_l[p * 17usize + tx + 8usize];
                let u0 = s_u[ty * 17usize + p];
                let u1 = s_u[(ty + 8usize) * 17usize + p];
                acc00 += l0 * u0;
                acc10 += l1 * u0;
                acc01 += l0 * u1;
                acc11 += l1 * u1;
            }
        } else {
            let mut p = 0usize;
            while p + 4usize <= rem {
                #[unroll]
                for q in 0usize..4usize {
                    let pq = p + q;
                    let l0 = s_l[pq * 17usize + tx];
                    let l1 = s_l[pq * 17usize + tx + 8usize];
                    let u0 = s_u[ty * 17usize + pq];
                    let u1 = s_u[(ty + 8usize) * 17usize + pq];
                    acc00 += l0 * u0;
                    acc10 += l1 * u0;
                    acc01 += l0 * u1;
                    acc11 += l1 * u1;
                }
                p += 4usize;
            }
            while p < rem {
                let l0 = s_l[p * 17usize + tx];
                let l1 = s_l[p * 17usize + tx + 8usize];
                let u0 = s_u[ty * 17usize + p];
                let u1 = s_u[(ty + 8usize) * 17usize + p];
                acc00 += l0 * u0;
                acc10 += l1 * u0;
                acc01 += l0 * u1;
                acc11 += l1 * u1;
                p += 1;
            }
        }
        kk += 16usize;
        if kk < k_s {
            sync_cube();
        }
    }

    if overwrite {
        if ra < m_off && ca < m_off {
            cb[cb_off + ra + ca * m_off] = zero - acc00;
        }
        if rb < m_off && ca < m_off {
            cb[cb_off + rb + ca * m_off] = zero - acc10;
        }
        if ra < m_off && cb_c < m_off {
            cb[cb_off + ra + cb_c * m_off] = zero - acc01;
        }
        if rb < m_off && cb_c < m_off {
            cb[cb_off + rb + cb_c * m_off] = zero - acc11;
        }
    } else {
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

/// Batched tiled `32 x 32` (`4 x 4` register-blocked per thread in `8 x 8` CTA, K-block `16`)
/// Schur-complement update `C_s -= L_21 * U_12` (or overwrite `C_s = -L_21 * U_12` when bit 31
/// of `tasks[tidx*3]` is set) for small and medium fronts (`m_off <= 384`).
/// Uses 5 storage buffers (`<= 8` WebGPU limit) and `8.4 KB` SMEM in `f64` (`<= 32 KB` Metal limit).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_lu_schur_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    cb: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 8usize + tx;

    let s_word = tasks[tidx * 3];
    let overwrite = (s_word & 0x8000_0000u32) != 0u32;
    let s = (s_word & 0x7fff_ffffu32) as usize;
    let r0 = (tasks[tidx * 3 + 1] as usize) * LU_SCHUR_TILE;
    let c0 = (tasks[tidx * 3 + 2] as usize) * LU_SCHUR_TILE;
    let k_s = snode_meta[s * 8 + 1] as usize;
    let m_s = snode_meta[s * 8 + 2] as usize;
    let l_off = snode_meta[s * 8 + 3] as usize;
    let u_off = snode_meta[s * 8 + 4] as usize;
    let cb_off = snode_meta[s * 8 + 5] as usize;
    let m_off = m_s - k_s;

    // s_l: 16 x 33 (k in 0..16, row in 0..32); s_u: 16 x 33 (k in 0..16, col in 0..32).
    let mut s_l = Shared::<[F]>::new_slice(comptime!(16usize * 33usize));
    let mut s_u = Shared::<[F]>::new_slice(comptime!(16usize * 33usize));

    let zero = F::new(0.0_f32);
    let mut c00 = zero;
    let mut c10 = zero;
    let mut c20 = zero;
    let mut c30 = zero;
    let mut c01 = zero;
    let mut c11 = zero;
    let mut c21 = zero;
    let mut c31 = zero;
    let mut c02 = zero;
    let mut c12 = zero;
    let mut c22 = zero;
    let mut c32 = zero;
    let mut c03 = zero;
    let mut c13 = zero;
    let mut c23 = zero;
    let mut c33 = zero;

    let l_r = tid & 31usize;
    let l_k_base = tid >> 5usize;
    let g_lr = r0 + l_r;
    let in_lr = g_lr < m_off;
    let u_k = tid & 15usize;
    let u_c_base = tid >> 4usize;

    let mut kk = 0usize;
    while kk < k_s {
        #[unroll]
        for s_step in 0usize..8usize {
            let lk = l_k_base + s_step * 2usize;
            let g_k = kk + lk;
            s_l[lk * 33usize + l_r] = if in_lr && g_k < k_s {
                l_values[l_off + (k_s + g_lr) + g_k * m_s]
            } else {
                zero
            };
        }
        let g_uk = kk + u_k;
        let in_uk = g_uk < k_s;
        #[unroll]
        for s_step in 0usize..8usize {
            let uc = u_c_base + s_step * 4usize;
            let g_c = c0 + uc;
            s_u[u_k * 33usize + uc] = if in_uk && g_c < m_off {
                u_values[u_off + g_uk + g_c * k_s]
            } else {
                zero
            };
        }
        sync_cube();

        let rem = k_s - kk;
        if rem >= 16usize {
            #[unroll]
            for p in 0usize..16usize {
                let po = p * 33usize;
                let l0 = s_l[po + tx];
                let l1 = s_l[po + tx + 8usize];
                let l2 = s_l[po + tx + 16usize];
                let l3 = s_l[po + tx + 24usize];
                let u0 = s_u[po + ty];
                let u1 = s_u[po + ty + 8usize];
                let u2 = s_u[po + ty + 16usize];
                let u3 = s_u[po + ty + 24usize];
                c00 += l0 * u0;
                c10 += l1 * u0;
                c20 += l2 * u0;
                c30 += l3 * u0;
                c01 += l0 * u1;
                c11 += l1 * u1;
                c21 += l2 * u1;
                c31 += l3 * u1;
                c02 += l0 * u2;
                c12 += l1 * u2;
                c22 += l2 * u2;
                c32 += l3 * u2;
                c03 += l0 * u3;
                c13 += l1 * u3;
                c23 += l2 * u3;
                c33 += l3 * u3;
            }
        } else {
            let mut p = 0usize;
            while p < rem {
                let po = p * 33usize;
                let l0 = s_l[po + tx];
                let l1 = s_l[po + tx + 8usize];
                let l2 = s_l[po + tx + 16usize];
                let l3 = s_l[po + tx + 24usize];
                let u0 = s_u[po + ty];
                let u1 = s_u[po + ty + 8usize];
                let u2 = s_u[po + ty + 16usize];
                let u3 = s_u[po + ty + 24usize];
                c00 += l0 * u0;
                c10 += l1 * u0;
                c20 += l2 * u0;
                c30 += l3 * u0;
                c01 += l0 * u1;
                c11 += l1 * u1;
                c21 += l2 * u1;
                c31 += l3 * u1;
                c02 += l0 * u2;
                c12 += l1 * u2;
                c22 += l2 * u2;
                c32 += l3 * u2;
                c03 += l0 * u3;
                c13 += l1 * u3;
                c23 += l2 * u3;
                c33 += l3 * u3;
                p += 1;
            }
        }
        kk += 16usize;
        if kk < k_s {
            sync_cube();
        }
    }

    let r_a = r0 + tx;
    let r_b = r_a + 8usize;
    let r_c = r_a + 16usize;
    let r_d = r_a + 24usize;
    let c_a = c0 + ty;
    let c_b = c_a + 8usize;
    let c_c = c_a + 16usize;
    let c_d = c_a + 24usize;

    if overwrite {
        if c_a < m_off {
            let co = cb_off + c_a * m_off;
            if r_a < m_off {
                cb[co + r_a] = zero - c00;
            }
            if r_b < m_off {
                cb[co + r_b] = zero - c10;
            }
            if r_c < m_off {
                cb[co + r_c] = zero - c20;
            }
            if r_d < m_off {
                cb[co + r_d] = zero - c30;
            }
        }
        if c_b < m_off {
            let co = cb_off + c_b * m_off;
            if r_a < m_off {
                cb[co + r_a] = zero - c01;
            }
            if r_b < m_off {
                cb[co + r_b] = zero - c11;
            }
            if r_c < m_off {
                cb[co + r_c] = zero - c21;
            }
            if r_d < m_off {
                cb[co + r_d] = zero - c31;
            }
        }
        if c_c < m_off {
            let co = cb_off + c_c * m_off;
            if r_a < m_off {
                cb[co + r_a] = zero - c02;
            }
            if r_b < m_off {
                cb[co + r_b] = zero - c12;
            }
            if r_c < m_off {
                cb[co + r_c] = zero - c22;
            }
            if r_d < m_off {
                cb[co + r_d] = zero - c32;
            }
        }
        if c_d < m_off {
            let co = cb_off + c_d * m_off;
            if r_a < m_off {
                cb[co + r_a] = zero - c03;
            }
            if r_b < m_off {
                cb[co + r_b] = zero - c13;
            }
            if r_c < m_off {
                cb[co + r_c] = zero - c23;
            }
            if r_d < m_off {
                cb[co + r_d] = zero - c33;
            }
        }
    } else {
        if c_a < m_off {
            let co = cb_off + c_a * m_off;
            if r_a < m_off {
                cb[co + r_a] -= c00;
            }
            if r_b < m_off {
                cb[co + r_b] -= c10;
            }
            if r_c < m_off {
                cb[co + r_c] -= c20;
            }
            if r_d < m_off {
                cb[co + r_d] -= c30;
            }
        }
        if c_b < m_off {
            let co = cb_off + c_b * m_off;
            if r_a < m_off {
                cb[co + r_a] -= c01;
            }
            if r_b < m_off {
                cb[co + r_b] -= c11;
            }
            if r_c < m_off {
                cb[co + r_c] -= c21;
            }
            if r_d < m_off {
                cb[co + r_d] -= c31;
            }
        }
        if c_c < m_off {
            let co = cb_off + c_c * m_off;
            if r_a < m_off {
                cb[co + r_a] -= c02;
            }
            if r_b < m_off {
                cb[co + r_b] -= c12;
            }
            if r_c < m_off {
                cb[co + r_c] -= c22;
            }
            if r_d < m_off {
                cb[co + r_d] -= c32;
            }
        }
        if c_d < m_off {
            let co = cb_off + c_d * m_off;
            if r_a < m_off {
                cb[co + r_a] -= c03;
            }
            if r_b < m_off {
                cb[co + r_b] -= c13;
            }
            if r_c < m_off {
                cb[co + r_c] -= c23;
            }
            if r_d < m_off {
                cb[co + r_d] -= c33;
            }
        }
    }
}

/// Batched tiled `64 x 64` (`4 x 4` register-blocked per thread in `16 x 16` CTA, K-block `8`)
/// full-rectangular Schur-complement update `C_s -= L_21 * U_12` (or overwrite `C_s = -L_21 * U_12`
/// when bit 31 of `tasks[tidx*3]` is set) for medium fronts (`32 < m_off <= 384`).
/// Uses 5 storage buffers (`<= 8` WebGPU limit) and `8.3 KB` SMEM in `f64` (`<= 32 KB` Metal limit).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_lu_schur_64_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    cb: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32], // [s | (overwrite << 31), tr, tc]
    num_tasks: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;

    let s_word = tasks[tidx * 3];
    let overwrite = (s_word & 0x8000_0000u32) != 0u32;
    let s = (s_word & 0x7fff_ffffu32) as usize;
    let r_base = (tasks[tidx * 3 + 1] as usize) * LU_SCHUR64_TILE;
    let c_base = (tasks[tidx * 3 + 2] as usize) * LU_SCHUR64_TILE;

    let base = s * 8;
    let k_s = snode_meta[base + 1] as usize;
    let m_s = snode_meta[base + 2] as usize;
    let l_off = snode_meta[base + 3] as usize;
    let u_off = snode_meta[base + 4] as usize;
    let cb_off = snode_meta[base + 5] as usize;
    let m_off = m_s - k_s;

    let mut sa = Shared::<[F]>::new_slice(comptime!(LU_SCHUR64_SMEM));
    let mut sb = Shared::<[F]>::new_slice(comptime!(LU_SCHUR64_SMEM));

    let zero = F::new(0.0_f32);
    let mut c00 = zero;
    let mut c10 = zero;
    let mut c20 = zero;
    let mut c30 = zero;
    let mut c01 = zero;
    let mut c11 = zero;
    let mut c21 = zero;
    let mut c31 = zero;
    let mut c02 = zero;
    let mut c12 = zero;
    let mut c22 = zero;
    let mut c32 = zero;
    let mut c03 = zero;
    let mut c13 = zero;
    let mut c23 = zero;
    let mut c33 = zero;

    let load_r = tid & 63usize;
    let load_k0 = tid >> 6usize; // 0..4
    let load_k1 = load_k0 + 4usize; // 4..8
    let load_k2 = load_k0 + 8usize; // 8..12
    let load_k3 = load_k0 + 12usize; // 12..16
    let g_r = r_base + load_r;

    let u_k = tid & 15usize; // 0..16
    let u_c0 = tid >> 4usize; // 0..16
    let u_c1 = u_c0 + 16usize; // 16..32
    let u_c2 = u_c0 + 32usize; // 32..48
    let u_c3 = u_c0 + 48usize; // 48..64
    let g_c0 = c_base + u_c0;
    let g_c1 = c_base + u_c1;
    let g_c2 = c_base + u_c2;
    let g_c3 = c_base + u_c3;

    let mut k0 = 0usize;
    while k0 < k_s {
        let g_k0 = k0 + load_k0;
        let g_k1 = k0 + load_k1;
        let g_k2 = k0 + load_k2;
        let g_k3 = k0 + load_k3;
        sa[load_k0 * LU_SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k0 < k_s {
            l_values[l_off + (k_s + g_r) + g_k0 * m_s]
        } else {
            zero
        };
        sa[load_k1 * LU_SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k1 < k_s {
            l_values[l_off + (k_s + g_r) + g_k1 * m_s]
        } else {
            zero
        };
        sa[load_k2 * LU_SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k2 < k_s {
            l_values[l_off + (k_s + g_r) + g_k2 * m_s]
        } else {
            zero
        };
        sa[load_k3 * LU_SCHUR64_STRIDE + load_r] = if g_r < m_off && g_k3 < k_s {
            l_values[l_off + (k_s + g_r) + g_k3 * m_s]
        } else {
            zero
        };

        let g_uk = k0 + u_k;
        sb[u_k * LU_SCHUR64_STRIDE + u_c0] = if g_uk < k_s && g_c0 < m_off {
            u_values[u_off + g_uk + g_c0 * k_s]
        } else {
            zero
        };
        sb[u_k * LU_SCHUR64_STRIDE + u_c1] = if g_uk < k_s && g_c1 < m_off {
            u_values[u_off + g_uk + g_c1 * k_s]
        } else {
            zero
        };
        sb[u_k * LU_SCHUR64_STRIDE + u_c2] = if g_uk < k_s && g_c2 < m_off {
            u_values[u_off + g_uk + g_c2 * k_s]
        } else {
            zero
        };
        sb[u_k * LU_SCHUR64_STRIDE + u_c3] = if g_uk < k_s && g_c3 < m_off {
            u_values[u_off + g_uk + g_c3 * k_s]
        } else {
            zero
        };
        sync_cube();

        let rem = k_s - k0;
        if rem >= LU_SCHUR64_K {
            #[unroll]
            for kk in 0usize..LU_SCHUR64_K {
                let off = kk * LU_SCHUR64_STRIDE;
                let a0 = sa[off + tx];
                let a1 = sa[off + tx + 16];
                let a2 = sa[off + tx + 32];
                let a3 = sa[off + tx + 48];
                let b0 = sb[off + ty];
                let b1 = sb[off + ty + 16];
                let b2 = sb[off + ty + 32];
                let b3 = sb[off + ty + 48];
                c00 += a0 * b0;
                c10 += a1 * b0;
                c20 += a2 * b0;
                c30 += a3 * b0;
                c01 += a0 * b1;
                c11 += a1 * b1;
                c21 += a2 * b1;
                c31 += a3 * b1;
                c02 += a0 * b2;
                c12 += a1 * b2;
                c22 += a2 * b2;
                c32 += a3 * b2;
                c03 += a0 * b3;
                c13 += a1 * b3;
                c23 += a2 * b3;
                c33 += a3 * b3;
            }
        } else {
            let mut kk = 0usize;
            while kk < rem {
                let off = kk * LU_SCHUR64_STRIDE;
                let a0 = sa[off + tx];
                let a1 = sa[off + tx + 16];
                let a2 = sa[off + tx + 32];
                let a3 = sa[off + tx + 48];
                let b0 = sb[off + ty];
                let b1 = sb[off + ty + 16];
                let b2 = sb[off + ty + 32];
                let b3 = sb[off + ty + 48];
                c00 += a0 * b0;
                c10 += a1 * b0;
                c20 += a2 * b0;
                c30 += a3 * b0;
                c01 += a0 * b1;
                c11 += a1 * b1;
                c21 += a2 * b1;
                c31 += a3 * b1;
                c02 += a0 * b2;
                c12 += a1 * b2;
                c22 += a2 * b2;
                c32 += a3 * b2;
                c03 += a0 * b3;
                c13 += a1 * b3;
                c23 += a2 * b3;
                c33 += a3 * b3;
                kk += 1;
            }
        }
        k0 += LU_SCHUR64_K;
        if k0 < k_s {
            sync_cube();
        }
    }

    let r0 = r_base + tx;
    let r1 = r0 + 16;
    let r2 = r0 + 32;
    let r3 = r0 + 48;
    let c0 = c_base + ty;
    let c1 = c0 + 16;
    let c2 = c0 + 32;
    let c3 = c0 + 48;

    if overwrite {
        if c0 < m_off {
            let base0 = cb_off + c0 * m_off;
            if r0 < m_off {
                cb[base0 + r0] = zero - c00;
            }
            if r1 < m_off {
                cb[base0 + r1] = zero - c10;
            }
            if r2 < m_off {
                cb[base0 + r2] = zero - c20;
            }
            if r3 < m_off {
                cb[base0 + r3] = zero - c30;
            }
        }
        if c1 < m_off {
            let base1 = cb_off + c1 * m_off;
            if r0 < m_off {
                cb[base1 + r0] = zero - c01;
            }
            if r1 < m_off {
                cb[base1 + r1] = zero - c11;
            }
            if r2 < m_off {
                cb[base1 + r2] = zero - c21;
            }
            if r3 < m_off {
                cb[base1 + r3] = zero - c31;
            }
        }
        if c2 < m_off {
            let base2 = cb_off + c2 * m_off;
            if r0 < m_off {
                cb[base2 + r0] = zero - c02;
            }
            if r1 < m_off {
                cb[base2 + r1] = zero - c12;
            }
            if r2 < m_off {
                cb[base2 + r2] = zero - c22;
            }
            if r3 < m_off {
                cb[base2 + r3] = zero - c32;
            }
        }
        if c3 < m_off {
            let base3 = cb_off + c3 * m_off;
            if r0 < m_off {
                cb[base3 + r0] = zero - c03;
            }
            if r1 < m_off {
                cb[base3 + r1] = zero - c13;
            }
            if r2 < m_off {
                cb[base3 + r2] = zero - c23;
            }
            if r3 < m_off {
                cb[base3 + r3] = zero - c33;
            }
        }
    } else {
        if c0 < m_off {
            let base0 = cb_off + c0 * m_off;
            if r0 < m_off {
                cb[base0 + r0] -= c00;
            }
            if r1 < m_off {
                cb[base0 + r1] -= c10;
            }
            if r2 < m_off {
                cb[base0 + r2] -= c20;
            }
            if r3 < m_off {
                cb[base0 + r3] -= c30;
            }
        }
        if c1 < m_off {
            let base1 = cb_off + c1 * m_off;
            if r0 < m_off {
                cb[base1 + r0] -= c01;
            }
            if r1 < m_off {
                cb[base1 + r1] -= c11;
            }
            if r2 < m_off {
                cb[base1 + r2] -= c21;
            }
            if r3 < m_off {
                cb[base1 + r3] -= c31;
            }
        }
        if c2 < m_off {
            let base2 = cb_off + c2 * m_off;
            if r0 < m_off {
                cb[base2 + r0] -= c02;
            }
            if r1 < m_off {
                cb[base2 + r1] -= c12;
            }
            if r2 < m_off {
                cb[base2 + r2] -= c22;
            }
            if r3 < m_off {
                cb[base2 + r3] -= c32;
            }
        }
        if c3 < m_off {
            let base3 = cb_off + c3 * m_off;
            if r0 < m_off {
                cb[base3 + r0] -= c03;
            }
            if r1 < m_off {
                cb[base3 + r1] -= c13;
            }
            if r2 < m_off {
                cb[base3 + r2] -= c23;
            }
            if r3 < m_off {
                cb[base3 + r3] -= c33;
            }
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

/// Fused small-supernode forward solve (`k_s <= 32`, `m_off <= 256`):
/// applies `P_s` + solves `L_11` (or `U_11^T` for `Trans`) using warp-shuffle or SMEM and computes
/// `fwd_work` (`L_21 * y_1` or `U_12^T * y_1`) in a single 32-thread CTA per `(snode, rhs)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_lu_fwd_small_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    pivots: &[u32],
    y: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    fwd_offsets: &[u32], // [fwd_offsets] or [fwd_offsets | pull_ptr (n+1) | pull_src]
    snode_ids: &[u32],
    num_snodes: u32,
    n_u32: u32,
    max_fwd_len_u32: u32,
    pull_ptr_base_u32: u32,
    pull_src_base_u32: u32,
    #[comptime] is_trans: bool,
    #[comptime] use_plane: bool,
    #[comptime] use_pull_gather: bool,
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
    let fwd_rhs_base = rhs * (max_fwd_len_u32 as usize);
    let w_base = (fwd_offsets[s] as usize) + fwd_rhs_base;
    let pull_ptr_base = pull_ptr_base_u32 as usize;
    let pull_src_base = pull_src_base_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let zero = F::new(0.0_f32);

    let mut s_y = Shared::<[F]>::new_slice(comptime!(if use_plane {
        1usize
    } else {
        LU_SMALL_SNODE_COLS
    }));

    let mut init_val = zero;
    if tid < k_s {
        init_val = y[y_base + tid];
        if comptime!(use_pull_gather) {
            let ps = fwd_offsets[pull_ptr_base + c0 + tid] as usize;
            let pe = fwd_offsets[pull_ptr_base + c0 + tid + 1] as usize;
            let mut pp = ps;
            while pp < pe {
                init_val -= fwd_work[fwd_rhs_base + (fwd_offsets[pull_src_base + pp] as usize)];
                pp += 1;
            }
        }
    }

    if comptime!(use_plane) {
        let mut my_y = init_val;
        if comptime!(!is_trans) {
            if k_s > 1usize {
                let my_piv = if tid < k_s && c0 + tid < pivots.len() {
                    pivots[c0 + tid]
                } else {
                    tid as u32
                };
                let has_swap = plane_max(if my_piv != tid as u32 { 1u32 } else { 0u32 }) != 0u32;
                if has_swap {
                    let mut k = 0usize;
                    while k < k_s {
                        let p = plane_shuffle(my_piv, k as u32) as usize;
                        if p != k && p < k_s {
                            let yk = plane_shuffle(my_y, k as u32);
                            let yp = plane_shuffle(my_y, p as u32);
                            if tid == k {
                                my_y = yp;
                            } else if tid == p {
                                my_y = yk;
                            }
                        }
                        k += 1;
                    }
                }
                let mut j = 0usize;
                while j < k_s {
                    let yj = plane_shuffle(my_y, j as u32);
                    if tid > j && tid < k_s {
                        my_y -= l_values[l_off + tid + j * m_s] * yj;
                    }
                    j += 1;
                }
            }
        } else {
            let one = F::new(1.0_f32);
            let inv_d = if tid < k_s {
                one / l_values[l_off + tid + tid * m_s]
            } else {
                zero
            };
            let mut i = 0usize;
            while i < k_s {
                if tid == i {
                    my_y *= inv_d;
                }
                let yi = plane_shuffle(my_y, i as u32);
                if tid > i && tid < k_s {
                    my_y -= l_values[l_off + i + tid * m_s] * yi;
                }
                i += 1;
            }
        }
        if tid < k_s {
            y[y_base + tid] = my_y;
        }

        let mut r0 = 0usize;
        while r0 < m_off {
            let r = r0 + tid;
            let mut sum = zero;
            let mut j = 0usize;
            while j + 4usize <= k_s {
                let yj0 = plane_shuffle(my_y, j as u32);
                let yj1 = plane_shuffle(my_y, (j + 1usize) as u32);
                let yj2 = plane_shuffle(my_y, (j + 2usize) as u32);
                let yj3 = plane_shuffle(my_y, (j + 3usize) as u32);
                if r < m_off {
                    if comptime!(!is_trans) {
                        let base = l_off + (k_s + r) + j * m_s;
                        sum += l_values[base] * yj0
                            + l_values[base + m_s] * yj1
                            + l_values[base + 2usize * m_s] * yj2
                            + l_values[base + 3usize * m_s] * yj3;
                    } else {
                        let base = u_off + r * k_s + j;
                        sum += u_values[base] * yj0
                            + u_values[base + 1usize] * yj1
                            + u_values[base + 2usize] * yj2
                            + u_values[base + 3usize] * yj3;
                    }
                }
                j += 4usize;
            }
            while j < k_s {
                let yj = plane_shuffle(my_y, j as u32);
                if r < m_off {
                    let a_rj = if comptime!(!is_trans) {
                        l_values[l_off + (k_s + r) + j * m_s]
                    } else {
                        u_values[u_off + j + r * k_s]
                    };
                    sum += a_rj * yj;
                }
                j += 1;
            }
            if r < m_off {
                fwd_work[w_base + r] = sum;
            }
            r0 += LU_SMALL_SNODE_COLS;
        }
    } else {
        if comptime!(!is_trans) {
            if tid < k_s {
                s_y[tid] = init_val;
            }
            sync_cube();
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
                let j_safe = if j < LU_SMALL_SNODE_COLS { j } else { 0usize };
                let yj = s_y[j_safe];
                if tid > j && tid < k_s {
                    s_y[tid] -= l_values[l_off + tid + j * m_s] * yj;
                }
                sync_cube();
                j += 1;
            }
            if tid < k_s {
                y[y_base + tid] = s_y[tid];
            }
        } else {
            if tid < k_s {
                s_y[tid] = init_val;
            }
            sync_cube();
            let mut i = 0usize;
            while i < k_s {
                let i_safe = if i < LU_SMALL_SNODE_COLS { i } else { 0usize };
                if tid == 0 {
                    let d_raw = l_off + i + i * m_s;
                    let d_idx = if d_raw < l_values.len() {
                        d_raw
                    } else {
                        0usize
                    };
                    s_y[i_safe] = s_y[i_safe] / l_values[d_idx];
                }
                sync_cube();
                let yi = s_y[i_safe];
                if tid > i && tid < k_s {
                    s_y[tid] -= l_values[l_off + i + tid * m_s] * yi;
                }
                sync_cube();
                i += 1;
            }
            if tid < k_s {
                y[y_base + tid] = s_y[tid];
            }
        }

        if m_off > 0 {
            let mut r = tid;
            while r < m_off {
                let mut sum = zero;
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
}

/// Fused small-supernode backward solve (`k_s <= 32`, `m_off <= 256`):
/// tiles `y[snode_rows[k_s..]]` in 32-element SMEM chunks, subtracts `U_12 * y_off`
/// (or `L_21^T * y_off`), and solves `U_11` (or `L_11^T` + `P_s^T`) in a single 32-thread CTA
/// per `(snode, rhs)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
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
    #[comptime] use_plane: bool,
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
    let zero = F::new(0.0_f32);

    let mut s_y = Shared::<[F]>::new_slice(comptime!(if use_plane {
        1usize
    } else {
        LU_SMALL_SNODE_COLS
    }));
    let mut s_yoff = Shared::<[F]>::new_slice(comptime!(if use_plane {
        1usize
    } else {
        LU_SMALL_SNODE_COLS
    }));

    let mut my_y = if tid < k_s { y[y_base + tid] } else { zero };

    if comptime!(use_plane) {
        if comptime!(!is_trans) {
            if k_s == 1usize {
                let mut acc = zero;
                let mut gr = tid;
                while gr < m_off {
                    let g_row = snode_rows[row_off + 1usize + gr] as usize;
                    acc += u_values[u_off + gr] * y[y_col + g_row];
                    gr += LU_SMALL_SNODE_COLS;
                }
                let dot = plane_sum(acc);
                if tid == 0 {
                    y[y_base] = (my_y - dot) / l_values[l_off];
                }
            } else {
                if k_s <= 8usize {
                    let row = tid & 7usize;
                    let grp = tid >> 3usize;
                    let mut acc = zero;
                    let mut r0 = 0usize;
                    while r0 < m_off {
                        let gr = r0 + tid;
                        let x_val = if gr < m_off {
                            let g_row = snode_rows[row_off + k_s + gr] as usize;
                            y[y_col + g_row]
                        } else {
                            zero
                        };
                        let mut chunk = m_off - r0;
                        if chunk > LU_SMALL_SNODE_COLS {
                            chunk = LU_SMALL_SNODE_COLS;
                        }
                        let mut rb = 0usize;
                        while rb < chunk {
                            let rr = rb + grp;
                            let src = if rr < chunk { rr } else { 0usize };
                            let xv = plane_shuffle(x_val, src as u32);
                            if rr < chunk && row < k_s {
                                acc += u_values[u_off + row + (r0 + rr) * k_s] * xv;
                            }
                            rb += 4usize;
                        }
                        r0 += LU_SMALL_SNODE_COLS;
                    }
                    acc += plane_shuffle(acc, (tid ^ 16usize) as u32);
                    acc += plane_shuffle(acc, (tid ^ 8usize) as u32);
                    if tid < k_s {
                        my_y -= acc;
                    }
                } else if k_s <= 16usize {
                    let row = tid & 15usize;
                    let grp = tid >> 4usize;
                    let mut acc = zero;
                    let mut r0 = 0usize;
                    while r0 < m_off {
                        let gr = r0 + tid;
                        let x_val = if gr < m_off {
                            let g_row = snode_rows[row_off + k_s + gr] as usize;
                            y[y_col + g_row]
                        } else {
                            zero
                        };
                        let mut chunk = m_off - r0;
                        if chunk > LU_SMALL_SNODE_COLS {
                            chunk = LU_SMALL_SNODE_COLS;
                        }
                        let mut rb = 0usize;
                        while rb < chunk {
                            let rr = rb + grp;
                            let src = if rr < chunk { rr } else { 0usize };
                            let xv = plane_shuffle(x_val, src as u32);
                            if rr < chunk && row < k_s {
                                acc += u_values[u_off + row + (r0 + rr) * k_s] * xv;
                            }
                            rb += 2usize;
                        }
                        r0 += LU_SMALL_SNODE_COLS;
                    }
                    acc += plane_shuffle(acc, (tid ^ 16usize) as u32);
                    if tid < k_s {
                        my_y -= acc;
                    }
                } else {
                    let mut r0 = 0usize;
                    while r0 < m_off {
                        let gr = r0 + tid;
                        let x_val = if gr < m_off {
                            let g_row = snode_rows[row_off + k_s + gr] as usize;
                            y[y_col + g_row]
                        } else {
                            zero
                        };
                        let mut chunk = m_off - r0;
                        if chunk > LU_SMALL_SNODE_COLS {
                            chunk = LU_SMALL_SNODE_COLS;
                        }
                        let mut rr = 0usize;
                        while rr + 4usize <= chunk {
                            let xv0 = plane_shuffle(x_val, rr as u32);
                            let xv1 = plane_shuffle(x_val, (rr + 1usize) as u32);
                            let xv2 = plane_shuffle(x_val, (rr + 2usize) as u32);
                            let xv3 = plane_shuffle(x_val, (rr + 3usize) as u32);
                            if tid < k_s {
                                let base = u_off + tid + (r0 + rr) * k_s;
                                my_y -= u_values[base] * xv0
                                    + u_values[base + k_s] * xv1
                                    + u_values[base + 2usize * k_s] * xv2
                                    + u_values[base + 3usize * k_s] * xv3;
                            }
                            rr += 4usize;
                        }
                        while rr < chunk {
                            let xv = plane_shuffle(x_val, rr as u32);
                            if tid < k_s {
                                my_y -= u_values[u_off + tid + (r0 + rr) * k_s] * xv;
                            }
                            rr += 1;
                        }
                        r0 += LU_SMALL_SNODE_COLS;
                    }
                }

                let one = F::new(1.0_f32);
                let inv_d = if tid < k_s {
                    one / l_values[l_off + tid + tid * m_s]
                } else {
                    zero
                };
                let mut step = 0usize;
                while step < k_s {
                    let col = k_s - 1 - step;
                    if tid == col {
                        my_y *= inv_d;
                    }
                    let yc = plane_shuffle(my_y, col as u32);
                    if tid < col {
                        my_y -= l_values[l_off + tid + col * m_s] * yc;
                    }
                    step += 1;
                }
                if tid < k_s {
                    y[y_base + tid] = my_y;
                }
            }
        } else {
            let mut r0 = 0usize;
            while r0 < m_off {
                let gr = r0 + tid;
                let x_val = if gr < m_off {
                    let g_row = snode_rows[row_off + k_s + gr] as usize;
                    y[y_col + g_row]
                } else {
                    zero
                };
                let mut chunk = m_off - r0;
                if chunk > LU_SMALL_SNODE_COLS {
                    chunk = LU_SMALL_SNODE_COLS;
                }
                let mut rr = 0usize;
                while rr + 4usize <= chunk {
                    let xv0 = plane_shuffle(x_val, rr as u32);
                    let xv1 = plane_shuffle(x_val, (rr + 1usize) as u32);
                    let xv2 = plane_shuffle(x_val, (rr + 2usize) as u32);
                    let xv3 = plane_shuffle(x_val, (rr + 3usize) as u32);
                    if tid < k_s {
                        let base = l_off + (k_s + r0 + rr) + tid * m_s;
                        my_y -= l_values[base] * xv0
                            + l_values[base + 1usize] * xv1
                            + l_values[base + 2usize] * xv2
                            + l_values[base + 3usize] * xv3;
                    }
                    rr += 4usize;
                }
                while rr < chunk {
                    let xv = plane_shuffle(x_val, rr as u32);
                    if tid < k_s {
                        my_y -= l_values[l_off + (k_s + r0 + rr) + tid * m_s] * xv;
                    }
                    rr += 1;
                }
                r0 += LU_SMALL_SNODE_COLS;
            }

            if k_s > 1usize {
                let mut step = 0usize;
                while step < k_s {
                    let col = k_s - 1 - step;
                    let yc = plane_shuffle(my_y, col as u32);
                    if tid < col {
                        my_y -= l_values[l_off + col + tid * m_s] * yc;
                    }
                    step += 1;
                }
                let my_piv = if tid < k_s && c0 + tid < pivots.len() {
                    pivots[c0 + tid]
                } else {
                    tid as u32
                };
                let has_swap = plane_max(if my_piv != tid as u32 { 1u32 } else { 0u32 }) != 0u32;
                if has_swap {
                    let mut pstep = 0usize;
                    while pstep < k_s {
                        let k = k_s - 1 - pstep;
                        let p = plane_shuffle(my_piv, k as u32) as usize;
                        if p != k && p < k_s {
                            let yk = plane_shuffle(my_y, k as u32);
                            let yp = plane_shuffle(my_y, p as u32);
                            if tid == k {
                                my_y = yp;
                            } else if tid == p {
                                my_y = yk;
                            }
                        }
                        pstep += 1;
                    }
                }
            }
            if tid < k_s {
                y[y_base + tid] = my_y;
            }
        }
    } else {
        // Tiled 32-element SMEM gather + off-diagonal subtract (supports arbitrary m_off).
        let mut r0 = 0usize;
        while r0 < m_off {
            let gr = r0 + tid;
            if gr < m_off {
                let g_row = snode_rows[row_off + k_s + gr] as usize;
                s_yoff[tid] = y[y_col + g_row];
            }
            sync_cube();
            let mut chunk = m_off - r0;
            if chunk > LU_SMALL_SNODE_COLS {
                chunk = LU_SMALL_SNODE_COLS;
            }
            if tid < k_s {
                let mut sum = zero;
                let mut rr = 0usize;
                while rr < chunk {
                    let r = r0 + rr;
                    let a_ir = if comptime!(!is_trans) {
                        u_values[u_off + tid + r * k_s]
                    } else {
                        l_values[l_off + (k_s + r) + tid * m_s]
                    };
                    sum += a_ir * s_yoff[rr];
                    rr += 1;
                }
                my_y -= sum;
            }
            sync_cube();
            r0 += LU_SMALL_SNODE_COLS;
        }
        if tid < k_s {
            s_y[tid] = my_y;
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
}

/// Fused bottom-subtree forward solve (levels `0..K` in 1 launch per `(subtree, rhs)`):
/// sweeps each subtree in DFS post-order, applying CTA-private internal updates directly to
/// `y[y_col + g_row]` (zero gather) and emitting only boundary rows (`r >= internal_count`) into
/// `fwd_work` for a single CSR gather pass. Strictly 8 storage buffers (`<= 8` WebGPU limit).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_lu_subtree_fwd_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    pivots: &[u32],
    snode_rows: &[u32],
    y: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    solve_tables: &[u32], // [ranges (2*num_subtrees) | nodes (3*num_nodes): s, internal_count, bnd_off]
    num_subtrees: u32,
    nodes_base_u32: u32,
    n_u32: u32,
    max_fwd_len_u32: u32,
    #[comptime] is_trans: bool,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_subtrees as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let zero = F::new(0.0_f32);
    let nodes_base = nodes_base_u32 as usize;
    let y_col = rhs * (n_u32 as usize);
    let w_col = rhs * (max_fwd_len_u32 as usize);

    let mut s_y = Shared::<[F]>::new_slice(comptime!(if use_plane {
        1usize
    } else {
        LU_SMALL_SNODE_COLS
    }));

    let node_start = solve_tables[bidx * 2] as usize;
    let node_end = solve_tables[bidx * 2 + 1] as usize;

    let mut node_idx = node_start;
    while node_idx < node_end {
        let nb_raw = nodes_base + node_idx * 3;
        let nb = if nb_raw + 2 < solve_tables.len() {
            nb_raw
        } else {
            0usize
        };
        let s = solve_tables[nb] as usize;
        let internal_count = solve_tables[nb + 1] as usize;
        let bnd_off = solve_tables[nb + 2] as usize;

        let sbase = if s * 8 + 7 < snode_meta.len() {
            s * 8
        } else {
            0usize
        };
        let c0 = snode_meta[sbase] as usize;
        let k_s = snode_meta[sbase + 1] as usize;
        let m_s = snode_meta[sbase + 2] as usize;
        let l_off = snode_meta[sbase + 3] as usize;
        let u_off = snode_meta[sbase + 4] as usize;
        let row_off = snode_meta[sbase + 6] as usize;
        let m_off = m_s - k_s;
        let y_base = y_col + c0;

        if comptime!(use_plane) {
            let mut my_y = if tid < k_s { y[y_base + tid] } else { zero };
            if comptime!(!is_trans) {
                if k_s == 1usize {
                    let y0 = plane_shuffle(my_y, 0u32);
                    let mut r = tid;
                    while r < m_off {
                        let sum = l_values[l_off + 1usize + r] * y0;
                        if r < internal_count {
                            let g_row = snode_rows[row_off + 1usize + r] as usize;
                            y[y_col + g_row] -= sum;
                        } else {
                            fwd_work[w_col + bnd_off + (r - internal_count)] = sum;
                        }
                        r += LU_SMALL_SNODE_COLS;
                    }
                } else {
                    let my_piv = if tid < k_s && c0 + tid < pivots.len() {
                        pivots[c0 + tid]
                    } else {
                        tid as u32
                    };
                    let has_swap =
                        plane_max(if my_piv != tid as u32 { 1u32 } else { 0u32 }) != 0u32;
                    if has_swap {
                        let mut k = 0usize;
                        while k < k_s {
                            let p = plane_shuffle(my_piv, k as u32) as usize;
                            if p != k && p < k_s {
                                let yk = plane_shuffle(my_y, k as u32);
                                let yp = plane_shuffle(my_y, p as u32);
                                if tid == k {
                                    my_y = yp;
                                } else if tid == p {
                                    my_y = yk;
                                }
                            }
                            k += 1;
                        }
                    }
                    let mut j = 0usize;
                    while j < k_s {
                        let yj = plane_shuffle(my_y, j as u32);
                        if tid > j && tid < k_s {
                            my_y -= l_values[l_off + tid + j * m_s] * yj;
                        }
                        j += 1;
                    }
                    if tid < k_s {
                        y[y_base + tid] = my_y;
                    }

                    let mut r0 = 0usize;
                    while r0 < m_off {
                        let r = r0 + tid;
                        let mut sum = zero;
                        let mut j = 0usize;
                        while j + 4usize <= k_s {
                            let yj0 = plane_shuffle(my_y, j as u32);
                            let yj1 = plane_shuffle(my_y, (j + 1usize) as u32);
                            let yj2 = plane_shuffle(my_y, (j + 2usize) as u32);
                            let yj3 = plane_shuffle(my_y, (j + 3usize) as u32);
                            if r < m_off {
                                let base = l_off + (k_s + r) + j * m_s;
                                sum += l_values[base] * yj0
                                    + l_values[base + m_s] * yj1
                                    + l_values[base + 2usize * m_s] * yj2
                                    + l_values[base + 3usize * m_s] * yj3;
                            }
                            j += 4usize;
                        }
                        while j < k_s {
                            let yj = plane_shuffle(my_y, j as u32);
                            if r < m_off {
                                sum += l_values[l_off + (k_s + r) + j * m_s] * yj;
                            }
                            j += 1;
                        }
                        if r < m_off {
                            if r < internal_count {
                                let g_row = snode_rows[row_off + k_s + r] as usize;
                                y[y_col + g_row] -= sum;
                            } else {
                                fwd_work[w_col + bnd_off + (r - internal_count)] = sum;
                            }
                        }
                        r0 += LU_SMALL_SNODE_COLS;
                    }
                }
            } else {
                let one = F::new(1.0_f32);
                let inv_d = if tid < k_s {
                    one / l_values[l_off + tid + tid * m_s]
                } else {
                    zero
                };
                let mut i = 0usize;
                while i < k_s {
                    if tid == i {
                        my_y *= inv_d;
                    }
                    let yi = plane_shuffle(my_y, i as u32);
                    if tid > i && tid < k_s {
                        my_y -= l_values[l_off + i + tid * m_s] * yi;
                    }
                    i += 1;
                }
                if tid < k_s {
                    y[y_base + tid] = my_y;
                }

                let mut r0 = 0usize;
                while r0 < m_off {
                    let r = r0 + tid;
                    let mut sum = zero;
                    let mut j = 0usize;
                    while j + 4usize <= k_s {
                        let yj0 = plane_shuffle(my_y, j as u32);
                        let yj1 = plane_shuffle(my_y, (j + 1usize) as u32);
                        let yj2 = plane_shuffle(my_y, (j + 2usize) as u32);
                        let yj3 = plane_shuffle(my_y, (j + 3usize) as u32);
                        if r < m_off {
                            let base = u_off + r * k_s + j;
                            sum += u_values[base] * yj0
                                + u_values[base + 1usize] * yj1
                                + u_values[base + 2usize] * yj2
                                + u_values[base + 3usize] * yj3;
                        }
                        j += 4usize;
                    }
                    while j < k_s {
                        let yj = plane_shuffle(my_y, j as u32);
                        if r < m_off {
                            sum += u_values[u_off + j + r * k_s] * yj;
                        }
                        j += 1;
                    }
                    if r < m_off {
                        if r < internal_count {
                            let g_row = snode_rows[row_off + k_s + r] as usize;
                            y[y_col + g_row] -= sum;
                        } else {
                            fwd_work[w_col + bnd_off + (r - internal_count)] = sum;
                        }
                    }
                    r0 += LU_SMALL_SNODE_COLS;
                }
            }
        } else {
            if comptime!(!is_trans) {
                if tid < k_s {
                    s_y[tid] = y[y_base + tid];
                }
                sync_cube();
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
                    let j_safe = if j < LU_SMALL_SNODE_COLS { j } else { 0usize };
                    let yj = s_y[j_safe];
                    if tid > j && tid < k_s {
                        s_y[tid] -= l_values[l_off + tid + j * m_s] * yj;
                    }
                    sync_cube();
                    j += 1;
                }
                if tid < k_s {
                    y[y_base + tid] = s_y[tid];
                }
            } else {
                if tid < k_s {
                    s_y[tid] = y[y_base + tid];
                }
                sync_cube();
                let mut i = 0usize;
                while i < k_s {
                    let i_safe = if i < LU_SMALL_SNODE_COLS { i } else { 0usize };
                    if tid == 0 {
                        let d_raw = l_off + i + i * m_s;
                        let d_idx = if d_raw < l_values.len() {
                            d_raw
                        } else {
                            0usize
                        };
                        s_y[i_safe] = s_y[i_safe] / l_values[d_idx];
                    }
                    sync_cube();
                    let yi = s_y[i_safe];
                    if tid > i && tid < k_s {
                        s_y[tid] -= l_values[l_off + i + tid * m_s] * yi;
                    }
                    sync_cube();
                    i += 1;
                }
                if tid < k_s {
                    y[y_base + tid] = s_y[tid];
                }
            }

            if m_off > 0usize {
                let mut r = tid;
                while r < m_off {
                    let mut sum = zero;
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
                    if r < internal_count {
                        let g_row = snode_rows[row_off + k_s + r] as usize;
                        y[y_col + g_row] -= sum;
                    } else {
                        fwd_work[w_col + bnd_off + (r - internal_count)] = sum;
                    }
                    r += LU_SMALL_SNODE_COLS;
                }
            }
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        node_idx += 1;
    }
}

/// Fused bottom-subtree backward solve (levels `0..K` in 1 launch per `(subtree, rhs)`):
/// sweeps each subtree in reverse post-order, reading CTA-private ancestor values directly from
/// `y` with zero gather kernel. Strictly 7 storage buffers (`<= 8` WebGPU limit).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_lu_subtree_bwd_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    pivots: &[u32],
    snode_rows: &[u32],
    y: &mut [F],
    snode_meta: &[u32],
    solve_tables: &[u32],
    num_subtrees: u32,
    nodes_base_u32: u32,
    n_u32: u32,
    #[comptime] is_trans: bool,
    #[comptime] use_plane: bool,
    #[comptime] need_storage_sync: bool,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_subtrees as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let zero = F::new(0.0_f32);
    let nodes_base = nodes_base_u32 as usize;
    let y_col = rhs * (n_u32 as usize);

    let mut s_y = Shared::<[F]>::new_slice(comptime!(if use_plane {
        1usize
    } else {
        LU_SMALL_SNODE_COLS
    }));
    let mut s_yoff = Shared::<[F]>::new_slice(comptime!(if use_plane {
        1usize
    } else {
        LU_SMALL_SNODE_COLS
    }));

    let node_start = solve_tables[bidx * 2] as usize;
    let node_end = solve_tables[bidx * 2 + 1] as usize;
    let count = node_end - node_start;

    let mut rev_step = 0usize;
    while rev_step < count {
        let node_idx = if rev_step < count {
            node_end - 1 - rev_step
        } else {
            node_start
        };
        let nb_raw = nodes_base + node_idx * 3;
        let nb = if nb_raw + 2 < solve_tables.len() {
            nb_raw
        } else {
            0usize
        };
        let s = solve_tables[nb] as usize;

        let sbase = if s * 8 + 7 < snode_meta.len() {
            s * 8
        } else {
            0usize
        };
        let c0 = snode_meta[sbase] as usize;
        let k_s = snode_meta[sbase + 1] as usize;
        let m_s = snode_meta[sbase + 2] as usize;
        let l_off = snode_meta[sbase + 3] as usize;
        let u_off = snode_meta[sbase + 4] as usize;
        let row_off = snode_meta[sbase + 6] as usize;
        let m_off = m_s - k_s;
        let y_base = y_col + c0;

        let mut my_y = if tid < k_s { y[y_base + tid] } else { zero };

        if comptime!(use_plane) {
            if comptime!(!is_trans) {
                if k_s == 1usize {
                    let mut acc = zero;
                    let mut gr = tid;
                    while gr < m_off {
                        let g_row = snode_rows[row_off + 1usize + gr] as usize;
                        acc += u_values[u_off + gr] * y[y_col + g_row];
                        gr += LU_SMALL_SNODE_COLS;
                    }
                    let dot = plane_sum(acc);
                    if tid == 0 {
                        y[y_base] = (my_y - dot) / l_values[l_off];
                    }
                } else {
                    if k_s <= 8usize {
                        let row = tid & 7usize;
                        let grp = tid >> 3usize;
                        let mut acc = zero;
                        let mut r0 = 0usize;
                        while r0 < m_off {
                            let gr = r0 + tid;
                            let x_val = if gr < m_off {
                                let g_row = snode_rows[row_off + k_s + gr] as usize;
                                y[y_col + g_row]
                            } else {
                                zero
                            };
                            let mut chunk = m_off - r0;
                            if chunk > LU_SMALL_SNODE_COLS {
                                chunk = LU_SMALL_SNODE_COLS;
                            }
                            let mut rb = 0usize;
                            while rb < chunk {
                                let rr = rb + grp;
                                let src = if rr < chunk { rr } else { 0usize };
                                let xv = plane_shuffle(x_val, src as u32);
                                if rr < chunk && row < k_s {
                                    acc += u_values[u_off + row + (r0 + rr) * k_s] * xv;
                                }
                                rb += 4usize;
                            }
                            r0 += LU_SMALL_SNODE_COLS;
                        }
                        acc += plane_shuffle(acc, (tid ^ 16usize) as u32);
                        acc += plane_shuffle(acc, (tid ^ 8usize) as u32);
                        if tid < k_s {
                            my_y -= acc;
                        }
                    } else if k_s <= 16usize {
                        let row = tid & 15usize;
                        let grp = tid >> 4usize;
                        let mut acc = zero;
                        let mut r0 = 0usize;
                        while r0 < m_off {
                            let gr = r0 + tid;
                            let x_val = if gr < m_off {
                                let g_row = snode_rows[row_off + k_s + gr] as usize;
                                y[y_col + g_row]
                            } else {
                                zero
                            };
                            let mut chunk = m_off - r0;
                            if chunk > LU_SMALL_SNODE_COLS {
                                chunk = LU_SMALL_SNODE_COLS;
                            }
                            let mut rb = 0usize;
                            while rb < chunk {
                                let rr = rb + grp;
                                let src = if rr < chunk { rr } else { 0usize };
                                let xv = plane_shuffle(x_val, src as u32);
                                if rr < chunk && row < k_s {
                                    acc += u_values[u_off + row + (r0 + rr) * k_s] * xv;
                                }
                                rb += 2usize;
                            }
                            r0 += LU_SMALL_SNODE_COLS;
                        }
                        acc += plane_shuffle(acc, (tid ^ 16usize) as u32);
                        if tid < k_s {
                            my_y -= acc;
                        }
                    } else {
                        let mut r0 = 0usize;
                        while r0 < m_off {
                            let gr = r0 + tid;
                            let x_val = if gr < m_off {
                                let g_row = snode_rows[row_off + k_s + gr] as usize;
                                y[y_col + g_row]
                            } else {
                                zero
                            };
                            let mut chunk = m_off - r0;
                            if chunk > LU_SMALL_SNODE_COLS {
                                chunk = LU_SMALL_SNODE_COLS;
                            }
                            let mut rr = 0usize;
                            while rr + 4usize <= chunk {
                                let xv0 = plane_shuffle(x_val, rr as u32);
                                let xv1 = plane_shuffle(x_val, (rr + 1usize) as u32);
                                let xv2 = plane_shuffle(x_val, (rr + 2usize) as u32);
                                let xv3 = plane_shuffle(x_val, (rr + 3usize) as u32);
                                if tid < k_s {
                                    let base = u_off + tid + (r0 + rr) * k_s;
                                    my_y -= u_values[base] * xv0
                                        + u_values[base + k_s] * xv1
                                        + u_values[base + 2usize * k_s] * xv2
                                        + u_values[base + 3usize * k_s] * xv3;
                                }
                                rr += 4usize;
                            }
                            while rr < chunk {
                                let xv = plane_shuffle(x_val, rr as u32);
                                if tid < k_s {
                                    my_y -= u_values[u_off + tid + (r0 + rr) * k_s] * xv;
                                }
                                rr += 1;
                            }
                            r0 += LU_SMALL_SNODE_COLS;
                        }
                    }

                    let one = F::new(1.0_f32);
                    let inv_d = if tid < k_s {
                        one / l_values[l_off + tid + tid * m_s]
                    } else {
                        zero
                    };
                    let mut step = 0usize;
                    while step < k_s {
                        let col = k_s - 1 - step;
                        if tid == col {
                            my_y *= inv_d;
                        }
                        let yc = plane_shuffle(my_y, col as u32);
                        if tid < col {
                            my_y -= l_values[l_off + tid + col * m_s] * yc;
                        }
                        step += 1;
                    }
                    if tid < k_s {
                        y[y_base + tid] = my_y;
                    }
                }
            } else {
                let mut r0 = 0usize;
                while r0 < m_off {
                    let gr = r0 + tid;
                    let x_val = if gr < m_off {
                        let g_row = snode_rows[row_off + k_s + gr] as usize;
                        y[y_col + g_row]
                    } else {
                        zero
                    };
                    let mut chunk = m_off - r0;
                    if chunk > LU_SMALL_SNODE_COLS {
                        chunk = LU_SMALL_SNODE_COLS;
                    }
                    let mut rr = 0usize;
                    while rr + 4usize <= chunk {
                        let xv0 = plane_shuffle(x_val, rr as u32);
                        let xv1 = plane_shuffle(x_val, (rr + 1usize) as u32);
                        let xv2 = plane_shuffle(x_val, (rr + 2usize) as u32);
                        let xv3 = plane_shuffle(x_val, (rr + 3usize) as u32);
                        if tid < k_s {
                            let base = l_off + (k_s + r0 + rr) + tid * m_s;
                            my_y -= l_values[base] * xv0
                                + l_values[base + 1usize] * xv1
                                + l_values[base + 2usize] * xv2
                                + l_values[base + 3usize] * xv3;
                        }
                        rr += 4usize;
                    }
                    while rr < chunk {
                        let xv = plane_shuffle(x_val, rr as u32);
                        if tid < k_s {
                            my_y -= l_values[l_off + (k_s + r0 + rr) + tid * m_s] * xv;
                        }
                        rr += 1;
                    }
                    r0 += LU_SMALL_SNODE_COLS;
                }

                if k_s > 1usize {
                    let mut step = 0usize;
                    while step < k_s {
                        let col = k_s - 1 - step;
                        let yc = plane_shuffle(my_y, col as u32);
                        if tid < col {
                            my_y -= l_values[l_off + col + tid * m_s] * yc;
                        }
                        step += 1;
                    }
                    let my_piv = if tid < k_s && c0 + tid < pivots.len() {
                        pivots[c0 + tid]
                    } else {
                        tid as u32
                    };
                    let has_swap =
                        plane_max(if my_piv != tid as u32 { 1u32 } else { 0u32 }) != 0u32;
                    if has_swap {
                        let mut pstep = 0usize;
                        while pstep < k_s {
                            let k = k_s - 1 - pstep;
                            let p = plane_shuffle(my_piv, k as u32) as usize;
                            if p != k && p < k_s {
                                let yk = plane_shuffle(my_y, k as u32);
                                let yp = plane_shuffle(my_y, p as u32);
                                if tid == k {
                                    my_y = yp;
                                } else if tid == p {
                                    my_y = yk;
                                }
                            }
                            pstep += 1;
                        }
                    }
                }
                if tid < k_s {
                    y[y_base + tid] = my_y;
                }
            }
        } else {
            let mut r0 = 0usize;
            while r0 < m_off {
                let gr = r0 + tid;
                if gr < m_off {
                    let g_row = snode_rows[row_off + k_s + gr] as usize;
                    s_yoff[tid] = y[y_col + g_row];
                }
                sync_cube();
                let mut chunk = m_off - r0;
                if chunk > LU_SMALL_SNODE_COLS {
                    chunk = LU_SMALL_SNODE_COLS;
                }
                if tid < k_s {
                    let mut sum = zero;
                    let mut rr = 0usize;
                    while rr < chunk {
                        let r = r0 + rr;
                        let a_ir = if comptime!(!is_trans) {
                            u_values[u_off + tid + r * k_s]
                        } else {
                            l_values[l_off + (k_s + r) + tid * m_s]
                        };
                        sum += a_ir * s_yoff[rr];
                        rr += 1;
                    }
                    my_y -= sum;
                }
                sync_cube();
                r0 += LU_SMALL_SNODE_COLS;
            }
            if tid < k_s {
                s_y[tid] = my_y;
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

        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        rev_step += 1;
    }
}

/// Batched 32x32 SMEM-blocked medium-supernode diagonal triangular solve (`k_s <= 512`, `nrhs <= 4`):
/// One 256-thread CTA per `(snode, rhs)` solves `P_s` + `L_11` / `U_11^T` (forward) or
/// `U_11` / `L_11^T` + `P_s^T` (backward) using 32x32 SMEM diagonal panels with warp
/// `plane_shuffle` / `plane_sum` (2 barriers per 32 columns, `<= 14.3 KB` SMEM in `f64`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn batched_lu_med_trsv_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    pivots: &[u32],
    y: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    aux_u32: &[u32], // fwd_offsets (or fwd_pull_tables) when is_fwd, snode_rows when !is_fwd
    snode_ids: &[u32],
    num_snodes: u32,
    n_u32: u32,
    max_fwd_len_u32: u32,
    pull_ptr_base_u32: u32,
    pull_src_base_u32: u32,
    #[comptime] is_fwd: bool,
    #[comptime] is_trans: bool,
    #[comptime] use_plane: bool,
    #[comptime] use_pull_gather: bool,
    #[comptime] sred_len: usize,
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
    let fwd_rhs_base = rhs * (max_fwd_len_u32 as usize);
    let pull_ptr_base = pull_ptr_base_u32 as usize;
    let pull_src_base = pull_src_base_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut s_y = Shared::<[F]>::new_slice(comptime!(LU_SOLVE_MED_MAX_COLS));
    let mut sa =
        Shared::<[F]>::new_slice(comptime!(LU_SOLVE_TRSV_PANEL * LU_SOLVE_TRSV_SMEM_STRIDE));
    let mut sred = Shared::<[F]>::new_slice(sred_len);
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(if (is_fwd && !is_trans)
        || (!is_fwd && is_trans)
    {
        LU_SOLVE_MED_MAX_COLS
    } else {
        1usize
    }));
    let mut s_flag = Shared::<[u32]>::new_slice(comptime!(if use_plane
        && ((is_fwd && !is_trans) || (!is_fwd && is_trans))
    {
        8usize
    } else {
        1usize
    }));

    let mut local_swap = 0u32;
    let mut load_i = tid;
    while load_i < k_s {
        let mut val = y[y_base + load_i];
        if comptime!(is_fwd && use_pull_gather) {
            let ps = aux_u32[pull_ptr_base + c0 + load_i] as usize;
            let pe = aux_u32[pull_ptr_base + c0 + load_i + 1] as usize;
            let mut pp = ps;
            while pp < pe {
                val -= fwd_work[fwd_rhs_base + (aux_u32[pull_src_base + pp] as usize)];
                pp += 1;
            }
        }
        s_y[load_i] = val;
        if comptime!((is_fwd && !is_trans) || (!is_fwd && is_trans)) {
            let p_raw = c0 + load_i;
            let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
            let p_u32 = pivots[p_idx];
            s_piv[load_i] = p_u32;
            if p_u32 as usize != load_i {
                local_swap = 1u32;
            }
        }
        load_i += 256usize;
    }
    if comptime!(use_plane && ((is_fwd && !is_trans) || (!is_fwd && is_trans))) {
        let wswap = plane_max(local_swap);
        if lane == 0usize {
            s_flag[warp] = wswap;
        }
    }
    if comptime!(!is_fwd) {
        if m_off > 0usize && m_off <= LU_SOLVE_MED_FUSE_MAX_MOFF && tid < m_off {
            let g_row = aux_u32[row_off + k_s + tid] as usize;
            sa[tid] = y[y_col + g_row];
        }
    }
    sync_cube();

    if comptime!(!is_fwd) {
        if m_off > 0usize && m_off <= LU_SOLVE_MED_FUSE_MAX_MOFF {
            if k_s <= 64usize {
                let grp = tid >> 6usize;
                let row_i = tid & 63usize;
                let chunk = (m_off + 3usize) >> 2usize;
                let r_start = grp * chunk;
                let r_end_raw = r_start + chunk;
                let r_end = if r_end_raw < m_off { r_end_raw } else { m_off };
                if row_i < k_s {
                    let mut a0 = zero;
                    let mut a1 = zero;
                    let mut a2 = zero;
                    let mut a3 = zero;
                    let mut r = r_start;
                    if comptime!(!is_trans) {
                        let base = u_off + row_i;
                        while r + 4usize <= r_end {
                            a0 += u_values[base + r * k_s] * sa[r];
                            a1 += u_values[base + (r + 1usize) * k_s] * sa[r + 1usize];
                            a2 += u_values[base + (r + 2usize) * k_s] * sa[r + 2usize];
                            a3 += u_values[base + (r + 3usize) * k_s] * sa[r + 3usize];
                            r += 4usize;
                        }
                        while r < r_end {
                            a0 += u_values[base + r * k_s] * sa[r];
                            r += 1;
                        }
                    } else {
                        let base = l_off + k_s + row_i * m_s;
                        while r + 4usize <= r_end {
                            a0 += l_values[base + r] * sa[r];
                            a1 += l_values[base + r + 1usize] * sa[r + 1usize];
                            a2 += l_values[base + r + 2usize] * sa[r + 2usize];
                            a3 += l_values[base + r + 3usize] * sa[r + 3usize];
                            r += 4usize;
                        }
                        while r < r_end {
                            a0 += l_values[base + r] * sa[r];
                            r += 1;
                        }
                    }
                    sa[256usize + grp * 64usize + row_i] = (a0 + a1) + (a2 + a3);
                }
                sync_cube();
                if tid < k_s {
                    s_y[tid] -= (sa[256usize + tid] + sa[320usize + tid])
                        + (sa[384usize + tid] + sa[448usize + tid]);
                }
                sync_cube();
            } else {
                let mut i = tid;
                while i < k_s {
                    let mut a0 = zero;
                    let mut a1 = zero;
                    let mut a2 = zero;
                    let mut a3 = zero;
                    let mut r = 0usize;
                    if comptime!(!is_trans) {
                        let base = u_off + i;
                        while r + 4usize <= m_off {
                            a0 += u_values[base + r * k_s] * sa[r];
                            a1 += u_values[base + (r + 1usize) * k_s] * sa[r + 1usize];
                            a2 += u_values[base + (r + 2usize) * k_s] * sa[r + 2usize];
                            a3 += u_values[base + (r + 3usize) * k_s] * sa[r + 3usize];
                            r += 4usize;
                        }
                        while r < m_off {
                            a0 += u_values[base + r * k_s] * sa[r];
                            r += 1;
                        }
                    } else {
                        let base = l_off + k_s + i * m_s;
                        while r + 4usize <= m_off {
                            a0 += l_values[base + r] * sa[r];
                            a1 += l_values[base + r + 1usize] * sa[r + 1usize];
                            a2 += l_values[base + r + 2usize] * sa[r + 2usize];
                            a3 += l_values[base + r + 3usize] * sa[r + 3usize];
                            r += 4usize;
                        }
                        while r < m_off {
                            a0 += l_values[base + r] * sa[r];
                            r += 1;
                        }
                    }
                    s_y[i] -= (a0 + a1) + (a2 + a3);
                    i += 256usize;
                }
                sync_cube();
            }
        }
    }

    if comptime!(is_fwd) {
        if comptime!(!is_trans) {
            // Forward NoTrans: apply P_s swaps (fast-skip when no pivots swapped), then solve unit-lower L_11 * x = P_s * y.
            let mut has_swap_u32 = 1u32;
            if comptime!(use_plane) {
                has_swap_u32 = s_flag[0]
                    | s_flag[1]
                    | s_flag[2]
                    | s_flag[3]
                    | s_flag[4]
                    | s_flag[5]
                    | s_flag[6]
                    | s_flag[7];
            }
            if has_swap_u32 != 0u32 {
                if tid == 0 {
                    let mut k = 0usize;
                    while k < k_s {
                        let p = s_piv[k] as usize;
                        if p != k && k < LU_SOLVE_MED_MAX_COLS && p < LU_SOLVE_MED_MAX_COLS {
                            let tmp = s_y[k];
                            s_y[k] = s_y[p];
                            s_y[p] = tmp;
                        }
                        k += 1;
                    }
                }
                sync_cube();
            }

            let mut p0 = 0usize;
            while p0 < k_s {
                let mut jb = k_s - p0;
                if jb > LU_SOLVE_TRSV_PANEL {
                    jb = LU_SOLVE_TRSV_PANEL;
                }

                // Load strictly lower triangle of jb x jb diagonal block into `sa`.
                if lane < jb {
                    let mut c = warp;
                    while c < lane {
                        sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                            l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                        c += 8usize;
                    }
                }
                sync_cube();

                if comptime!(use_plane) {
                    if warp == 0 {
                        let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                        let mut k = 0usize;
                        while k < jb {
                            let xk = plane_shuffle(xi, k as u32);
                            if lane > k && lane < jb {
                                xi -= sa[k * LU_SOLVE_TRSV_SMEM_STRIDE + lane] * xk;
                            }
                            k += 1;
                        }
                        if lane < jb {
                            s_y[p0 + lane] = xi;
                        }
                    }
                    sync_cube();
                } else {
                    let mut k = 0usize;
                    while k < jb {
                        let yk_idx = if p0 + k < LU_SOLVE_MED_MAX_COLS {
                            p0 + k
                        } else {
                            0usize
                        };
                        let xk = s_y[yk_idx];
                        if tid > k && tid < jb {
                            s_y[p0 + tid] -= sa[k * LU_SOLVE_TRSV_SMEM_STRIDE + tid] * xk;
                        }
                        sync_cube();
                        k += 1;
                    }
                }

                // Update trailing rows s_y[p0+jb..k_s] (next panel's post-load sync_cube syncs s_y).
                let mut r = p0 + jb + tid;
                while r < k_s {
                    let col_base = l_off + r + p0 * m_s;
                    if jb == LU_SOLVE_TRSV_PANEL {
                        let mut a0 = zero;
                        let mut a1 = zero;
                        let mut a2 = zero;
                        let mut a3 = zero;
                        #[unroll]
                        for j in 0..8usize {
                            let k = j * 4;
                            a0 += l_values[col_base + k * m_s] * s_y[p0 + k];
                            a1 += l_values[col_base + (k + 1) * m_s] * s_y[p0 + k + 1];
                            a2 += l_values[col_base + (k + 2) * m_s] * s_y[p0 + k + 2];
                            a3 += l_values[col_base + (k + 3) * m_s] * s_y[p0 + k + 3];
                        }
                        s_y[r] -= (a0 + a1) + (a2 + a3);
                    } else {
                        let mut acc = s_y[r];
                        let mut k = 0usize;
                        while k < jb {
                            acc -= l_values[col_base + k * m_s] * s_y[p0 + k];
                            k += 1;
                        }
                        s_y[r] = acc;
                    }
                    r += 256usize;
                }
                p0 += jb;
            }
        } else {
            // Forward Trans: solve non-unit lower U_11^T * x = y in 32-column panels.
            let mut p0 = 0usize;
            while p0 < k_s {
                let mut jb = k_s - p0;
                if jb > LU_SOLVE_TRSV_PANEL {
                    jb = LU_SOLVE_TRSV_PANEL;
                }

                // 1. Subtract already-solved s_y[0..p0] via coalesced columns U_11[0..p0, p0..p0+jb].
                if p0 > 0usize {
                    if comptime!(use_plane) {
                        if jb == LU_SOLVE_TRSV_PANEL {
                            let k0 = warp * 4;
                            let b0 = l_off + (p0 + k0) * m_s;
                            let b1 = b0 + m_s;
                            let b2 = b1 + m_s;
                            let b3 = b2 + m_s;
                            let mut acc0 = zero;
                            let mut acc1 = zero;
                            let mut acc2 = zero;
                            let mut acc3 = zero;
                            let mut r = lane;
                            while r < p0 {
                                let yr = s_y[r];
                                acc0 += l_values[b0 + r] * yr;
                                acc1 += l_values[b1 + r] * yr;
                                acc2 += l_values[b2 + r] * yr;
                                acc3 += l_values[b3 + r] * yr;
                                r += 32usize;
                            }
                            let d0 = plane_sum(acc0);
                            let d1 = plane_sum(acc1);
                            let d2 = plane_sum(acc2);
                            let d3 = plane_sum(acc3);
                            if lane == 0 {
                                s_y[p0 + k0] -= d0;
                                s_y[p0 + k0 + 1] -= d1;
                                s_y[p0 + k0 + 2] -= d2;
                                s_y[p0 + k0 + 3] -= d3;
                            }
                        } else {
                            let mut step = 0usize;
                            while step < 4usize {
                                let k = warp + step * 8;
                                let mut acc = zero;
                                if k < jb {
                                    let col_base = l_off + (p0 + k) * m_s;
                                    let mut r = lane;
                                    while r < p0 {
                                        acc += l_values[col_base + r] * s_y[r];
                                        r += 32usize;
                                    }
                                }
                                let d = plane_sum(acc);
                                if lane == 0 && k < jb {
                                    s_y[p0 + k] -= d;
                                }
                                step += 1;
                            }
                        }
                    } else {
                        let mut step = 0usize;
                        while step < 4usize {
                            let k = warp + step * 8;
                            let mut acc = zero;
                            if k < jb {
                                let col_base = l_off + (p0 + k) * m_s;
                                let mut r = lane;
                                while r < p0 {
                                    acc += l_values[col_base + r] * s_y[r];
                                    r += 32usize;
                                }
                            }
                            sred[tid] = acc;
                            sync_cube();
                            let wbase = warp * 32;
                            if lane < 16 {
                                sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 16];
                            }
                            sync_cube();
                            if lane < 8 {
                                sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 8];
                            }
                            sync_cube();
                            if lane < 4 {
                                sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 4];
                            }
                            sync_cube();
                            if lane < 2 {
                                sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 2];
                            }
                            sync_cube();
                            if lane == 0 && k < jb {
                                s_y[p0 + k] -= sred[wbase] + sred[wbase + 1];
                            }
                            sync_cube();
                            step += 1;
                        }
                    }
                }

                // 2. Load upper triangle U_11[p0..p0+jb, p0..p0+jb] into `sa[c*STRIDE + lane]`.
                if lane < jb {
                    let mut c = warp;
                    while c < jb {
                        if lane <= c {
                            sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                                l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                        }
                        c += 8usize;
                    }
                }
                sync_cube();

                // 3. Solve jb x jb diagonal block U_11^T * x = y (sa[lane*STRIDE + k] = U_11[k, lane]).
                if comptime!(use_plane) {
                    if warp == 0 {
                        let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                        let inv_d = if lane < jb {
                            one / sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + lane]
                        } else {
                            zero
                        };
                        let mut k = 0usize;
                        while k < jb {
                            if lane == k {
                                xi *= inv_d;
                            }
                            let xk = plane_shuffle(xi, k as u32);
                            if lane > k && lane < jb {
                                xi -= sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + k] * xk;
                            }
                            k += 1;
                        }
                        if lane < jb {
                            s_y[p0 + lane] = xi;
                        }
                    }
                    sync_cube();
                } else {
                    let mut k = 0usize;
                    while k < jb {
                        let k_safe = if k < LU_SOLVE_TRSV_PANEL { k } else { 0usize };
                        let yk_idx = if p0 + k_safe < LU_SOLVE_MED_MAX_COLS {
                            p0 + k_safe
                        } else {
                            0usize
                        };
                        if tid == k {
                            s_y[yk_idx] =
                                s_y[yk_idx] / sa[k_safe * LU_SOLVE_TRSV_SMEM_STRIDE + k_safe];
                        }
                        sync_cube();
                        let xk = s_y[yk_idx];
                        if tid > k && tid < jb {
                            s_y[p0 + tid] -= sa[tid * LU_SOLVE_TRSV_SMEM_STRIDE + k_safe] * xk;
                        }
                        sync_cube();
                        k += 1;
                    }
                }
                p0 += jb;
            }
        }
    } else if comptime!(!is_trans) {
        // Backward NoTrans: solve non-unit upper U_11 * x = y in 32-column panels bottom-to-top.
        let num_panels = (k_s + LU_SOLVE_TRSV_PANEL - 1) / LU_SOLVE_TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = if p_step < num_panels {
                num_panels - 1 - p_step
            } else {
                0usize
            };
            let p0 = p * LU_SOLVE_TRSV_PANEL;
            let mut jb = k_s - p0;
            if jb > LU_SOLVE_TRSV_PANEL {
                jb = LU_SOLVE_TRSV_PANEL;
            }

            // Load upper triangle U_11[p0..p0+jb, p0..p0+jb] into `sa`.
            if lane < jb {
                let mut c = warp;
                while c < jb {
                    if lane <= c {
                        sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                            l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                    }
                    c += 8usize;
                }
            }
            sync_cube();

            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                    let inv_d = if lane < jb {
                        one / sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + lane]
                    } else {
                        zero
                    };
                    let mut step = 0usize;
                    while step < jb {
                        let col = jb - 1 - step;
                        if lane == col {
                            xi *= inv_d;
                        }
                        let yc = plane_shuffle(xi, col as u32);
                        if lane < col {
                            xi -= sa[col * LU_SOLVE_TRSV_SMEM_STRIDE + lane] * yc;
                        }
                        step += 1;
                    }
                    if lane < jb {
                        s_y[p0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut step = 0usize;
                while step < jb {
                    let col_raw = jb - 1 - step;
                    let col = if step < jb && col_raw < LU_SOLVE_TRSV_PANEL {
                        col_raw
                    } else {
                        0usize
                    };
                    let yc_idx = if p0 + col < LU_SOLVE_MED_MAX_COLS {
                        p0 + col
                    } else {
                        0usize
                    };
                    if tid == col {
                        s_y[yc_idx] = s_y[yc_idx] / sa[col * LU_SOLVE_TRSV_SMEM_STRIDE + col];
                    }
                    sync_cube();
                    let yc = s_y[yc_idx];
                    if tid < col {
                        s_y[p0 + tid] -= sa[col * LU_SOLVE_TRSV_SMEM_STRIDE + tid] * yc;
                    }
                    sync_cube();
                    step += 1;
                }
            }

            // Update earlier rows s_y[0..p0] (next panel's post-load sync_cube syncs s_y).
            let mut r = tid;
            while r < p0 {
                let col_base = l_off + r + p0 * m_s;
                if jb == LU_SOLVE_TRSV_PANEL {
                    let mut a0 = zero;
                    let mut a1 = zero;
                    let mut a2 = zero;
                    let mut a3 = zero;
                    #[unroll]
                    for j in 0..8usize {
                        let k = j * 4;
                        a0 += l_values[col_base + k * m_s] * s_y[p0 + k];
                        a1 += l_values[col_base + (k + 1) * m_s] * s_y[p0 + k + 1];
                        a2 += l_values[col_base + (k + 2) * m_s] * s_y[p0 + k + 2];
                        a3 += l_values[col_base + (k + 3) * m_s] * s_y[p0 + k + 3];
                    }
                    s_y[r] -= (a0 + a1) + (a2 + a3);
                } else {
                    let mut acc = s_y[r];
                    let mut k = 0usize;
                    while k < jb {
                        acc -= l_values[col_base + k * m_s] * s_y[p0 + k];
                        k += 1;
                    }
                    s_y[r] = acc;
                }
                r += 256usize;
            }
            p_step += 1;
        }
    } else {
        // Backward Trans: solve unit-upper L_11^T * x = y in 32-column panels, then apply P_s^T.
        let num_panels = (k_s + LU_SOLVE_TRSV_PANEL - 1) / LU_SOLVE_TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = if p_step < num_panels {
                num_panels - 1 - p_step
            } else {
                0usize
            };
            let p0 = p * LU_SOLVE_TRSV_PANEL;
            let mut jb = k_s - p0;
            if jb > LU_SOLVE_TRSV_PANEL {
                jb = LU_SOLVE_TRSV_PANEL;
            }

            // 1. Subtract already-solved s_y[p0+jb..k_s] via coalesced columns L_11[tail..k_s, p0..p0+32].
            // Whenever tail_start < k_s, this panel is strictly above the bottom panel, so jb == 32.
            let tail_start = p0 + jb;
            if tail_start < k_s {
                if comptime!(use_plane) {
                    let k0 = warp * 4;
                    let b0 = l_off + (p0 + k0) * m_s;
                    let b1 = b0 + m_s;
                    let b2 = b1 + m_s;
                    let b3 = b2 + m_s;
                    let mut acc0 = zero;
                    let mut acc1 = zero;
                    let mut acc2 = zero;
                    let mut acc3 = zero;
                    let mut r = tail_start + lane;
                    while r < k_s {
                        let yr = s_y[r];
                        acc0 += l_values[b0 + r] * yr;
                        acc1 += l_values[b1 + r] * yr;
                        acc2 += l_values[b2 + r] * yr;
                        acc3 += l_values[b3 + r] * yr;
                        r += 32usize;
                    }
                    let d0 = plane_sum(acc0);
                    let d1 = plane_sum(acc1);
                    let d2 = plane_sum(acc2);
                    let d3 = plane_sum(acc3);
                    if lane == 0 {
                        s_y[p0 + k0] -= d0;
                        s_y[p0 + k0 + 1] -= d1;
                        s_y[p0 + k0 + 2] -= d2;
                        s_y[p0 + k0 + 3] -= d3;
                    }
                } else {
                    let mut step = 0usize;
                    while step < 4usize {
                        let k = warp + step * 8;
                        let mut acc = zero;
                        if k < jb {
                            let col_base = l_off + (p0 + k) * m_s;
                            let mut r = tail_start + lane;
                            while r < k_s {
                                acc += l_values[col_base + r] * s_y[r];
                                r += 32usize;
                            }
                        }
                        sred[tid] = acc;
                        sync_cube();
                        let wbase = warp * 32;
                        if lane < 16 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 16];
                        }
                        sync_cube();
                        if lane < 8 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 8];
                        }
                        sync_cube();
                        if lane < 4 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 4];
                        }
                        sync_cube();
                        if lane < 2 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 2];
                        }
                        sync_cube();
                        if lane == 0 && k < jb {
                            s_y[p0 + k] -= sred[wbase] + sred[wbase + 1];
                        }
                        sync_cube();
                        step += 1;
                    }
                }
            }

            // 2. Load strictly lower triangle L_11[p0..p0+jb, p0..p0+jb] into `sa[c*STRIDE + lane]`.
            if lane < jb {
                let mut c = warp;
                while c < lane {
                    sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                        l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                    c += 8usize;
                }
            }
            sync_cube();

            // 3. Solve jb x jb unit-upper L_11^T block (sa[lane*STRIDE + col] = L_11[col, lane]).
            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                    let mut step = 0usize;
                    while step < jb {
                        let col = jb - 1 - step;
                        let yc = plane_shuffle(xi, col as u32);
                        if lane < col {
                            xi -= sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + col] * yc;
                        }
                        step += 1;
                    }
                    if lane < jb {
                        s_y[p0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut step = 0usize;
                while step < jb {
                    let col_raw = jb - 1 - step;
                    let col = if step < jb && col_raw < LU_SOLVE_TRSV_PANEL {
                        col_raw
                    } else {
                        0usize
                    };
                    let yc_idx = if p0 + col < LU_SOLVE_MED_MAX_COLS {
                        p0 + col
                    } else {
                        0usize
                    };
                    let yc = s_y[yc_idx];
                    if tid < col {
                        s_y[p0 + tid] -= sa[tid * LU_SOLVE_TRSV_SMEM_STRIDE + col] * yc;
                    }
                    sync_cube();
                    step += 1;
                }
            }
            p_step += 1;
        }

        // Apply reverse row swaps P_s^T (fast-skip when no pivots swapped).
        let mut has_swap_u32 = 1u32;
        if comptime!(use_plane) {
            has_swap_u32 = s_flag[0]
                | s_flag[1]
                | s_flag[2]
                | s_flag[3]
                | s_flag[4]
                | s_flag[5]
                | s_flag[6]
                | s_flag[7];
        }
        if has_swap_u32 != 0u32 {
            if tid == 0 {
                let mut step = 0usize;
                while step < k_s {
                    let k_raw = k_s - 1 - step;
                    let k = if step < k_s && k_raw < LU_SOLVE_MED_MAX_COLS {
                        k_raw
                    } else {
                        0usize
                    };
                    let p = s_piv[k] as usize;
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
    }

    let mut store_i = tid;
    while store_i < k_s {
        y[y_base + store_i] = s_y[store_i];
        store_i += 256usize;
    }
    if comptime!(is_fwd) {
        if m_off > 0usize && m_off <= LU_SOLVE_MED_FUSE_MAX_MOFF {
            let fwd_off = aux_u32[s] as usize;
            let w_col = rhs * (max_fwd_len_u32 as usize);
            if tid < m_off {
                let mut s0 = zero;
                let mut s1 = zero;
                let mut s2 = zero;
                let mut s3 = zero;
                let mut j = 0usize;
                if comptime!(!is_trans) {
                    let base = l_off + k_s + tid;
                    while j + 4usize <= k_s {
                        s0 += l_values[base + j * m_s] * s_y[j];
                        s1 += l_values[base + (j + 1usize) * m_s] * s_y[j + 1usize];
                        s2 += l_values[base + (j + 2usize) * m_s] * s_y[j + 2usize];
                        s3 += l_values[base + (j + 3usize) * m_s] * s_y[j + 3usize];
                        j += 4usize;
                    }
                    while j < k_s {
                        s0 += l_values[base + j * m_s] * s_y[j];
                        j += 1;
                    }
                } else {
                    let base = u_off + tid * k_s;
                    while j + 4usize <= k_s {
                        s0 += u_values[base + j] * s_y[j];
                        s1 += u_values[base + j + 1usize] * s_y[j + 1usize];
                        s2 += u_values[base + j + 2usize] * s_y[j + 2usize];
                        s3 += u_values[base + j + 3usize] * s_y[j + 3usize];
                        j += 4usize;
                    }
                    while j < k_s {
                        s0 += u_values[base + j] * s_y[j];
                        j += 1;
                    }
                }
                fwd_work[w_col + fwd_off + tid] = (s0 + s1) + (s2 + s3);
            }
        }
    }
}

/// Fused root-level forward + backward solve (`m_off == 0`, `k_s <= 512`):
/// - `!is_trans`: pull-gather descendant `fwd_work`, apply `P_s`, solve `L_11^{-1}` and `U_11^{-1}`
///   in SMEM, and write `y` once.
/// - `is_trans`: pull-gather descendant `fwd_work`, solve `U_11^{-T}` and `L_11^{-T}` in SMEM,
///   apply `P_s^T`, and write `y` once.
///
/// Uses 7 storage buffers (`<= 8` WebGPU limit) and `<= 14.5 KB` SMEM in `f64`.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn batched_lu_root_fwd_bwd_kernel<F: Float>(
    l_values: &[F],
    pivots: &[u32],
    y: &mut [F],
    fwd_work: &[F],
    snode_meta: &[u32],
    fwd_pull_tables: &[u32], // [pull_fwd_offsets | pull_ptr (n+1) | pull_src]
    snode_ids: &[u32],
    num_snodes: u32,
    n_u32: u32,
    max_fwd_len_u32: u32,
    pull_ptr_base_u32: u32,
    pull_src_base_u32: u32,
    #[comptime] is_trans: bool,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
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
    let y_col = rhs * (n_u32 as usize);
    let y_base = c0 + y_col;
    let fwd_rhs_base = rhs * (max_fwd_len_u32 as usize);
    let pull_ptr_base = pull_ptr_base_u32 as usize;
    let pull_src_base = pull_src_base_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut s_y = Shared::<[F]>::new_slice(comptime!(LU_SOLVE_MED_MAX_COLS));
    let mut sa =
        Shared::<[F]>::new_slice(comptime!(LU_SOLVE_TRSV_PANEL * LU_SOLVE_TRSV_SMEM_STRIDE));
    let mut sred = Shared::<[F]>::new_slice(sred_len);
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(LU_SOLVE_MED_MAX_COLS));
    let mut s_flag = Shared::<[u32]>::new_slice(comptime!(if use_plane { 8usize } else { 1usize }));

    // 1. Pull-gather descendant fwd_work contributions into s_y + parallel pivot load.
    let mut local_swap = 0u32;
    let mut load_i = tid;
    while load_i < k_s {
        let mut val = y[y_base + load_i];
        let ps = fwd_pull_tables[pull_ptr_base + c0 + load_i] as usize;
        let pe = fwd_pull_tables[pull_ptr_base + c0 + load_i + 1] as usize;
        let mut pp = ps;
        while pp < pe {
            val -= fwd_work[fwd_rhs_base + (fwd_pull_tables[pull_src_base + pp] as usize)];
            pp += 1;
        }
        s_y[load_i] = val;
        let p_raw = c0 + load_i;
        let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
        let p_u32 = pivots[p_idx];
        s_piv[load_i] = p_u32;
        if p_u32 as usize != load_i {
            local_swap = 1u32;
        }
        load_i += 256usize;
    }
    if comptime!(use_plane) {
        let wswap = plane_max(local_swap);
        if lane == 0usize {
            s_flag[warp] = wswap;
        }
    }
    sync_cube();

    if comptime!(!is_trans) {
        // 2a. Apply P_s row swaps (fast-skip when no pivots swapped).
        let mut has_swap_u32 = 1u32;
        if comptime!(use_plane) {
            has_swap_u32 = s_flag[0]
                | s_flag[1]
                | s_flag[2]
                | s_flag[3]
                | s_flag[4]
                | s_flag[5]
                | s_flag[6]
                | s_flag[7];
        }
        if has_swap_u32 != 0u32 {
            if tid == 0 {
                let mut k = 0usize;
                while k < k_s {
                    let p = s_piv[k] as usize;
                    if p != k && k < LU_SOLVE_MED_MAX_COLS && p < LU_SOLVE_MED_MAX_COLS {
                        let tmp = s_y[k];
                        s_y[k] = s_y[p];
                        s_y[p] = tmp;
                    }
                    k += 1;
                }
            }
            sync_cube();
        }

        // 2b. Forward unit-lower L_11 * x = P_s * y.
        let mut p0 = 0usize;
        while p0 < k_s {
            let mut jb = k_s - p0;
            if jb > LU_SOLVE_TRSV_PANEL {
                jb = LU_SOLVE_TRSV_PANEL;
            }
            if lane < jb {
                let mut c = warp;
                while c < lane {
                    sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                        l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                    c += 8usize;
                }
            }
            sync_cube();

            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                    let mut k = 0usize;
                    while k < jb {
                        let xk = plane_shuffle(xi, k as u32);
                        if lane > k && lane < jb {
                            xi -= sa[k * LU_SOLVE_TRSV_SMEM_STRIDE + lane] * xk;
                        }
                        k += 1;
                    }
                    if lane < jb {
                        s_y[p0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut k = 0usize;
                while k < jb {
                    let yk_idx = if p0 + k < LU_SOLVE_MED_MAX_COLS {
                        p0 + k
                    } else {
                        0usize
                    };
                    let xk = s_y[yk_idx];
                    if tid > k && tid < jb {
                        s_y[p0 + tid] -= sa[k * LU_SOLVE_TRSV_SMEM_STRIDE + tid] * xk;
                    }
                    sync_cube();
                    k += 1;
                }
            }

            let mut r = p0 + jb + tid;
            while r < k_s {
                let col_base = l_off + r + p0 * m_s;
                if jb == LU_SOLVE_TRSV_PANEL {
                    let mut a0 = zero;
                    let mut a1 = zero;
                    let mut a2 = zero;
                    let mut a3 = zero;
                    #[unroll]
                    for j in 0..8usize {
                        let k = j * 4;
                        a0 += l_values[col_base + k * m_s] * s_y[p0 + k];
                        a1 += l_values[col_base + (k + 1) * m_s] * s_y[p0 + k + 1];
                        a2 += l_values[col_base + (k + 2) * m_s] * s_y[p0 + k + 2];
                        a3 += l_values[col_base + (k + 3) * m_s] * s_y[p0 + k + 3];
                    }
                    s_y[r] -= (a0 + a1) + (a2 + a3);
                } else {
                    let mut acc = s_y[r];
                    let mut k = 0usize;
                    while k < jb {
                        acc -= l_values[col_base + k * m_s] * s_y[p0 + k];
                        k += 1;
                    }
                    s_y[r] = acc;
                }
                r += 256usize;
            }
            p0 += jb;
        }

        // 2c. Backward non-unit upper U_11 * x = z.
        let num_panels = (k_s + LU_SOLVE_TRSV_PANEL - 1) / LU_SOLVE_TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = if p_step < num_panels {
                num_panels - 1 - p_step
            } else {
                0usize
            };
            let p0 = p * LU_SOLVE_TRSV_PANEL;
            let mut jb = k_s - p0;
            if jb > LU_SOLVE_TRSV_PANEL {
                jb = LU_SOLVE_TRSV_PANEL;
            }

            if lane < jb {
                let mut c = warp;
                while c < jb {
                    if lane <= c {
                        sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                            l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                    }
                    c += 8usize;
                }
            }
            sync_cube();

            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                    let inv_d = if lane < jb {
                        one / sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + lane]
                    } else {
                        zero
                    };
                    let mut step = 0usize;
                    while step < jb {
                        let col = jb - 1 - step;
                        if lane == col {
                            xi *= inv_d;
                        }
                        let yc = plane_shuffle(xi, col as u32);
                        if lane < col {
                            xi -= sa[col * LU_SOLVE_TRSV_SMEM_STRIDE + lane] * yc;
                        }
                        step += 1;
                    }
                    if lane < jb {
                        s_y[p0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut step = 0usize;
                while step < jb {
                    let col_raw = jb - 1 - step;
                    let col = if step < jb && col_raw < LU_SOLVE_TRSV_PANEL {
                        col_raw
                    } else {
                        0usize
                    };
                    let yc_idx = if p0 + col < LU_SOLVE_MED_MAX_COLS {
                        p0 + col
                    } else {
                        0usize
                    };
                    if tid == col {
                        s_y[yc_idx] = s_y[yc_idx] / sa[col * LU_SOLVE_TRSV_SMEM_STRIDE + col];
                    }
                    sync_cube();
                    let yc = s_y[yc_idx];
                    if tid < col {
                        s_y[p0 + tid] -= sa[col * LU_SOLVE_TRSV_SMEM_STRIDE + tid] * yc;
                    }
                    sync_cube();
                    step += 1;
                }
            }

            let mut r = tid;
            while r < p0 {
                let col_base = l_off + r + p0 * m_s;
                if jb == LU_SOLVE_TRSV_PANEL {
                    let mut a0 = zero;
                    let mut a1 = zero;
                    let mut a2 = zero;
                    let mut a3 = zero;
                    #[unroll]
                    for j in 0..8usize {
                        let k = j * 4;
                        a0 += l_values[col_base + k * m_s] * s_y[p0 + k];
                        a1 += l_values[col_base + (k + 1) * m_s] * s_y[p0 + k + 1];
                        a2 += l_values[col_base + (k + 2) * m_s] * s_y[p0 + k + 2];
                        a3 += l_values[col_base + (k + 3) * m_s] * s_y[p0 + k + 3];
                    }
                    s_y[r] -= (a0 + a1) + (a2 + a3);
                } else {
                    let mut acc = s_y[r];
                    let mut k = 0usize;
                    while k < jb {
                        acc -= l_values[col_base + k * m_s] * s_y[p0 + k];
                        k += 1;
                    }
                    s_y[r] = acc;
                }
                r += 256usize;
            }
            p_step += 1;
        }
    } else {
        // 3a. Forward Trans: non-unit lower U_11^T * z = y.
        let mut p0 = 0usize;
        while p0 < k_s {
            let mut jb = k_s - p0;
            if jb > LU_SOLVE_TRSV_PANEL {
                jb = LU_SOLVE_TRSV_PANEL;
            }

            if p0 > 0usize {
                if comptime!(use_plane) {
                    if jb == LU_SOLVE_TRSV_PANEL {
                        let k0 = warp * 4;
                        let b0 = l_off + (p0 + k0) * m_s;
                        let b1 = b0 + m_s;
                        let b2 = b1 + m_s;
                        let b3 = b2 + m_s;
                        let mut acc0 = zero;
                        let mut acc1 = zero;
                        let mut acc2 = zero;
                        let mut acc3 = zero;
                        let mut r = lane;
                        while r < p0 {
                            let yr = s_y[r];
                            acc0 += l_values[b0 + r] * yr;
                            acc1 += l_values[b1 + r] * yr;
                            acc2 += l_values[b2 + r] * yr;
                            acc3 += l_values[b3 + r] * yr;
                            r += 32usize;
                        }
                        let d0 = plane_sum(acc0);
                        let d1 = plane_sum(acc1);
                        let d2 = plane_sum(acc2);
                        let d3 = plane_sum(acc3);
                        if lane == 0 {
                            s_y[p0 + k0] -= d0;
                            s_y[p0 + k0 + 1] -= d1;
                            s_y[p0 + k0 + 2] -= d2;
                            s_y[p0 + k0 + 3] -= d3;
                        }
                    } else {
                        let mut step = 0usize;
                        while step < 4usize {
                            let k = warp + step * 8;
                            let mut acc = zero;
                            if k < jb {
                                let col_base = l_off + (p0 + k) * m_s;
                                let mut r = lane;
                                while r < p0 {
                                    acc += l_values[col_base + r] * s_y[r];
                                    r += 32usize;
                                }
                            }
                            let d = plane_sum(acc);
                            if lane == 0 && k < jb {
                                s_y[p0 + k] -= d;
                            }
                            step += 1;
                        }
                    }
                } else {
                    let mut step = 0usize;
                    while step < 4usize {
                        let k = warp + step * 8;
                        let mut acc = zero;
                        if k < jb {
                            let col_base = l_off + (p0 + k) * m_s;
                            let mut r = lane;
                            while r < p0 {
                                acc += l_values[col_base + r] * s_y[r];
                                r += 32usize;
                            }
                        }
                        sred[tid] = acc;
                        sync_cube();
                        let wbase = warp * 32;
                        if lane < 16 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 16];
                        }
                        sync_cube();
                        if lane < 8 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 8];
                        }
                        sync_cube();
                        if lane < 4 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 4];
                        }
                        sync_cube();
                        if lane < 2 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 2];
                        }
                        sync_cube();
                        if lane == 0 && k < jb {
                            s_y[p0 + k] -= sred[wbase] + sred[wbase + 1];
                        }
                        sync_cube();
                        step += 1;
                    }
                }
            }

            if lane < jb {
                let mut c = warp;
                while c < jb {
                    if lane <= c {
                        sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                            l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                    }
                    c += 8usize;
                }
            }
            sync_cube();

            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                    let inv_d = if lane < jb {
                        one / sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + lane]
                    } else {
                        zero
                    };
                    let mut k = 0usize;
                    while k < jb {
                        if lane == k {
                            xi *= inv_d;
                        }
                        let xk = plane_shuffle(xi, k as u32);
                        if lane > k && lane < jb {
                            xi -= sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + k] * xk;
                        }
                        k += 1;
                    }
                    if lane < jb {
                        s_y[p0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut k = 0usize;
                while k < jb {
                    let k_safe = if k < LU_SOLVE_TRSV_PANEL { k } else { 0usize };
                    let yk_idx = if p0 + k_safe < LU_SOLVE_MED_MAX_COLS {
                        p0 + k_safe
                    } else {
                        0usize
                    };
                    if tid == k {
                        s_y[yk_idx] = s_y[yk_idx] / sa[k_safe * LU_SOLVE_TRSV_SMEM_STRIDE + k_safe];
                    }
                    sync_cube();
                    let xk = s_y[yk_idx];
                    if tid > k && tid < jb {
                        s_y[p0 + tid] -= sa[tid * LU_SOLVE_TRSV_SMEM_STRIDE + k_safe] * xk;
                    }
                    sync_cube();
                    k += 1;
                }
            }
            p0 += jb;
        }

        // 3b. Backward Trans: unit-upper L_11^T * v = z, then P_s^T.
        let num_panels = (k_s + LU_SOLVE_TRSV_PANEL - 1) / LU_SOLVE_TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = if p_step < num_panels {
                num_panels - 1 - p_step
            } else {
                0usize
            };
            let p0 = p * LU_SOLVE_TRSV_PANEL;
            let mut jb = k_s - p0;
            if jb > LU_SOLVE_TRSV_PANEL {
                jb = LU_SOLVE_TRSV_PANEL;
            }

            let tail_start = p0 + jb;
            if tail_start < k_s {
                if comptime!(use_plane) {
                    let k0 = warp * 4;
                    let b0 = l_off + (p0 + k0) * m_s;
                    let b1 = b0 + m_s;
                    let b2 = b1 + m_s;
                    let b3 = b2 + m_s;
                    let mut acc0 = zero;
                    let mut acc1 = zero;
                    let mut acc2 = zero;
                    let mut acc3 = zero;
                    let mut r = tail_start + lane;
                    while r < k_s {
                        let yr = s_y[r];
                        acc0 += l_values[b0 + r] * yr;
                        acc1 += l_values[b1 + r] * yr;
                        acc2 += l_values[b2 + r] * yr;
                        acc3 += l_values[b3 + r] * yr;
                        r += 32usize;
                    }
                    let d0 = plane_sum(acc0);
                    let d1 = plane_sum(acc1);
                    let d2 = plane_sum(acc2);
                    let d3 = plane_sum(acc3);
                    if lane == 0 {
                        s_y[p0 + k0] -= d0;
                        s_y[p0 + k0 + 1] -= d1;
                        s_y[p0 + k0 + 2] -= d2;
                        s_y[p0 + k0 + 3] -= d3;
                    }
                } else {
                    let mut step = 0usize;
                    while step < 4usize {
                        let k = warp + step * 8;
                        let mut acc = zero;
                        if k < jb {
                            let col_base = l_off + (p0 + k) * m_s;
                            let mut r = tail_start + lane;
                            while r < k_s {
                                acc += l_values[col_base + r] * s_y[r];
                                r += 32usize;
                            }
                        }
                        sred[tid] = acc;
                        sync_cube();
                        let wbase = warp * 32;
                        if lane < 16 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 16];
                        }
                        sync_cube();
                        if lane < 8 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 8];
                        }
                        sync_cube();
                        if lane < 4 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 4];
                        }
                        sync_cube();
                        if lane < 2 {
                            sred[wbase + lane] = sred[wbase + lane] + sred[wbase + lane + 2];
                        }
                        sync_cube();
                        if lane == 0 && k < jb {
                            s_y[p0 + k] -= sred[wbase] + sred[wbase + 1];
                        }
                        sync_cube();
                        step += 1;
                    }
                }
            }

            if lane < jb {
                let mut c = warp;
                while c < lane {
                    sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                        l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                    c += 8usize;
                }
            }
            sync_cube();

            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                    let mut step = 0usize;
                    while step < jb {
                        let col = jb - 1 - step;
                        let yc = plane_shuffle(xi, col as u32);
                        if lane < col {
                            xi -= sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + col] * yc;
                        }
                        step += 1;
                    }
                    if lane < jb {
                        s_y[p0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut step = 0usize;
                while step < jb {
                    let col_raw = jb - 1 - step;
                    let col = if step < jb && col_raw < LU_SOLVE_TRSV_PANEL {
                        col_raw
                    } else {
                        0usize
                    };
                    let yc_idx = if p0 + col < LU_SOLVE_MED_MAX_COLS {
                        p0 + col
                    } else {
                        0usize
                    };
                    let yc = s_y[yc_idx];
                    if tid < col {
                        s_y[p0 + tid] -= sa[tid * LU_SOLVE_TRSV_SMEM_STRIDE + col] * yc;
                    }
                    sync_cube();
                    step += 1;
                }
            }
            p_step += 1;
        }

        // Apply reverse row swaps P_s^T (fast-skip when no pivots swapped).
        let mut has_swap_u32 = 1u32;
        if comptime!(use_plane) {
            has_swap_u32 = s_flag[0]
                | s_flag[1]
                | s_flag[2]
                | s_flag[3]
                | s_flag[4]
                | s_flag[5]
                | s_flag[6]
                | s_flag[7];
        }
        if has_swap_u32 != 0u32 {
            if tid == 0 {
                let mut step = 0usize;
                while step < k_s {
                    let k_raw = k_s - 1 - step;
                    let k = if step < k_s && k_raw < LU_SOLVE_MED_MAX_COLS {
                        k_raw
                    } else {
                        0usize
                    };
                    let p = s_piv[k] as usize;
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
    }

    let mut store_i = tid;
    while store_i < k_s {
        y[y_base + store_i] = s_y[store_i];
        store_i += 256usize;
    }
}

/// Fused multi-level apex solve (`apex_start .. num_levels`) executing the entire upper forward
/// sweep, root forward+backward solve, and upper backward sweep inside a single 256-thread
/// (8-warp) CTA launch per RHS (`CUBE_POS_Z`).
///
/// Small supernodes (`k_s <= 32`) are processed 8-at-a-time across the 8 warps using register +
/// `plane_shuffle` triangular solves, pivot swaps, and off-diagonal GEMVs/gathers (zero SMEM,
/// zero intra-level barriers); medium and root supernodes (`k_s <= 512`, `m_off <= 256`) run
/// cooperatively across all 256 threads in `s_y`/`sa`.
///
/// Supports both `NoTrans` (`!is_trans`) and `Trans` (`is_trans`) and multi-RHS (`nrhs >= 1`).
/// Uses 8 storage buffers (`<= 8` WebGPU limit) and `12.5 KB` SMEM in `f64` (`6.3 KB` in `f32`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn batched_lu_apex_fwd_bwd_kernel<F: Float>(
    l_values: &[F],
    u_values: &[F],
    pivots: &[u32],
    y: &mut [F],
    fwd_work: &mut [F],
    snode_meta: &[u32],
    snode_rows: &[u32],
    apex_tables: &[u32], // [level_meta (3*L) | node_meta (3*N: s, fwd_off, ptr_off) | pull_ptrs | pull_srcs]
    num_apex_levels_u32: u32,
    node_meta_base_u32: u32,
    pull_ptr_base_u32: u32,
    pull_src_base_u32: u32,
    n_u32: u32,
    max_fwd_len_u32: u32,
    #[comptime] is_trans: bool,
    #[comptime] need_storage_sync: bool,
) {
    let rhs = CUBE_POS_Z as usize;
    let num_levels = num_apex_levels_u32 as usize;
    let node_meta_base = node_meta_base_u32 as usize;
    let pull_ptr_base = pull_ptr_base_u32 as usize;
    let pull_src_base = pull_src_base_u32 as usize;
    let y_col = rhs * (n_u32 as usize);
    let fwd_rhs_base = rhs * (max_fwd_len_u32 as usize);

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut s_y = Shared::<[F]>::new_slice(comptime!(LU_SOLVE_MED_MAX_COLS));
    let mut sa =
        Shared::<[F]>::new_slice(comptime!(LU_SOLVE_TRSV_PANEL * LU_SOLVE_TRSV_SMEM_STRIDE));
    let mut s_piv = Shared::<[u32]>::new_slice(comptime!(LU_SOLVE_MED_MAX_COLS));
    let mut s_has_swap = Shared::<[u32]>::new_slice(8usize);

    // 1. Forward sweep across non-root apex levels (0 .. num_levels - 1).
    let mut lvl = 0usize;
    while lvl + 1usize < num_levels {
        let small_start = apex_tables[lvl * 3] as usize;
        let small_end = apex_tables[lvl * 3 + 1] as usize;
        let med_end = apex_tables[lvl * 3 + 2] as usize;

        // 1a. Small supernodes (k_s <= 64): 8 warps in parallel, register + plane_shuffle only.
        let mut ni = small_start + warp;
        while ni < small_end {
            let s = apex_tables[node_meta_base + ni * 3] as usize;
            let fwd_off = apex_tables[node_meta_base + ni * 3 + 1] as usize;
            let ptr_off = apex_tables[node_meta_base + ni * 3 + 2] as usize;
            let c0 = snode_meta[s * 8] as usize;
            let k_s = snode_meta[s * 8 + 1] as usize;
            let m_s = snode_meta[s * 8 + 2] as usize;
            let l_off = snode_meta[s * 8 + 3] as usize;
            let u_off = snode_meta[s * 8 + 4] as usize;
            let m_off = m_s - k_s;
            let y_base = c0 + y_col;
            let w_base = fwd_off + fwd_rhs_base;

            if k_s <= 32usize {
                let mut y0 = if lane < k_s {
                    let mut v = y[y_base + lane];
                    let ps = apex_tables[pull_ptr_base + ptr_off + lane] as usize;
                    let pe = apex_tables[pull_ptr_base + ptr_off + lane + 1] as usize;
                    let mut pp = ps;
                    while pp < pe {
                        v -= fwd_work[fwd_rhs_base + (apex_tables[pull_src_base + pp] as usize)];
                        pp += 1;
                    }
                    v
                } else {
                    zero
                };

                if comptime!(!is_trans) {
                    if k_s > 1usize {
                        let p0 = if lane < k_s {
                            pivots[c0 + lane]
                        } else {
                            lane as u32
                        };
                        let has_swap =
                            plane_max(if p0 != lane as u32 { 1u32 } else { 0u32 }) != 0u32;
                        if has_swap {
                            let mut k = 0usize;
                            while k < k_s {
                                let p = plane_shuffle(p0, k as u32) as usize;
                                if p != k && p < k_s {
                                    let yk = plane_shuffle(y0, k as u32);
                                    let yp = plane_shuffle(y0, p as u32);
                                    if lane == k {
                                        y0 = yp;
                                    } else if lane == p {
                                        y0 = yk;
                                    }
                                }
                                k += 1;
                            }
                        }
                        let mut j = 0usize;
                        while j < k_s {
                            let yj = plane_shuffle(y0, j as u32);
                            if lane > j && lane < k_s {
                                y0 -= l_values[l_off + lane + j * m_s] * yj;
                            }
                            j += 1;
                        }
                    }
                } else {
                    let inv_d0 = if lane < k_s {
                        one / l_values[l_off + lane + lane * m_s]
                    } else {
                        zero
                    };
                    let mut i = 0usize;
                    while i < k_s {
                        if lane == i {
                            y0 *= inv_d0;
                        }
                        let yi = plane_shuffle(y0, i as u32);
                        if lane > i && lane < k_s {
                            y0 -= l_values[l_off + i + lane * m_s] * yi;
                        }
                        i += 1;
                    }
                }

                if lane < k_s {
                    y[y_base + lane] = y0;
                }

                let mut off_r0 = 0usize;
                while off_r0 < m_off {
                    let r = off_r0 + lane;
                    let mut sum = zero;
                    let mut j = 0usize;
                    while j + 4usize <= k_s {
                        let yj0 = plane_shuffle(y0, j as u32);
                        let yj1 = plane_shuffle(y0, (j + 1usize) as u32);
                        let yj2 = plane_shuffle(y0, (j + 2usize) as u32);
                        let yj3 = plane_shuffle(y0, (j + 3usize) as u32);
                        if r < m_off {
                            if comptime!(!is_trans) {
                                let base = l_off + (k_s + r) + j * m_s;
                                sum += l_values[base] * yj0
                                    + l_values[base + m_s] * yj1
                                    + l_values[base + 2usize * m_s] * yj2
                                    + l_values[base + 3usize * m_s] * yj3;
                            } else {
                                let base = u_off + r * k_s + j;
                                sum += u_values[base] * yj0
                                    + u_values[base + 1usize] * yj1
                                    + u_values[base + 2usize] * yj2
                                    + u_values[base + 3usize] * yj3;
                            }
                        }
                        j += 4usize;
                    }
                    while j < k_s {
                        let yj = plane_shuffle(y0, j as u32);
                        if r < m_off {
                            let a_rj = if comptime!(!is_trans) {
                                l_values[l_off + (k_s + r) + j * m_s]
                            } else {
                                u_values[u_off + j + r * k_s]
                            };
                            sum += a_rj * yj;
                        }
                        j += 1;
                    }
                    if r < m_off {
                        fwd_work[w_base + r] = sum;
                    }
                    off_r0 += 32usize;
                }
            } else {
                // 32 < k_s <= 64: 2 elements per lane (`lane` and `r1 = lane + 32`).
                let r1 = lane + 32usize;
                let has1 = r1 < k_s;
                let mut y0 = {
                    let mut v = y[y_base + lane];
                    let ps = apex_tables[pull_ptr_base + ptr_off + lane] as usize;
                    let pe = apex_tables[pull_ptr_base + ptr_off + lane + 1] as usize;
                    let mut pp = ps;
                    while pp < pe {
                        v -= fwd_work[fwd_rhs_base + (apex_tables[pull_src_base + pp] as usize)];
                        pp += 1;
                    }
                    v
                };
                let mut y1 = if has1 {
                    let mut v = y[y_base + r1];
                    let ps = apex_tables[pull_ptr_base + ptr_off + r1] as usize;
                    let pe = apex_tables[pull_ptr_base + ptr_off + r1 + 1] as usize;
                    let mut pp = ps;
                    while pp < pe {
                        v -= fwd_work[fwd_rhs_base + (apex_tables[pull_src_base + pp] as usize)];
                        pp += 1;
                    }
                    v
                } else {
                    zero
                };

                if comptime!(!is_trans) {
                    let p0 = pivots[c0 + lane];
                    let p1 = if has1 { pivots[c0 + r1] } else { r1 as u32 };
                    let has_swap = plane_max(if p0 != lane as u32 || p1 != r1 as u32 {
                        1u32
                    } else {
                        0u32
                    }) != 0u32;
                    if has_swap {
                        let mut k = 0usize;
                        while k < k_s {
                            let p = if k < 32usize {
                                plane_shuffle(p0, k as u32) as usize
                            } else {
                                plane_shuffle(p1, (k - 32usize) as u32) as usize
                            };
                            if p != k && p < k_s {
                                let yk = if k < 32usize {
                                    plane_shuffle(y0, k as u32)
                                } else {
                                    plane_shuffle(y1, (k - 32usize) as u32)
                                };
                                let yp = if p < 32usize {
                                    plane_shuffle(y0, p as u32)
                                } else {
                                    plane_shuffle(y1, (p - 32usize) as u32)
                                };
                                if lane == k {
                                    y0 = yp;
                                } else if r1 == k {
                                    y1 = yp;
                                }
                                if lane == p {
                                    y0 = yk;
                                } else if r1 == p {
                                    y1 = yk;
                                }
                            }
                            k += 1;
                        }
                    }
                    let mut j = 0usize;
                    while j < 32usize {
                        let yj = plane_shuffle(y0, j as u32);
                        let col_j = l_off + j * m_s;
                        if lane > j {
                            y0 -= l_values[col_j + lane] * yj;
                        }
                        if has1 {
                            y1 -= l_values[col_j + r1] * yj;
                        }
                        j += 1;
                    }
                    while j < k_s {
                        let yj = plane_shuffle(y1, (j - 32usize) as u32);
                        let col_j = l_off + j * m_s;
                        if r1 > j && has1 {
                            y1 -= l_values[col_j + r1] * yj;
                        }
                        j += 1;
                    }
                } else {
                    let inv_d0 = one / l_values[l_off + lane + lane * m_s];
                    let inv_d1 = if has1 {
                        one / l_values[l_off + r1 + r1 * m_s]
                    } else {
                        zero
                    };
                    let mut i = 0usize;
                    while i < 32usize {
                        if lane == i {
                            y0 *= inv_d0;
                        }
                        let yi = plane_shuffle(y0, i as u32);
                        if lane > i {
                            y0 -= l_values[l_off + i + lane * m_s] * yi;
                        }
                        if has1 {
                            y1 -= l_values[l_off + i + r1 * m_s] * yi;
                        }
                        i += 1;
                    }
                    while i < k_s {
                        if r1 == i {
                            y1 *= inv_d1;
                        }
                        let yi = plane_shuffle(y1, (i - 32usize) as u32);
                        if r1 > i && has1 {
                            y1 -= l_values[l_off + i + r1 * m_s] * yi;
                        }
                        i += 1;
                    }
                }

                y[y_base + lane] = y0;
                if has1 {
                    y[y_base + r1] = y1;
                }

                let mut off_r0 = 0usize;
                while off_r0 < m_off {
                    let r = off_r0 + lane;
                    let mut sum = zero;
                    let mut j = 0usize;
                    while j < 32usize {
                        let yj0 = plane_shuffle(y0, j as u32);
                        let yj1 = plane_shuffle(y0, (j + 1usize) as u32);
                        let yj2 = plane_shuffle(y0, (j + 2usize) as u32);
                        let yj3 = plane_shuffle(y0, (j + 3usize) as u32);
                        if r < m_off {
                            if comptime!(!is_trans) {
                                let base = l_off + (k_s + r) + j * m_s;
                                sum += l_values[base] * yj0
                                    + l_values[base + m_s] * yj1
                                    + l_values[base + 2usize * m_s] * yj2
                                    + l_values[base + 3usize * m_s] * yj3;
                            } else {
                                let base = u_off + r * k_s + j;
                                sum += u_values[base] * yj0
                                    + u_values[base + 1usize] * yj1
                                    + u_values[base + 2usize] * yj2
                                    + u_values[base + 3usize] * yj3;
                            }
                        }
                        j += 4usize;
                    }
                    while j + 4usize <= k_s {
                        let yj0 = plane_shuffle(y1, (j - 32usize) as u32);
                        let yj1 = plane_shuffle(y1, (j - 31usize) as u32);
                        let yj2 = plane_shuffle(y1, (j - 30usize) as u32);
                        let yj3 = plane_shuffle(y1, (j - 29usize) as u32);
                        if r < m_off {
                            if comptime!(!is_trans) {
                                let base = l_off + (k_s + r) + j * m_s;
                                sum += l_values[base] * yj0
                                    + l_values[base + m_s] * yj1
                                    + l_values[base + 2usize * m_s] * yj2
                                    + l_values[base + 3usize * m_s] * yj3;
                            } else {
                                let base = u_off + r * k_s + j;
                                sum += u_values[base] * yj0
                                    + u_values[base + 1usize] * yj1
                                    + u_values[base + 2usize] * yj2
                                    + u_values[base + 3usize] * yj3;
                            }
                        }
                        j += 4usize;
                    }
                    while j < k_s {
                        let yj = plane_shuffle(y1, (j - 32usize) as u32);
                        if r < m_off {
                            let a_rj = if comptime!(!is_trans) {
                                l_values[l_off + (k_s + r) + j * m_s]
                            } else {
                                u_values[u_off + j + r * k_s]
                            };
                            sum += a_rj * yj;
                        }
                        j += 1;
                    }
                    if r < m_off {
                        fwd_work[w_base + r] = sum;
                    }
                    off_r0 += 32usize;
                }
            }

            ni += 8usize;
        }

        // 1b. Medium supernodes (64 < k_s <= 512, m_off <= 256): full 256-thread CTA per node.
        let mut mi = small_end;
        while mi < med_end {
            let s = apex_tables[node_meta_base + mi * 3] as usize;
            let fwd_off = apex_tables[node_meta_base + mi * 3 + 1] as usize;
            let ptr_off = apex_tables[node_meta_base + mi * 3 + 2] as usize;
            let c0 = snode_meta[s * 8] as usize;
            let k_s = snode_meta[s * 8 + 1] as usize;
            let m_s = snode_meta[s * 8 + 2] as usize;
            let l_off = snode_meta[s * 8 + 3] as usize;
            let u_off = snode_meta[s * 8 + 4] as usize;
            let m_off = m_s - k_s;
            let y_base = c0 + y_col;

            let mut local_sw = 0u32;
            let mut load_i = tid;
            while load_i < k_s {
                let mut val = y[y_base + load_i];
                let ps = apex_tables[pull_ptr_base + ptr_off + load_i] as usize;
                let pe = apex_tables[pull_ptr_base + ptr_off + load_i + 1] as usize;
                let mut pp = ps;
                while pp < pe {
                    val -= fwd_work[fwd_rhs_base + (apex_tables[pull_src_base + pp] as usize)];
                    pp += 1;
                }
                s_y[load_i] = val;
                if comptime!(!is_trans) {
                    let pv = pivots[c0 + load_i];
                    s_piv[load_i] = pv;
                    if pv != load_i as u32 {
                        local_sw = 1u32;
                    }
                }
                load_i += 256usize;
            }
            if comptime!(!is_trans) {
                let w_sw = plane_max(local_sw);
                if lane == 0usize {
                    s_has_swap[warp] = w_sw;
                }
            }
            sync_cube();

            if comptime!(!is_trans) {
                let mut sw = 0u32;
                #[unroll]
                for w in 0usize..8usize {
                    sw |= s_has_swap[w];
                }
                if sw != 0u32 {
                    if tid == 0usize {
                        let mut k = 0usize;
                        while k < k_s {
                            let p = s_piv[k] as usize;
                            if p != k {
                                let tmp = s_y[k];
                                s_y[k] = s_y[p];
                                s_y[p] = tmp;
                            }
                            k += 1;
                        }
                    }
                    sync_cube();
                }

                let mut p0 = 0usize;
                while p0 < k_s {
                    let mut jb = k_s - p0;
                    if jb > LU_SOLVE_TRSV_PANEL {
                        jb = LU_SOLVE_TRSV_PANEL;
                    }
                    if lane < jb {
                        let mut c = warp;
                        while c < lane {
                            sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                                l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                            c += 8usize;
                        }
                    }
                    sync_cube();

                    if warp == 0usize {
                        let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                        let mut k = 0usize;
                        while k < jb {
                            let xk = plane_shuffle(xi, k as u32);
                            if lane > k && lane < jb {
                                xi -= sa[k * LU_SOLVE_TRSV_SMEM_STRIDE + lane] * xk;
                            }
                            k += 1;
                        }
                        if lane < jb {
                            s_y[p0 + lane] = xi;
                        }
                    }
                    sync_cube();

                    if p0 + jb < k_s {
                        let mut r = p0 + jb + tid;
                        while r < k_s {
                            let col_base = l_off + r + p0 * m_s;
                            if jb == LU_SOLVE_TRSV_PANEL {
                                let mut a0 = zero;
                                let mut a1 = zero;
                                let mut a2 = zero;
                                let mut a3 = zero;
                                #[unroll]
                                for j in 0..8usize {
                                    let k = j * 4;
                                    a0 += l_values[col_base + k * m_s] * s_y[p0 + k];
                                    a1 += l_values[col_base + (k + 1) * m_s] * s_y[p0 + k + 1];
                                    a2 += l_values[col_base + (k + 2) * m_s] * s_y[p0 + k + 2];
                                    a3 += l_values[col_base + (k + 3) * m_s] * s_y[p0 + k + 3];
                                }
                                s_y[r] -= (a0 + a1) + (a2 + a3);
                            } else {
                                let mut acc = s_y[r];
                                let mut k = 0usize;
                                while k < jb {
                                    acc -= l_values[col_base + k * m_s] * s_y[p0 + k];
                                    k += 1;
                                }
                                s_y[r] = acc;
                            }
                            r += 256usize;
                        }
                        sync_cube();
                    }
                    p0 += jb;
                }
            } else {
                // Forward Trans: non-unit lower U_11^T * z = y.
                let mut p0 = 0usize;
                while p0 < k_s {
                    let mut jb = k_s - p0;
                    if jb > LU_SOLVE_TRSV_PANEL {
                        jb = LU_SOLVE_TRSV_PANEL;
                    }
                    if p0 > 0usize {
                        if jb == LU_SOLVE_TRSV_PANEL {
                            let k0 = warp * 4;
                            let b0 = l_off + (p0 + k0) * m_s;
                            let b1 = b0 + m_s;
                            let b2 = b1 + m_s;
                            let b3 = b2 + m_s;
                            let mut acc0 = zero;
                            let mut acc1 = zero;
                            let mut acc2 = zero;
                            let mut acc3 = zero;
                            let mut r = lane;
                            while r < p0 {
                                let yr = s_y[r];
                                acc0 += l_values[b0 + r] * yr;
                                acc1 += l_values[b1 + r] * yr;
                                acc2 += l_values[b2 + r] * yr;
                                acc3 += l_values[b3 + r] * yr;
                                r += 32usize;
                            }
                            let d0 = plane_sum(acc0);
                            let d1 = plane_sum(acc1);
                            let d2 = plane_sum(acc2);
                            let d3 = plane_sum(acc3);
                            if lane == 0usize {
                                s_y[p0 + k0] -= d0;
                                s_y[p0 + k0 + 1] -= d1;
                                s_y[p0 + k0 + 2] -= d2;
                                s_y[p0 + k0 + 3] -= d3;
                            }
                        } else {
                            let mut step = 0usize;
                            while step < 4usize {
                                let k = warp + step * 8;
                                let mut acc = zero;
                                if k < jb {
                                    let col_base = l_off + (p0 + k) * m_s;
                                    let mut r = lane;
                                    while r < p0 {
                                        acc += l_values[col_base + r] * s_y[r];
                                        r += 32usize;
                                    }
                                }
                                let d = plane_sum(acc);
                                if lane == 0usize && k < jb {
                                    s_y[p0 + k] -= d;
                                }
                                step += 1;
                            }
                        }
                    }

                    if lane < jb {
                        let mut c = warp;
                        while c < jb {
                            if lane <= c {
                                sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                                    l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                            }
                            c += 8usize;
                        }
                    }
                    sync_cube();

                    if warp == 0usize {
                        let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                        let inv_d = if lane < jb {
                            one / sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + lane]
                        } else {
                            zero
                        };
                        let mut k = 0usize;
                        while k < jb {
                            if lane == k {
                                xi *= inv_d;
                            }
                            let xk = plane_shuffle(xi, k as u32);
                            if lane > k && lane < jb {
                                xi -= sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + k] * xk;
                            }
                            k += 1;
                        }
                        if lane < jb {
                            s_y[p0 + lane] = xi;
                        }
                    }
                    sync_cube();
                    p0 += jb;
                }
            }

            let mut store_i = tid;
            while store_i < k_s {
                y[y_base + store_i] = s_y[store_i];
                store_i += 256usize;
            }
            if m_off > 0usize && tid < m_off {
                let mut sum = zero;
                if comptime!(!is_trans) {
                    let l_base = l_off + k_s + tid;
                    let mut j = 0usize;
                    while j + 4usize <= k_s {
                        sum += l_values[l_base + j * m_s] * s_y[j];
                        sum += l_values[l_base + (j + 1) * m_s] * s_y[j + 1];
                        sum += l_values[l_base + (j + 2) * m_s] * s_y[j + 2];
                        sum += l_values[l_base + (j + 3) * m_s] * s_y[j + 3];
                        j += 4usize;
                    }
                    while j < k_s {
                        sum += l_values[l_base + j * m_s] * s_y[j];
                        j += 1;
                    }
                } else {
                    let u_base = u_off + tid * k_s;
                    let mut j = 0usize;
                    while j + 4usize <= k_s {
                        sum += u_values[u_base + j] * s_y[j];
                        sum += u_values[u_base + j + 1] * s_y[j + 1];
                        sum += u_values[u_base + j + 2] * s_y[j + 2];
                        sum += u_values[u_base + j + 3] * s_y[j + 3];
                        j += 4usize;
                    }
                    while j < k_s {
                        sum += u_values[u_base + j] * s_y[j];
                        j += 1;
                    }
                }
                fwd_work[fwd_rhs_base + fwd_off + tid] = sum;
            }
            sync_cube();
            mi += 1;
        }

        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        lvl += 1;
    }

    // 2. Root level (lvl == num_levels - 1): fused pull-gather + fwd + bwd in SMEM.
    let root_lvl = num_levels - 1usize;
    let root_start = apex_tables[root_lvl * 3 + 1] as usize;
    let root_end = apex_tables[root_lvl * 3 + 2] as usize;
    let mut ri = root_start;
    while ri < root_end {
        let s = apex_tables[node_meta_base + ri * 3] as usize;
        let ptr_off = apex_tables[node_meta_base + ri * 3 + 2] as usize;
        let c0 = snode_meta[s * 8] as usize;
        let k_s = snode_meta[s * 8 + 1] as usize;
        let m_s = snode_meta[s * 8 + 2] as usize;
        let l_off = snode_meta[s * 8 + 3] as usize;
        let y_base = c0 + y_col;

        let mut local_sw = 0u32;
        let mut load_i = tid;
        while load_i < k_s {
            let mut val = y[y_base + load_i];
            let ps = apex_tables[pull_ptr_base + ptr_off + load_i] as usize;
            let pe = apex_tables[pull_ptr_base + ptr_off + load_i + 1] as usize;
            let mut pp = ps;
            while pp < pe {
                val -= fwd_work[fwd_rhs_base + (apex_tables[pull_src_base + pp] as usize)];
                pp += 1;
            }
            s_y[load_i] = val;
            let pv = pivots[c0 + load_i];
            s_piv[load_i] = pv;
            if pv != load_i as u32 {
                local_sw = 1u32;
            }
            load_i += 256usize;
        }
        let w_sw = plane_max(local_sw);
        if lane == 0usize {
            s_has_swap[warp] = w_sw;
        }
        sync_cube();
        let mut sw = 0u32;
        #[unroll]
        for w in 0usize..8usize {
            sw |= s_has_swap[w];
        }
        let has_swap = sw != 0u32;

        if comptime!(!is_trans) {
            if has_swap {
                if tid == 0usize {
                    let mut k = 0usize;
                    while k < k_s {
                        let p = s_piv[k] as usize;
                        if p != k {
                            let tmp = s_y[k];
                            s_y[k] = s_y[p];
                            s_y[p] = tmp;
                        }
                        k += 1;
                    }
                }
                sync_cube();
            }

            // Forward unit-lower L_11 * z = P_s * y.
            let mut p0 = 0usize;
            while p0 < k_s {
                let mut jb = k_s - p0;
                if jb > LU_SOLVE_TRSV_PANEL {
                    jb = LU_SOLVE_TRSV_PANEL;
                }
                if lane < jb {
                    let mut c = warp;
                    while c < lane {
                        sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                            l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                        c += 8usize;
                    }
                }
                sync_cube();

                if warp == 0usize {
                    let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                    let mut k = 0usize;
                    while k < jb {
                        let xk = plane_shuffle(xi, k as u32);
                        if lane > k && lane < jb {
                            xi -= sa[k * LU_SOLVE_TRSV_SMEM_STRIDE + lane] * xk;
                        }
                        k += 1;
                    }
                    if lane < jb {
                        s_y[p0 + lane] = xi;
                    }
                }
                sync_cube();

                if p0 + jb < k_s {
                    let mut r = p0 + jb + tid;
                    while r < k_s {
                        let col_base = l_off + r + p0 * m_s;
                        if jb == LU_SOLVE_TRSV_PANEL {
                            let mut a0 = zero;
                            let mut a1 = zero;
                            let mut a2 = zero;
                            let mut a3 = zero;
                            #[unroll]
                            for j in 0..8usize {
                                let k = j * 4;
                                a0 += l_values[col_base + k * m_s] * s_y[p0 + k];
                                a1 += l_values[col_base + (k + 1) * m_s] * s_y[p0 + k + 1];
                                a2 += l_values[col_base + (k + 2) * m_s] * s_y[p0 + k + 2];
                                a3 += l_values[col_base + (k + 3) * m_s] * s_y[p0 + k + 3];
                            }
                            s_y[r] -= (a0 + a1) + (a2 + a3);
                        } else {
                            let mut acc = s_y[r];
                            let mut k = 0usize;
                            while k < jb {
                                acc -= l_values[col_base + k * m_s] * s_y[p0 + k];
                                k += 1;
                            }
                            s_y[r] = acc;
                        }
                        r += 256usize;
                    }
                    sync_cube();
                }
                p0 += jb;
            }

            // Backward non-unit upper U_11 * x = z.
            let num_panels = (k_s + LU_SOLVE_TRSV_PANEL - 1) / LU_SOLVE_TRSV_PANEL;
            let mut p_step = 0usize;
            while p_step < num_panels {
                let p = num_panels - 1 - p_step;
                let p0 = p * LU_SOLVE_TRSV_PANEL;
                let mut jb = k_s - p0;
                if jb > LU_SOLVE_TRSV_PANEL {
                    jb = LU_SOLVE_TRSV_PANEL;
                }

                if lane < jb {
                    let mut c = warp;
                    while c < jb {
                        if lane <= c {
                            sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                                l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                        }
                        c += 8usize;
                    }
                }
                sync_cube();

                if warp == 0usize {
                    let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                    let inv_d = if lane < jb {
                        one / sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + lane]
                    } else {
                        zero
                    };
                    let mut step = 0usize;
                    while step < jb {
                        let col = jb - 1 - step;
                        if lane == col {
                            xi *= inv_d;
                        }
                        let yc = plane_shuffle(xi, col as u32);
                        if lane < col {
                            xi -= sa[col * LU_SOLVE_TRSV_SMEM_STRIDE + lane] * yc;
                        }
                        step += 1;
                    }
                    if lane < jb {
                        s_y[p0 + lane] = xi;
                    }
                }
                sync_cube();

                if p0 > 0usize {
                    let mut r = tid;
                    while r < p0 {
                        let col_base = l_off + r + p0 * m_s;
                        if jb == LU_SOLVE_TRSV_PANEL {
                            let mut a0 = zero;
                            let mut a1 = zero;
                            let mut a2 = zero;
                            let mut a3 = zero;
                            #[unroll]
                            for j in 0..8usize {
                                let k = j * 4;
                                a0 += l_values[col_base + k * m_s] * s_y[p0 + k];
                                a1 += l_values[col_base + (k + 1) * m_s] * s_y[p0 + k + 1];
                                a2 += l_values[col_base + (k + 2) * m_s] * s_y[p0 + k + 2];
                                a3 += l_values[col_base + (k + 3) * m_s] * s_y[p0 + k + 3];
                            }
                            s_y[r] -= (a0 + a1) + (a2 + a3);
                        } else {
                            let mut acc = s_y[r];
                            let mut k = 0usize;
                            while k < jb {
                                acc -= l_values[col_base + k * m_s] * s_y[p0 + k];
                                k += 1;
                            }
                            s_y[r] = acc;
                        }
                        r += 256usize;
                    }
                    sync_cube();
                }
                p_step += 1;
            }
        } else {
            // Forward Trans: non-unit lower U_11^T * z = y.
            let mut p0 = 0usize;
            while p0 < k_s {
                let mut jb = k_s - p0;
                if jb > LU_SOLVE_TRSV_PANEL {
                    jb = LU_SOLVE_TRSV_PANEL;
                }
                if p0 > 0usize {
                    if jb == LU_SOLVE_TRSV_PANEL {
                        let k0 = warp * 4;
                        let b0 = l_off + (p0 + k0) * m_s;
                        let b1 = b0 + m_s;
                        let b2 = b1 + m_s;
                        let b3 = b2 + m_s;
                        let mut acc0 = zero;
                        let mut acc1 = zero;
                        let mut acc2 = zero;
                        let mut acc3 = zero;
                        let mut r = lane;
                        while r < p0 {
                            let yr = s_y[r];
                            acc0 += l_values[b0 + r] * yr;
                            acc1 += l_values[b1 + r] * yr;
                            acc2 += l_values[b2 + r] * yr;
                            acc3 += l_values[b3 + r] * yr;
                            r += 32usize;
                        }
                        let d0 = plane_sum(acc0);
                        let d1 = plane_sum(acc1);
                        let d2 = plane_sum(acc2);
                        let d3 = plane_sum(acc3);
                        if lane == 0usize {
                            s_y[p0 + k0] -= d0;
                            s_y[p0 + k0 + 1] -= d1;
                            s_y[p0 + k0 + 2] -= d2;
                            s_y[p0 + k0 + 3] -= d3;
                        }
                    } else {
                        let mut step = 0usize;
                        while step < 4usize {
                            let k = warp + step * 8;
                            let mut acc = zero;
                            if k < jb {
                                let col_base = l_off + (p0 + k) * m_s;
                                let mut r = lane;
                                while r < p0 {
                                    acc += l_values[col_base + r] * s_y[r];
                                    r += 32usize;
                                }
                            }
                            let d = plane_sum(acc);
                            if lane == 0usize && k < jb {
                                s_y[p0 + k] -= d;
                            }
                            step += 1;
                        }
                    }
                }

                if lane < jb {
                    let mut c = warp;
                    while c < jb {
                        if lane <= c {
                            sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                                l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                        }
                        c += 8usize;
                    }
                }
                sync_cube();

                if warp == 0usize {
                    let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                    let inv_d = if lane < jb {
                        one / sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + lane]
                    } else {
                        zero
                    };
                    let mut k = 0usize;
                    while k < jb {
                        if lane == k {
                            xi *= inv_d;
                        }
                        let xk = plane_shuffle(xi, k as u32);
                        if lane > k && lane < jb {
                            xi -= sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + k] * xk;
                        }
                        k += 1;
                    }
                    if lane < jb {
                        s_y[p0 + lane] = xi;
                    }
                }
                sync_cube();
                p0 += jb;
            }

            // Backward Trans: unit-upper L_11^T * v = z, then P_s^T.
            let num_panels = (k_s + LU_SOLVE_TRSV_PANEL - 1) / LU_SOLVE_TRSV_PANEL;
            let mut p_step = 0usize;
            while p_step < num_panels {
                let p = num_panels - 1 - p_step;
                let p0 = p * LU_SOLVE_TRSV_PANEL;
                let mut jb = k_s - p0;
                if jb > LU_SOLVE_TRSV_PANEL {
                    jb = LU_SOLVE_TRSV_PANEL;
                }

                let tail_start = p0 + jb;
                if tail_start < k_s {
                    let k0 = warp * 4;
                    let b0 = l_off + (p0 + k0) * m_s;
                    let b1 = b0 + m_s;
                    let b2 = b1 + m_s;
                    let b3 = b2 + m_s;
                    let mut acc0 = zero;
                    let mut acc1 = zero;
                    let mut acc2 = zero;
                    let mut acc3 = zero;
                    let mut r = tail_start + lane;
                    while r < k_s {
                        let yr = s_y[r];
                        acc0 += l_values[b0 + r] * yr;
                        acc1 += l_values[b1 + r] * yr;
                        acc2 += l_values[b2 + r] * yr;
                        acc3 += l_values[b3 + r] * yr;
                        r += 32usize;
                    }
                    let d0 = plane_sum(acc0);
                    let d1 = plane_sum(acc1);
                    let d2 = plane_sum(acc2);
                    let d3 = plane_sum(acc3);
                    if lane == 0usize {
                        s_y[p0 + k0] -= d0;
                        s_y[p0 + k0 + 1] -= d1;
                        s_y[p0 + k0 + 2] -= d2;
                        s_y[p0 + k0 + 3] -= d3;
                    }
                }

                if lane < jb {
                    let mut c = warp;
                    while c < lane {
                        sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                            l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                        c += 8usize;
                    }
                }
                sync_cube();

                if warp == 0usize {
                    let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                    let mut step = 0usize;
                    while step < jb {
                        let col = jb - 1 - step;
                        let yc = plane_shuffle(xi, col as u32);
                        if lane < col {
                            xi -= sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + col] * yc;
                        }
                        step += 1;
                    }
                    if lane < jb {
                        s_y[p0 + lane] = xi;
                    }
                }
                sync_cube();
                p_step += 1;
            }

            if has_swap {
                if tid == 0usize {
                    let mut step = 0usize;
                    while step < k_s {
                        let k = k_s - 1 - step;
                        let p = s_piv[k] as usize;
                        if p != k {
                            let tmp = s_y[k];
                            s_y[k] = s_y[p];
                            s_y[p] = tmp;
                        }
                        step += 1;
                    }
                }
                sync_cube();
            }
        }

        let mut store_i = tid;
        while store_i < k_s {
            y[y_base + store_i] = s_y[store_i];
            store_i += 256usize;
        }
        sync_cube();
        ri += 1;
    }
    if comptime!(need_storage_sync) {
        sync_storage();
    }
    sync_cube();

    // 3. Backward sweep across non-root apex levels (num_levels - 2 down to 0).
    let mut bstep = 0usize;
    while bstep + 1usize < num_levels {
        let blvl = num_levels - 2usize - bstep;
        let small_start = apex_tables[blvl * 3] as usize;
        let small_end = apex_tables[blvl * 3 + 1] as usize;
        let med_end = apex_tables[blvl * 3 + 2] as usize;

        // 3a. Medium supernodes: fused ancestor gather/GEMV + U_11^{-1} (or L_11^{-T} + P_s^T).
        let mut mi = small_end;
        while mi < med_end {
            let s = apex_tables[node_meta_base + mi * 3] as usize;
            let c0 = snode_meta[s * 8] as usize;
            let k_s = snode_meta[s * 8 + 1] as usize;
            let m_s = snode_meta[s * 8 + 2] as usize;
            let l_off = snode_meta[s * 8 + 3] as usize;
            let u_off = snode_meta[s * 8 + 4] as usize;
            let row_off = snode_meta[s * 8 + 6] as usize;
            let m_off = m_s - k_s;
            let y_base = c0 + y_col;

            let mut local_sw = 0u32;
            let mut load_i = tid;
            while load_i < k_s {
                s_y[load_i] = y[y_base + load_i];
                if comptime!(is_trans) {
                    let pv = pivots[c0 + load_i];
                    s_piv[load_i] = pv;
                    if pv != load_i as u32 {
                        local_sw = 1u32;
                    }
                }
                load_i += 256usize;
            }
            if comptime!(is_trans) {
                let w_sw = plane_max(local_sw);
                if lane == 0usize {
                    s_has_swap[warp] = w_sw;
                }
            }
            if m_off > 0usize && tid < m_off {
                let g_row = snode_rows[row_off + k_s + tid] as usize;
                sa[tid] = y[y_col + g_row];
            }
            sync_cube();

            if m_off > 0usize {
                if comptime!(!is_trans) {
                    let mut i = tid;
                    while i < k_s {
                        let mut sum = zero;
                        let mut r = 0usize;
                        while r + 4usize <= m_off {
                            sum += u_values[u_off + i + r * k_s] * sa[r];
                            sum += u_values[u_off + i + (r + 1) * k_s] * sa[r + 1];
                            sum += u_values[u_off + i + (r + 2) * k_s] * sa[r + 2];
                            sum += u_values[u_off + i + (r + 3) * k_s] * sa[r + 3];
                            r += 4usize;
                        }
                        while r < m_off {
                            sum += u_values[u_off + i + r * k_s] * sa[r];
                            r += 1;
                        }
                        s_y[i] -= sum;
                        i += 256usize;
                    }
                } else {
                    // Trans: L_21^T * y_off — coalesce along rows r = lane, 2 cols per warp.
                    let mut i0 = 0usize;
                    while i0 < k_s {
                        let col0 = i0 + warp * 2;
                        let col1 = col0 + 1;
                        let mut acc0 = zero;
                        let mut acc1 = zero;
                        if col1 < k_s {
                            let b0 = l_off + k_s + col0 * m_s;
                            let b1 = l_off + k_s + col1 * m_s;
                            let mut r = lane;
                            while r < m_off {
                                let xv = sa[r];
                                acc0 += l_values[b0 + r] * xv;
                                acc1 += l_values[b1 + r] * xv;
                                r += 32usize;
                            }
                        } else if col0 < k_s {
                            let b0 = l_off + k_s + col0 * m_s;
                            let mut r = lane;
                            while r < m_off {
                                acc0 += l_values[b0 + r] * sa[r];
                                r += 32usize;
                            }
                        }
                        let sum0 = plane_sum(acc0);
                        let sum1 = plane_sum(acc1);
                        if lane == 0usize && col0 < k_s {
                            s_y[col0] -= sum0;
                        }
                        if lane == 0usize && col1 < k_s {
                            s_y[col1] -= sum1;
                        }
                        i0 += 16usize;
                    }
                }
                sync_cube();
            }

            if comptime!(!is_trans) {
                let num_panels = (k_s + LU_SOLVE_TRSV_PANEL - 1) / LU_SOLVE_TRSV_PANEL;
                let mut p_step = 0usize;
                while p_step < num_panels {
                    let p = num_panels - 1 - p_step;
                    let p0 = p * LU_SOLVE_TRSV_PANEL;
                    let mut jb = k_s - p0;
                    if jb > LU_SOLVE_TRSV_PANEL {
                        jb = LU_SOLVE_TRSV_PANEL;
                    }

                    if lane < jb {
                        let mut c = warp;
                        while c < jb {
                            if lane <= c {
                                sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                                    l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                            }
                            c += 8usize;
                        }
                    }
                    sync_cube();

                    if warp == 0usize {
                        let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                        let inv_d = if lane < jb {
                            one / sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + lane]
                        } else {
                            zero
                        };
                        let mut step = 0usize;
                        while step < jb {
                            let col = jb - 1 - step;
                            if lane == col {
                                xi *= inv_d;
                            }
                            let yc = plane_shuffle(xi, col as u32);
                            if lane < col {
                                xi -= sa[col * LU_SOLVE_TRSV_SMEM_STRIDE + lane] * yc;
                            }
                            step += 1;
                        }
                        if lane < jb {
                            s_y[p0 + lane] = xi;
                        }
                    }
                    sync_cube();

                    if p0 > 0usize {
                        let mut r = tid;
                        while r < p0 {
                            let col_base = l_off + r + p0 * m_s;
                            if jb == LU_SOLVE_TRSV_PANEL {
                                let mut a0 = zero;
                                let mut a1 = zero;
                                let mut a2 = zero;
                                let mut a3 = zero;
                                #[unroll]
                                for j in 0..8usize {
                                    let k = j * 4;
                                    a0 += l_values[col_base + k * m_s] * s_y[p0 + k];
                                    a1 += l_values[col_base + (k + 1) * m_s] * s_y[p0 + k + 1];
                                    a2 += l_values[col_base + (k + 2) * m_s] * s_y[p0 + k + 2];
                                    a3 += l_values[col_base + (k + 3) * m_s] * s_y[p0 + k + 3];
                                }
                                s_y[r] -= (a0 + a1) + (a2 + a3);
                            } else {
                                let mut acc = s_y[r];
                                let mut k = 0usize;
                                while k < jb {
                                    acc -= l_values[col_base + k * m_s] * s_y[p0 + k];
                                    k += 1;
                                }
                                s_y[r] = acc;
                            }
                            r += 256usize;
                        }
                        sync_cube();
                    }
                    p_step += 1;
                }
            } else {
                let num_panels = (k_s + LU_SOLVE_TRSV_PANEL - 1) / LU_SOLVE_TRSV_PANEL;
                let mut p_step = 0usize;
                while p_step < num_panels {
                    let p = num_panels - 1 - p_step;
                    let p0 = p * LU_SOLVE_TRSV_PANEL;
                    let mut jb = k_s - p0;
                    if jb > LU_SOLVE_TRSV_PANEL {
                        jb = LU_SOLVE_TRSV_PANEL;
                    }

                    let tail_start = p0 + jb;
                    if tail_start < k_s {
                        let k0 = warp * 4;
                        let b0 = l_off + (p0 + k0) * m_s;
                        let b1 = b0 + m_s;
                        let b2 = b1 + m_s;
                        let b3 = b2 + m_s;
                        let mut acc0 = zero;
                        let mut acc1 = zero;
                        let mut acc2 = zero;
                        let mut acc3 = zero;
                        let mut r = tail_start + lane;
                        while r < k_s {
                            let yr = s_y[r];
                            acc0 += l_values[b0 + r] * yr;
                            acc1 += l_values[b1 + r] * yr;
                            acc2 += l_values[b2 + r] * yr;
                            acc3 += l_values[b3 + r] * yr;
                            r += 32usize;
                        }
                        let d0 = plane_sum(acc0);
                        let d1 = plane_sum(acc1);
                        let d2 = plane_sum(acc2);
                        let d3 = plane_sum(acc3);
                        if lane == 0usize {
                            s_y[p0 + k0] -= d0;
                            s_y[p0 + k0 + 1] -= d1;
                            s_y[p0 + k0 + 2] -= d2;
                            s_y[p0 + k0 + 3] -= d3;
                        }
                    }

                    if lane < jb {
                        let mut c = warp;
                        while c < lane {
                            sa[c * LU_SOLVE_TRSV_SMEM_STRIDE + lane] =
                                l_values[l_off + (p0 + lane) + (p0 + c) * m_s];
                            c += 8usize;
                        }
                    }
                    sync_cube();

                    if warp == 0usize {
                        let mut xi = if lane < jb { s_y[p0 + lane] } else { zero };
                        let mut step = 0usize;
                        while step < jb {
                            let col = jb - 1 - step;
                            let yc = plane_shuffle(xi, col as u32);
                            if lane < col {
                                xi -= sa[lane * LU_SOLVE_TRSV_SMEM_STRIDE + col] * yc;
                            }
                            step += 1;
                        }
                        if lane < jb {
                            s_y[p0 + lane] = xi;
                        }
                    }
                    sync_cube();
                    p_step += 1;
                }

                let mut sw = 0u32;
                #[unroll]
                for w in 0usize..8usize {
                    sw |= s_has_swap[w];
                }
                if sw != 0u32 {
                    if tid == 0usize {
                        let mut step = 0usize;
                        while step < k_s {
                            let k = k_s - 1 - step;
                            let p = s_piv[k] as usize;
                            if p != k {
                                let tmp = s_y[k];
                                s_y[k] = s_y[p];
                                s_y[p] = tmp;
                            }
                            step += 1;
                        }
                    }
                    sync_cube();
                }
            }

            let mut store_i = tid;
            while store_i < k_s {
                y[y_base + store_i] = s_y[store_i];
                store_i += 256usize;
            }
            sync_cube();
            mi += 1;
        }

        // 3b. Small supernodes (k_s <= 64): 8 warps in parallel, register + plane_shuffle only.
        let mut ni = small_start + warp;
        while ni < small_end {
            let s = apex_tables[node_meta_base + ni * 3] as usize;
            let c0 = snode_meta[s * 8] as usize;
            let k_s = snode_meta[s * 8 + 1] as usize;
            let m_s = snode_meta[s * 8 + 2] as usize;
            let l_off = snode_meta[s * 8 + 3] as usize;
            let u_off = snode_meta[s * 8 + 4] as usize;
            let row_off = snode_meta[s * 8 + 6] as usize;
            let m_off = m_s - k_s;
            let y_base = c0 + y_col;

            if k_s <= 32usize {
                let mut y0 = if lane < k_s { y[y_base + lane] } else { zero };

                if comptime!(!is_trans) {
                    if k_s == 1usize {
                        let mut acc = zero;
                        let mut gr = lane;
                        while gr < m_off {
                            let g_row = snode_rows[row_off + 1usize + gr] as usize;
                            acc += u_values[u_off + gr] * y[y_col + g_row];
                            gr += 32usize;
                        }
                        let dot = plane_sum(acc);
                        if lane == 0usize {
                            y[y_base] = (y0 - dot) / l_values[l_off];
                        }
                    } else {
                        if k_s <= 8usize {
                            let row = lane & 7usize;
                            let grp = lane >> 3usize;
                            let mut acc = zero;
                            let mut off_r0 = 0usize;
                            while off_r0 < m_off {
                                let gr = off_r0 + lane;
                                let x_val = if gr < m_off {
                                    let g_row = snode_rows[row_off + k_s + gr] as usize;
                                    y[y_col + g_row]
                                } else {
                                    zero
                                };
                                let mut chunk = m_off - off_r0;
                                if chunk > 32usize {
                                    chunk = 32usize;
                                }
                                let mut rb = 0usize;
                                while rb < chunk {
                                    let rr = rb + grp;
                                    let src = if rr < chunk { rr } else { 0usize };
                                    let xv = plane_shuffle(x_val, src as u32);
                                    if rr < chunk && row < k_s {
                                        acc += u_values[u_off + row + (off_r0 + rr) * k_s] * xv;
                                    }
                                    rb += 4usize;
                                }
                                off_r0 += 32usize;
                            }
                            acc += plane_shuffle(acc, (lane ^ 16usize) as u32);
                            acc += plane_shuffle(acc, (lane ^ 8usize) as u32);
                            if lane < k_s {
                                y0 -= acc;
                            }
                        } else if k_s <= 16usize {
                            let row = lane & 15usize;
                            let grp = lane >> 4usize;
                            let mut acc = zero;
                            let mut off_r0 = 0usize;
                            while off_r0 < m_off {
                                let gr = off_r0 + lane;
                                let x_val = if gr < m_off {
                                    let g_row = snode_rows[row_off + k_s + gr] as usize;
                                    y[y_col + g_row]
                                } else {
                                    zero
                                };
                                let mut chunk = m_off - off_r0;
                                if chunk > 32usize {
                                    chunk = 32usize;
                                }
                                let mut rb = 0usize;
                                while rb < chunk {
                                    let rr = rb + grp;
                                    let src = if rr < chunk { rr } else { 0usize };
                                    let xv = plane_shuffle(x_val, src as u32);
                                    if rr < chunk && row < k_s {
                                        acc += u_values[u_off + row + (off_r0 + rr) * k_s] * xv;
                                    }
                                    rb += 2usize;
                                }
                                off_r0 += 32usize;
                            }
                            acc += plane_shuffle(acc, (lane ^ 16usize) as u32);
                            if lane < k_s {
                                y0 -= acc;
                            }
                        } else {
                            let mut off_r0 = 0usize;
                            while off_r0 < m_off {
                                let gr = off_r0 + lane;
                                let x_val = if gr < m_off {
                                    let g_row = snode_rows[row_off + k_s + gr] as usize;
                                    y[y_col + g_row]
                                } else {
                                    zero
                                };
                                let mut chunk = m_off - off_r0;
                                if chunk > 32usize {
                                    chunk = 32usize;
                                }
                                let mut rr = 0usize;
                                while rr + 4usize <= chunk {
                                    let xv0 = plane_shuffle(x_val, rr as u32);
                                    let xv1 = plane_shuffle(x_val, (rr + 1usize) as u32);
                                    let xv2 = plane_shuffle(x_val, (rr + 2usize) as u32);
                                    let xv3 = plane_shuffle(x_val, (rr + 3usize) as u32);
                                    if lane < k_s {
                                        let base = u_off + lane + (off_r0 + rr) * k_s;
                                        y0 -= u_values[base] * xv0
                                            + u_values[base + k_s] * xv1
                                            + u_values[base + 2usize * k_s] * xv2
                                            + u_values[base + 3usize * k_s] * xv3;
                                    }
                                    rr += 4usize;
                                }
                                while rr < chunk {
                                    let xv = plane_shuffle(x_val, rr as u32);
                                    if lane < k_s {
                                        y0 -= u_values[u_off + lane + (off_r0 + rr) * k_s] * xv;
                                    }
                                    rr += 1;
                                }
                                off_r0 += 32usize;
                            }
                        }

                        let inv_d0 = if lane < k_s {
                            one / l_values[l_off + lane + lane * m_s]
                        } else {
                            zero
                        };
                        let mut step = 0usize;
                        while step < k_s {
                            let col = k_s - 1usize - step;
                            if lane == col {
                                y0 *= inv_d0;
                            }
                            let yc = plane_shuffle(y0, col as u32);
                            if lane < col {
                                y0 -= l_values[l_off + lane + col * m_s] * yc;
                            }
                            step += 1;
                        }
                        if lane < k_s {
                            y[y_base + lane] = y0;
                        }
                    }
                } else {
                    let mut off_r0 = 0usize;
                    while off_r0 < m_off {
                        let gr = off_r0 + lane;
                        let x_val = if gr < m_off {
                            let g_row = snode_rows[row_off + k_s + gr] as usize;
                            y[y_col + g_row]
                        } else {
                            zero
                        };
                        let mut chunk = m_off - off_r0;
                        if chunk > 32usize {
                            chunk = 32usize;
                        }
                        let mut rr = 0usize;
                        while rr + 4usize <= chunk {
                            let xv0 = plane_shuffle(x_val, rr as u32);
                            let xv1 = plane_shuffle(x_val, (rr + 1usize) as u32);
                            let xv2 = plane_shuffle(x_val, (rr + 2usize) as u32);
                            let xv3 = plane_shuffle(x_val, (rr + 3usize) as u32);
                            if lane < k_s {
                                let base = l_off + (k_s + off_r0 + rr) + lane * m_s;
                                y0 -= l_values[base] * xv0
                                    + l_values[base + 1usize] * xv1
                                    + l_values[base + 2usize] * xv2
                                    + l_values[base + 3usize] * xv3;
                            }
                            rr += 4usize;
                        }
                        while rr < chunk {
                            let xv = plane_shuffle(x_val, rr as u32);
                            if lane < k_s {
                                y0 -= l_values[l_off + (k_s + off_r0 + rr) + lane * m_s] * xv;
                            }
                            rr += 1;
                        }
                        off_r0 += 32usize;
                    }

                    if k_s > 1usize {
                        let mut step = 0usize;
                        while step < k_s {
                            let col = k_s - 1usize - step;
                            let yc = plane_shuffle(y0, col as u32);
                            if lane < col {
                                y0 -= l_values[l_off + col + lane * m_s] * yc;
                            }
                            step += 1;
                        }
                        let p0 = if lane < k_s {
                            pivots[c0 + lane]
                        } else {
                            lane as u32
                        };
                        let has_swap =
                            plane_max(if p0 != lane as u32 { 1u32 } else { 0u32 }) != 0u32;
                        if has_swap {
                            let mut pstep = 0usize;
                            while pstep < k_s {
                                let k = k_s - 1usize - pstep;
                                let p = plane_shuffle(p0, k as u32) as usize;
                                if p != k && p < k_s {
                                    let yk = plane_shuffle(y0, k as u32);
                                    let yp = plane_shuffle(y0, p as u32);
                                    if lane == k {
                                        y0 = yp;
                                    } else if lane == p {
                                        y0 = yk;
                                    }
                                }
                                pstep += 1;
                            }
                        }
                    }
                    if lane < k_s {
                        y[y_base + lane] = y0;
                    }
                }
            } else {
                // 32 < k_s <= 64: 2 elements per lane (`lane` and `r1 = lane + 32`).
                let r1 = lane + 32usize;
                let has1 = r1 < k_s;
                let mut y0 = y[y_base + lane];
                let mut y1 = if has1 { y[y_base + r1] } else { zero };

                let mut off_r0 = 0usize;
                while off_r0 < m_off {
                    let gr = off_r0 + lane;
                    let x_val = if gr < m_off {
                        let g_row = snode_rows[row_off + k_s + gr] as usize;
                        y[y_col + g_row]
                    } else {
                        zero
                    };
                    let mut chunk = m_off - off_r0;
                    if chunk > 32usize {
                        chunk = 32usize;
                    }
                    let mut rr = 0usize;
                    while rr + 4usize <= chunk {
                        let xv0 = plane_shuffle(x_val, rr as u32);
                        let xv1 = plane_shuffle(x_val, (rr + 1usize) as u32);
                        let xv2 = plane_shuffle(x_val, (rr + 2usize) as u32);
                        let xv3 = plane_shuffle(x_val, (rr + 3usize) as u32);
                        let r = off_r0 + rr;
                        if comptime!(!is_trans) {
                            let u_col = u_off + r * k_s;
                            y0 -= u_values[u_col + lane] * xv0
                                + u_values[u_col + k_s + lane] * xv1
                                + u_values[u_col + 2usize * k_s + lane] * xv2
                                + u_values[u_col + 3usize * k_s + lane] * xv3;
                            if has1 {
                                y1 -= u_values[u_col + r1] * xv0
                                    + u_values[u_col + k_s + r1] * xv1
                                    + u_values[u_col + 2usize * k_s + r1] * xv2
                                    + u_values[u_col + 3usize * k_s + r1] * xv3;
                            }
                        } else {
                            let row_r = l_off + k_s + r;
                            let b0 = row_r + lane * m_s;
                            y0 -= l_values[b0] * xv0
                                + l_values[b0 + 1usize] * xv1
                                + l_values[b0 + 2usize] * xv2
                                + l_values[b0 + 3usize] * xv3;
                            if has1 {
                                let b1 = row_r + r1 * m_s;
                                y1 -= l_values[b1] * xv0
                                    + l_values[b1 + 1usize] * xv1
                                    + l_values[b1 + 2usize] * xv2
                                    + l_values[b1 + 3usize] * xv3;
                            }
                        }
                        rr += 4usize;
                    }
                    while rr < chunk {
                        let xv = plane_shuffle(x_val, rr as u32);
                        let r = off_r0 + rr;
                        if comptime!(!is_trans) {
                            let u_col = u_off + r * k_s;
                            y0 -= u_values[u_col + lane] * xv;
                            if has1 {
                                y1 -= u_values[u_col + r1] * xv;
                            }
                        } else {
                            let row_r = l_off + k_s + r;
                            y0 -= l_values[row_r + lane * m_s] * xv;
                            if has1 {
                                y1 -= l_values[row_r + r1 * m_s] * xv;
                            }
                        }
                        rr += 1;
                    }
                    off_r0 += 32usize;
                }

                if comptime!(!is_trans) {
                    let inv_d0 = one / l_values[l_off + lane + lane * m_s];
                    let inv_d1 = if has1 {
                        one / l_values[l_off + r1 + r1 * m_s]
                    } else {
                        zero
                    };
                    let hi_n = k_s - 32usize;
                    let mut step = 0usize;
                    while step < hi_n {
                        let col = k_s - 1usize - step;
                        if r1 == col {
                            y1 *= inv_d1;
                        }
                        let yc = plane_shuffle(y1, (col - 32usize) as u32);
                        let col_base = l_off + col * m_s;
                        y0 -= l_values[col_base + lane] * yc;
                        if r1 < col {
                            y1 -= l_values[col_base + r1] * yc;
                        }
                        step += 1;
                    }
                    let mut step2 = 0usize;
                    while step2 < 32usize {
                        let col = 31usize - step2;
                        if lane == col {
                            y0 *= inv_d0;
                        }
                        let yc = plane_shuffle(y0, col as u32);
                        if lane < col {
                            y0 -= l_values[l_off + lane + col * m_s] * yc;
                        }
                        step2 += 1;
                    }
                } else {
                    let hi_n = k_s - 32usize;
                    let mut step = 0usize;
                    while step < hi_n {
                        let col = k_s - 1usize - step;
                        let yc = plane_shuffle(y1, (col - 32usize) as u32);
                        y0 -= l_values[l_off + col + lane * m_s] * yc;
                        if r1 < col {
                            y1 -= l_values[l_off + col + r1 * m_s] * yc;
                        }
                        step += 1;
                    }
                    let mut step2 = 0usize;
                    while step2 < 32usize {
                        let col = 31usize - step2;
                        let yc = plane_shuffle(y0, col as u32);
                        if lane < col {
                            y0 -= l_values[l_off + col + lane * m_s] * yc;
                        }
                        step2 += 1;
                    }
                    let p0 = pivots[c0 + lane];
                    let p1 = if has1 { pivots[c0 + r1] } else { r1 as u32 };
                    let has_swap = plane_max(if p0 != lane as u32 || p1 != r1 as u32 {
                        1u32
                    } else {
                        0u32
                    }) != 0u32;
                    if has_swap {
                        let mut pstep = 0usize;
                        while pstep < k_s {
                            let k = k_s - 1usize - pstep;
                            let p = if k < 32usize {
                                plane_shuffle(p0, k as u32) as usize
                            } else {
                                plane_shuffle(p1, (k - 32usize) as u32) as usize
                            };
                            if p != k && p < k_s {
                                let yk = if k < 32usize {
                                    plane_shuffle(y0, k as u32)
                                } else {
                                    plane_shuffle(y1, (k - 32usize) as u32)
                                };
                                let yp = if p < 32usize {
                                    plane_shuffle(y0, p as u32)
                                } else {
                                    plane_shuffle(y1, (p - 32usize) as u32)
                                };
                                if lane == k {
                                    y0 = yp;
                                } else if r1 == k {
                                    y1 = yp;
                                }
                                if lane == p {
                                    y0 = yk;
                                } else if r1 == p {
                                    y1 = yk;
                                }
                            }
                            pstep += 1;
                        }
                    }
                }

                y[y_base + lane] = y0;
                if has1 {
                    y[y_base + r1] = y1;
                }
            }

            ni += 8usize;
        }

        if comptime!(need_storage_sync) {
            sync_storage();
        }
        sync_cube();
        bstep += 1;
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

struct LuParentExtendDev {
    parent_meta: Handle,
    child_ids: Handle,
    num_parents: usize,
    num_children: usize,
}

struct LuExtendBatchDev {
    tiles: Handle,
    num_tiles: usize,
}

struct LuFwdGatherDev {
    target_rows: Handle,
    row_ptr: Handle,
    src_indices: Handle,
    num_targets: usize,
    total_srcs: usize,
}

struct DeviceLuSubtreeSchedule {
    num_subtrees: usize,
    nodes_base: usize,
    children_base: usize,
    tables_len: usize,
    subtree_tables: Handle,
    max_k: usize,
    max_moff: usize,
}

struct DeviceLuSolveSubtreeSchedule {
    num_subtrees: usize,
    solve_nodes_base: usize,
    solve_tables_len: usize,
    subtree_solve_tables: Handle,
    fwd_gather: LuFwdGatherDev,
}

struct LuBlockedStepDev {
    j0: usize,
    ext_panel: Option<LuExtStepPanelDev>,
    panel_ids: Handle,
    num_panels: usize,
    swp_trsm_tiles: Handle,
    num_swp_trsm_tiles: usize,
    smem_finish_ids: Handle,
    num_smem_finish: usize,
    smem_finish_cols: usize,
}

struct LuSmallExtPanelDev {
    num_snodes: usize,
    children_base: usize,
    tables_len: usize,
    tables: Handle,
    num_threads: usize,
    fuse_schur: bool,
    max_k: usize,
}

struct LuExtSmemPanelDev {
    num_snodes: usize,
    children_base: usize,
    tables_len: usize,
    tables: Handle,
    smem_cols: usize,
    fuse_offdiag: bool,
}

struct LuExtStepPanelDev {
    num_snodes: usize,
    children_base: usize,
    tables_len: usize,
    tables: Handle,
}

struct LuLevelDev {
    zero_chunks: Handle,
    num_zero_chunks: usize,
    extend_small: Option<LuParentExtendDev>,
    extend_large_batches: Vec<LuExtendBatchDev>,
    small_ext_panel: Option<LuSmallExtPanelDev>,
    ext_smem_panel: Option<LuExtSmemPanelDev>,
    ext_root_panel: Option<LuExtStepPanelDev>,
    small_snodes: Handle,
    num_small_snodes: usize,
    small_panel_threads: usize,
    smem_panel_snodes: Handle,
    num_smem_panel_snodes: usize,
    smem_panel_cols: usize,
    step_nb: usize,
    step_panel_stride: usize,
    blocked_steps: Vec<LuBlockedStepDev>,
    blocked_snodes: Handle,
    num_blocked_snodes: usize,
    blocked_offdiag_tiles: Handle,
    num_blocked_offdiag_tiles: usize,
    blocked_offdiag_max_k: usize,
    large_snodes: Vec<(usize, bool)>,
    batched_schur16_tasks: Handle,
    num_batched_schur16_tasks: usize,
    batched_schur_tasks: Handle,
    num_batched_schur_tasks: usize,
    batched_schur64_tasks: Handle,
    num_batched_schur64_tasks: usize,
    large_schur_snodes: Vec<(usize, bool)>,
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

struct LuApexSolvePlan {
    num_apex_levels: usize,
    apex_tables: Handle,
    apex_tables_len: usize,
    node_meta_base: usize,
    pull_ptr_base: usize,
    pull_src_base: usize,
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
    cb_total_elems: usize,
    pub(crate) pivots: Handle,
    status_buf: Handle,
    y_work: Handle,
    fwd_work: Handle,
    max_fwd_work_len: usize,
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
    lu_init_src: Option<(Handle, Handle)>,
    subtree: Option<DeviceLuSubtreeSchedule>,
    solve_subtree: Option<DeviceLuSolveSubtreeSchedule>,
    solve_level_offset: usize,
    solve_fast_fused: bool,
    solve_root_fused: bool,
    solve_root_ids: Option<(Handle, usize)>,
    solve_apex: Option<LuApexSolvePlan>,
    fwd_pull_tables: Handle,
    fwd_pull_ptr_base: usize,
    fwd_pull_src_base: usize,
    fwd_pull_tables_len: usize,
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
        let num_levels = sym.level_snodes.len();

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
        let lu_init_src = if (sym.l_total_elems > 0 || symbolic.u_total_elems > 0)
            && sym.l_total_elems <= 2_000_000
            && symbolic.u_total_elems <= 2_000_000
        {
            let mut l_tbl = vec![0xffff_ffffu32; sym.l_total_elems.max(1)];
            let mut u_tbl = vec![0xffff_ffffu32; symbolic.u_total_elems.max(1)];
            let mut unique = true;
            for (&src, &dst) in symbolic.a_to_l_src.iter().zip(symbolic.a_to_l_dst.iter()) {
                let d = dst as usize;
                if d >= sym.l_total_elems || l_tbl[d] != 0xffff_ffffu32 {
                    unique = false;
                    break;
                }
                l_tbl[d] = src;
            }
            if unique {
                for (&src, &dst) in symbolic.a_to_u_src.iter().zip(symbolic.a_to_u_dst.iter()) {
                    let d = dst as usize;
                    if d >= symbolic.u_total_elems || u_tbl[d] != 0xffff_ffffu32 {
                        unique = false;
                        break;
                    }
                    u_tbl[d] = src;
                }
            }
            if unique {
                Some((
                    upload_u32_slice(client, &l_tbl),
                    upload_u32_slice(client, &u_tbl),
                ))
            } else {
                None
            }
        } else {
            None
        };

        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane_32 = use_plane_raw && num_warps == 8;
        let (solve_max_nodes, solve_min_roots) = (16usize, 200usize);
        let (fact_max_nodes, fact_min_roots) = (LU_SUBTREE_MAX_NODES, LU_SUBTREE_MIN_ROOTS);

        // Reconstruct supernode levels, parent/children links, and CB touch flags.
        let mut snode_level = vec![0usize; num_snodes];
        for (lvl, nodes) in sym.level_snodes.iter().enumerate() {
            for &s in nodes {
                snode_level[s] = lvl;
            }
        }
        let mut cb_touched = vec![false; num_snodes];
        let mut snode_parent = vec![usize::MAX; num_snodes];
        let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); num_snodes];
        for lvl_batches in &sym.level_extend_batches {
            for batch in lvl_batches {
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c = c_u32 as usize;
                    let p = p_u32 as usize;
                    snode_parent[c] = p;
                    children_of[p].push(c);
                    let cm = &sym.snodes[c];
                    let c_moff = cm.nrows - cm.ncols;
                    if c_moff > 0 {
                        let pm_ncols = sym.snodes[p].ncols;
                        let rel =
                            &sym.child_rel_maps_flat[cm.rel_map_offset..cm.rel_map_offset + c_moff];
                        if rel.iter().any(|&r| (r as usize) >= pm_ncols) {
                            cb_touched[p] = true;
                        }
                    }
                }
            }
        }

        // Choose largest bottom cutoff K in 2..num_levels where every node in 0..K fits the
        // 1-warp subtree factorize kernel (`ncols <= 32, m_off <= 64`) and separately a deeper
        // solve-only cutoff `best_k_solve` (`ncols <= 32`, no `m_off` cap) since solve has no
        // Schur complement or CB workspace.
        let mut best_k = 0usize;
        let mut best_k_solve = 0usize;
        if num_levels >= 3 {
            let mut sub_size = vec![0usize; num_snodes];
            let mut fact_open = true;
            for k_cand in 2..num_levels {
                let lvl_cols_ok = sym.level_snodes[k_cand - 1]
                    .iter()
                    .all(|&s| sym.snodes[s].ncols <= LU_SMALL_SNODE_COLS);
                if !lvl_cols_ok {
                    break;
                }
                if k_cand == 2 {
                    let lvl0_cols_ok = sym.level_snodes[0]
                        .iter()
                        .all(|&s| sym.snodes[s].ncols <= LU_SMALL_SNODE_COLS);
                    if !lvl0_cols_ok {
                        break;
                    }
                }
                if fact_open {
                    let lvl_moff_ok = sym.level_snodes[k_cand - 1].iter().all(|&s| {
                        let sm = &sym.snodes[s];
                        (sm.nrows - sm.ncols) <= LU_SMALL_CB_MOFF
                    }) && (k_cand > 2
                        || sym.level_snodes[0].iter().all(|&s| {
                            let sm = &sym.snodes[s];
                            (sm.nrows - sm.ncols) <= LU_SMALL_CB_MOFF
                        }));
                    if !lvl_moff_ok {
                        fact_open = false;
                    }
                }
                let start_l = if k_cand == 2 { 0 } else { k_cand - 1 };
                for l in start_l..k_cand {
                    for &s in &sym.level_snodes[l] {
                        let mut sz = 1usize;
                        for &c in &children_of[s] {
                            sz += sub_size[c];
                        }
                        sub_size[s] = sz;
                    }
                }
                let mut num_roots = 0usize;
                let mut max_sub_nodes = 0usize;
                for l in 0..k_cand {
                    for &s in &sym.level_snodes[l] {
                        let p = snode_parent[s];
                        if p == usize::MAX || snode_level[p] >= k_cand {
                            num_roots += 1;
                            if sub_size[s] > max_sub_nodes {
                                max_sub_nodes = sub_size[s];
                            }
                        }
                    }
                }
                if fact_open && num_roots >= fact_min_roots && max_sub_nodes <= fact_max_nodes {
                    best_k = k_cand;
                    best_k_solve = best_k_solve.max(k_cand);
                } else {
                    fact_open = false;
                }
                if num_roots >= solve_min_roots && max_sub_nodes <= solve_max_nodes {
                    best_k_solve = k_cand;
                } else if !fact_open {
                    break;
                }
            }
        }

        let mut scratch_elems = 0usize;
        let subtree = if best_k >= 2 {
            let mut subtrees_raw: Vec<(usize, usize, Vec<usize>)> = Vec::new();
            for l in 0..best_k {
                for &r in &sym.level_snodes[l] {
                    let p = snode_parent[r];
                    if p == usize::MAX || snode_level[p] >= best_k {
                        let mut post = Vec::new();
                        let mut stack: Vec<(usize, bool)> = vec![(r, false)];
                        while let Some((u, expanded)) = stack.pop() {
                            if expanded {
                                post.push(u);
                            } else {
                                stack.push((u, true));
                                for &c in children_of[u].iter().rev() {
                                    stack.push((c, false));
                                }
                            }
                        }
                        let work: usize = post
                            .iter()
                            .map(|&s| {
                                let sm = &sym.snodes[s];
                                sm.ncols * sm.nrows * sm.nrows
                            })
                            .sum();
                        subtrees_raw.push((work, r, post));
                    }
                }
            }
            subtrees_raw.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

            let num_subtrees = subtrees_raw.len();
            let mut subtree_ranges_flat = Vec::<u32>::with_capacity(num_subtrees * 2);
            let mut subtree_nodes_flat = Vec::<u32>::new();
            let mut subtree_children_flat = Vec::<u32>::new();
            let scratch_base = sym.cb_workspace_elems;
            let mut scratch_cursor = 0usize;
            let mut local_cb_off = vec![0usize; num_snodes];
            let mut local_cb_cap = vec![0usize; num_snodes];

            for (_, r, post) in &subtrees_raw {
                let mut free_slots: Vec<(usize, usize)> = Vec::new();
                let mut local_peak = 0usize;
                let node_start = (subtree_nodes_flat.len() / 4) as u32;

                for &u in post {
                    let um = &sym.snodes[u];
                    let m_off = um.nrows - um.ncols;
                    let dst_cb_off = if u == *r {
                        um.cb_offset
                    } else if m_off > 0 {
                        let need = m_off * m_off;
                        let slot = if let Some(pos) =
                            free_slots.iter().position(|&(_, cap)| cap >= need)
                        {
                            free_slots.swap_remove(pos)
                        } else {
                            let off = local_peak;
                            local_peak += need;
                            (off, need)
                        };
                        let abs_off = scratch_base + scratch_cursor + slot.0;
                        local_cb_off[u] = abs_off;
                        local_cb_cap[u] = slot.1;
                        abs_off
                    } else {
                        0usize
                    };

                    let c_start = subtree_children_flat.len() / 2;
                    for &c in &children_of[u] {
                        let cm = &sym.snodes[c];
                        if cm.nrows > cm.ncols {
                            subtree_children_flat.push(c as u32);
                            subtree_children_flat.push(local_cb_off[c] as u32);
                        }
                    }
                    let c_end = subtree_children_flat.len() / 2;

                    // Free children's scratch slots after recording them so `u` never aliases them.
                    for &c in &children_of[u] {
                        if local_cb_cap[c] > 0 {
                            let rel_off = local_cb_off[c] - (scratch_base + scratch_cursor);
                            free_slots.push((rel_off, local_cb_cap[c]));
                            local_cb_cap[c] = 0;
                        }
                    }

                    let w1 = (c_start as u32) | if cb_touched[u] { 0x8000_0000u32 } else { 0u32 };
                    subtree_nodes_flat.push(u as u32);
                    subtree_nodes_flat.push(w1);
                    subtree_nodes_flat.push(c_end as u32);
                    subtree_nodes_flat.push(dst_cb_off as u32);
                }

                let node_end = (subtree_nodes_flat.len() / 4) as u32;
                subtree_ranges_flat.push(node_start);
                subtree_ranges_flat.push(node_end);
                scratch_cursor += local_peak;
            }

            scratch_elems = scratch_cursor;

            let nodes_base = subtree_ranges_flat.len();
            let children_base = nodes_base + subtree_nodes_flat.len();
            let mut tables_flat = Vec::with_capacity(children_base + subtree_children_flat.len());
            tables_flat.extend_from_slice(&subtree_ranges_flat);
            tables_flat.extend_from_slice(&subtree_nodes_flat);
            tables_flat.extend_from_slice(&subtree_children_flat);
            let tables_len = tables_flat.len().max(1);
            let subtree_tables = upload_u32_slice(client, &tables_flat);

            let mut st_max_k = 0usize;
            let mut st_max_moff = 0usize;
            for l in 0..best_k {
                for &s in &sym.level_snodes[l] {
                    let sm = &sym.snodes[s];
                    st_max_k = st_max_k.max(sm.ncols);
                    st_max_moff = st_max_moff.max(sm.nrows - sm.ncols);
                }
            }
            let max_k = if st_max_k <= 16 {
                16usize
            } else {
                LU_SMALL_SNODE_COLS
            };
            let max_moff = if st_max_moff <= LU_SMALL_SNODE_COLS {
                LU_SMALL_SNODE_COLS
            } else {
                LU_SMALL_CB_MOFF
            };

            Some(DeviceLuSubtreeSchedule {
                num_subtrees,
                nodes_base,
                children_base,
                tables_len,
                subtree_tables,
                max_k,
                max_moff,
            })
        } else {
            None
        };

        let mut subtree_bnd_len = 0usize;
        let mut subtree_bnd_by_target: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let solve_subtree = if best_k_solve >= 2 {
            let mut subtrees_raw: Vec<(usize, usize, Vec<usize>)> = Vec::new();
            for l in 0..best_k_solve {
                for &r in &sym.level_snodes[l] {
                    let p = snode_parent[r];
                    if p == usize::MAX || snode_level[p] >= best_k_solve {
                        let mut post = Vec::new();
                        let mut stack: Vec<(usize, bool)> = vec![(r, false)];
                        while let Some((u, expanded)) = stack.pop() {
                            if expanded {
                                post.push(u);
                            } else {
                                stack.push((u, true));
                                for &c in children_of[u].iter().rev() {
                                    stack.push((c, false));
                                }
                            }
                        }
                        let work: usize = post
                            .iter()
                            .map(|&s| {
                                let sm = &sym.snodes[s];
                                sm.ncols * sm.nrows
                            })
                            .sum();
                        subtrees_raw.push((work, r, post));
                    }
                }
            }
            subtrees_raw.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

            let num_subtrees = subtrees_raw.len();
            let mut solve_ranges_flat = Vec::<u32>::with_capacity(num_subtrees * 2);
            let mut solve_nodes_flat = Vec::<u32>::new();
            let mut bnd_by_target: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            let mut bnd_cursor = 0usize;

            for (_, r, post) in &subtrees_raw {
                let solve_start = (solve_nodes_flat.len() / 3) as u32;
                let sr = &sym.snodes[*r];
                let t_col_max = sr.col_start + sr.ncols;

                for &u in post {
                    let um = &sym.snodes[u];
                    let off_rows =
                        &sym.snode_rows_flat[um.row_offset + um.ncols..um.row_offset + um.nrows];
                    let internal_count =
                        off_rows.partition_point(|&row| (row as usize) < t_col_max);
                    let bnd_off = bnd_cursor;
                    for &g_row in &off_rows[internal_count..] {
                        bnd_by_target
                            .entry(g_row)
                            .or_default()
                            .push(bnd_cursor as u32);
                        bnd_cursor += 1;
                    }
                    solve_nodes_flat.push(u as u32);
                    solve_nodes_flat.push(internal_count as u32);
                    solve_nodes_flat.push(bnd_off as u32);
                }

                let solve_end = (solve_nodes_flat.len() / 3) as u32;
                solve_ranges_flat.push(solve_start);
                solve_ranges_flat.push(solve_end);
            }

            subtree_bnd_len = bnd_cursor;
            let solve_nodes_base = solve_ranges_flat.len();
            let mut solve_tables_flat =
                Vec::with_capacity(solve_nodes_base + solve_nodes_flat.len());
            solve_tables_flat.extend_from_slice(&solve_ranges_flat);
            solve_tables_flat.extend_from_slice(&solve_nodes_flat);
            let solve_tables_len = solve_tables_flat.len().max(1);
            let subtree_solve_tables = upload_u32_slice(client, &solve_tables_flat);

            let mut target_rows = Vec::with_capacity(bnd_by_target.len());
            let mut row_ptr = Vec::with_capacity(bnd_by_target.len() + 1);
            let mut src_indices = Vec::with_capacity(bnd_cursor);
            row_ptr.push(0u32);
            for (&row, srcs) in &bnd_by_target {
                target_rows.push(row);
                src_indices.extend_from_slice(srcs);
                row_ptr.push(src_indices.len() as u32);
            }
            subtree_bnd_by_target = bnd_by_target;
            let fwd_gather = LuFwdGatherDev {
                num_targets: target_rows.len(),
                total_srcs: src_indices.len(),
                target_rows: upload_u32_slice(client, &target_rows),
                row_ptr: upload_u32_slice(client, &row_ptr),
                src_indices: upload_u32_slice(client, &src_indices),
            };

            Some(DeviceLuSolveSubtreeSchedule {
                num_subtrees,
                solve_nodes_base,
                solve_tables_len,
                subtree_solve_tables,
                fwd_gather,
            })
        } else {
            None
        };

        let start_lvl = if subtree.is_some() { best_k } else { 0 };
        let solve_start_lvl = if solve_subtree.is_some() {
            best_k_solve
        } else {
            0
        };
        let solve_level_offset = solve_start_lvl.saturating_sub(start_lvl);
        let cb_total_elems = (sym.cb_workspace_elems + scratch_elems).max(1);

        let l_bytes = sym.l_total_elems.max(1) * size_of::<F>();
        let u_bytes = symbolic.u_total_elems.max(1) * size_of::<F>();
        let cb_bytes = cb_total_elems * size_of::<F>();
        let piv_bytes = n.max(1) * size_of::<u32>();
        let y_bytes = n.max(1) * size_of::<F>();

        let l_values = client.empty(l_bytes);
        let u_values = client.empty(u_bytes);
        let cb_workspace = client.empty(cb_bytes);
        let pivots = client.empty(piv_bytes);
        let status_buf = client.create_from_slice(i32::as_bytes(&[0i32]));
        let y_work = client.empty(y_bytes);

        let is_f32 = size_of::<F>() == 4;
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let smem_panel_cols = if is_f32 {
            if max_smem >= 48 * 1024 && use_plane_32 {
                LU_SMEM_PANEL_COLS_F32_MAX
            } else if max_smem >= 42 * 1024 {
                LU_SMEM_PANEL_COLS_F32_HI
            } else if max_smem >= 20 * 1024 {
                LU_SMEM_PANEL_COLS_F32_LO
            } else {
                0
            }
        } else if max_smem >= 48 * 1024 && use_plane_32 {
            LU_SMEM_PANEL_COLS_F64_HI
        } else if max_smem >= 32 * 1024 {
            LU_SMEM_PANEL_COLS_F64_LO
        } else {
            0
        };
        let step_strip_w = if is_f32 {
            LU_STEP_STRIP_W_F32
        } else {
            LU_STEP_STRIP_W_F64
        };

        let mut levels = Vec::with_capacity(num_levels.saturating_sub(start_lvl));
        for lvl in start_lvl..num_levels {
            let lvl_snodes = &sym.level_snodes[lvl];

            // Separate parent-centric extend-add (`m_off_c <= 128`) from large (`m_off_c > 128`)
            // 16x16 tiled extend-add batches.
            let mut small_children_by_parent: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            let mut extend_large_batches = Vec::<LuExtendBatchDev>::new();
            for batch in &sym.level_extend_batches[lvl] {
                let mut large_tiles_host = Vec::<u32>::new();
                for (&c, &p) in batch.children.iter().zip(batch.parents.iter()) {
                    let cm = &sym.snodes[c as usize];
                    let m_off_c = cm.nrows - cm.ncols;
                    if m_off_c == 0 {
                        continue;
                    }
                    if m_off_c <= LU_PARENT_EXTEND_MAX_MOFF {
                        small_children_by_parent
                            .entry(p as usize)
                            .or_default()
                            .push(c);
                    } else {
                        let mut c0 = 0usize;
                        while c0 < m_off_c {
                            let mut r0 = 0usize;
                            while r0 < m_off_c {
                                large_tiles_host.push(c);
                                large_tiles_host.push(p);
                                large_tiles_host.push(r0 as u32);
                                large_tiles_host.push(c0 as u32);
                                r0 += LU_LARGE_EXTEND_TILE;
                            }
                            c0 += LU_LARGE_EXTEND_TILE;
                        }
                    }
                }
                if !large_tiles_host.is_empty() {
                    extend_large_batches.push(LuExtendBatchDev {
                        num_tiles: large_tiles_host.len() / 4,
                        tiles: upload_u32_slice(client, &large_tiles_host),
                    });
                }
            }

            let mut parent_meta_host =
                Vec::<u32>::with_capacity(small_children_by_parent.len() * 3);
            let mut child_ids_host = Vec::<u32>::new();
            let mut fused_zero_parents = vec![false; lvl_snodes.len()];
            // Map global snode id -> position in `lvl_snodes` only for fused-zero check.
            for (&p, kids) in &small_children_by_parent {
                let pm = &sym.snodes[p];
                let p_moff = pm.nrows - pm.ncols;
                let fuse_zero = cb_touched[p] && p_moff > 0 && p_moff <= LU_BATCHED_SCHUR_MAX_MOFF;
                let c_start = child_ids_host.len() as u32;
                child_ids_host.extend_from_slice(kids);
                let c_end = child_ids_host.len() as u32;
                let w0 = (p as u32) | if fuse_zero { 0x8000_0000u32 } else { 0u32 };
                parent_meta_host.push(w0);
                parent_meta_host.push(c_start);
                parent_meta_host.push(c_end);
                if fuse_zero && let Some(pos) = lvl_snodes.iter().position(|&s| s == p) {
                    fused_zero_parents[pos] = true;
                }
            }
            let extend_small = if !parent_meta_host.is_empty() {
                Some(LuParentExtendDev {
                    num_parents: parent_meta_host.len() / 3,
                    num_children: child_ids_host.len(),
                    parent_meta: upload_u32_slice(client, &parent_meta_host),
                    child_ids: upload_u32_slice(client, &child_ids_host),
                })
            } else {
                None
            };

            let mut zero_chunks_host = Vec::<u32>::new();
            let mut small_snodes_host = Vec::<u32>::new();
            let mut max_small_moff = 0usize;
            let mut smem_panel_snodes_host = Vec::<u32>::new();
            let mut stepped_snodes_host = Vec::<usize>::new();
            let mut max_stepped_k = 0usize;
            let mut blocked_snodes_host = Vec::<u32>::new();
            let mut blocked_offdiag_tiles_host = Vec::<u32>::new();
            let mut large_snodes = Vec::<(usize, bool)>::new();
            let mut schur16_tasks_host = Vec::<u32>::new();
            let mut schur_tasks_host = Vec::<u32>::new();
            let mut schur64_tasks_host = Vec::<u32>::new();
            let mut large_schur_snodes = Vec::<(usize, bool)>::new();
            let mut off_snodes_host = Vec::<u32>::new();

            let mut solve_small_host = Vec::<u32>::new();
            let mut solve_med_trsv_host = Vec::<u32>::new();
            let mut solve_huge_trsv = Vec::<usize>::new();
            let mut solve_fwd_gemv_nt_host = Vec::<u32>::new();
            let mut solve_fwd_gemv_t_host = Vec::<u32>::new();
            let mut solve_bwd_gemv_nt_host = Vec::<u32>::new();
            let mut solve_bwd_gemv_t_host = Vec::<u32>::new();
            let mut solve_non_small_snodes = Vec::<usize>::new();

            let mut level_schur32_tiles = 0usize;
            let mut level_schur64_tiles = 0usize;
            let mut has_large_batched_schur = false;
            let mut all_batched_gt_64 = true;
            let mut num_small_on_lvl = 0usize;
            let mut has_smem_panel_on_lvl = false;
            let mut num_solve_small_on_lvl = 0usize;
            let mut has_solve_med_on_lvl = false;
            for &s in lvl_snodes {
                let m = &sym.snodes[s];
                let k_s = m.ncols;
                let m_off = m.nrows - k_s;
                if k_s <= LU_SMALL_SNODE_COLS {
                    num_small_on_lvl += 1;
                } else if k_s <= smem_panel_cols {
                    has_smem_panel_on_lvl = true;
                }
                if k_s <= LU_SMALL_SNODE_COLS && m_off <= LU_SOLVE_SMALL_MAX_MOFF {
                    num_solve_small_on_lvl += 1;
                } else if k_s <= LU_SOLVE_MED_MAX_COLS {
                    has_solve_med_on_lvl = true;
                }
                if k_s <= LU_BLOCKED_MAX_COLS && m_off > 0 && m_off <= LU_BATCHED_SCHUR_MAX_MOFF {
                    let t32 = m_off.div_ceil(LU_SCHUR_TILE);
                    level_schur32_tiles += t32 * t32;
                    if m_off > LU_SCHUR64_TILE {
                        let tiles = m_off.div_ceil(LU_SCHUR64_TILE);
                        level_schur64_tiles += tiles * tiles;
                        if m_off > 256 {
                            has_large_batched_schur = true;
                        }
                    } else {
                        all_batched_gt_64 = false;
                    }
                }
            }
            let promote_small_panel =
                has_smem_panel_on_lvl && num_small_on_lvl > 0 && num_small_on_lvl <= 16;
            let promote_solve_small =
                has_solve_med_on_lvl && num_solve_small_on_lvl > 0 && num_solve_small_on_lvl <= 16;
            let use_schur64_lvl =
                has_large_batched_schur || (level_schur64_tiles >= 64 && all_batched_gt_64);
            let schur16_t32_cap = if is_f32 { 256usize } else { 384usize };
            let use_schur16_lvl = !use_schur64_lvl && level_schur32_tiles <= schur16_t32_cap;

            for (pos, &s) in lvl_snodes.iter().enumerate() {
                let m = &sym.snodes[s];
                let k_s = m.ncols;
                let m_off = m.nrows - k_s;
                let overwrite_cb = !cb_touched[s];
                if m_off > 0 {
                    off_snodes_host.push(s as u32);
                    if cb_touched[s] && !fused_zero_parents[pos] {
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
                }
                if k_s <= LU_SMALL_SNODE_COLS && !promote_small_panel {
                    small_snodes_host.push(s as u32);
                    max_small_moff = max_small_moff.max(m_off);
                    if m_off > 0 {
                        if m_off <= LU_BATCHED_SCHUR_MAX_MOFF {
                            let s_word =
                                (s as u32) | if overwrite_cb { 0x8000_0000u32 } else { 0u32 };
                            if use_schur64_lvl && m_off > LU_SCHUR64_TILE {
                                let tiles = m_off.div_ceil(LU_SCHUR64_TILE);
                                for tr in 0..tiles {
                                    for tc in 0..tiles {
                                        schur64_tasks_host.push(s_word);
                                        schur64_tasks_host.push(tr as u32);
                                        schur64_tasks_host.push(tc as u32);
                                    }
                                }
                            } else if use_schur16_lvl {
                                let tiles = m_off.div_ceil(LU_SCHUR16_TILE);
                                for tr in 0..tiles {
                                    for tc in 0..tiles {
                                        schur16_tasks_host.push(s_word);
                                        schur16_tasks_host.push(tr as u32);
                                        schur16_tasks_host.push(tc as u32);
                                    }
                                }
                            } else {
                                let tiles = m_off.div_ceil(LU_SCHUR_TILE);
                                for tr in 0..tiles {
                                    for tc in 0..tiles {
                                        schur_tasks_host.push(s_word);
                                        schur_tasks_host.push(tr as u32);
                                        schur_tasks_host.push(tc as u32);
                                    }
                                }
                            }
                        } else {
                            large_schur_snodes.push((s, overwrite_cb));
                        }
                    }
                } else {
                    solve_non_small_snodes.push(s);
                    if k_s <= LU_BLOCKED_MAX_COLS {
                        if k_s <= smem_panel_cols {
                            smem_panel_snodes_host.push(s as u32);
                        } else if smem_panel_cols > 0 {
                            stepped_snodes_host.push(s);
                            max_stepped_k = max_stepped_k.max(k_s);
                        } else {
                            blocked_snodes_host.push(s as u32);
                        }
                        if m_off > 0 {
                            let mut off = 0usize;
                            while off < m_off {
                                blocked_offdiag_tiles_host.push(s as u32);
                                blocked_offdiag_tiles_host.push(off as u32);
                                blocked_offdiag_tiles_host.push((s as u32) | 0x8000_0000u32);
                                blocked_offdiag_tiles_host.push(off as u32);
                                off += LU_OFFDIAG_TILE;
                            }
                            if m_off <= LU_BATCHED_SCHUR_MAX_MOFF {
                                let s_word =
                                    (s as u32) | if overwrite_cb { 0x8000_0000u32 } else { 0u32 };
                                if use_schur64_lvl && m_off > LU_SCHUR64_TILE {
                                    let tiles = m_off.div_ceil(LU_SCHUR64_TILE);
                                    for tr in 0..tiles {
                                        for tc in 0..tiles {
                                            schur64_tasks_host.push(s_word);
                                            schur64_tasks_host.push(tr as u32);
                                            schur64_tasks_host.push(tc as u32);
                                        }
                                    }
                                } else if use_schur16_lvl {
                                    let tiles = m_off.div_ceil(LU_SCHUR16_TILE);
                                    for tr in 0..tiles {
                                        for tc in 0..tiles {
                                            schur16_tasks_host.push(s_word);
                                            schur16_tasks_host.push(tr as u32);
                                            schur16_tasks_host.push(tc as u32);
                                        }
                                    }
                                } else {
                                    let tiles = m_off.div_ceil(LU_SCHUR_TILE);
                                    for tr in 0..tiles {
                                        for tc in 0..tiles {
                                            schur_tasks_host.push(s_word);
                                            schur_tasks_host.push(tr as u32);
                                            schur_tasks_host.push(tc as u32);
                                        }
                                    }
                                }
                            } else {
                                large_schur_snodes.push((s, overwrite_cb));
                            }
                        }
                    } else {
                        large_snodes.push((s, overwrite_cb));
                    }
                }

                // Solve classification for `nrhs <= LU_SOLVE_BATCHED_MAX_NRHS`.
                if k_s <= LU_SMALL_SNODE_COLS
                    && m_off <= LU_SOLVE_SMALL_MAX_MOFF
                    && !promote_solve_small
                {
                    solve_small_host.push(s as u32);
                } else {
                    let fused_med_gemv =
                        k_s <= LU_SOLVE_MED_MAX_COLS && m_off <= LU_SOLVE_MED_FUSE_MAX_MOFF;
                    if k_s <= LU_SOLVE_MED_MAX_COLS {
                        solve_med_trsv_host.push(s as u32);
                    } else {
                        solve_huge_trsv.push(s);
                    }
                    if m_off > 0 && !fused_med_gemv {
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
            let small_panel_threads = if max_small_moff > 64 && (is_f32 || max_smem >= 44 * 1024) {
                128
            } else if max_small_moff > 32 {
                64
            } else {
                LU_SMALL_SNODE_COLS
            };
            let small_ext_max_k = {
                let raw = small_snodes_host
                    .iter()
                    .map(|&s| sym.snodes[s as usize].ncols)
                    .max()
                    .unwrap_or(0);
                if raw <= 16 {
                    16usize
                } else if raw <= 24 {
                    24usize
                } else {
                    LU_SMALL_SNODE_COLS
                }
            };
            let small_ext_threads = if use_plane_32
                && ((is_f32 && max_smem >= 24 * 1024)
                    || (small_ext_max_k <= 16 && max_smem >= 26 * 1024)
                    || (small_ext_max_k <= 24 && max_smem >= 32 * 1024)
                    || max_smem >= 44 * 1024)
            {
                128
            } else if (is_f32 && max_smem >= 16 * 1024)
                || (small_ext_max_k <= 16 && max_smem >= 14 * 1024)
                || (small_ext_max_k <= 24 && max_smem >= 22 * 1024)
                || max_smem >= 28 * 1024
            {
                64
            } else {
                0
            };
            let mut extend_small = extend_small;
            let small_ext_panel = if small_ext_threads > 0
                && !small_snodes_host.is_empty()
                && small_snodes_host.len() == lvl_snodes.len()
                && extend_large_batches.is_empty()
                && zero_chunks_host.is_empty()
                && large_schur_snodes.is_empty()
            {
                let num_s = small_snodes_host.len();
                let fuse_schur = if is_f32 {
                    max_small_moff <= LU_SMALL_CB_MOFF
                        || (small_ext_max_k <= 16
                            && small_ext_threads >= 128
                            && num_s >= 48
                            && max_small_moff <= LU_SMALL_CB_MOFF_K16)
                } else {
                    max_small_moff <= LU_SMALL_CB_MOFF && (max_small_moff <= 48 || num_s >= 96)
                };
                let sep_threads =
                    if !fuse_schur && use_plane_32 && num_s <= 96 && small_ext_threads == 128 {
                        256
                    } else {
                        small_ext_threads
                    };
                let mut sep_tables = Vec::<u32>::with_capacity(num_s * 3 + child_ids_host.len());
                let mut sep_children = Vec::<u32>::with_capacity(child_ids_host.len());
                for &s_u32 in &small_snodes_host {
                    let s = s_u32 as usize;
                    let c_start = sep_children.len() as u32;
                    if let Some(kids) = small_children_by_parent.get(&s) {
                        sep_children.extend_from_slice(kids);
                    }
                    let c_end = sep_children.len() as u32;
                    let w0 = s_u32 | if cb_touched[s] { 0x8000_0000u32 } else { 0u32 };
                    sep_tables.push(w0);
                    sep_tables.push(c_start);
                    sep_tables.push(c_end);
                }
                let children_base = sep_tables.len();
                sep_tables.extend_from_slice(&sep_children);
                extend_small = None;
                if fuse_schur {
                    schur16_tasks_host.clear();
                    schur_tasks_host.clear();
                    schur64_tasks_host.clear();
                }
                Some(LuSmallExtPanelDev {
                    num_snodes: num_s,
                    children_base,
                    tables_len: sep_tables.len(),
                    tables: upload_u32_slice(client, &sep_tables),
                    num_threads: sep_threads,
                    fuse_schur,
                    max_k: small_ext_max_k,
                })
            } else {
                None
            };

            let build_inline_ext_tables = |snode_ids: &[u32]| -> (usize, usize, Handle) {
                let mut parent_meta = Vec::<u32>::with_capacity(snode_ids.len() * 3);
                let mut child_pairs = Vec::<u32>::new();
                let mut inline_rels = Vec::<u32>::new();
                for &s_u32 in snode_ids {
                    let s = s_u32 as usize;
                    let c_start = (child_pairs.len() / 2) as u32;
                    if let Some(kids) = small_children_by_parent.get(&s) {
                        for &c_u32 in kids {
                            let cm = &sym.snodes[c_u32 as usize];
                            let c_moff = cm.nrows - cm.ncols;
                            let rel_start = inline_rels.len() as u32;
                            inline_rels.extend_from_slice(
                                &sym.child_rel_maps_flat
                                    [cm.rel_map_offset..cm.rel_map_offset + c_moff],
                            );
                            child_pairs.push(c_u32);
                            child_pairs.push(rel_start);
                        }
                    }
                    let c_end = (child_pairs.len() / 2) as u32;
                    let w0 = s_u32 | if cb_touched[s] { 0x8000_0000u32 } else { 0u32 };
                    parent_meta.push(w0);
                    parent_meta.push(c_start);
                    parent_meta.push(c_end);
                }
                let children_base = parent_meta.len();
                let rels_base = children_base + child_pairs.len();
                for pair in child_pairs.as_chunks_mut::<2>().0 {
                    pair[1] += rels_base as u32;
                }
                let mut tables = Vec::<u32>::with_capacity(rels_base + inline_rels.len());
                tables.extend_from_slice(&parent_meta);
                tables.extend_from_slice(&child_pairs);
                tables.extend_from_slice(&inline_rels);
                let tlen = tables.len().max(1);
                (children_base, tlen, upload_u32_slice(client, &tables))
            };

            let choose_smem_cols = |max_k: usize| -> usize {
                let lo = if is_f32 {
                    LU_SMEM_PANEL_COLS_F32_LO
                } else {
                    LU_SMEM_PANEL_COLS_F64_LO
                };
                if max_k <= lo && lo <= smem_panel_cols {
                    lo
                } else {
                    smem_panel_cols
                }
            };

            let ext_smem_panel = if small_ext_panel.is_none()
                && smem_panel_cols > 0
                && !smem_panel_snodes_host.is_empty()
                && smem_panel_snodes_host.len() == lvl_snodes.len()
                && extend_small.is_some()
                && extend_large_batches.is_empty()
                && zero_chunks_host.is_empty()
            {
                let num_s = smem_panel_snodes_host.len();
                let max_k = smem_panel_snodes_host
                    .iter()
                    .map(|&s| sym.snodes[s as usize].ncols)
                    .max()
                    .unwrap_or(0);
                let sc = choose_smem_cols(max_k);
                // Keep multi-CTA tiled offdiag (`batched_snode_lu_blocked_offdiag_kernel`) on
                // upper levels: fusing 96-128 row/col TRSMs onto 1-4 CTAs serializes across SMs.
                let fuse_offdiag = false;
                let (children_base, tables_len, tables) =
                    build_inline_ext_tables(&smem_panel_snodes_host);
                extend_small = None;
                smem_panel_snodes_host.clear();
                if fuse_offdiag {
                    blocked_offdiag_tiles_host.clear();
                }
                Some(LuExtSmemPanelDev {
                    num_snodes: num_s,
                    children_base,
                    tables_len,
                    tables,
                    smem_cols: sc,
                    fuse_offdiag,
                })
            } else {
                None
            };

            let root_smem_ok = if is_f32 {
                max_smem >= 22 * 1024
            } else {
                max_smem >= 40 * 1024
            };
            let ext_root_panel = if is_f32
                && small_ext_panel.is_none()
                && ext_smem_panel.is_none()
                && use_plane_32
                && root_smem_ok
                && !stepped_snodes_host.is_empty()
                && stepped_snodes_host.len() == lvl_snodes.len()
                && stepped_snodes_host.len() <= 4
                && extend_large_batches.is_empty()
                && zero_chunks_host.is_empty()
                && small_snodes_host.is_empty()
                && smem_panel_snodes_host.is_empty()
                && blocked_snodes_host.is_empty()
                && large_snodes.is_empty()
                && stepped_snodes_host.iter().all(|&s| {
                    let m = &sym.snodes[s];
                    m.ncols <= LU_EXT_ROOT_MAX_K && m.nrows == m.ncols
                }) {
                let ids_u32: Vec<u32> = stepped_snodes_host.iter().map(|&s| s as u32).collect();
                let (children_base, tables_len, tables) = build_inline_ext_tables(&ids_u32);
                extend_small = None;
                stepped_snodes_host.clear();
                Some(LuExtStepPanelDev {
                    num_snodes: ids_u32.len(),
                    children_base,
                    tables_len,
                    tables,
                })
            } else {
                None
            };

            let smem_panel_max_k = smem_panel_snodes_host
                .iter()
                .map(|&s| sym.snodes[s as usize].ncols)
                .max()
                .unwrap_or(0);
            let lvl_smem_panel_cols = choose_smem_cols(smem_panel_max_k);

            let pick_step_stride = |mk: usize| -> usize {
                if mk <= LU_STEP_PANEL_MAX_K_96 {
                    LU_STEP_PANEL_STRIDE_96
                } else if mk <= LU_STEP_PANEL_MAX_K_160 {
                    LU_STEP_PANEL_STRIDE_160
                } else {
                    LU_BLOCKED_PANEL_STRIDE
                }
            };
            let (lvl_step_nb, lvl_step_panel_stride) = if is_f32 {
                (LU_STEP_NB_F32, pick_step_stride(max_stepped_k))
            } else if use_plane_32
                && max_smem >= 48 * 1024
                && max_stepped_k <= LU_STEP_PANEL_MAX_K_160
            {
                (LU_STEP_NB_F64_MAX, pick_step_stride(max_stepped_k))
            } else if max_smem >= 44 * 1024 {
                (LU_STEP_NB_F64_HI, pick_step_stride(max_stepped_k))
            } else {
                (LU_STEP_NB_F64_LO, LU_BLOCKED_PANEL_STRIDE)
            };

            let mut blocked_steps = Vec::<LuBlockedStepDev>::new();
            if !stepped_snodes_host.is_empty() {
                let finish_cap = if !is_f32 && use_plane_32 && lvl_step_nb >= 32 {
                    40usize.min(smem_panel_cols)
                } else {
                    smem_panel_cols
                };
                let mut active = stepped_snodes_host;
                let mut j0 = 0usize;
                while !active.is_empty() {
                    let mut panel_ids = Vec::<u32>::new();
                    let mut swp_trsm_tiles = Vec::<u32>::new();
                    let mut smem_finish_ids = Vec::<u32>::new();
                    let mut smem_finish_max_rem = 0usize;
                    let mut next_active = Vec::<usize>::new();

                    for &s in &active {
                        let k_s = sym.snodes[s].ncols;
                        let n_rem = k_s - j0;
                        if n_rem <= finish_cap {
                            smem_finish_ids.push(s as u32);
                            if n_rem > smem_finish_max_rem {
                                smem_finish_max_rem = n_rem;
                            }
                        } else {
                            panel_ids.push(s as u32);
                            let mut lc = 0usize;
                            while lc < j0 {
                                swp_trsm_tiles.push((s as u32) | 0x8000_0000u32);
                                swp_trsm_tiles.push(lc as u32);
                                lc += 128;
                            }
                            let trail = j0 + lvl_step_nb;
                            let mut rc = trail;
                            while rc < k_s {
                                swp_trsm_tiles.push(s as u32);
                                swp_trsm_tiles.push(rc as u32);
                                rc += step_strip_w;
                            }
                            next_active.push(s);
                        }
                    }

                    let (ext_panel, num_panels) = if j0 == 0
                        && small_ext_panel.is_none()
                        && ext_smem_panel.is_none()
                        && extend_small.is_some()
                        && extend_large_batches.is_empty()
                        && zero_chunks_host.is_empty()
                        && small_snodes_host.is_empty()
                        && smem_panel_snodes_host.is_empty()
                        && blocked_snodes_host.is_empty()
                        && large_snodes.is_empty()
                        && smem_finish_ids.is_empty()
                        && panel_ids.len() == lvl_snodes.len()
                    {
                        let (children_base, tables_len, tables) =
                            build_inline_ext_tables(&panel_ids);
                        extend_small = None;
                        (
                            Some(LuExtStepPanelDev {
                                num_snodes: panel_ids.len(),
                                children_base,
                                tables_len,
                                tables,
                            }),
                            0,
                        )
                    } else {
                        (None, panel_ids.len())
                    };

                    blocked_steps.push(LuBlockedStepDev {
                        j0,
                        ext_panel,
                        num_panels,
                        panel_ids: upload_u32_slice(client, &panel_ids),
                        num_swp_trsm_tiles: swp_trsm_tiles.len() / 2,
                        swp_trsm_tiles: upload_u32_slice(client, &swp_trsm_tiles),
                        num_smem_finish: smem_finish_ids.len(),
                        smem_finish_ids: upload_u32_slice(client, &smem_finish_ids),
                        smem_finish_cols: choose_smem_cols(smem_finish_max_rem),
                    });
                    active = next_active;
                    j0 += lvl_step_nb;
                }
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
                extend_small,
                extend_large_batches,
                small_ext_panel,
                ext_smem_panel,
                ext_root_panel,
                num_small_snodes: small_snodes_host.len(),
                small_snodes: upload_u32_slice(client, &small_snodes_host),
                small_panel_threads,
                num_smem_panel_snodes: smem_panel_snodes_host.len(),
                smem_panel_snodes: upload_u32_slice(client, &smem_panel_snodes_host),
                smem_panel_cols: lvl_smem_panel_cols,
                step_nb: lvl_step_nb,
                step_panel_stride: lvl_step_panel_stride,
                blocked_steps,
                num_blocked_snodes: blocked_snodes_host.len(),
                blocked_snodes: upload_u32_slice(client, &blocked_snodes_host),
                num_blocked_offdiag_tiles: blocked_offdiag_tiles_host.len() / 2,
                blocked_offdiag_tiles: upload_u32_slice(client, &blocked_offdiag_tiles_host),
                blocked_offdiag_max_k: if (0..blocked_offdiag_tiles_host.len()).step_by(2).all(
                    |i| {
                        sym.snodes[(blocked_offdiag_tiles_host[i] & 0x7fff_ffffu32) as usize].ncols
                            <= LU_OFFDIAG_MAX_K_64
                    },
                ) {
                    LU_OFFDIAG_MAX_K_64
                } else {
                    LU_BLOCKED_MAX_COLS
                },
                large_snodes,
                num_batched_schur16_tasks: schur16_tasks_host.len() / 3,
                batched_schur16_tasks: upload_u32_slice(client, &schur16_tasks_host),
                num_batched_schur_tasks: schur_tasks_host.len() / 3,
                batched_schur_tasks: upload_u32_slice(client, &schur_tasks_host),
                num_batched_schur64_tasks: schur64_tasks_host.len() / 3,
                batched_schur64_tasks: upload_u32_slice(client, &schur64_tasks_host),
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

        let solve_levels_slice = &levels[solve_level_offset..];
        let solve_fast_fused = solve_levels_slice.iter().all(|l| {
            l.solve_huge_trsv_snodes.is_empty()
                && l.num_solve_fwd_gemv_nt_tiles == 0
                && l.num_solve_fwd_gemv_t_tiles == 0
                && l.num_solve_bwd_gemv_nt_tiles == 0
                && l.num_solve_bwd_gemv_t_tiles == 0
        });
        let (solve_root_fused, solve_root_ids) =
            if solve_fast_fused && solve_level_offset < levels.len() && num_levels > 0 {
                let top_snodes = &sym.level_snodes[num_levels - 1];
                let ok = !top_snodes.is_empty()
                    && top_snodes.iter().all(|&s| {
                        let m = &sym.snodes[s];
                        m.nrows == m.ncols && m.ncols > 0 && m.ncols <= LU_SOLVE_MED_MAX_COLS
                    });
                if ok {
                    let ids: Vec<u32> = top_snodes.iter().map(|&s| s as u32).collect();
                    let len = ids.len();
                    (true, Some((upload_u32_slice(client, &ids), len)))
                } else {
                    (false, None)
                }
            } else {
                (false, None)
            };

        let mut pull_fwd_cursor = subtree_bnd_len;
        let (
            fwd_pull_tables,
            fwd_pull_ptr_base,
            fwd_pull_src_base,
            fwd_pull_tables_len,
            solve_apex,
        ) = if solve_fast_fused {
            let mut pull_fwd_offsets = vec![0u32; num_snodes];
            let mut pull_by_row: Vec<Vec<u32>> = vec![Vec::new(); n];
            for (row_u32, srcs) in &subtree_bnd_by_target {
                let r = *row_u32 as usize;
                if r < n {
                    pull_by_row[r].extend_from_slice(srcs);
                }
            }
            for lvl in solve_start_lvl..num_levels {
                for &s in &sym.level_snodes[lvl] {
                    let m = &sym.snodes[s];
                    let m_off = m.nrows - m.ncols;
                    if m_off > 0 {
                        pull_fwd_offsets[s] = pull_fwd_cursor as u32;
                        let off_rows =
                            &sym.snode_rows_flat[m.row_offset + m.ncols..m.row_offset + m.nrows];
                        for (idx, &g_row) in off_rows.iter().enumerate() {
                            let r = g_row as usize;
                            if r < n {
                                pull_by_row[r].push((pull_fwd_cursor + idx) as u32);
                            }
                        }
                        pull_fwd_cursor += m_off;
                    }
                }
            }
            let ptr_base = pull_fwd_offsets.len();
            let mut tables = Vec::with_capacity(ptr_base + n + 1 + pull_fwd_cursor);
            tables.extend_from_slice(&pull_fwd_offsets);
            let mut src_acc = 0u32;
            tables.push(0u32);
            for srcs in &pull_by_row {
                src_acc += srcs.len() as u32;
                tables.push(src_acc);
            }
            let src_base = tables.len();
            for srcs in &pull_by_row {
                tables.extend_from_slice(srcs);
            }
            let tlen = tables.len().max(1);

            // Build fused multi-level apex solve plan (walking top-down from root).
            // Only fuse genuinely tiny upper levels where single-CTA launch savings outweigh
            // losing multi-CTA SM parallelism across sibling supernodes.
            let apex_plan =
                if solve_root_fused && num_levels >= 2 && solve_start_lvl + 1 < num_levels {
                    let is_f64 = size_of::<F>() >= 8;
                    let (max_level_snodes, max_nodes, max_cum_nnz, per_launch_budget) =
                        (8usize, 16usize, 12_000usize, 1_500usize);

                    let mut apex_start = num_levels - 1;
                    let root_snodes = &sym.level_snodes[num_levels - 1];
                    let mut cum_nodes = root_snodes.len();
                    let mut cum_nnz: usize = root_snodes
                        .iter()
                        .map(|&s| {
                            let m = &sym.snodes[s];
                            m.ncols * (m.ncols + 1) / 2
                        })
                        .sum();

                    let mut lvl = num_levels - 1;
                    while lvl > solve_start_lvl {
                        lvl -= 1;
                        let snodes = &sym.level_snodes[lvl];
                        if snodes.is_empty() {
                            apex_start = lvl;
                            continue;
                        }
                        if snodes.len() > max_level_snodes {
                            break;
                        }
                        let mut ok = true;
                        let mut has_small = false;
                        let mut has_med = false;
                        let mut lvl_nnz = 0usize;
                        let mut small_cnt = 0usize;
                        let mut max_small_nnz = 0usize;
                        let mut med_nnz = 0usize;
                        let mut max_med_nnz = 0usize;
                        let level_small_cap = if !is_f64 || snodes.len() >= 4 {
                            LU_SOLVE_APEX_SMALL_COLS
                        } else {
                            32usize
                        };
                        for &s in snodes {
                            let m = &sym.snodes[s];
                            let k = m.ncols;
                            let m_off = m.nrows - k;
                            if k == 0 || k > LU_SOLVE_MED_MAX_COLS {
                                ok = false;
                                break;
                            }
                            let node_nnz = k * (k + 1) / 2 + k * m_off;
                            if k <= level_small_cap {
                                has_small = true;
                                small_cnt += 1;
                                if node_nnz > max_small_nnz {
                                    max_small_nnz = node_nnz;
                                }
                            } else {
                                if m_off > LU_SOLVE_MED_FUSE_MAX_MOFF {
                                    ok = false;
                                    break;
                                }
                                has_med = true;
                                med_nnz += node_nnz;
                                if node_nnz > max_med_nnz {
                                    max_med_nnz = node_nnz;
                                }
                            }
                            lvl_nnz += node_nnz;
                        }
                        if !ok {
                            break;
                        }
                        // Up to 8 small supernodes run in parallel across the apex CTA's 8 warps.
                        let small_extra = if small_cnt <= 8 {
                            0usize
                        } else {
                            (small_cnt.div_ceil(8) - 1) * max_small_nnz
                        };
                        let med_extra = med_nnz.saturating_sub(max_med_nnz);
                        let extra_nnz = small_extra + med_extra;
                        let launches_saved = (if has_small { 2usize } else { 0 })
                            + (if has_med { 2usize } else { 0 });
                        if cum_nodes + snodes.len() > max_nodes
                            || cum_nnz + lvl_nnz > max_cum_nnz
                            || (snodes.len() > 1 && extra_nnz > launches_saved * per_launch_budget)
                        {
                            break;
                        }
                        cum_nodes += snodes.len();
                        cum_nnz += lvl_nnz;
                        apex_start = lvl;
                    }

                    let num_apex_levels = num_levels - apex_start;
                    if num_apex_levels >= 2 {
                        let mut level_meta: Vec<u32> = Vec::with_capacity(num_apex_levels * 3);
                        let mut node_meta: Vec<u32> = Vec::with_capacity(cum_nodes * 3);
                        let mut pull_ptrs: Vec<u32> = Vec::new();
                        let mut pull_srcs: Vec<u32> = Vec::new();
                        let mut node_cursor = 0usize;

                        for lvl_idx in apex_start..num_levels {
                            let is_root = lvl_idx + 1 == num_levels;
                            let lvl_snodes = &sym.level_snodes[lvl_idx];
                            let level_small_cap = if !is_f64 || lvl_snodes.len() >= 4 {
                                LU_SOLVE_APEX_SMALL_COLS
                            } else {
                                32usize
                            };
                            let mut smalls: Vec<usize> = Vec::new();
                            let mut meds: Vec<usize> = Vec::new();
                            for &s in lvl_snodes {
                                if !is_root && sym.snodes[s].ncols <= level_small_cap {
                                    smalls.push(s);
                                } else {
                                    meds.push(s);
                                }
                            }
                            let small_start = node_cursor as u32;
                            for &s in &smalls {
                                let m = &sym.snodes[s];
                                let ptr_off = pull_ptrs.len() as u32;
                                node_meta.push(s as u32);
                                node_meta.push(pull_fwd_offsets[s]);
                                node_meta.push(ptr_off);
                                pull_ptrs.push(pull_srcs.len() as u32);
                                for i in 0..m.ncols {
                                    pull_srcs.extend_from_slice(&pull_by_row[m.col_start + i]);
                                    pull_ptrs.push(pull_srcs.len() as u32);
                                }
                                node_cursor += 1;
                            }
                            let small_end = node_cursor as u32;
                            for &s in &meds {
                                let m = &sym.snodes[s];
                                let ptr_off = pull_ptrs.len() as u32;
                                node_meta.push(s as u32);
                                node_meta.push(pull_fwd_offsets[s]);
                                node_meta.push(ptr_off);
                                pull_ptrs.push(pull_srcs.len() as u32);
                                for i in 0..m.ncols {
                                    pull_srcs.extend_from_slice(&pull_by_row[m.col_start + i]);
                                    pull_ptrs.push(pull_srcs.len() as u32);
                                }
                                node_cursor += 1;
                            }
                            let med_end = node_cursor as u32;
                            level_meta.push(small_start);
                            level_meta.push(small_end);
                            level_meta.push(med_end);
                        }
                        if pull_srcs.is_empty() {
                            pull_srcs.push(0u32);
                        }
                        let node_meta_base = level_meta.len();
                        let pull_ptr_base = node_meta_base + node_meta.len();
                        let pull_src_base = pull_ptr_base + pull_ptrs.len();
                        let mut packed = Vec::with_capacity(pull_src_base + pull_srcs.len());
                        packed.extend_from_slice(&level_meta);
                        packed.extend_from_slice(&node_meta);
                        packed.extend_from_slice(&pull_ptrs);
                        packed.extend_from_slice(&pull_srcs);
                        let apex_tables_len = packed.len();
                        Some(LuApexSolvePlan {
                            num_apex_levels,
                            apex_tables: upload_u32_slice(client, &packed),
                            apex_tables_len,
                            node_meta_base,
                            pull_ptr_base,
                            pull_src_base,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };

            (
                upload_u32_slice(client, &tables),
                ptr_base,
                src_base,
                tlen,
                apex_plan,
            )
        } else {
            (upload_u32_slice(client, &[0u32]), 0, 0, 1, None)
        };

        let max_fwd_work_len = sym
            .max_fwd_work_len
            .max(subtree_bnd_len)
            .max(pull_fwd_cursor)
            .max(1);
        let fwd_work = client.empty(max_fwd_work_len * size_of::<F>());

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
            cb_total_elems,
            pivots,
            status_buf,
            y_work,
            fwd_work,
            max_fwd_work_len,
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
            lu_init_src,
            subtree,
            solve_subtree,
            solve_level_offset,
            solve_fast_fused,
            solve_root_fused,
            solve_root_ids,
            solve_apex,
            fwd_pull_tables,
            fwd_pull_ptr_base,
            fwd_pull_src_base,
            fwd_pull_tables_len,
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

    /// Factorize a large supernode (`ncols > LU_BLOCKED_MAX_COLS`) on `c`:
    /// blocked LU of `F_11` (`NB = 32`), row-swap + `TRSM` for `U_12`, `TRSM` for `L_21`, and
    /// `GEMM` Schur complement update `C_s = beta * C_s - L_21 * U_12` (`beta = 0` when
    /// `overwrite_cb` is set, skipping redundant CB zeroing).
    fn factorize_large_snode(&self, c: &Client, s: usize, overwrite_cb: bool, pivot_eps: F) {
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
        let cb_buf = RawBuf::new(&self.cb_workspace, self.cb_total_elems.max(1));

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

            // 4. Schur complement C_s = beta * C_s - L_21 * U_12.
            let active_lowp = if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
                self.lowp
            } else {
                None
            };
            if let Some(prec) = active_lowp {
                let beta_f32 = if overwrite_cb { 0.0f32 } else { 1.0f32 };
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
                    beta_f32,
                    cb_buf,
                    cb_off,
                    m_off,
                );
            } else {
                let beta_f = if overwrite_cb {
                    F::new(0.0)
                } else {
                    F::new(1.0)
                };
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
                    beta_f,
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

        if let Some((ref l_init_src, ref u_init_src)) = self.lu_init_src {
            let limit = l_len.max(u_len).max(1);
            let (cc, cd) = launch_config_1d(limit);
            unsafe {
                init_lu_and_status_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(scatter_vals_handle.clone(), nnz.max(1)),
                    BufferArg::from_raw_parts(l_init_src.clone(), l_len.max(1)),
                    BufferArg::from_raw_parts(u_init_src.clone(), u_len.max(1)),
                    BufferArg::from_raw_parts(self.l_values.clone(), l_len.max(1)),
                    BufferArg::from_raw_parts(self.u_values.clone(), u_len.max(1)),
                    BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                    l_len as u32,
                    u_len as u32,
                );
            }
            return;
        }

        // 1. Fused status reset + L/U buffer zeroing (1 launch instead of 3).
        let zero_limit = l_len.max(u_len).max(1);
        let (cc, cd) = launch_config_1d(zero_limit);
        unsafe {
            zero_lu_and_status_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                BufferArg::from_raw_parts(self.l_values.clone(), l_len.max(1)),
                BufferArg::from_raw_parts(self.u_values.clone(), u_len.max(1)),
                BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                l_len as u32,
                u_len as u32,
            );
        }

        // 2. Fused scatter of A (or equilibrated D_r * A * D_c) into L and U panels (1 launch).
        let n_l = self.symbolic.a_to_l_src.len();
        let n_u = self.symbolic.a_to_u_src.len();
        let scatter_limit = n_l.max(n_u);
        if scatter_limit > 0 {
            let (cc, cd) = launch_config_1d(scatter_limit);
            unsafe {
                scatter_a_to_lu_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(scatter_vals_handle.clone(), nnz.max(1)),
                    BufferArg::from_raw_parts(self.a_to_l_src_dev.clone(), n_l.max(1)),
                    BufferArg::from_raw_parts(self.a_to_l_dst_dev.clone(), n_l.max(1)),
                    BufferArg::from_raw_parts(self.a_to_u_src_dev.clone(), n_u.max(1)),
                    BufferArg::from_raw_parts(self.a_to_u_dst_dev.clone(), n_u.max(1)),
                    BufferArg::from_raw_parts(self.l_values.clone(), l_len.max(1)),
                    BufferArg::from_raw_parts(self.u_values.clone(), u_len.max(1)),
                    n_l as u32,
                    n_u as u32,
                );
            }
        }
    }

    fn factorize_interior(&self, client: &Client, pivot_eps: F, allow_multi_stream: bool) {
        let n = self.symbolic.dim();
        let sym = &self.symbolic.sym;
        let l_len = sym.l_total_elems;
        let u_len = self.symbolic.u_total_elems;
        let cb_len = self.cb_total_elems;
        let num_snodes = sym.snodes.len();

        let l_buf = RawBuf::new(&self.l_values, l_len.max(1));
        let u_buf = RawBuf::new(&self.u_values, u_len.max(1));
        let cb_buf = RawBuf::new(&self.cb_workspace, cb_len.max(1));
        let active_lowp = if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
            self.lowp
        } else {
            None
        };
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane_32 = use_plane_raw && num_warps == 8;
        let need_storage_sync = !crate::context::is_cuda_or_hip(client);
        let panel_red_len = if use_plane_32 { 4usize } else { 128usize };
        let step_panel_threads = if use_plane_32 { 256u32 } else { 128u32 };
        let step_panel_red_len = if use_plane_32 { 8usize } else { 128usize };
        let step_strip_w = if size_of::<F>() == 4 {
            LU_STEP_STRIP_W_F32
        } else {
            LU_STEP_STRIP_W_F64
        };

        // 0. Batched leaf-subtree factorization: one 32-thread CTA per pruned subtree eliminates
        //    hundreds of tiny bottom levels in a single kernel launch.
        if let Some(ref sub) = self.subtree {
            let cc = grid_2d_for_blocks(sub.num_subtrees, 1);
            unsafe {
                batched_lu_subtree_factorize_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    CubeDim::new_1d(LU_SMALL_SNODE_COLS as u32),
                    l_buf.as_arg(),
                    u_buf.as_arg(),
                    cb_buf.as_arg(),
                    BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                    BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                    BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                    BufferArg::from_raw_parts(
                        self.rel_maps_dev.clone(),
                        sym.child_rel_maps_flat.len().max(1),
                    ),
                    BufferArg::from_raw_parts(sub.subtree_tables.clone(), sub.tables_len.max(1)),
                    sub.num_subtrees as u32,
                    sub.nodes_base as u32,
                    sub.children_base as u32,
                    InputScalar::new(pivot_eps, F::elem_type_native()),
                    use_plane_32,
                    need_storage_sync,
                    sub.max_k,
                    sub.max_moff,
                );
            }
        }

        for lvl in &self.levels {
            if let Some(ref sep) = lvl.small_ext_panel {
                // Fused CB zero + small-child extend-add + small panel LU/TRSM (+ optional Schur).
                let cc = grid_2d_for_blocks(sep.num_snodes, 1);
                unsafe {
                    batched_lu_small_ext_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(sep.num_threads as u32),
                        l_buf.as_arg(),
                        u_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(
                            self.rel_maps_dev.clone(),
                            sym.child_rel_maps_flat.len().max(1),
                        ),
                        BufferArg::from_raw_parts(sep.tables.clone(), sep.tables_len.max(1)),
                        sep.num_snodes as u32,
                        sep.children_base as u32,
                        InputScalar::new(pivot_eps, F::elem_type_native()),
                        use_plane_32,
                        need_storage_sync,
                        sep.num_threads,
                        sep.fuse_schur,
                        sep.max_k,
                        size_of::<F>() <= 4,
                    );
                }
            } else if let Some(ref esp) = lvl.ext_smem_panel {
                // Fused CB zero + small-child extend-add + all-in-SMEM F_11 panel LU.
                let cc = grid_2d_for_blocks(esp.num_snodes, 1);
                unsafe {
                    batched_snode_lu_ext_smem_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(256),
                        l_buf.as_arg(),
                        u_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(esp.tables.clone(), esp.tables_len.max(1)),
                        esp.num_snodes as u32,
                        esp.children_base as u32,
                        InputScalar::new(pivot_eps, F::elem_type_native()),
                        esp.smem_cols,
                        use_plane_32,
                        need_storage_sync,
                        panel_red_len,
                        esp.fuse_offdiag,
                    );
                }
            } else if let Some(ref erp) = lvl.ext_root_panel {
                // Single-launch fused extend-add + blocked SMEM LU + finish for root supernodes.
                let cc = grid_2d_for_blocks(erp.num_snodes, 1);
                unsafe {
                    batched_snode_lu_ext_root_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(256),
                        l_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(erp.tables.clone(), erp.tables_len.max(1)),
                        erp.num_snodes as u32,
                        erp.children_base as u32,
                        InputScalar::new(pivot_eps, F::elem_type_native()),
                        need_storage_sync,
                    );
                }
            } else {
                // 1. Zero contribution blocks that receive large child extend-adds (small-child parents
                //    fuse CB zeroing into `batched_lu_parent_extend_add_kernel`, and untouched CBs
                //    overwrite directly during Schur GEMM).
                if lvl.num_zero_chunks > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_zero_chunks, 1);
                    unsafe {
                        batched_zero_chunks_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            cb_buf.as_arg(),
                            BufferArg::from_raw_parts(
                                lvl.zero_chunks.clone(),
                                lvl.num_zero_chunks * 2,
                            ),
                            lvl.num_zero_chunks as u32,
                        );
                    }
                }

                // 2a. Parent-centric small-child extend-add (1 launch for all small children + fused CB zero).
                if let Some(ref ext) = lvl.extend_small {
                    let cc = grid_2d_for_blocks(ext.num_parents, 1);
                    unsafe {
                        batched_lu_parent_extend_add_kernel::launch_unchecked::<F>(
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
                            BufferArg::from_raw_parts(ext.parent_meta.clone(), ext.num_parents * 3),
                            BufferArg::from_raw_parts(
                                ext.child_ids.clone(),
                                ext.num_children.max(1),
                            ),
                            ext.num_parents as u32,
                            need_storage_sync,
                        );
                    }
                }

                // 2b. Tiled 16x16 conflict-free large-child extend-add batches.
                for batch in &lvl.extend_large_batches {
                    if batch.num_tiles == 0 {
                        continue;
                    }
                    let cc = grid_2d_for_blocks(batch.num_tiles, 1);
                    unsafe {
                        batched_lu_large_extend_add_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_2d(
                                LU_LARGE_EXTEND_TILE as u32,
                                LU_LARGE_EXTEND_TILE as u32,
                            ),
                            cb_buf.as_arg(),
                            l_buf.as_arg(),
                            u_buf.as_arg(),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                self.rel_maps_dev.clone(),
                                sym.child_rel_maps_flat.len().max(1),
                            ),
                            BufferArg::from_raw_parts(batch.tiles.clone(), batch.num_tiles * 4),
                            batch.num_tiles as u32,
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
                            CubeDim::new_1d(lvl.small_panel_threads as u32),
                            l_buf.as_arg(),
                            u_buf.as_arg(),
                            BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                            BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                lvl.small_snodes.clone(),
                                lvl.num_small_snodes,
                            ),
                            lvl.num_small_snodes as u32,
                            InputScalar::new(pivot_eps, F::elem_type_native()),
                            use_plane_32,
                            lvl.small_panel_threads,
                        );
                    }
                }
            }

            // 3b. Mid-sized supernodes (`32 < ncols <= 192`): all-in-SMEM diagonal panel for
            //     `ncols <= smem_panel_cols`, multi-CTA blocked panel + fused swp/TRSM/GEMM +
            //     all-in-SMEM finish for `smem_panel_cols < ncols <= 192`, and a single unified
            //     K-blocked SMEM TRSM launch for both U_12 and L_21.
            if lvl.num_smem_panel_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_smem_panel_snodes, 1);
                unsafe {
                    batched_snode_lu_smem_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(256),
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(
                            lvl.smem_panel_snodes.clone(),
                            lvl.num_smem_panel_snodes,
                        ),
                        0u32,
                        lvl.num_smem_panel_snodes as u32,
                        InputScalar::new(pivot_eps, F::elem_type_native()),
                        lvl.smem_panel_cols,
                        use_plane_32,
                        panel_red_len,
                    );
                }
            }
            for step in &lvl.blocked_steps {
                if step.num_smem_finish > 0 {
                    let cc = grid_2d_for_blocks(step.num_smem_finish, 1);
                    unsafe {
                        batched_snode_lu_smem_panel_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(256),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                            BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                step.smem_finish_ids.clone(),
                                step.num_smem_finish,
                            ),
                            step.j0 as u32,
                            step.num_smem_finish as u32,
                            InputScalar::new(pivot_eps, F::elem_type_native()),
                            step.smem_finish_cols,
                            use_plane_32,
                            panel_red_len,
                        );
                    }
                }
                if let Some(ref ext_p) = step.ext_panel {
                    let cc = grid_2d_for_blocks(ext_p.num_snodes, 1);
                    unsafe {
                        batched_lu_ext_step_panel_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(step_panel_threads),
                            l_buf.as_arg(),
                            u_buf.as_arg(),
                            cb_buf.as_arg(),
                            BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                            BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                ext_p.tables.clone(),
                                ext_p.tables_len.max(1),
                            ),
                            ext_p.num_snodes as u32,
                            ext_p.children_base as u32,
                            InputScalar::new(pivot_eps, F::elem_type_native()),
                            lvl.step_nb,
                            lvl.step_panel_stride,
                            use_plane_32,
                            need_storage_sync,
                            step_panel_red_len,
                        );
                    }
                } else if step.num_panels > 0 {
                    let cc = grid_2d_for_blocks(step.num_panels, 1);
                    unsafe {
                        batched_lu_step_panel_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(step_panel_threads),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                            BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(step.panel_ids.clone(), step.num_panels),
                            step.j0 as u32,
                            step.num_panels as u32,
                            InputScalar::new(pivot_eps, F::elem_type_native()),
                            lvl.step_nb,
                            lvl.step_panel_stride,
                            use_plane_32,
                            step_panel_red_len,
                        );
                    }
                }
                if step.num_swp_trsm_tiles > 0 {
                    let cc = grid_2d_for_blocks(step.num_swp_trsm_tiles, 1);
                    unsafe {
                        batched_lu_step_swp_trsm_gemm_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(128),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                step.swp_trsm_tiles.clone(),
                                step.num_swp_trsm_tiles * 2,
                            ),
                            step.j0 as u32,
                            step.num_swp_trsm_tiles as u32,
                            lvl.step_nb,
                            step_strip_w,
                            use_plane_32,
                            need_storage_sync,
                        );
                    }
                }
            }
            if lvl.num_blocked_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_blocked_snodes, 1);
                unsafe {
                    batched_snode_lu_blocked_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(128),
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(
                            lvl.blocked_snodes.clone(),
                            lvl.num_blocked_snodes,
                        ),
                        lvl.num_blocked_snodes as u32,
                        InputScalar::new(pivot_eps, F::elem_type_native()),
                        use_plane_32,
                        need_storage_sync,
                    );
                }
            }
            if lvl.num_blocked_offdiag_tiles > 0 {
                let cc = grid_2d_for_blocks(lvl.num_blocked_offdiag_tiles, 1);
                unsafe {
                    batched_snode_lu_blocked_offdiag_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(256),
                        l_buf.as_arg(),
                        u_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n.max(1)),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(
                            lvl.blocked_offdiag_tiles.clone(),
                            lvl.num_blocked_offdiag_tiles * 2,
                        ),
                        lvl.num_blocked_offdiag_tiles as u32,
                        use_plane_32,
                        lvl.blocked_offdiag_max_k,
                    );
                }
            }

            // 3c. Batched tiled `16x16` (upper low-tile levels), `32x32`, and `64x64` Schur complements.
            if lvl.num_batched_schur16_tasks > 0 {
                let cc = grid_2d_for_blocks(lvl.num_batched_schur16_tasks, 1);
                unsafe {
                    batched_snode_lu_schur_16_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(8, 8),
                        l_buf.as_arg(),
                        u_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(
                            lvl.batched_schur16_tasks.clone(),
                            lvl.num_batched_schur16_tasks * 3,
                        ),
                        lvl.num_batched_schur16_tasks as u32,
                    );
                }
            }
            if lvl.num_batched_schur_tasks > 0 {
                let cc = grid_2d_for_blocks(lvl.num_batched_schur_tasks, 1);
                unsafe {
                    batched_snode_lu_schur_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(8, 8),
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
            if lvl.num_batched_schur64_tasks > 0 {
                let cc = grid_2d_for_blocks(lvl.num_batched_schur64_tasks, 1);
                unsafe {
                    batched_snode_lu_schur_64_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(16, 16),
                        l_buf.as_arg(),
                        u_buf.as_arg(),
                        cb_buf.as_arg(),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(
                            lvl.batched_schur64_tasks.clone(),
                            lvl.num_batched_schur64_tasks * 3,
                        ),
                        lvl.num_batched_schur64_tasks as u32,
                    );
                }
            }

            for &(s, overwrite_cb) in &lvl.large_schur_snodes {
                let m = &sym.snodes[s];
                let m_off = m.nrows - m.ncols;
                if let Some(prec) = active_lowp {
                    let beta_f32 = if overwrite_cb { 0.0f32 } else { 1.0f32 };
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
                        beta_f32,
                        cb_buf,
                        m.cb_offset,
                        m_off,
                    );
                } else {
                    let beta_f = if overwrite_cb {
                        F::new(0.0)
                    } else {
                        F::new(1.0)
                    };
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
                        beta_f,
                        cb_buf,
                        m.cb_offset,
                        m_off,
                    );
                }
            }

            // 4. Large supernodes (`ncols > 192`), optionally overlapped via StreamPool when
            //    not recording a single-stream command graph.
            if allow_multi_stream && lvl.large_snodes.len() >= 2 && self.streams.is_multi_stream() {
                let n_workers = self.streams.num_workers().min(lvl.large_snodes.len());
                for w in 0..n_workers {
                    self.streams.wait_worker_on_primary(w);
                }
                for (i, &(s, overwrite_cb)) in lvl.large_snodes.iter().enumerate() {
                    let wc = self.streams.worker(i % n_workers);
                    self.factorize_large_snode(wc, s, overwrite_cb, pivot_eps);
                }
                for w in 0..n_workers {
                    self.streams.wait_primary_on_worker(w);
                }
            } else {
                for &(s, overwrite_cb) in &lvl.large_snodes {
                    self.factorize_large_snode(client, s, overwrite_cb, pivot_eps);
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
    /// 3. Eliminates leaf subtrees in a single batched subtree kernel, then traverses the
    ///    remaining upper elimination tree bottom-up level by level: runs parent-centric and
    ///    tiled extend-add batches, factors small (`ncols ≤ 32`) and blocked (`32 < ncols ≤ 192`)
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
        let use_graph = self.graph_capture && self.pivot_perturbation == 0.0;
        if use_graph {
            let mut graph = core::mem::take(&mut self.factorize_graph);
            let needs_clean_fallback = graph.execute_or_replay(client, true, || {
                self.factorize_interior(client, pivot_eps, false);
            });
            self.factorize_graph = graph;
            if needs_clean_fallback {
                self.stage_a_into_lu(client, &scatter_vals_handle, a.nnz());
                self.factorize_interior(client, pivot_eps, true);
            }
        } else {
            self.factorize_interior(client, pivot_eps, true);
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
            let max_fwd = self.max_fwd_work_len;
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
        let max_fwd = self.max_fwd_work_len.max(1);
        let y_len = n * nrhs;
        let fwd_len = max_fwd * nrhs;

        let l_buf = RawBuf::new(&self.l_values, l_len);
        let y_buf = RawBuf::new(&self.y_work, y_len.max(1));

        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let sred_len = if use_plane { 1usize } else { 256usize };
        let need_storage_sync = !crate::context::is_cuda_or_hip(client);
        let use_fused = nrhs <= LU_SOLVE_BATCHED_MAX_NRHS && self.solve_fast_fused;

        // 0. Batched leaf-subtree forward solve (shared across all nrhs >= 1 via CUBE_POS_Z).
        if let Some(ref sub) = self.solve_subtree {
            let cc = grid_2d_for_blocks(sub.num_subtrees, nrhs);
            unsafe {
                batched_lu_subtree_fwd_kernel::launch_unchecked::<F>(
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
                    BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                    BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                    BufferArg::from_raw_parts(
                        sub.subtree_solve_tables.clone(),
                        sub.solve_tables_len.max(1),
                    ),
                    sub.num_subtrees as u32,
                    sub.solve_nodes_base as u32,
                    n as u32,
                    max_fwd as u32,
                    is_trans,
                    use_plane,
                    need_storage_sync,
                );
            }
            if !use_fused && sub.fwd_gather.num_targets > 0 {
                let (cc, cd) = launch_config_1d(sub.fwd_gather.num_targets * nrhs);
                unsafe {
                    lu_fwd_gather_subtract_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(
                            sub.fwd_gather.target_rows.clone(),
                            sub.fwd_gather.num_targets,
                        ),
                        BufferArg::from_raw_parts(
                            sub.fwd_gather.row_ptr.clone(),
                            sub.fwd_gather.num_targets + 1,
                        ),
                        BufferArg::from_raw_parts(
                            sub.fwd_gather.src_indices.clone(),
                            sub.fwd_gather.total_srcs.max(1),
                        ),
                        y_buf.as_arg(),
                        sub.fwd_gather.num_targets as u32,
                        n as u32,
                        max_fwd as u32,
                        nrhs as u32,
                    );
                }
            }
        }

        let solve_levels = &self.levels[self.solve_level_offset..];
        if nrhs <= LU_SOLVE_BATCHED_MAX_NRHS {
            let apex_active = if use_fused && use_plane {
                self.solve_apex.as_ref()
            } else {
                None
            };
            let use_root_fused = use_fused && self.solve_root_fused;
            let sweep_levels = if let Some(apex) = apex_active {
                &solve_levels[..solve_levels.len() - apex.num_apex_levels]
            } else if use_root_fused {
                &solve_levels[..solve_levels.len() - 1]
            } else {
                solve_levels
            };
            let fwd_table_handle = if use_fused {
                self.fwd_pull_tables.clone()
            } else {
                self.fwd_offsets_dev.clone()
            };
            let fwd_table_len = if use_fused {
                self.fwd_pull_tables_len
            } else {
                num_snodes
            };
            let pull_ptr_base = if use_fused {
                self.fwd_pull_ptr_base as u32
            } else {
                0u32
            };
            let pull_src_base = if use_fused {
                self.fwd_pull_src_base as u32
            } else {
                0u32
            };

            // Forward sweep (bottom-up over upper elimination tree levels).
            for lvl in sweep_levels {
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
                            BufferArg::from_raw_parts(fwd_table_handle.clone(), fwd_table_len),
                            BufferArg::from_raw_parts(
                                lvl.solve_small_snodes.clone(),
                                lvl.num_solve_small_snodes,
                            ),
                            lvl.num_solve_small_snodes as u32,
                            n as u32,
                            max_fwd as u32,
                            pull_ptr_base,
                            pull_src_base,
                            is_trans,
                            use_plane,
                            use_fused,
                        );
                    }
                }
                if lvl.num_solve_med_trsv_snodes > 0 {
                    let cc = grid_2d_for_blocks(lvl.num_solve_med_trsv_snodes, nrhs);
                    unsafe {
                        batched_lu_med_trsv_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.u_values.clone(), u_len),
                            BufferArg::from_raw_parts(self.pivots.clone(), n),
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(fwd_table_handle.clone(), fwd_table_len),
                            BufferArg::from_raw_parts(
                                lvl.solve_med_trsv_snodes.clone(),
                                lvl.num_solve_med_trsv_snodes,
                            ),
                            lvl.num_solve_med_trsv_snodes as u32,
                            n as u32,
                            max_fwd as u32,
                            pull_ptr_base,
                            pull_src_base,
                            true,
                            is_trans,
                            use_plane,
                            use_fused,
                            sred_len,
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
                if !use_fused && lvl.fwd_gather.num_targets > 0 {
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

            if let Some(apex) = apex_active {
                let cc = CubeCount::Static(1, 1, nrhs as u32);
                unsafe {
                    batched_lu_apex_fwd_bwd_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.u_values.clone(), u_len),
                        BufferArg::from_raw_parts(self.pivots.clone(), n),
                        y_buf.as_arg(),
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(
                            self.snode_rows_dev.clone(),
                            sym.snode_rows_flat.len().max(1),
                        ),
                        BufferArg::from_raw_parts(apex.apex_tables.clone(), apex.apex_tables_len),
                        apex.num_apex_levels as u32,
                        apex.node_meta_base as u32,
                        apex.pull_ptr_base as u32,
                        apex.pull_src_base as u32,
                        n as u32,
                        max_fwd as u32,
                        is_trans,
                        need_storage_sync,
                    );
                }
            } else if use_root_fused && let Some((ref root_ids, num_roots)) = self.solve_root_ids {
                let cc = grid_2d_for_blocks(num_roots, nrhs);
                unsafe {
                    batched_lu_root_fwd_bwd_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        l_buf.as_arg(),
                        BufferArg::from_raw_parts(self.pivots.clone(), n),
                        y_buf.as_arg(),
                        BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                        BufferArg::from_raw_parts(
                            self.fwd_pull_tables.clone(),
                            self.fwd_pull_tables_len,
                        ),
                        BufferArg::from_raw_parts(root_ids.clone(), num_roots),
                        num_roots as u32,
                        n as u32,
                        max_fwd as u32,
                        self.fwd_pull_ptr_base as u32,
                        self.fwd_pull_src_base as u32,
                        is_trans,
                        use_plane,
                        sred_len,
                    );
                }
            }

            // Backward sweep (top-down over upper elimination tree levels).
            for lvl in sweep_levels.iter().rev() {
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
                            use_plane,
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
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            l_buf.as_arg(),
                            BufferArg::from_raw_parts(self.u_values.clone(), u_len),
                            BufferArg::from_raw_parts(self.pivots.clone(), n),
                            y_buf.as_arg(),
                            BufferArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                            BufferArg::from_raw_parts(self.snode_meta_dev.clone(), num_snodes * 8),
                            BufferArg::from_raw_parts(
                                self.snode_rows_dev.clone(),
                                sym.snode_rows_flat.len().max(1),
                            ),
                            BufferArg::from_raw_parts(
                                lvl.solve_med_trsv_snodes.clone(),
                                lvl.num_solve_med_trsv_snodes,
                            ),
                            lvl.num_solve_med_trsv_snodes as u32,
                            n as u32,
                            max_fwd as u32,
                            0u32,
                            0u32,
                            false,
                            is_trans,
                            use_plane,
                            false,
                            sred_len,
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
        } else {
            // General multi-RHS path (`nrhs > LU_SOLVE_BATCHED_MAX_NRHS`):
            // 2. Forward sweep (bottom-up over upper elimination tree levels).
            for lvl in solve_levels {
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
                            BufferArg::from_raw_parts(
                                lvl.small_snodes.clone(),
                                lvl.num_small_snodes,
                            ),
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

            // 3. Backward sweep (top-down over upper elimination tree levels).
            for lvl in solve_levels.iter().rev() {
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
                            BufferArg::from_raw_parts(
                                lvl.small_snodes.clone(),
                                lvl.num_small_snodes,
                            ),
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

        // Final batched leaf-subtree backward solve (reverse post-order, zero gather).
        if let Some(ref sub) = self.solve_subtree {
            let cc = grid_2d_for_blocks(sub.num_subtrees, nrhs);
            unsafe {
                batched_lu_subtree_bwd_kernel::launch_unchecked::<F>(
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
                        sub.subtree_solve_tables.clone(),
                        sub.solve_tables_len.max(1),
                    ),
                    sub.num_subtrees as u32,
                    sub.solve_nodes_base as u32,
                    n as u32,
                    is_trans,
                    use_plane,
                    need_storage_sync,
                );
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
