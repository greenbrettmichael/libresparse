//! GPU multifrontal supernodal sparse direct Householder QR solver ([`SparseQr`]).
//!
//! Computes a sparse multifrontal Householder QR factorization `A P_c = Q R` for general
//! overdetermined rectangular (`m ≥ n`) or square (`m = n`) sparse matrices `A ∈ ℝ^(m × n)`
//! directly on the GPU without forming the normal equations `Aᵀ A` (avoiding squaring the
//! condition number `κ(A)`):
//!
//! - **Fill-reducing column ordering**: supports [`Ordering::Colamd`] (recommended default;
//!   COLAMD directly on `A` without forming `Aᵀ A`), [`Ordering::Amd`],
//!   [`Ordering::NestedDissection`], [`Ordering::Rcm`], [`Ordering::Natural`], and
//!   [`Ordering::Custom`].
//! - **Conflict-free multifrontal assembly**: every child contribution block writes to a disjoint
//!   row slice of its parent frontal matrix, so an entire elimination-tree level assembles in
//!   **one parallel GPU launch** with zero atomics.
//! - **Hybrid batched SMEM + Tier-2 BLAS-3 execution**:
//!   - Small frontal matrices (`h ≤ 32` and `w ≤ 32`) are factored in parallel batched
//!     shared-memory Householder QR kernels (one workgroup per front).
//!   - Large frontal matrices dispatch to Tier-2 blocked compact-WY [`crate::geqrf`] and
//!     orthogonal reflector application (cf. [`crate::ormqr`]).
//! - **Full thin-QR operations**:
//!   - [`SparseQr::solve_ls`] & [`SparseQr::solve_ls_mat`]: overdetermined or square linear
//!     least squares `min_X ‖A X - B‖_F`.
//!   - [`SparseQr::apply_qt`] & [`SparseQr::apply_qt_mat`]: thin orthogonal projection `Q_1ᵀ B`.
//!   - [`SparseQr::apply_q`] & [`SparseQr::apply_q_mat`]: thin orthogonal application `Q_1 Y`.
//!   - [`SparseQr::solve_r`] & [`SparseQr::solve_r_mat`]: upper-triangular back-substitution
//!     `R P_cᵀ X = C`.
//! - Implements [`DirectSolver`] for square (`m = n`) nonsingular sparse systems.
//!
//! # References
//!
//! - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
//!   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
//! - J. R. Gilbert, E. G. Ng, and B. W. Peyton, *"An Efficient Algorithm to Compute Row and
//!   Column Counts for Sparse Cholesky Factorization"*, SIAM J. Matrix Anal. Appl.
//!   15(4):1075–1091, 1994.
//! - T. A. Davis, J. R. Gilbert, S. I. Larimore, and E. G. Ng, *"A Column Approximate Minimum
//!   Degree Ordering Algorithm"*, ACM TOMS 30(3):353–376, 2004 (COLAMD).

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
fn upload_u32_slice(client: &Client, data: &[u32]) -> Handle {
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
    pub ncols: usize,          // k_s
    pub front_width: usize,    // w_s = k_s + m_off
    pub front_height: usize,   // h_s = r_orig + sum(r_cb(children))
    pub num_reflectors: usize, // p_s = min(h_s, w_s)
    pub r_orig: usize,
    pub r_cb: usize,            // contribution rows passed to parent
    pub front_offset: usize,    // offset in flat front_values (h_s * w_s)
    pub tau_offset: usize,      // offset in flat tau_values (p_s)
    pub rhs_row_offset: usize,  // offset in sum_s h_s
    pub row_offset: usize,      // offset in snode_cols_flat (length w_s)
    pub rel_map_offset: usize,  // offset in child_rel_maps_flat (length m_off)
    pub parent: usize,          // usize::MAX if root
    pub child_row_start: usize, // row start inside parent front
}

/// Complete CPU symbolic factorization plan for multifrontal supernodal [`SparseQr`].
///
/// Encodes the fill-reducing column permutation `P_c`, the post-ordered column elimination tree
/// of `Aᵀ A` (computed in `O(nnz(A))` via the row-star graph without explicitly forming `Aᵀ A`),
/// amalgamated supernode frontal dimensions, disjoint child-to-parent assembly offsets, original
/// row assignments, and deterministic CSR scatter maps.
///
/// Built once for an `m × n` (`m ≥ n`) sparsity pattern and uploaded to the GPU via
/// [`SparseQr::from_symbolic`] (or implicitly through [`SparseQr::analyze`] /
/// [`SparseQr::analyze_csr`]) so repeated numeric QR factorizations on the same pattern reuse
/// the entire symbolic structure and device buffers.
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
    /// Runs symbolic QR analysis on a rectangular (`nrows ≥ ncols`) 0-based CSR sparsity pattern
    /// using default [`SupernodeConfig`] amalgamation settings.
    ///
    /// Computes the fill-reducing column permutation `P_c`, constructs the `O(nnz(A))` row-star
    /// graph whose filled structure matches the Cholesky factor of `(A P_c)ᵀ (A P_c)`, builds
    /// the post-ordered column elimination tree and supernode fronts, assigns each non-empty row
    /// of `A` to the front owning its minimum ordered column, and precomputes exact frontal
    /// heights and CSR scatter tables.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    /// - J. R. Gilbert, E. G. Ng, and B. W. Peyton, *"An Efficient Algorithm to Compute Row and
    ///   Column Counts for Sparse Cholesky Factorization"*, SIAM J. Matrix Anal. Appl.
    ///   15(4):1075–1091, 1994.
    /// - T. A. Davis, J. R. Gilbert, S. I. Larimore, and E. G. Ng, *"A Column Approximate Minimum
    ///   Degree Ordering Algorithm"*, ACM TOMS 30(3):353–376, 2004 (COLAMD).
    ///
    /// # Parameters
    ///
    /// - `nrows`: Number of rows `m` of `A` (must satisfy `nrows ≥ ncols`).
    /// - `ncols`: Number of columns `n` of `A`.
    /// - `row_ptr`: 0-based CSR row pointer slice of length `nrows + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[nrows]`.
    /// - `ordering`: Fill-reducing column [`Ordering`] (typically [`Ordering::Colamd`]).
    ///
    /// # Returns
    ///
    /// A [`SymbolicQr`] plan ready to inspect or upload via [`SparseQr::from_symbolic`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidMatrix`] if `nrows < ncols`.
    /// - [`LibreSparseError::InvalidCsr`] if `(nrows, ncols, row_ptr, col_ind)` is not a valid
    ///   0-based CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is [`Ordering::Custom`] and does not
    ///   contain a valid permutation of `0..ncols`.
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

    /// Runs symbolic QR analysis on a rectangular (`nrows ≥ ncols`) 0-based CSR sparsity pattern
    /// with custom [`SupernodeConfig`] amalgamation parameters.
    ///
    /// Identical to [`Self::analyze`], but allows tuning relaxed supernode merging to trade a
    /// small amount of explicit zero padding in `R` for larger BLAS-3 frontal matrices.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    /// - J. R. Gilbert, E. G. Ng, and B. W. Peyton, *"An Efficient Algorithm to Compute Row and
    ///   Column Counts for Sparse Cholesky Factorization"*, SIAM J. Matrix Anal. Appl.
    ///   15(4):1075–1091, 1994.
    ///
    /// # Parameters
    ///
    /// - `nrows`: Number of rows `m` of `A` (must satisfy `nrows ≥ ncols`).
    /// - `ncols`: Number of columns `n` of `A`.
    /// - `row_ptr`: 0-based CSR row pointer slice of length `nrows + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[nrows]`.
    /// - `ordering`: Fill-reducing column [`Ordering`] (typically [`Ordering::Colamd`]).
    /// - `config`: [`SupernodeConfig`] controlling supernode amalgamation thresholds.
    ///
    /// # Returns
    ///
    /// A [`SymbolicQr`] plan ready to inspect or upload via [`SparseQr::from_symbolic`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidMatrix`] if `nrows < ncols`.
    /// - [`LibreSparseError::InvalidCsr`] if `(nrows, ncols, row_ptr, col_ind)` is not a valid
    ///   0-based CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is [`Ordering::Custom`] and does not
    ///   contain a valid permutation of `0..ncols`.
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
            Ordering::Auto => {
                let max_row_nnz = (0..nrows)
                    .map(|r| (row_ptr[r + 1] - row_ptr[r]) as usize)
                    .max()
                    .unwrap_or(0);
                if ncols >= 8_000 && max_row_nnz <= 64 {
                    let adj = build_ata_adjacency(nrows, ncols, row_ptr, col_ind);
                    if crate::ordering::should_use_nested_dissection(ncols, &adj) {
                        nested_dissection_order(ncols, &adj)
                    } else {
                        colamd_order(nrows, ncols, row_ptr, col_ind)
                    }
                } else {
                    colamd_order(nrows, ncols, row_ptr, col_ind)
                }
            }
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

    /// Returns the number of rows `m` of the analyzed matrix `A`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic QR plan.
    ///
    /// # Returns
    ///
    /// Row count `m` (`≥ ncols()`).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns `n` of the analyzed matrix `A`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic QR plan.
    ///
    /// # Returns
    ///
    /// Column count `n` (`≤ nrows()`).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the number of structural nonzeros in the analyzed CSR pattern of `A`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic QR plan.
    ///
    /// # Returns
    ///
    /// Total nonzero count `nnz(A)`.
    #[inline]
    pub fn nnz_a(&self) -> usize {
        self.nnz_a
    }

    /// Returns the number of structural nonzeros in the upper-triangular factor `R`.
    ///
    /// Equals the true nonzero count of the Cholesky factor of `(A P_c)ᵀ (A P_c)` (excluding
    /// supernodal amalgamation padding).
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic QR plan.
    ///
    /// # Returns
    ///
    /// Structural nonzero count `nnz(R)`.
    #[inline]
    pub fn nnz_r(&self) -> usize {
        self.nnz_r
    }

    /// Returns the number of amalgamated supernode fronts in the column elimination tree.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic QR plan.
    ///
    /// # Returns
    ///
    /// Total count of supernode frontal matrices.
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.fronts.len()
    }

    /// Returns the fill-reducing column permutation `P_c`.
    ///
    /// Ordered column `j` of `A P_c` corresponds to original column `col_perm[j]` of `A`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic QR plan.
    ///
    /// # Returns
    ///
    /// Slice of length [`Self::ncols`] mapping ordered column indices to original column indices.
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Returns the inverse column permutation `P_c⁻¹`.
    ///
    /// Original column `c` of `A` maps to ordered column `inv_col_perm[c]` of `A P_c`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic QR plan.
    ///
    /// # Returns
    ///
    /// Slice of length [`Self::ncols`] mapping original column indices to ordered column indices.
    #[inline]
    pub fn inv_col_perm(&self) -> &[usize] {
        &self.inv_col_perm
    }

    /// Returns the largest frontal matrix height (row count) across the elimination tree.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic QR plan.
    ///
    /// # Returns
    ///
    /// Maximum frontal row count `max_s h_s`.
    #[inline]
    pub fn max_front_height(&self) -> usize {
        self.max_front_height
    }

    /// Returns the largest frontal matrix width (column count) across the elimination tree.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this symbolic QR plan.
    ///
    /// # Returns
    ///
    /// Maximum frontal column count `max_s w_s`.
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
fn zero_i32_scalar_kernel(buf: &mut [i32]) {
    if ABSOLUTE_POS == 0 {
        buf[0] = 0i32;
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
fn copy_range_kernel<F: Float>(src: &[F], src_off: u32, dst: &mut [F], dst_off: u32, len: u32) {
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
    front_values: &mut [F],
    front_meta: &[u32],
    rel_maps: &[u32],
    child_pairs: &[u32],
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
    front_values: &mut [F],
    tau_values: &mut [F],
    front_meta: &[u32],
    snode_ids: &[u32],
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

    let mut s_a = Shared::<[F]>::new_slice(comptime!(QR_SMALL_FRONT_DIM * QR_SMALL_SMEM_STRIDE));
    let mut s_tau = Shared::<[F]>::new_slice(1usize);
    let mut s_scale = Shared::<[F]>::new_slice(1usize);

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
                let mut sigma = F::new(0.0_f32);
                let mut i = j + 1;
                while i < h_s {
                    let v = s_a[j * QR_SMALL_SMEM_STRIDE + i];
                    sigma += v * v;
                    i += 1;
                }
                if sigma == F::new(0.0_f32) {
                    s_tau[0] = F::new(0.0_f32);
                    s_scale[0] = F::new(0.0_f32);
                    tau_values[t_off + j] = F::new(0.0_f32);
                } else {
                    let norm = F::sqrt(alpha * alpha + sigma);
                    let beta = if alpha >= F::new(0.0_f32) {
                        -norm
                    } else {
                        norm
                    };
                    let tau_j = (beta - alpha) / beta;
                    let scale = F::new(1.0_f32) / (alpha - beta);
                    s_a[j * QR_SMALL_SMEM_STRIDE + j] = beta;
                    s_tau[0] = tau_j;
                    s_scale[0] = scale;
                    tau_values[t_off + j] = tau_j;
                }
            } else {
                s_tau[0] = F::new(0.0_f32);
                s_scale[0] = F::new(0.0_f32);
            }
        }
        sync_cube();

        let tau_j = s_tau[0];
        let scale = s_scale[0];

        if valid && tau_j != F::new(0.0_f32) && tid > j && tid < h_s {
            s_a[j * QR_SMALL_SMEM_STRIDE + tid] *= scale;
        }
        sync_cube();

        // Update trailing columns c = tid (j < c < w_s) in parallel.
        if valid && tau_j != F::new(0.0_f32) && tid > j && tid < w_s {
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
    b: &[F],
    rhs_front: &mut [F],
    front_meta: &[u32],
    orig_gather: &[u32],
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
    rhs_front: &[F],
    x: &mut [F],
    front_meta: &[u32],
    orig_gather: &[u32],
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
    rhs_front: &mut [F],
    front_meta: &[u32],
    child_pairs: &[u32],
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
    front_values: &[F],
    tau_values: &[F],
    rhs_front: &mut [F],
    front_meta: &[u32],
    snode_ids: &[u32],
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
        let t_raw = t_off + j;
        let t_idx = if t_raw < tau_values.len() {
            t_raw
        } else {
            0usize
        };
        let tau_j = tau_values[t_idx];
        if tau_j != F::new(0.0_f32) && j < h_s {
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
    rhs_front: &mut [F],
    c_global: &mut [F],
    front_meta: &[u32],
    snode_ids: &[u32],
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
                F::new(0.0_f32)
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
    front_values: &[F],
    snode_cols: &[u32],
    y: &mut [F],
    front_meta: &[u32],
    snode_ids: &[u32],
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
        let mut sum = F::new(0.0_f32);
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
    front_values: &[F],
    y: &mut [F],
    status: &mut [i32],
    front_meta: &[u32],
    snode_ids: &[u32],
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
        let yi = if y_base + i < y.len() {
            y_base + i
        } else {
            0usize
        };
        if i >= h_s {
            if i < k_s {
                status[0] = (c0 + i + 1) as i32;
                y[yi] = F::new(0.0_f32);
            }
        } else {
            let mut sum = y[yi];
            let mut j = i + 1;
            while j < k_s {
                sum -= front_values[f_off + i + j * h_s] * y[y_base + j];
                j += 1;
            }
            let d_raw = f_off + i + i * h_s;
            let d_idx = if d_raw < front_values.len() {
                d_raw
            } else {
                0usize
            };
            let diag = front_values[d_idx];
            if diag == F::new(0.0_f32) {
                status[0] = (c0 + i + 1) as i32;
                y[yi] = F::new(0.0_f32);
            } else {
                y[yi] = sum / diag;
            }
        }
        step += 1;
    }
}

/// Copy `src` (`n x nrhs`, `ld = lds`) into contiguous `dst` (`n x nrhs`, `ld = n`).
#[cube(launch_unchecked)]
fn copy_mat_to_contig_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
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
    y: &[F],
    col_perm: &[u32],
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
/// Factorizes general overdetermined rectangular (`m ≥ n`) or square (`m = n`) sparse matrices
/// `A P_c = Q R` directly on the GPU without forming the normal equations `Aᵀ A`. Ideal for
/// ill-conditioned linear least squares, bundle adjustment / SLAM Gauss–Newton steps,
/// constrained optimization, and square nonsingular systems where orthogonality is preferred
/// over partial pivoting.
///
/// Follows the **analyze-once, factorize-many, solve-many** workflow:
/// 1. Analyze a sparsity pattern once via [`Self::analyze`], [`Self::analyze_with_config`],
///    [`Self::analyze_csr`], or [`Self::from_symbolic`].
/// 2. Call [`Self::factorize`] for each numeric matrix matching that sparsity pattern.
/// 3. Solve least-squares systems ([`Self::solve_ls`], [`Self::solve_ls_mat`]), apply thin
///    orthogonal factors ([`Self::apply_qt`], [`Self::apply_qt_mat`], [`Self::apply_q`],
///    [`Self::apply_q_mat`]), or back-substitute with `R` ([`Self::solve_r`],
///    [`Self::solve_r_mat`]).
pub struct SparseQr<F: Float> {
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
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> SparseQr<F> {
    /// Runs symbolic QR analysis on a host CSR sparsity pattern (`nrows ≥ ncols`) using default
    /// [`SupernodeConfig`] settings and allocates persistent GPU workspaces.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    /// - T. A. Davis, J. R. Gilbert, S. I. Larimore, and E. G. Ng, *"A Column Approximate Minimum
    ///   Degree Ordering Algorithm"*, ACM TOMS 30(3):353–376, 2004 (COLAMD).
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to allocate device buffers and upload
    ///   symbolic tables.
    /// - `nrows`: Number of rows `m` of `A` (must satisfy `nrows ≥ ncols`).
    /// - `ncols`: Number of columns `n` of `A`.
    /// - `row_ptr`: 0-based CSR row pointer slice of length `nrows + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[nrows]`.
    /// - `ordering`: Fill-reducing column [`Ordering`] (typically [`Ordering::Colamd`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`SparseQr`] solver ready for [`Self::factorize`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidMatrix`] if `nrows < ncols`.
    /// - [`LibreSparseError::InvalidCsr`] if `(nrows, ncols, row_ptr, col_ind)` is not a valid
    ///   0-based CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is an invalid [`Ordering::Custom`].
    pub fn analyze(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        let symbolic = SymbolicQr::analyze(nrows, ncols, row_ptr, col_ind, ordering)?;
        Ok(Self::from_symbolic(client, symbolic))
    }

    /// Runs symbolic QR analysis on a host CSR sparsity pattern with custom [`SupernodeConfig`]
    /// amalgamation settings and allocates GPU workspaces.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `nrows`: Number of rows `m` of `A` (must satisfy `nrows ≥ ncols`).
    /// - `ncols`: Number of columns `n` of `A`.
    /// - `row_ptr`: 0-based CSR row pointer slice of length `nrows + 1`.
    /// - `col_ind`: 0-based CSR column index slice of length `row_ptr[nrows]`.
    /// - `ordering`: Fill-reducing column [`Ordering`] (typically [`Ordering::Colamd`]).
    /// - `config`: [`SupernodeConfig`] controlling supernode amalgamation thresholds.
    ///
    /// # Returns
    ///
    /// An unfactorized [`SparseQr`] solver ready for [`Self::factorize`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidMatrix`] if `nrows < ncols`.
    /// - [`LibreSparseError::InvalidCsr`] if `(nrows, ncols, row_ptr, col_ind)` is not a valid
    ///   0-based CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is an invalid [`Ordering::Custom`].
    pub fn analyze_with_config(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_with_config")?;
        let symbolic =
            SymbolicQr::analyze_with_config(nrows, ncols, row_ptr, col_ind, ordering, config)?;
        Ok(Self::from_symbolic(client, symbolic))
    }

    /// Runs symbolic QR analysis on a device [`CsrMatrix`] (`nrows ≥ ncols`) and allocates GPU
    /// workspaces.
    ///
    /// Downloads `row_ptr` and `col_ind` once to the host to build [`SymbolicQr`] and records
    /// `a.pattern_id()` so subsequent [`Self::factorize`] calls verify pattern compatibility in
    /// `O(1)`.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Rectangular (`a.nrows() ≥ a.ncols()`) or square sparse matrix in device CSR format.
    /// - `ordering`: Fill-reducing column [`Ordering`] (typically [`Ordering::Colamd`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`SparseQr`] solver bound to `a`'s sparsity pattern.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidMatrix`] if `a.nrows() < a.ncols()`.
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s CSR index arrays are invalid.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is an invalid [`Ordering::Custom`].
    /// - [`LibreSparseError::DeviceError`] if reading `a`'s CSR pattern from the GPU fails.
    pub fn analyze_csr(client: &Client, a: &CsrMatrix<F>, ordering: Ordering) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr")?;
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;
        let mut solver = Self::analyze(client, a.nrows(), a.ncols(), &row_ptr, &col_ind, ordering)?;
        solver.pattern_id = Some(a.pattern_id());
        Ok(solver)
    }

    /// Uploads a precomputed [`SymbolicQr`] plan to the GPU and allocates persistent factor and
    /// solve workspaces.
    ///
    /// Allocates flat GPU storage for all frontal Householder factors (`front_values`), scalar
    /// reflector weights (`tau_values`), frontal RHS staging (`rhs_front`), and back-substitution
    /// scratch (`y_work`), along with static per-level assembly and solve tables.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `symbolic`: Precomputed [`SymbolicQr`] plan to take ownership of and upload.
    ///
    /// # Returns
    ///
    /// An unfactorized [`SparseQr`] solver ready for [`Self::factorize`].
    pub fn from_symbolic(client: &Client, symbolic: SymbolicQr) -> Self {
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

    /// Borrows the underlying [`SymbolicQr`] analysis plan.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this solver.
    ///
    /// # Returns
    ///
    /// Immutable reference to the [`SymbolicQr`] plan (column permutation, frontal counts, and
    /// nonzero statistics).
    #[inline]
    pub fn symbolic(&self) -> &SymbolicQr {
        &self.symbolic
    }

    /// Returns the number of rows `m` of the analyzed matrix `A`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this solver.
    ///
    /// # Returns
    ///
    /// Row count `m` (`≥ ncols()`).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.symbolic.nrows
    }

    /// Returns the number of columns `n` of the analyzed matrix `A`.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this solver.
    ///
    /// # Returns
    ///
    /// Column count `n` (`≤ nrows()`).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.symbolic.ncols
    }

    /// Returns `true` if [`Self::factorize`] has populated numeric Householder QR factors.
    ///
    /// # Parameters
    ///
    /// - `self`: Reference to this solver.
    ///
    /// # Returns
    ///
    /// `true` when the solver is ready for orthogonal applications and least-squares solves.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Performs GPU multifrontal supernodal Householder QR factorization `A P_c = Q R` of `a`.
    ///
    /// Scatters the numeric CSR entries of `a` into pre-allocated frontal matrices and traverses
    /// the column elimination tree bottom-up level by level:
    /// 1. Assembles all child contribution blocks into disjoint parent row slices in a single
    ///    atomic-free GPU launch per level.
    /// 2. Factors small fronts (`h_s ≤ 32` and `w_s ≤ 32`) in a batched shared-memory
    ///    Householder QR kernel.
    /// 3. Factors large fronts via Tier-2 blocked compact-WY [`crate::geqrf`].
    ///
    /// Householder reflectors (`v_j`, `τ_j`) and the upper-triangular `R` blocks are retained
    /// on the GPU for subsequent [`Self::apply_qt`], [`Self::apply_q`], [`Self::solve_r`], and
    /// [`Self::solve_ls`] calls. Can be called repeatedly for new numeric values sharing the
    /// same sparsity pattern without re-running symbolic analysis.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this solver; stores the Householder reflectors and `R`
    ///   factor in device memory and sets [`Self::is_factorized`] to `true`.
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Rectangular (`m × n`, `m ≥ n`) or square sparse matrix in device CSR format
    ///   matching the analyzed dimensions and sparsity pattern.
    ///
    /// # Returns
    ///
    /// `Ok(())` after enqueueing the multifrontal Householder QR factorization on `client`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows()`, `a.ncols()`, or `a.nnz()` does
    ///   not match the analyzed symbolic plan.
    /// - [`LibreSparseError::InvalidCsr`] if `self` was created via [`Self::analyze_csr`] and
    ///   `a.pattern_id()` differs from the analyzed CSR pattern.
    pub fn factorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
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
                zero_f_buf_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.front_values.clone(), f_len),
                    f_len as u32,
                );
            }
        }
        if t_len > 0 {
            let (cc, cd) = launch_config_1d(t_len);
            unsafe {
                zero_f_buf_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.tau_values.clone(), t_len),
                    t_len as u32,
                );
            }
        }

        // Scatter A entries into front_values.
        let n_nz = self.symbolic.a_to_front_src.len();
        if n_nz > 0 {
            let (cc, cd) = launch_config_1d(n_nz);
            unsafe {
                scatter_indexed_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.values_arg(),
                    BufferArg::from_raw_parts(self.a_to_front_src_dev.clone(), n_nz),
                    BufferArg::from_raw_parts(self.a_to_front_dst_dev.clone(), n_nz),
                    BufferArg::from_raw_parts(self.front_values.clone(), f_len.max(1)),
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
                    qr_assemble_children_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.front_values.clone(), f_len.max(1)),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(
                            self.rel_maps_dev.clone(),
                            self.symbolic.child_rel_maps_flat.len().max(1),
                        ),
                        BufferArg::from_raw_parts(lvl.child_pairs.clone(), lvl.num_children * 3),
                        lvl.num_children as u32,
                    );
                }
            }

            // 2. Small fronts (`h_s <= 32 && w_s <= 32`): single batched SMEM QR launch.
            if lvl.num_small_factor_snodes > 0 {
                let cc = grid_2d_for_blocks(lvl.num_small_factor_snodes, 1);
                unsafe {
                    batched_qr_small_fronts_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(QR_SMALL_FRONT_DIM as u32),
                        BufferArg::from_raw_parts(self.front_values.clone(), f_len.max(1)),
                        BufferArg::from_raw_parts(self.tau_values.clone(), t_len.max(1)),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(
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
                let mut front_mat = DenseMatrix::<F>::uninit(client, f.front_height, f.front_width);
                let (cc, cd) = launch_config_1d(elems);
                unsafe {
                    copy_range_kernel::launch_unchecked::<F>(
                        client,
                        cc.clone(),
                        cd,
                        BufferArg::from_raw_parts(self.front_values.clone(), f_len.max(1)),
                        f.front_offset as u32,
                        front_mat.as_array_arg(),
                        0u32,
                        elems as u32,
                    );
                }
                let tau_s = geqrf(client, &mut front_mat)?;
                unsafe {
                    copy_range_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        front_mat.as_array_arg(),
                        0u32,
                        BufferArg::from_raw_parts(self.front_values.clone(), f_len.max(1)),
                        f.front_offset as u32,
                        elems as u32,
                    );
                }
                let (tc, td) = launch_config_1d(f.num_reflectors);
                unsafe {
                    copy_range_kernel::launch_unchecked::<F>(
                        client,
                        tc,
                        td,
                        tau_s.as_array_arg(),
                        0u32,
                        BufferArg::from_raw_parts(self.tau_values.clone(), t_len.max(1)),
                        f.tau_offset as u32,
                        f.num_reflectors as u32,
                    );
                }
            }
        }

        self.factorized = true;
        Ok(())
    }

    fn ensure_rhs_workspace(&mut self, client: &Client, nrhs: usize) {
        if nrhs > self.rhs_nrhs_cap {
            self.rhs_front =
                client.empty((self.symbolic.total_rhs_rows * nrhs).max(1) * size_of::<F>());
            self.rhs_nrhs_cap = nrhs;
        }
    }

    fn ensure_y_workspace(&mut self, client: &Client, nrhs: usize) {
        if nrhs > self.y_nrhs_cap {
            self.y_work = client.empty((self.symbolic.ncols * nrhs).max(1) * size_of::<F>());
            self.y_nrhs_cap = nrhs;
        }
    }

    fn apply_qt_raw(
        &mut self,
        client: &Client,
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
                    qr_gather_orig_rhs_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        BufferArg::from_raw_parts(b_handle.clone(), (ldb * nrhs).max(1)),
                        BufferArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(
                            lvl.orig_gather.clone(),
                            lvl.num_orig_entries * 3,
                        ),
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
                    qr_transfer_child_rhs_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(lvl.child_pairs.clone(), lvl.num_children * 3),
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
                    batched_qr_apply_q_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        BufferArg::from_raw_parts(self.front_values.clone(), f_len),
                        BufferArg::from_raw_parts(self.tau_values.clone(), t_len),
                        BufferArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(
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
                let tau_s = DeviceVec::<F>::uninit(client, f.num_reflectors);
                let (tc, td) = launch_config_1d(f.num_reflectors);
                unsafe {
                    copy_range_kernel::launch_unchecked::<F>(
                        client,
                        tc,
                        td,
                        BufferArg::from_raw_parts(self.tau_values.clone(), t_len),
                        f.tau_offset as u32,
                        tau_s.as_array_arg(),
                        0u32,
                        f.num_reflectors as u32,
                    );
                }
                let tau_buf = RawBuf::new(tau_s.handle(), tau_s.len());
                ormqr_submatrix::<F>(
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
                    qr_copy_top_rows_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        BufferArg::from_raw_parts(c_handle.clone(), (ldc * nrhs).max(1)),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(lvl.all_snodes.clone(), lvl.num_all_snodes),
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
        client: &Client,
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
                zero_f_buf_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(x_handle.clone(), x_total.max(1)),
                    x_total as u32,
                );
            }
        }
        {
            let (cc, cd) = launch_config_1d(rhs_len);
            unsafe {
                zero_f_buf_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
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
                    qr_copy_top_rows_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        BufferArg::from_raw_parts(y_handle.clone(), (ldy * nrhs).max(1)),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(lvl.all_snodes.clone(), lvl.num_all_snodes),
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
                    batched_qr_apply_q_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        BufferArg::from_raw_parts(self.front_values.clone(), f_len),
                        BufferArg::from_raw_parts(self.tau_values.clone(), t_len),
                        BufferArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(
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
                let tau_s = DeviceVec::<F>::uninit(client, f.num_reflectors);
                let (tc, td) = launch_config_1d(f.num_reflectors);
                unsafe {
                    copy_range_kernel::launch_unchecked::<F>(
                        client,
                        tc,
                        td,
                        BufferArg::from_raw_parts(self.tau_values.clone(), t_len),
                        f.tau_offset as u32,
                        tau_s.as_array_arg(),
                        0u32,
                        f.num_reflectors as u32,
                    );
                }
                let tau_buf = RawBuf::new(tau_s.handle(), tau_s.len());
                ormqr_submatrix::<F>(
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
                    qr_scatter_orig_sol_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        BufferArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        BufferArg::from_raw_parts(x_handle.clone(), (ldx * nrhs).max(1)),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(
                            lvl.orig_gather.clone(),
                            lvl.num_orig_entries * 3,
                        ),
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
                    qr_transfer_child_rhs_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.rhs_front.clone(), rhs_len),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(lvl.child_pairs.clone(), lvl.num_children * 3),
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
        client: &Client,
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
            zero_i32_scalar_kernel::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(self.status_buf.clone(), 1),
            );
        }

        // Copy rhs into contiguous y_work (n x nrhs).
        {
            let (cc, cd) = launch_config_1d(y_len);
            unsafe {
                copy_mat_to_contig_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(rhs_handle.clone(), (ldrhs * nrhs).max(1)),
                    BufferArg::from_raw_parts(self.y_work.clone(), y_len),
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
                    qr_bwd_off_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        BufferArg::from_raw_parts(self.front_values.clone(), f_len),
                        BufferArg::from_raw_parts(
                            self.snode_cols_dev.clone(),
                            self.symbolic.snode_cols_flat.len().max(1),
                        ),
                        BufferArg::from_raw_parts(self.y_work.clone(), y_len),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(lvl.off_snodes.clone(), lvl.num_off_snodes),
                        lvl.num_off_snodes as u32,
                        n as u32,
                        nrhs as u32,
                    );
                }
            }
            if lvl.num_all_snodes > 0 {
                let (cc, cd) = launch_config_1d(lvl.num_all_snodes * nrhs);
                unsafe {
                    qr_bwd_diag_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        BufferArg::from_raw_parts(self.front_values.clone(), f_len),
                        BufferArg::from_raw_parts(self.y_work.clone(), y_len),
                        BufferArg::from_raw_parts(self.status_buf.clone(), 1),
                        BufferArg::from_raw_parts(self.front_meta_dev.clone(), num_snodes * 12),
                        BufferArg::from_raw_parts(lvl.all_snodes.clone(), lvl.num_all_snodes),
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
                unpermute_col_mat_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.y_work.clone(), y_len),
                    BufferArg::from_raw_parts(self.col_perm_dev.clone(), n),
                    BufferArg::from_raw_parts(x_handle.clone(), (ldx * nrhs).max(1)),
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

    /// Computes the thin orthogonal projection `c = Q_1ᵀ b ∈ ℝⁿ` from `b ∈ ℝᵐ`.
    ///
    /// Applies the stored multifrontal Householder reflectors in bottom-up elimination-tree
    /// order without explicitly forming the dense orthogonal matrix `Q_1`.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver (reuses frontal RHS workspace).
    /// - `client`: Active CubeCL compute client.
    /// - `b`: Input device vector of length `m == self.nrows()`.
    ///
    /// # Returns
    ///
    /// A newly allocated [`DeviceVec`] of length `n == self.ncols()` containing `Q_1ᵀ b`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not been called yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != self.nrows()`.
    pub fn apply_qt(&mut self, client: &Client, b: &DeviceVec<F>) -> Result<DeviceVec<F>> {
        crate::context::require_float_support::<F>(client, "apply_qt")?;
        if b.len() != self.symbolic.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::apply_qt vector length",
                expected: self.symbolic.nrows,
                actual: b.len(),
            });
        }
        let c = DeviceVec::<F>::zeros(client, self.symbolic.ncols);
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

    /// Computes the multi-RHS thin orthogonal projection `C = Q_1ᵀ B ∈ ℝ^(n × nrhs)` from
    /// `B ∈ ℝ^(m × nrhs)`.
    ///
    /// Applies the stored multifrontal Householder reflectors simultaneously across all
    /// `nrhs = b.ncols()` right-hand sides in bottom-up tree order.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `b`: Column-major input [`DenseMatrix`] of dimensions `m × nrhs`, where
    ///   `m == self.nrows()`.
    ///
    /// # Returns
    ///
    /// A newly allocated column-major [`DenseMatrix`] of dimensions `n × nrhs`
    /// (`n == self.ncols()`) containing `Q_1ᵀ B`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not been called yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != self.nrows()`.
    pub fn apply_qt_mat(&mut self, client: &Client, b: &DenseMatrix<F>) -> Result<DenseMatrix<F>> {
        crate::context::require_float_support::<F>(client, "apply_qt_mat")?;
        if b.nrows() != self.symbolic.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::apply_qt_mat row count",
                expected: self.symbolic.nrows,
                actual: b.nrows(),
            });
        }
        let c = DenseMatrix::<F>::zeros(client, self.symbolic.ncols, b.ncols());
        self.apply_qt_raw(client, b.handle(), b.ld(), c.handle(), c.ld(), b.ncols())?;
        Ok(c)
    }

    /// Applies the thin orthogonal factor `Q_1`, computing `x = Q_1 y ∈ ℝᵐ` from `y ∈ ℝⁿ`.
    ///
    /// Traverses the column elimination tree top-down in reverse reflector order without
    /// forming `Q_1` explicitly. Rows of `A` that are structurally empty remain zero in `x`.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `y`: Input device vector of length `n == self.ncols()`.
    ///
    /// # Returns
    ///
    /// A newly allocated [`DeviceVec`] of length `m == self.nrows()` containing `Q_1 y`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not been called yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `y.len() != self.ncols()`.
    pub fn apply_q(&mut self, client: &Client, y: &DeviceVec<F>) -> Result<DeviceVec<F>> {
        crate::context::require_float_support::<F>(client, "apply_q")?;
        if y.len() != self.symbolic.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::apply_q vector length",
                expected: self.symbolic.ncols,
                actual: y.len(),
            });
        }
        let x = DeviceVec::<F>::zeros(client, self.symbolic.nrows);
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

    /// Applies the thin orthogonal factor `Q_1` to multiple columns, computing
    /// `X = Q_1 Y ∈ ℝ^(m × nrhs)` from `Y ∈ ℝ^(n × nrhs)`.
    ///
    /// Traverses the elimination tree top-down in reverse reflector order across all
    /// `nrhs = y.ncols()` columns simultaneously.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `y`: Column-major input [`DenseMatrix`] of dimensions `n × nrhs`, where
    ///   `n == self.ncols()`.
    ///
    /// # Returns
    ///
    /// A newly allocated column-major [`DenseMatrix`] of dimensions `m × nrhs`
    /// (`m == self.nrows()`) containing `Q_1 Y`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not been called yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `y.nrows() != self.ncols()`.
    pub fn apply_q_mat(&mut self, client: &Client, y: &DenseMatrix<F>) -> Result<DenseMatrix<F>> {
        crate::context::require_float_support::<F>(client, "apply_q_mat")?;
        if y.nrows() != self.symbolic.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseQr::apply_q_mat row count",
                expected: self.symbolic.ncols,
                actual: y.nrows(),
            });
        }
        let x = DenseMatrix::<F>::zeros(client, self.symbolic.nrows, y.ncols());
        self.apply_q_raw(client, y.handle(), y.ld(), x.handle(), x.ld(), y.ncols())?;
        Ok(x)
    }

    /// Solves the upper-triangular system `R P_cᵀ x = c` for a single right-hand side vector
    /// `c ∈ ℝⁿ`.
    ///
    /// Performs top-down supernodal upper-triangular back-substitution on the GPU, unpermutes
    /// the columns by `P_c` into `x`, and checks the device status flag for zero diagonal
    /// entries of `R` (rank deficiency).
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `c`: Right-hand side device vector of length `n == self.ncols()` (typically produced
    ///   by [`Self::apply_qt`]).
    /// - `x`: Output device vector of length `n == self.ncols()` overwritten with the solution.
    ///
    /// # Returns
    ///
    /// `Ok(())` when `R` is nonsingular and `x` holds the back-substituted solution.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not been called yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `c.len() != self.ncols()` or
    ///   `x.len() != self.ncols()`.
    /// - [`LibreSparseError::SingularMatrix`] if a zero diagonal entry is encountered in `R`
    ///   (indicating `A` is numerically rank-deficient).
    /// - [`LibreSparseError::DeviceError`] if reading back the device singularity flag fails.
    pub fn solve_r(
        &mut self,
        client: &Client,
        c: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_r")?;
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

    /// Solves the multi-RHS upper-triangular system `R P_cᵀ X = C` for column-major
    /// [`DenseMatrix`]es.
    ///
    /// Performs batched top-down supernodal back-substitution across all `nrhs = c.ncols()`
    /// columns, unpermutes columns by `P_c` into `x`, and verifies that `R` has no zero
    /// diagonal entries.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `c`: Column-major right-hand side matrix `C` of dimensions `n × nrhs`
    ///   (`n == self.ncols()`, typically produced by [`Self::apply_qt_mat`]).
    /// - `x`: Column-major output matrix `X` of dimensions `n × nrhs` overwritten with the
    ///   solution.
    ///
    /// # Returns
    ///
    /// `Ok(())` when `R` is nonsingular and `x` holds the solution.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not been called yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `c.nrows() != self.ncols()`,
    ///   `x.nrows() != self.ncols()`, or `c.ncols() != x.ncols()`.
    /// - [`LibreSparseError::SingularMatrix`] if `R` has a zero diagonal entry.
    /// - [`LibreSparseError::DeviceError`] if reading back the device singularity flag fails.
    pub fn solve_r_mat(
        &mut self,
        client: &Client,
        c: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_r_mat")?;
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

    /// Solves the sparse linear least-squares problem `min_x ‖A x - b‖_2` using the computed
    /// Householder QR factorization (`A P_c = Q R`).
    ///
    /// Computes `c = Q_1ᵀ b` via [`Self::apply_qt`] and then solves `R P_cᵀ x = c` via
    /// [`Self::solve_r`]. For square nonsingular `A` (`m = n`), this solves `A x = b` directly
    /// with backward stability proportional to `κ(A)` rather than `κ(A)²`.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    /// - Å. Björck, *"Numerical Methods for Least Squares Problems"*, SIAM, 1996.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `b`: Right-hand side device vector of length `m == self.nrows()`.
    /// - `x`: Output device vector of length `n == self.ncols()` overwritten with the
    ///   least-squares minimizer.
    ///
    /// # Returns
    ///
    /// `Ok(())` when `A` has full column rank and `x` holds the least-squares solution.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not been called yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != self.nrows()` or
    ///   `x.len() != self.ncols()`.
    /// - [`LibreSparseError::SingularMatrix`] if `R` is singular (column-rank-deficient `A`).
    /// - [`LibreSparseError::DeviceError`] if checking the device singularity flag fails.
    pub fn solve_ls(
        &mut self,
        client: &Client,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_ls")?;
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

    /// Solves the multi-RHS sparse linear least-squares problem `min_X ‖A X - B‖_F` using the
    /// computed Householder QR factorization (`A P_c = Q R`).
    ///
    /// Computes `C = Q_1ᵀ B` via [`Self::apply_qt_mat`] and then solves `R P_cᵀ X = C` via
    /// [`Self::solve_r_mat`] across all `nrhs = b.ncols()` right-hand sides simultaneously.
    ///
    /// # References
    ///
    /// - T. A. Davis, *"Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
    ///   Sparse QR Factorization"*, ACM TOMS 38(1):8:1–8:22, 2011.
    /// - Å. Björck, *"Numerical Methods for Least Squares Problems"*, SIAM, 1996.
    ///
    /// # Parameters
    ///
    /// - `self`: Mutable reference to this factorized solver.
    /// - `client`: Active CubeCL compute client.
    /// - `b`: Column-major right-hand side matrix `B` of dimensions `m × nrhs`, where
    ///   `m == self.nrows()`.
    /// - `x`: Column-major output matrix `X` of dimensions `n × nrhs`, where
    ///   `n == self.ncols()`, overwritten with the least-squares minimizers.
    ///
    /// # Returns
    ///
    /// `Ok(())` when `A` has full column rank and `x` holds the least-squares solutions.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not been called yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != self.nrows()`,
    ///   `x.nrows() != self.ncols()`, or `b.ncols() != x.ncols()`.
    /// - [`LibreSparseError::SingularMatrix`] if `R` is singular (column-rank-deficient `A`).
    /// - [`LibreSparseError::DeviceError`] if checking the device singularity flag fails.
    pub fn solve_ls_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_ls_mat")?;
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

impl<F: Float + CubeElement + num_traits::Float> DirectSolver<F> for SparseQr<F> {
    fn dim(&self) -> usize {
        self.ncols()
    }

    fn is_factorized(&self) -> bool {
        self.is_factorized()
    }

    fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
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
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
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
