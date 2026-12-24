//! Level-of-fill and dual-threshold incomplete factorization preconditioners for systems where
//! zero-fill `IC(0)` / `ILU(0)` stagnates.
//!
//! # Preconditioners
//! - [`IlukPreconditioner`]: Level-of-fill Incomplete LU `ILU(k)` (`A ≈ Pᵀ L U P`) combining
//!   exact Saad symbolic level-of-fill analysis, GPU numeric factorization (exact level-scheduled
//!   wavefronts or Chow–Patel asynchronous `ParILU(k)` sweeps), zero-allocation GPU
//!   [`refactorize`](IlukPreconditioner::refactorize), and coalesced `LevelPackedTriangular` GPU
//!   apply with fused symmetric reordering. Pairs with [`GmresSolver`](crate::GmresSolver),
//!   [`FgmresSolver`](crate::FgmresSolver), [`BiCgStabSolver`](crate::BiCgStabSolver), and
//!   [`IdrsSolver`](crate::IdrsSolver).
//! - [`IckPreconditioner`]: Symmetric level-of-fill Incomplete Cholesky `IC(k)`
//!   (`A ≈ Pᵀ L Lᵀ P`), producing an SPD preconditioner suitable for
//!   [`PcgSolver`](crate::PcgSolver), [`MinresSolver`](crate::MinresSolver), and
//!   [`lobpcg_solve`](crate::lobpcg_solve), supporting exact wavefront or Chow–Patel `ParIC(k)`
//!   GPU numeric factorization and zero-allocation GPU
//!   [`refactorize`](IckPreconditioner::refactorize).
//! - [`IlutPreconditioner`]: Saad dual-threshold `ILUT(p, τ)` combining relative drop tolerance
//!   `τ` and per-row fill cap `p`, with optional symmetric reordering ([`Ordering::Rcm`],
//!   [`Ordering::Amd`], multicolor) and [`EquilibrationMethod`] (Ruiz / Sinkhorn / MC64), uploaded
//!   to GPU `LevelPackedTriangular` storage for zero-allocation GPU apply.
//!
//! All GPU kernels use at most 8 storage buffers, zero `u64`, and zero floating-point atomics for
//! full portability across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//!
//! # References
//! - J. A. Meijerink and H. A. van der Vorst (1977), *An Iterative Solution Method for Linear
//!   Systems of Which the Coefficient Matrix is a Symmetric M-Matrix*, Mathematics of Computation,
//!   31(137):148–162.
//! - Y. Saad (1994), *ILUT: A Dual Threshold Incomplete LU Factorization*, Numerical Linear
//!   Algebra with Applications, 1(4):387–402.
//! - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Chapter 10.
//! - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
//!   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.

use core::cmp::Reverse;
use core::marker::PhantomData;
use core::mem::size_of;
use std::collections::BinaryHeap;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::descriptors::Uplo;
use crate::equilibration::{EquilibrationConfig, EquilibrationMethod, EquilibrationResult, equilibrate_csr};
use crate::error::{LibreSparseError, Result};
use crate::ordering::{Ordering, build_permuted_csr_pattern, resolve_square_ordering};
use crate::par_ilu::{ParIc0Preconditioner, ParIlu0Preconditioner, ParIluApplyMode, ParIluConfig};
use crate::sptrsv::{LevelPackedTriangular, gather_perm_vec};
use crate::symbolic::invert_permutation;
use crate::traits::Preconditioner;
use crate::types::{
    CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d, max_fused_workgroup_size,
};

const FUSED_LEVEL_MAX_WIDTH: usize = 1024;

// ============================================================================
// Public Configuration Types
// ============================================================================

/// Configuration for [`IlukPreconditioner`] (`ILU(k)`).
///
/// Controls the symbolic fill level `k`, symmetric fill-reducing ordering, GPU numeric
/// factorization backend (exact wavefront vs. Chow–Patel asynchronous `ParILU(k)`), and optional
/// diagonal shift stabilization.
#[derive(Debug, Clone)]
pub struct IlukConfig {
    /// Symbolic fill level `k ≥ 0` (`0` = `ILU(0)`, `1` = `ILU(1)`, `2` = `ILU(2)`, etc.;
    /// default: `1`). Higher values improve preconditioning quality on stiff/convection-dominated
    /// systems at the cost of increased factor nonzeros and triangular solve work.
    pub fill_level: usize,
    /// Symmetric reordering applied to `P A Pᵀ` before symbolic fill analysis (default:
    /// [`Ordering::Natural`]). [`Ordering::Rcm`] or [`Ordering::Amd`] typically reduce fill-in and
    /// improve factorization stability.
    pub ordering: Ordering,
    /// If `true`, perform numeric factorization via Chow–Patel asynchronous fixed-point GPU
    /// `ParILU(k)` sweeps instead of exact DAG wavefronts (default: `false`). Useful when deep
    /// wavefront dependency chains limit GPU concurrency.
    pub use_par_factor: bool,
    /// Number of Chow–Patel fixed-point sweeps when `use_par_factor` is `true` (default: `6`;
    /// clamped to at least `1`).
    pub par_sweeps: usize,
    /// Optional diagonal shift added to `A_{ii}` prior to numeric factorization (default: `0.0`).
    /// Setting a nonzero shift also permits structurally missing diagonals by inserting them into
    /// the factor pattern.
    pub diag_shift: f64,
}

impl Default for IlukConfig {
    fn default() -> Self {
        Self {
            fill_level: 1,
            ordering: Ordering::Natural,
            use_par_factor: false,
            par_sweeps: 6,
            diag_shift: 0.0,
        }
    }
}

/// Configuration for [`IckPreconditioner`] (`IC(k)`).
///
/// Controls the symbolic fill level `k`, symmetric ordering, GPU numeric factorization backend
/// (exact wavefront vs. Chow–Patel asynchronous `ParIC(k)`), and optional positive diagonal shift
/// to prevent non-positive pivots on poorly conditioned SPD matrices.
#[derive(Debug, Clone)]
pub struct IckConfig {
    /// Symbolic fill level `k ≥ 0` (`0` = `IC(0)`, `1` = `IC(1)`, `2` = `IC(2)`, etc.;
    /// default: `1`). Higher values reduce PCG/MINRES iterations on stiff SPD matrices at the cost
    /// of extra nonzeros in `L`.
    pub fill_level: usize,
    /// Symmetric reordering applied to `P A Pᵀ` before symbolic fill analysis (default:
    /// [`Ordering::Natural`]). [`Ordering::Rcm`] or [`Ordering::Amd`] typically reduce fill-in and
    /// improve preconditioner quality.
    pub ordering: Ordering,
    /// If `true`, perform numeric factorization via Chow–Patel asynchronous fixed-point GPU
    /// `ParIC(k)` sweeps instead of exact DAG wavefronts (default: `false`).
    pub use_par_factor: bool,
    /// Number of Chow–Patel fixed-point sweeps when `use_par_factor` is `true` (default: `6`;
    /// clamped to at least `1`).
    pub par_sweeps: usize,
    /// Optional positive diagonal shift added to `A_{ii}` prior to numeric factorization
    /// (default: `0.0`). A positive shift stabilizes `IC(k)` when incomplete elimination produces
    /// a non-positive pivot and allows missing structural diagonals.
    pub diag_shift: f64,
}

impl Default for IckConfig {
    fn default() -> Self {
        Self {
            fill_level: 1,
            ordering: Ordering::Natural,
            use_par_factor: false,
            par_sweeps: 6,
            diag_shift: 0.0,
        }
    }
}

/// Configuration for [`IlutPreconditioner`] (Saad dual-threshold `ILUT(p, τ)`).
///
/// Balances preconditioner accuracy against memory and triangular-solve cost via both a relative
/// magnitude drop tolerance `τ` and a strict per-row fill cap `p`, with optional symmetric
/// reordering and row/column equilibration (including MC64 maximum-weight matching).
#[derive(Debug, Clone)]
pub struct IlutConfig {
    /// Relative drop tolerance `τ ≥ 0`: candidate entries smaller in magnitude than
    /// `τ · ‖A_{i,:}‖₂` are dropped during row elimination (default: `1e-3`). Smaller values retain
    /// more entries and yield a stronger preconditioner.
    pub drop_tol: f64,
    /// Maximum number of off-diagonal entries retained per row in `L` and per row in `U`
    /// (default: `20`). Bounds factor memory to at most `(2 * max_fill_per_row + 1) * n` entries.
    pub max_fill_per_row: usize,
    /// Minimum relative pivot threshold; near-zero diagonals satisfying
    /// `|u_{ii}| < pivot_tol · max(‖A_{i,:}‖₂, 1)` are clamped (preserving sign) to prevent
    /// division by zero during elimination (default: `1e-12`).
    pub pivot_tol: f64,
    /// Symmetric reordering applied to `P A Pᵀ` before `ILUT` factorization (default:
    /// [`Ordering::Natural`]).
    pub ordering: Ordering,
    /// Optional matrix equilibration or MC64 matching applied before `ILUT` factorization
    /// (default: [`EquilibrationMethod::None`]). Use MC64 matching for matrices with zero or small
    /// diagonals (e.g., saddle-point or circuit matrices).
    pub equilibration: EquilibrationMethod,
}

impl Default for IlutConfig {
    fn default() -> Self {
        Self {
            drop_tol: 1.0e-3,
            max_fill_per_row: 20,
            pivot_tol: 1.0e-12,
            ordering: Ordering::Natural,
            equilibration: EquilibrationMethod::None,
        }
    }
}

// ============================================================================
// Exact Saad Symbolic Level-of-Fill ILU(k) & Symmetric IC(k)
// ============================================================================

/// Exact Saad Algorithm 10.5 symbolic level-of-fill `ILU(k)` on a sorted square CSR pattern
/// `(row_ptr, col_ind, src_map)` (where `src_map[p]` is the index in the original matrix `A`).
///
/// Returns `(lu_row_ptr, lu_col_ind, lu_src_map)` with strictly sorted columns per row,
/// mandatory diagonal entry per row, and `lu_src_map[p] == -1` for fill-in entries.
fn symbolic_iluk_pattern(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    src_map: &[i32],
    fill_level: usize,
    allow_missing_diag: bool,
) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>)> {
    let k_max = fill_level.min(u16::MAX as usize - 1) as u16;

    // Fast path for k == 0: zero fill-in, just verify diagonal presence.
    if k_max == 0 {
        let mut out_rp = Vec::with_capacity(n + 1);
        let mut out_ci = Vec::with_capacity(col_ind.len() + n);
        let mut out_map = Vec::with_capacity(col_ind.len() + n);
        out_rp.push(0i32);
        for row in 0..n {
            let start = row_ptr[row] as usize;
            let end = row_ptr[row + 1] as usize;
            let mut has_diag = false;
            let mut inserted_diag = false;
            for p in start..end {
                let c = col_ind[p] as usize;
                if c == row {
                    has_diag = true;
                } else if c > row && !has_diag && !inserted_diag && allow_missing_diag {
                    out_ci.push(row as i32);
                    out_map.push(-1i32);
                    inserted_diag = true;
                    has_diag = true;
                }
                out_ci.push(c as i32);
                out_map.push(src_map[p]);
            }
            if !has_diag {
                if allow_missing_diag {
                    out_ci.push(row as i32);
                    out_map.push(-1i32);
                } else {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: 0,
                        reason: format!("ILU(k): missing structural diagonal at ordered row {row}"),
                    });
                }
            }
            out_rp.push(out_ci.len() as i32);
        }
        return Ok((out_rp, out_ci, out_map));
    }

    let mut out_rp = Vec::with_capacity(n + 1);
    let mut out_ci = Vec::with_capacity(col_ind.len() * (fill_level + 1).min(4));
    let mut out_map = Vec::with_capacity(col_ind.len() * (fill_level + 1).min(4));
    out_rp.push(0i32);

    // Sparse accumulator arrays (O(nnz_row) per row, zero O(n) clears).
    let mut stamp = vec![0u32; n];
    let mut levels = vec![u16::MAX; n];
    let mut orig_map = vec![-1i32; n];
    let mut cur_stamp: u32 = 0;

    // Store U_rows[j] = [(m, lev_jm) for m > j if lev_jm < k_max] because any entry with
    // lev_jm >= k_max satisfies lev_ij + lev_jm + 1 > k_max and can never generate kept fill.
    let mut u_rows: Vec<Vec<(usize, u16)>> = Vec::with_capacity(n);
    let mut row_cols: Vec<usize> = Vec::new();
    let mut heap: BinaryHeap<Reverse<usize>> = BinaryHeap::new();

    for row in 0..n {
        cur_stamp = cur_stamp.wrapping_add(1);
        if cur_stamp == 0 {
            stamp.fill(0);
            cur_stamp = 1;
        }
        row_cols.clear();
        heap.clear();

        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut has_diag = false;
        for p in start..end {
            let c = col_ind[p] as usize;
            if c == row {
                has_diag = true;
            }
            if stamp[c] != cur_stamp {
                stamp[c] = cur_stamp;
                levels[c] = 0;
                orig_map[c] = src_map[p];
                row_cols.push(c);
                if c < row {
                    heap.push(Reverse(c));
                }
            }
        }
        if !has_diag {
            if allow_missing_diag {
                stamp[row] = cur_stamp;
                levels[row] = 0;
                orig_map[row] = -1;
                row_cols.push(row);
            } else {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: 0,
                    reason: format!("ILU(k): missing structural diagonal at ordered row {row}"),
                });
            }
        }

        // Process elimination columns j < row in strictly increasing order.
        let mut prev_j = usize::MAX;
        while let Some(Reverse(j)) = heap.pop() {
            if j == prev_j {
                continue;
            }
            prev_j = j;
            let lev_ij = levels[j];
            if lev_ij >= k_max {
                continue;
            }
            for &(m, lev_jm) in &u_rows[j] {
                let cand = lev_ij.saturating_add(lev_jm).saturating_add(1);
                if cand <= k_max {
                    if stamp[m] != cur_stamp {
                        stamp[m] = cur_stamp;
                        levels[m] = cand;
                        orig_map[m] = -1;
                        row_cols.push(m);
                        if m < row && cand < k_max {
                            heap.push(Reverse(m));
                        }
                    } else if cand < levels[m] {
                        levels[m] = cand;
                        if m < row && cand < k_max {
                            heap.push(Reverse(m));
                        }
                    }
                }
            }
        }

        row_cols.sort_unstable();
        let mut u_row_cur = Vec::new();
        for &c in &row_cols {
            out_ci.push(c as i32);
            out_map.push(orig_map[c]);
            if c > row && levels[c] < k_max {
                u_row_cur.push((c, levels[c]));
            }
        }
        u_rows.push(u_row_cur);
        out_rp.push(out_ci.len() as i32);
    }

    Ok((out_rp, out_ci, out_map))
}

/// Symmetrize a sorted square CSR pattern `(rp, ci, src_map)` so that `(r, c)` exists whenever
/// `(r, c)` or `(c, r)` exists (preserving original `src_map` for existing entries and `-1` for
/// mirror entries). Required for exact symmetric `IC(k)` symbolic analysis even if the user
/// passed only one triangle or slightly asymmetric sparsity.
fn symmetrize_csr_pattern(
    n: usize,
    rp: &[i32],
    ci: &[i32],
    src_map: &[i32],
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut rows: Vec<Vec<(i32, i32)>> = vec![Vec::new(); n];
    for r in 0..n {
        let start = rp[r] as usize;
        let end = rp[r + 1] as usize;
        for p in start..end {
            let c = ci[p] as usize;
            rows[r].push((c as i32, src_map[p]));
            if c != r {
                rows[c].push((r as i32, -1i32));
            }
        }
    }
    let mut out_rp = Vec::with_capacity(n + 1);
    let mut out_ci = Vec::with_capacity(ci.len() * 2);
    let mut out_map = Vec::with_capacity(ci.len() * 2);
    out_rp.push(0i32);
    for entries in &mut rows {
        // Sort by column, keeping non-negative src_map ahead of -1 mirrors.
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        let mut prev = -1i32;
        for &(c, m) in entries.iter() {
            if c != prev {
                out_ci.push(c);
                out_map.push(m);
                prev = c;
            }
        }
        out_rp.push(out_ci.len() as i32);
    }
    (out_rp, out_ci, out_map)
}

// ============================================================================
// GPU Wavefront Kernels for Fill-Level ILU(k) & IC(k) (<= 8 storage buffers)
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum FillWaveGroup {
    Fused {
        lvl_start: usize,
        lvl_end: usize,
        threads: u32,
    },
    Wide {
        start: usize,
        count: usize,
    },
}

fn build_wavefront_schedule<R: Runtime>(
    client: &ComputeClient<R>,
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
) -> (usize, Handle, Handle, Vec<FillWaveGroup>) {
    let mut row_level = vec![0usize; n];
    let mut max_level = 0usize;
    for row in 0..n {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut lvl = 0usize;
        for &c in &col_ind[start..end] {
            let col = c as usize;
            if col < row {
                lvl = lvl.max(row_level[col] + 1);
            }
        }
        row_level[row] = lvl;
        max_level = max_level.max(lvl);
    }

    let num_levels = if n == 0 { 0 } else { max_level + 1 };
    let mut counts = vec![0usize; num_levels];
    for &l in &row_level {
        counts[l] += 1;
    }
    let mut level_offsets = Vec::with_capacity(num_levels + 1);
    level_offsets.push(0usize);
    for &c in &counts {
        level_offsets.push(level_offsets.last().copied().unwrap() + c);
    }

    let mut cursor = level_offsets[..num_levels].to_vec();
    let mut rows_packed = vec![0i32; n];
    for (row, &lvl) in row_level.iter().enumerate() {
        let pos = cursor[lvl];
        rows_packed[pos] = row as i32;
        cursor[lvl] += 1;
    }

    let max_wg = max_fused_workgroup_size(client) as usize;
    let mut groups = Vec::new();
    let mut lvl = 0usize;
    while lvl < num_levels {
        let count = level_offsets[lvl + 1] - level_offsets[lvl];
        if count == 0 {
            lvl += 1;
            continue;
        }
        if count <= FUSED_LEVEL_MAX_WIDTH {
            let run_start = lvl;
            let mut run_max = count;
            while lvl < num_levels
                && (level_offsets[lvl + 1] - level_offsets[lvl]) <= FUSED_LEVEL_MAX_WIDTH
            {
                let w = level_offsets[lvl + 1] - level_offsets[lvl];
                if w > run_max {
                    run_max = w;
                }
                lvl += 1;
            }
            if lvl - run_start >= 2 {
                let threads = run_max
                    .next_power_of_two()
                    .clamp(WORKGROUP_SIZE as usize, max_wg) as u32;
                groups.push(FillWaveGroup::Fused {
                    lvl_start: run_start,
                    lvl_end: lvl,
                    threads,
                });
            } else {
                groups.push(FillWaveGroup::Wide {
                    start: level_offsets[run_start],
                    count: level_offsets[run_start + 1] - level_offsets[run_start],
                });
            }
        } else {
            groups.push(FillWaveGroup::Wide {
                start: level_offsets[lvl],
                count,
            });
            lvl += 1;
        }
    }

    let level_offsets_u32: Vec<u32> = level_offsets.iter().map(|&v| v as u32).collect();
    let level_rows = if n == 0 {
        client.empty(size_of::<i32>())
    } else {
        client.create_from_slice(i32::as_bytes(&rows_packed))
    };
    let level_offsets_dev = client.create_from_slice(u32::as_bytes(&level_offsets_u32));
    (num_levels, level_rows, level_offsets_dev, groups)
}

/// Gather values from source CSR `A` into fill-level factor buffer (`src_map[k] < 0` => `0.0`)
/// and reset breakdown status to `0`.
#[cube(launch_unchecked)]
fn fill_gather_values_kernel<F: Float>(
    src_vals: &Array<F>,
    src_map: &Array<i32>,
    dst_vals: &mut Array<F>,
    status: &mut Array<i32>,
    nnz_u32: u32,
) {
    if ABSOLUTE_POS == 0 {
        status[0] = 0i32;
    }
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    let zero = F::new(0.0);
    while k < nnz {
        let s = src_map[k];
        if s >= 0i32 {
            dst_vals[k] = src_vals[s as usize];
        } else {
            dst_vals[k] = zero;
        }
        k += stride;
    }
}

/// Add optional diagonal shift `vals[diag_ptr[i]] += shift` on GPU.
#[cube(launch_unchecked)]
fn add_diag_shift_kernel<F: Float + CubeElement>(
    diag_ptr: &Array<i32>,
    vals: &mut Array<F>,
    n_u32: u32,
    shift: F,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let dp = diag_ptr[i] as usize;
        vals[dp] += shift;
        i += stride;
    }
}

/// Scatter lower factor values `L` into `L^T` via precomputed map.
#[cube(launch_unchecked)]
fn gather_u32_vals_kernel<F: Float>(
    src: &Array<F>,
    map: &Array<u32>,
    dst: &mut Array<F>,
    len_u32: u32,
) {
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    while k < len {
        dst[k] = src[map[k] as usize];
        k += stride;
    }
}

#[cube]
fn ick_factorize_row<F: Float>(
    row: usize,
    l_row_ptr: &Array<i32>,
    entry_meta: &Array<u32>,
    dot_pairs: &Array<u32>,
    l_vals: &mut Array<F>,
    inv_diag: &mut Array<F>,
    status: &mut Array<i32>,
) {
    let row_start = l_row_ptr[row] as usize;
    let row_end = l_row_ptr[row + 1] as usize;
    let row_diag = row_end - 1;
    let mut diag_sum = F::new(0.0);

    let mut p = row_start;
    while p < row_diag {
        let base = p * 2;
        let j = entry_meta[base] as usize;
        let mut k = entry_meta[base + 1] as usize;
        let k_end = entry_meta[base + 3] as usize;

        let mut dot_val = F::new(0.0);
        while k < k_end {
            let pi = dot_pairs[k * 2] as usize;
            let pj = dot_pairs[k * 2 + 1] as usize;
            dot_val += l_vals[pi] * l_vals[pj];
            k += 1;
        }

        let l_ij = (l_vals[p] - dot_val) * inv_diag[j];
        l_vals[p] = l_ij;
        diag_sum += l_ij * l_ij;
        p += 1;
    }

    let d = l_vals[row_diag] - diag_sum;
    if d > F::new(0.0) {
        let diag = F::sqrt(d);
        l_vals[row_diag] = diag;
        inv_diag[row] = F::new(1.0) / diag;
    } else {
        status[0] = (row + 1) as i32;
        l_vals[row_diag] = F::new(1.0);
        inv_diag[row] = F::new(1.0);
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ick_wide_level_kernel<F: Float>(
    l_row_ptr: &Array<i32>,
    entry_meta: &Array<u32>,
    dot_pairs: &Array<u32>,
    l_vals: &mut Array<F>,
    inv_diag: &mut Array<F>,
    level_rows: &Array<i32>,
    status: &mut Array<i32>,
    level_start_u32: u32,
    level_count_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let start = level_start_u32 as usize;
    let count = level_count_u32 as usize;
    while idx < count {
        let row = level_rows[start + idx] as usize;
        ick_factorize_row::<F>(row, l_row_ptr, entry_meta, dot_pairs, l_vals, inv_diag, status);
        idx += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ick_fused_levels_kernel<F: Float>(
    l_row_ptr: &Array<i32>,
    entry_meta: &Array<u32>,
    dot_pairs: &Array<u32>,
    l_vals: &mut Array<F>,
    inv_diag: &mut Array<F>,
    level_rows: &Array<i32>,
    level_offsets: &Array<u32>,
    status: &mut Array<i32>,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let block_dim = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;
    while lvl < lvl_end {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;
        let mut idx = tid;
        while idx < count {
            let row = level_rows[start + idx] as usize;
            ick_factorize_row::<F>(
                row, l_row_ptr, entry_meta, dot_pairs, l_vals, inv_diag, status,
            );
            idx += block_dim;
        }
        sync_storage();
        lvl += 1;
    }
}

#[cube]
fn iluk_factorize_row<F: Float>(
    row: usize,
    row_info: &Array<u32>,
    lower_meta: &Array<u32>,
    upd_pairs: &Array<u32>,
    lu_vals: &mut Array<F>,
    inv_diag: &mut Array<F>,
    status: &mut Array<i32>,
) {
    let rb = row * 3;
    let mut e = row_info[rb] as usize;
    let e_end = row_info[rb + 1] as usize;
    let diag_i = row_info[rb + 2] as usize;

    while e < e_end {
        let eb = e * 3;
        let pk = lower_meta[eb] as usize;
        let k = lower_meta[eb + 1] as usize;
        let mut u = lower_meta[eb + 2] as usize;
        let u_end = lower_meta[eb + 5] as usize;

        let lik = lu_vals[pk] * inv_diag[k];
        lu_vals[pk] = lik;

        while u < u_end {
            let pi = upd_pairs[u * 2] as usize;
            let pj = upd_pairs[u * 2 + 1] as usize;
            let u_kj = lu_vals[pj];
            lu_vals[pi] -= lik * u_kj;
            u += 1;
        }
        e += 1;
    }

    let u_ii = lu_vals[diag_i];
    if u_ii == F::new(0.0) {
        status[0] = (row + 1) as i32;
        lu_vals[diag_i] = F::new(1.0);
        inv_diag[row] = F::new(1.0);
    } else {
        inv_diag[row] = F::new(1.0) / u_ii;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn iluk_wide_level_kernel<F: Float>(
    row_info: &Array<u32>,
    lower_meta: &Array<u32>,
    upd_pairs: &Array<u32>,
    lu_vals: &mut Array<F>,
    inv_diag: &mut Array<F>,
    level_rows: &Array<i32>,
    status: &mut Array<i32>,
    level_start_u32: u32,
    level_count_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let start = level_start_u32 as usize;
    let count = level_count_u32 as usize;
    while idx < count {
        let row = level_rows[start + idx] as usize;
        iluk_factorize_row::<F>(
            row, row_info, lower_meta, upd_pairs, lu_vals, inv_diag, status,
        );
        idx += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn iluk_fused_levels_kernel<F: Float>(
    row_info: &Array<u32>,
    lower_meta: &Array<u32>,
    upd_pairs: &Array<u32>,
    lu_vals: &mut Array<F>,
    inv_diag: &mut Array<F>,
    level_rows: &Array<i32>,
    level_offsets: &Array<u32>,
    status: &mut Array<i32>,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let block_dim = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;
    while lvl < lvl_end {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;
        let mut idx = tid;
        while idx < count {
            let row = level_rows[start + idx] as usize;
            iluk_factorize_row::<F>(
                row, row_info, lower_meta, upd_pairs, lu_vals, inv_diag, status,
            );
            idx += block_dim;
        }
        sync_storage();
        lvl += 1;
    }
}

// ============================================================================
// IckPreconditioner: Symmetric Level-of-Fill IC(k)
// ============================================================================

struct WavefrontIckInner<R: Runtime, F: Float> {
    n: usize,
    src_nnz: usize,
    src_pattern_id: u64,
    diag_shift: f64,
    l_nnz: usize,
    l_row_ptr: Handle,
    l_diag_ptr: Handle,
    src_map: Handle,
    entry_meta: Handle,
    entry_meta_len: usize,
    dot_pairs: Handle,
    dot_pairs_len: usize,
    l_vals: Handle,
    lt_vals: Handle,
    l_to_lt_map: Handle,
    inv_diag: Handle,
    level_rows: Handle,
    level_offsets_dev: Handle,
    num_levels: usize,
    groups: Vec<FillWaveGroup>,
    l_packed: LevelPackedTriangular<R, F>,
    lt_packed: LevelPackedTriangular<R, F>,
    r_to_l_perm: Handle,
    l_to_lt_perm: Handle,
    lt_to_z_perm: Handle,
    status: Handle,
    scratch_a: Handle,
    scratch_b: Handle,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> WavefrontIckInner<R, F> {
    fn from_pattern(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        perm: &[usize],
        pat_rp: &[i32],
        pat_ci: &[i32],
        pat_src_map: &[i32],
        diag_shift: f64,
    ) -> Result<Self> {
        let n = a.nrows();
        let inv_perm = invert_permutation(perm);

        // Extract sorted lower triangle + diagonal.
        let mut l_rp = Vec::with_capacity(n + 1);
        let mut l_ci = Vec::new();
        let mut l_src_map = Vec::new();
        let mut l_diag_ptr = vec![0i32; n];
        l_rp.push(0i32);
        for row in 0..n {
            let start = pat_rp[row] as usize;
            let end = pat_rp[row + 1] as usize;
            for p in start..end {
                let c = pat_ci[p] as usize;
                if c <= row {
                    if c == row {
                        l_diag_ptr[row] = l_ci.len() as i32;
                    }
                    l_ci.push(c as i32);
                    l_src_map.push(pat_src_map[p]);
                }
            }
            l_rp.push(l_ci.len() as i32);
        }
        let l_nnz = l_ci.len();

        // Precompute zero-branch IC(k) dot-product pairs.
        let mut entry_meta = Vec::with_capacity(2 * l_nnz + 2);
        let mut dot_pairs = Vec::new();
        for row in 0..n {
            let row_start = l_rp[row] as usize;
            let row_end = l_rp[row + 1] as usize;
            let row_diag = row_end - 1;
            for p in row_start..row_end {
                let j = l_ci[p] as usize;
                let dot_start = (dot_pairs.len() / 2) as u32;
                if p < row_diag {
                    let j_start = l_rp[j] as usize;
                    let j_diag = l_rp[j + 1] as usize - 1;
                    let mut pi = row_start;
                    let mut pj = j_start;
                    while pi < p && pj < j_diag {
                        let ci = l_ci[pi];
                        let cj = l_ci[pj];
                        if ci == cj {
                            dot_pairs.push(pi as u32);
                            dot_pairs.push(pj as u32);
                            pi += 1;
                            pj += 1;
                        } else if ci < cj {
                            pi += 1;
                        } else {
                            pj += 1;
                        }
                    }
                }
                entry_meta.push(j as u32);
                entry_meta.push(dot_start);
            }
        }
        entry_meta.push(0u32);
        entry_meta.push((dot_pairs.len() / 2) as u32);

        // Build L^T CSR pattern + direct gather map.
        let mut lt_counts = vec![0usize; n];
        for &c in &l_ci {
            lt_counts[c as usize] += 1;
        }
        let mut lt_rp = Vec::with_capacity(n + 1);
        lt_rp.push(0i32);
        for &cnt in &lt_counts {
            lt_rp.push(lt_rp.last().copied().unwrap() + cnt as i32);
        }
        let mut lt_cursor: Vec<usize> = lt_rp[..n].iter().map(|&v| v as usize).collect();
        let mut lt_ci = vec![0i32; l_nnz];
        let mut l_to_lt = vec![0u32; l_nnz];
        for r in 0..n {
            let rs = l_rp[r] as usize;
            let re = l_rp[r + 1] as usize;
            for (off, &c_i32) in l_ci[rs..re].iter().enumerate() {
                let c = c_i32 as usize;
                let dst = lt_cursor[c];
                lt_ci[dst] = r as i32;
                l_to_lt[dst] = (rs + off) as u32;
                lt_cursor[c] += 1;
            }
        }

        let (num_levels, level_rows, level_offsets_dev, groups) =
            build_wavefront_schedule(client, n, &l_rp, &l_ci);
        let l_packed = LevelPackedTriangular::<R, F>::from_csr_pattern(
            client,
            n,
            &l_rp,
            &l_ci,
            Uplo::Lower,
            false,
        );
        let lt_packed = LevelPackedTriangular::<R, F>::from_csr_pattern(
            client,
            n,
            &lt_rp,
            &lt_ci,
            Uplo::Upper,
            false,
        );

        let r_to_l_vec: Vec<u32> = l_packed
            .perm_host()
            .iter()
            .map(|&ord| perm[ord as usize] as u32)
            .collect();
        let l_inv = l_packed.inv_perm_host();
        let l_to_lt_vec: Vec<u32> = lt_packed
            .perm_host()
            .iter()
            .map(|&ord| l_inv[ord as usize])
            .collect();
        let lt_inv = lt_packed.inv_perm_host();
        let lt_to_z_vec: Vec<u32> = (0..n).map(|orig| lt_inv[inv_perm[orig]]).collect();

        let entry_meta_len = entry_meta.len();
        let dot_pairs_len = dot_pairs.len().max(2);

        let mut inner = Self {
            n,
            src_nnz: a.nnz(),
            src_pattern_id: a.pattern_id(),
            diag_shift,
            l_nnz,
            l_row_ptr: client.create_from_slice(i32::as_bytes(&l_rp)),
            l_diag_ptr: if n == 0 {
                client.empty(size_of::<i32>())
            } else {
                client.create_from_slice(i32::as_bytes(&l_diag_ptr))
            },
            src_map: if l_nnz == 0 {
                client.empty(size_of::<i32>())
            } else {
                client.create_from_slice(i32::as_bytes(&l_src_map))
            },
            entry_meta: client.create_from_slice(u32::as_bytes(&entry_meta)),
            entry_meta_len,
            dot_pairs: if dot_pairs.is_empty() {
                client.empty(2 * size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&dot_pairs))
            },
            dot_pairs_len,
            l_vals: client.empty(l_nnz.max(1) * size_of::<F>()),
            lt_vals: client.empty(l_nnz.max(1) * size_of::<F>()),
            l_to_lt_map: if l_nnz == 0 {
                client.empty(size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&l_to_lt))
            },
            inv_diag: client.empty(n.max(1) * size_of::<F>()),
            level_rows,
            level_offsets_dev,
            num_levels,
            groups,
            l_packed,
            lt_packed,
            r_to_l_perm: if n == 0 {
                client.empty(size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&r_to_l_vec))
            },
            l_to_lt_perm: if n == 0 {
                client.empty(size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&l_to_lt_vec))
            },
            lt_to_z_perm: if n == 0 {
                client.empty(size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&lt_to_z_vec))
            },
            status: client.empty(size_of::<i32>()),
            scratch_a: client.empty(n.max(1) * size_of::<F>()),
            scratch_b: client.empty(n.max(1) * size_of::<F>()),
            _marker: PhantomData,
        };
        inner.refactorize(client, a)?;
        Ok(inner)
    }

    fn refactorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
        if a.nrows() != self.n || a.ncols() != self.n || a.nnz() != self.src_nnz {
            return Err(LibreSparseError::InvalidCsr(
                "IckPreconditioner::refactorize: matrix dimensions/nnz do not match analysis"
                    .into(),
            ));
        }
        if a.pattern_id() != self.src_pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "IckPreconditioner::refactorize: matrix sparsity pattern does not match analysis"
                    .into(),
            ));
        }
        if self.n == 0 || self.l_nnz == 0 {
            return Ok(());
        }

        let (cc_g, cd_g) = launch_config_1d(self.l_nnz);
        unsafe {
            fill_gather_values_kernel::launch_unchecked::<F, R>(
                client,
                cc_g.clone(),
                cd_g,
                a.values_arg(),
                ArrayArg::from_raw_parts(self.src_map.clone(), self.l_nnz),
                ArrayArg::from_raw_parts(self.l_vals.clone(), self.l_nnz),
                ArrayArg::from_raw_parts(self.status.clone(), 1),
                self.l_nnz as u32,
            );
        }
        if self.diag_shift != 0.0 {
            let shift_f: F = <F as num_traits::NumCast>::from(self.diag_shift).unwrap();
            let (cc_n, cd_n) = launch_config_1d(self.n);
            unsafe {
                add_diag_shift_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_n,
                    cd_n,
                    ArrayArg::from_raw_parts(self.l_diag_ptr.clone(), self.n),
                    ArrayArg::from_raw_parts(self.l_vals.clone(), self.l_nnz),
                    self.n as u32,
                    shift_f,
                );
            }
        }

        for &group in &self.groups {
            match group {
                FillWaveGroup::Fused {
                    lvl_start,
                    lvl_end,
                    threads,
                } => unsafe {
                    ick_fused_levels_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        ArrayArg::from_raw_parts(self.l_row_ptr.clone(), self.n + 1),
                        ArrayArg::from_raw_parts(self.entry_meta.clone(), self.entry_meta_len),
                        ArrayArg::from_raw_parts(self.dot_pairs.clone(), self.dot_pairs_len),
                        ArrayArg::from_raw_parts(self.l_vals.clone(), self.l_nnz),
                        ArrayArg::from_raw_parts(self.inv_diag.clone(), self.n),
                        ArrayArg::from_raw_parts(self.level_rows.clone(), self.n),
                        ArrayArg::from_raw_parts(
                            self.level_offsets_dev.clone(),
                            self.num_levels + 1,
                        ),
                        ArrayArg::from_raw_parts(self.status.clone(), 1),
                        lvl_start as u32,
                        lvl_end as u32,
                    );
                },
                FillWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        ick_wide_level_kernel::launch_unchecked::<F, R>(
                            client,
                            cc,
                            cd,
                            ArrayArg::from_raw_parts(self.l_row_ptr.clone(), self.n + 1),
                            ArrayArg::from_raw_parts(self.entry_meta.clone(), self.entry_meta_len),
                            ArrayArg::from_raw_parts(self.dot_pairs.clone(), self.dot_pairs_len),
                            ArrayArg::from_raw_parts(self.l_vals.clone(), self.l_nnz),
                            ArrayArg::from_raw_parts(self.inv_diag.clone(), self.n),
                            ArrayArg::from_raw_parts(self.level_rows.clone(), self.n),
                            ArrayArg::from_raw_parts(self.status.clone(), 1),
                            start as u32,
                            count as u32,
                        );
                    }
                }
            }
        }

        let status_bytes = client
            .read_one(self.status.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let st = i32::from_bytes(&status_bytes)[0];
        if st > 0 {
            return Err(LibreSparseError::NotPositiveDefinite {
                pivot: st as usize,
            });
        }

        unsafe {
            gather_u32_vals_kernel::launch_unchecked::<F, R>(
                client,
                cc_g,
                cd_g,
                ArrayArg::from_raw_parts(self.l_vals.clone(), self.l_nnz),
                ArrayArg::from_raw_parts(self.l_to_lt_map.clone(), self.l_nnz),
                ArrayArg::from_raw_parts(self.lt_vals.clone(), self.l_nnz),
                self.l_nnz as u32,
            );
        }
        self.l_packed
            .update_values(client, &self.l_vals, self.l_nnz, Some(&self.inv_diag));
        self.lt_packed
            .update_values(client, &self.lt_vals, self.l_nnz, Some(&self.inv_diag));
        Ok(())
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "IckPreconditioner::apply",
                expected: self.n,
                actual: if r.len() != self.n { r.len() } else { z.len() },
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        gather_perm_vec::<R, F>(
            client,
            r.handle(),
            self.n,
            &self.r_to_l_perm,
            &self.scratch_a,
            self.n,
        );
        self.l_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<R, F>(
            client,
            &self.scratch_b,
            self.n,
            &self.l_to_lt_perm,
            &self.scratch_a,
            self.n,
        );
        self.lt_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<R, F>(
            client,
            &self.scratch_b,
            self.n,
            &self.lt_to_z_perm,
            z.handle(),
            self.n,
        );
        Ok(())
    }
}

enum IckBackend<R: Runtime, F: Float> {
    Wavefront(Box<WavefrontIckInner<R, F>>),
    ParIc(Box<ParIc0Preconditioner<R, F>>),
}

/// Level-of-fill Incomplete Cholesky preconditioner `IC(k)` (`A ≈ Pᵀ L Lᵀ P`) for symmetric
/// positive-definite (SPD) sparse matrices.
///
/// # Usage and Pairing
/// Use `IckPreconditioner` when zero-fill [`Ic0Preconditioner`](crate::Ic0Preconditioner) yields
/// slow Krylov convergence or encounters breakdown on stiff SPD systems (e.g., high-contrast
/// elliptic PDEs, 3-D elasticity, structural FEM). Allowing controlled symbolic fill (`k = 1, 2,
/// ...`), optional fill-reducing symmetric ordering ([`Ordering::Rcm`], [`Ordering::Amd`]), and
/// optional positive diagonal shift produces a stronger SPD preconditioner `M = Pᵀ L Lᵀ P` that
/// pairs directly with [`PcgSolver`](crate::PcgSolver), [`MinresSolver`](crate::MinresSolver), and
/// [`lobpcg_solve`](crate::lobpcg_solve).
///
/// # Implementation
/// Combines exact Saad Algorithm 10.5 symbolic level-of-fill analysis (on the symmetrized pattern
/// of `P A Pᵀ`) with GPU numeric factorization—either exact level-scheduled wavefronts (default)
/// or Chow–Patel asynchronous `ParIC(k)` sweeps when [`IckConfig::use_par_factor`] is enabled—and
/// coalesced `LevelPackedTriangular` apply fusing symmetric permutation `P` with zero per-apply
/// allocations.
///
/// # References
/// - J. A. Meijerink and H. A. van der Vorst (1977), *An Iterative Solution Method for Linear
///   Systems of Which the Coefficient Matrix is a Symmetric M-Matrix*, Math. Comp., 31(137).
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 10.3.
/// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
pub struct IckPreconditioner<R: Runtime, F: Float> {
    fill_level: usize,
    src_nnz: usize,
    backend: IckBackend<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> IckPreconditioner<R, F> {
    /// Analyze and factorize a symmetric SPD [`CsrMatrix`] with the default [`IckConfig`]
    /// (`IC(1)`, natural ordering, exact GPU wavefront factorization).
    ///
    /// # Parameters
    /// - `client`: Compute client used for pattern readback, buffer upload, and GPU factorization.
    /// - `a`: Square symmetric positive-definite [`CsrMatrix`].
    ///
    /// # Returns
    /// A ready-to-apply [`IckPreconditioner`].
    ///
    /// # Errors
    /// Propagates all errors from [`Self::from_csr_with_config`].
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        Self::from_csr_with_config(client, a, &IckConfig::default())
    }

    /// Analyze and factorize a symmetric SPD [`CsrMatrix`] with an explicit [`IckConfig`].
    ///
    /// # Algorithm
    /// 1. Computes the symmetric permutation `P` specified by `config.ordering` and permutes the
    ///    sparsity pattern to `P A Pᵀ`.
    /// 2. Symmetrizes the pattern and runs exact Saad symbolic level-of-fill analysis up to
    ///    `config.fill_level` (`k`).
    /// 3. Dispatches GPU numeric factorization to either the exact DAG wavefront backend or
    ///    Chow–Patel asynchronous `ParIC(k)` sweeps (`config.use_par_factor`), applying
    ///    `config.diag_shift` to diagonal entries if nonzero.
    ///
    /// # References
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Algorithm
    ///   10.5 & Section 10.3.
    /// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
    ///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
    ///
    /// # Parameters
    /// - `client`: Compute client used for symbolic upload and GPU numeric factorization.
    /// - `a`: Square symmetric positive-definite [`CsrMatrix`].
    /// - `config`: Fill level `k`, ordering, backend selection, and optional diagonal shift.
    ///
    /// # Returns
    /// A ready-to-apply [`IckPreconditioner`] supporting zero-allocation [`Self::refactorize`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::NumericalBreakdown`] if a structural diagonal is missing when
    ///   `config.diag_shift <= 0.0`.
    /// - [`LibreSparseError::NotPositiveDefinite`] if numeric factorization encounters a
    ///   non-positive pivot `d ≤ 0`.
    /// - [`LibreSparseError::DeviceError`] or ordering errors propagated during setup.
    pub fn from_csr_with_config(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: &IckConfig,
    ) -> Result<Self> {
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "IckPreconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let (rp, ci) = a.pattern_to_host(client)?;
        let perm = resolve_square_ordering(n, &rp, &ci, &config.ordering)?;
        let (p_rp, p_ci, p_src_map) =
            build_permuted_csr_pattern(n, n, &rp, &ci, &perm, &perm)?;
        let (s_rp, s_ci, s_map) = symmetrize_csr_pattern(n, &p_rp, &p_ci, &p_src_map);
        let (k_rp, k_ci, k_map) = symbolic_iluk_pattern(
            n,
            &s_rp,
            &s_ci,
            &s_map,
            config.fill_level,
            config.diag_shift > 0.0,
        )?;

        let backend = if config.use_par_factor {
            let par_cfg = ParIluConfig {
                sweeps: config.par_sweeps.max(1),
                apply_mode: ParIluApplyMode::ExactSpTrsv,
                diag_shift: config.diag_shift,
                ordering: Ordering::Natural,
            };
            IckBackend::ParIc(Box::new(ParIc0Preconditioner::from_pattern_and_csr(
                client, a, &perm, &k_rp, &k_ci, &k_map, &par_cfg,
            )?))
        } else {
            IckBackend::Wavefront(Box::new(WavefrontIckInner::from_pattern(
                client,
                a,
                &perm,
                &k_rp,
                &k_ci,
                &k_map,
                config.diag_shift,
            )?))
        };

        Ok(Self {
            fill_level: config.fill_level,
            src_nnz: a.nnz(),
            backend,
        })
    }

    /// Recompute numeric `IC(k)` factors on the GPU for an updated matrix `a` sharing the same
    /// sparsity pattern (**zero GPU allocations**).
    ///
    /// Reuses the precomputed symbolic fill pattern, ordering, and wavefront/ParIC schedules
    /// built during [`Self::from_csr_with_config`].
    ///
    /// # Parameters
    /// - `client`: Compute client used to run GPU refactorization kernels.
    /// - `a`: Updated square [`CsrMatrix`] with the exact same `pattern_id`, dimensions, and `nnz`
    ///   as the matrix analyzed in [`Self::from_csr_with_config`].
    ///
    /// # Returns
    /// `Ok(())` once `L`, `Lᵀ`, and level-packed triangular solve buffers are updated.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions, `nnz`, or `pattern_id` do not match
    ///   analysis.
    /// - [`LibreSparseError::NotPositiveDefinite`] if a non-positive pivot `d ≤ 0` is encountered.
    /// - [`LibreSparseError::DeviceError`] on GPU status readback failure.
    pub fn refactorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
        match &mut self.backend {
            IckBackend::Wavefront(inner) => inner.refactorize(client, a),
            IckBackend::ParIc(par) => par.refactorize(client, a),
        }
    }

    /// Symbolic fill level `k` configured for this `IC(k)` preconditioner.
    ///
    /// # Returns
    /// The fill level `k ≥ 0`.
    #[inline]
    pub fn fill_level(&self) -> usize {
        self.fill_level
    }

    /// Number of stored nonzeros in the lower Cholesky factor `L` (including diagonal).
    ///
    /// # Returns
    /// Nonzero count `nnz(L)`.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        match &self.backend {
            IckBackend::Wavefront(inner) => inner.l_nnz,
            IckBackend::ParIc(par) => par.factor_nnz(),
        }
    }

    /// Approximate fill ratio `2 · nnz(L) / nnz(A)` relative to the input matrix `A`.
    ///
    /// # Returns
    /// Ratio of factor storage to original matrix storage (`1.0` if `nnz(A) == 0`).
    #[inline]
    pub fn fill_ratio(&self) -> f64 {
        let l_nnz = self.factor_nnz();
        if self.src_nnz == 0 {
            1.0
        } else {
            (2.0 * l_nnz as f64) / (self.src_nnz as f64)
        }
    }

    /// Number of DAG wavefront levels in the lower factor `L` for triangular solves.
    ///
    /// # Returns
    /// Count of triangular-solve dependency levels in `L`.
    #[inline]
    pub fn num_levels(&self) -> usize {
        match &self.backend {
            IckBackend::Wavefront(inner) => inner.l_packed.num_levels(),
            IckBackend::ParIc(par) => par.num_levels(),
        }
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for IckPreconditioner<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        match &self.backend {
            IckBackend::Wavefront(inner) => inner.apply(client, r, z),
            IckBackend::ParIc(par) => par.apply(client, r, z),
        }
    }
}

// ============================================================================
// IlukPreconditioner: Level-of-Fill ILU(k)
// ============================================================================

struct WavefrontIlukInner<R: Runtime, F: Float> {
    n: usize,
    src_nnz: usize,
    src_pattern_id: u64,
    diag_shift: f64,
    lu_nnz: usize,
    lu_vals: Handle,
    diag_ptr: Handle,
    src_map: Handle,
    row_info: Handle,
    row_info_len: usize,
    lower_meta: Handle,
    lower_meta_len: usize,
    upd_pairs: Handle,
    upd_pairs_len: usize,
    inv_diag: Handle,
    level_rows: Handle,
    level_offsets_dev: Handle,
    num_levels: usize,
    groups: Vec<FillWaveGroup>,
    l_packed: LevelPackedTriangular<R, F>,
    u_packed: LevelPackedTriangular<R, F>,
    r_to_l_perm: Handle,
    l_to_u_perm: Handle,
    u_to_z_perm: Handle,
    status: Handle,
    scratch_a: Handle,
    scratch_b: Handle,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> WavefrontIlukInner<R, F> {
    fn from_pattern(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        perm: &[usize],
        lu_rp: &[i32],
        lu_ci: &[i32],
        lu_src_map: &[i32],
        diag_shift: f64,
    ) -> Result<Self> {
        let n = a.nrows();
        let inv_perm = invert_permutation(perm);
        let lu_nnz = lu_ci.len();

        let mut diag_ptr = vec![0i32; n];
        for (row, dp) in diag_ptr.iter_mut().enumerate() {
            let start = lu_rp[row] as usize;
            let end = lu_rp[row + 1] as usize;
            let mut found = false;
            for (p, &c) in lu_ci.iter().enumerate().take(end).skip(start) {
                if c as usize == row {
                    *dp = p as i32;
                    found = true;
                    break;
                }
            }
            if !found {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: 0,
                    reason: format!("ILU(k): missing diagonal at ordered row {row}"),
                });
            }
        }

        // Precompute zero-branch elimination schedule (same layout as Ilu0Preconditioner).
        let mut row_info = Vec::with_capacity(3 * n);
        let mut lower_meta: Vec<u32> = Vec::new();
        let mut upd_pairs: Vec<u32> = Vec::new();
        for (row, &dp_i) in diag_ptr.iter().enumerate() {
            let row_start = lu_rp[row] as usize;
            let row_end = lu_rp[row + 1] as usize;
            let diag_i = dp_i as usize;
            let lower_start = (lower_meta.len() / 3) as u32;
            for pk in row_start..diag_i {
                let k = lu_ci[pk] as usize;
                let diag_k = diag_ptr[k] as usize;
                let k_end = lu_rp[k + 1] as usize;
                let upd_start = (upd_pairs.len() / 2) as u32;
                let mut pi = pk + 1;
                let mut pj = diag_k + 1;
                while pi < row_end && pj < k_end {
                    let ci = lu_ci[pi];
                    let cj = lu_ci[pj];
                    if ci == cj {
                        upd_pairs.push(pi as u32);
                        upd_pairs.push(pj as u32);
                        pi += 1;
                        pj += 1;
                    } else if ci < cj {
                        pi += 1;
                    } else {
                        pj += 1;
                    }
                }
                lower_meta.push(pk as u32);
                lower_meta.push(k as u32);
                lower_meta.push(upd_start);
            }
            let lower_end = (lower_meta.len() / 3) as u32;
            row_info.push(lower_start);
            row_info.push(lower_end);
            row_info.push(diag_i as u32);
        }
        lower_meta.push(0u32);
        lower_meta.push(0u32);
        lower_meta.push((upd_pairs.len() / 2) as u32);

        let row_info_len = row_info.len().max(3);
        let lower_meta_len = lower_meta.len();
        let upd_pairs_len = upd_pairs.len().max(2);

        let (num_levels, level_rows, level_offsets_dev, groups) =
            build_wavefront_schedule(client, n, lu_rp, lu_ci);
        let l_packed = LevelPackedTriangular::<R, F>::from_csr_pattern(
            client,
            n,
            lu_rp,
            lu_ci,
            Uplo::Lower,
            true,
        );
        let u_packed = LevelPackedTriangular::<R, F>::from_csr_pattern(
            client,
            n,
            lu_rp,
            lu_ci,
            Uplo::Upper,
            false,
        );

        let r_to_l_vec: Vec<u32> = l_packed
            .perm_host()
            .iter()
            .map(|&ord| perm[ord as usize] as u32)
            .collect();
        let l_inv = l_packed.inv_perm_host();
        let l_to_u_vec: Vec<u32> = u_packed
            .perm_host()
            .iter()
            .map(|&ord| l_inv[ord as usize])
            .collect();
        let u_inv = u_packed.inv_perm_host();
        let u_to_z_vec: Vec<u32> = (0..n).map(|orig| u_inv[inv_perm[orig]]).collect();

        let mut inner = Self {
            n,
            src_nnz: a.nnz(),
            src_pattern_id: a.pattern_id(),
            diag_shift,
            lu_nnz,
            lu_vals: client.empty(lu_nnz.max(1) * size_of::<F>()),
            diag_ptr: if n == 0 {
                client.empty(size_of::<i32>())
            } else {
                client.create_from_slice(i32::as_bytes(&diag_ptr))
            },
            src_map: if lu_nnz == 0 {
                client.empty(size_of::<i32>())
            } else {
                client.create_from_slice(i32::as_bytes(lu_src_map))
            },
            row_info: if row_info.is_empty() {
                client.empty(3 * size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&row_info))
            },
            row_info_len,
            lower_meta: client.create_from_slice(u32::as_bytes(&lower_meta)),
            lower_meta_len,
            upd_pairs: if upd_pairs.is_empty() {
                client.empty(2 * size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&upd_pairs))
            },
            upd_pairs_len,
            inv_diag: client.empty(n.max(1) * size_of::<F>()),
            level_rows,
            level_offsets_dev,
            num_levels,
            groups,
            l_packed,
            u_packed,
            r_to_l_perm: if n == 0 {
                client.empty(size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&r_to_l_vec))
            },
            l_to_u_perm: if n == 0 {
                client.empty(size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&l_to_u_vec))
            },
            u_to_z_perm: if n == 0 {
                client.empty(size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&u_to_z_vec))
            },
            status: client.empty(size_of::<i32>()),
            scratch_a: client.empty(n.max(1) * size_of::<F>()),
            scratch_b: client.empty(n.max(1) * size_of::<F>()),
            _marker: PhantomData,
        };
        inner.refactorize(client, a)?;
        Ok(inner)
    }

    fn refactorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
        if a.nrows() != self.n || a.ncols() != self.n || a.nnz() != self.src_nnz {
            return Err(LibreSparseError::InvalidCsr(
                "IlukPreconditioner::refactorize: matrix dimensions/nnz do not match analysis"
                    .into(),
            ));
        }
        if a.pattern_id() != self.src_pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "IlukPreconditioner::refactorize: matrix sparsity pattern does not match analysis"
                    .into(),
            ));
        }
        if self.n == 0 || self.lu_nnz == 0 {
            return Ok(());
        }

        let (cc_g, cd_g) = launch_config_1d(self.lu_nnz);
        unsafe {
            fill_gather_values_kernel::launch_unchecked::<F, R>(
                client,
                cc_g,
                cd_g,
                a.values_arg(),
                ArrayArg::from_raw_parts(self.src_map.clone(), self.lu_nnz),
                ArrayArg::from_raw_parts(self.lu_vals.clone(), self.lu_nnz),
                ArrayArg::from_raw_parts(self.status.clone(), 1),
                self.lu_nnz as u32,
            );
        }
        if self.diag_shift != 0.0 {
            let shift_f: F = <F as num_traits::NumCast>::from(self.diag_shift).unwrap();
            let (cc_n, cd_n) = launch_config_1d(self.n);
            unsafe {
                add_diag_shift_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_n,
                    cd_n,
                    ArrayArg::from_raw_parts(self.diag_ptr.clone(), self.n),
                    ArrayArg::from_raw_parts(self.lu_vals.clone(), self.lu_nnz),
                    self.n as u32,
                    shift_f,
                );
            }
        }

        for &group in &self.groups {
            match group {
                FillWaveGroup::Fused {
                    lvl_start,
                    lvl_end,
                    threads,
                } => unsafe {
                    iluk_fused_levels_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        ArrayArg::from_raw_parts(self.row_info.clone(), self.row_info_len),
                        ArrayArg::from_raw_parts(self.lower_meta.clone(), self.lower_meta_len),
                        ArrayArg::from_raw_parts(self.upd_pairs.clone(), self.upd_pairs_len),
                        ArrayArg::from_raw_parts(self.lu_vals.clone(), self.lu_nnz),
                        ArrayArg::from_raw_parts(self.inv_diag.clone(), self.n),
                        ArrayArg::from_raw_parts(self.level_rows.clone(), self.n),
                        ArrayArg::from_raw_parts(
                            self.level_offsets_dev.clone(),
                            self.num_levels + 1,
                        ),
                        ArrayArg::from_raw_parts(self.status.clone(), 1),
                        lvl_start as u32,
                        lvl_end as u32,
                    );
                },
                FillWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        iluk_wide_level_kernel::launch_unchecked::<F, R>(
                            client,
                            cc,
                            cd,
                            ArrayArg::from_raw_parts(self.row_info.clone(), self.row_info_len),
                            ArrayArg::from_raw_parts(self.lower_meta.clone(), self.lower_meta_len),
                            ArrayArg::from_raw_parts(self.upd_pairs.clone(), self.upd_pairs_len),
                            ArrayArg::from_raw_parts(self.lu_vals.clone(), self.lu_nnz),
                            ArrayArg::from_raw_parts(self.inv_diag.clone(), self.n),
                            ArrayArg::from_raw_parts(self.level_rows.clone(), self.n),
                            ArrayArg::from_raw_parts(self.status.clone(), 1),
                            start as u32,
                            count as u32,
                        );
                    }
                }
            }
        }

        let status_bytes = client
            .read_one(self.status.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let st = i32::from_bytes(&status_bytes)[0];
        if st > 0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: format!("ILU(k): zero pivot at ordered row {}", st - 1),
            });
        }

        self.l_packed
            .update_values(client, &self.lu_vals, self.lu_nnz, None);
        self.u_packed
            .update_values(client, &self.lu_vals, self.lu_nnz, Some(&self.inv_diag));
        Ok(())
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "IlukPreconditioner::apply",
                expected: self.n,
                actual: if r.len() != self.n { r.len() } else { z.len() },
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        gather_perm_vec::<R, F>(
            client,
            r.handle(),
            self.n,
            &self.r_to_l_perm,
            &self.scratch_a,
            self.n,
        );
        self.l_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<R, F>(
            client,
            &self.scratch_b,
            self.n,
            &self.l_to_u_perm,
            &self.scratch_a,
            self.n,
        );
        self.u_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<R, F>(
            client,
            &self.scratch_b,
            self.n,
            &self.u_to_z_perm,
            z.handle(),
            self.n,
        );
        Ok(())
    }
}

enum IlukBackend<R: Runtime, F: Float> {
    Wavefront(Box<WavefrontIlukInner<R, F>>),
    ParIlu(Box<ParIlu0Preconditioner<R, F>>),
}

/// Level-of-fill Incomplete LU preconditioner `ILU(k)` (`A ≈ Pᵀ L U P`) for general
/// non-symmetric sparse matrices.
///
/// # Usage and Pairing
/// Use `IlukPreconditioner` when zero-fill [`Ilu0Preconditioner`](crate::Ilu0Preconditioner)
/// causes Krylov solvers to stagnate on stiff, indefinite, or strongly non-symmetric systems
/// (e.g., convection-diffusion, Navier–Stokes, semiconductor / circuit Jacobians). Allowing
/// controlled symbolic fill (`k = 1, 2, ...`), optional fill-reducing symmetric ordering
/// ([`Ordering::Rcm`], [`Ordering::Amd`]), and optional diagonal shift yields a much stronger
/// preconditioner `M = Pᵀ L U P` that pairs naturally with [`GmresSolver`](crate::GmresSolver),
/// [`FgmresSolver`](crate::FgmresSolver), [`BiCgStabSolver`](crate::BiCgStabSolver), and
/// [`IdrsSolver`](crate::IdrsSolver). When numerical magnitude-based dropping or equilibration /
/// MC64 matching is required (e.g., zero diagonals or widely varying entry scales), prefer
/// [`IlutPreconditioner`].
///
/// # Implementation
/// Combines exact Saad Algorithm 10.5 symbolic level-of-fill analysis on `P A Pᵀ` with GPU numeric
/// factorization—either exact level-scheduled wavefronts (default) or Chow–Patel asynchronous
/// `ParILU(k)` sweeps when [`IlukConfig::use_par_factor`] is enabled—and coalesced
/// `LevelPackedTriangular` apply fusing symmetric permutation `P` with zero per-apply allocations.
///
/// # References
/// - J. A. Meijerink and H. A. van der Vorst (1977), *An Iterative Solution Method for Linear
///   Systems of Which the Coefficient Matrix is a Symmetric M-Matrix*, Math. Comp., 31(137).
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Algorithm 10.5
///   & Section 10.3.3.
/// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
pub struct IlukPreconditioner<R: Runtime, F: Float> {
    fill_level: usize,
    src_nnz: usize,
    backend: IlukBackend<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> IlukPreconditioner<R, F> {
    /// Analyze and factorize a square [`CsrMatrix`] with the default [`IlukConfig`] (`ILU(1)`,
    /// natural ordering, exact GPU wavefront factorization).
    ///
    /// # Parameters
    /// - `client`: Compute client used for pattern readback, buffer upload, and GPU factorization.
    /// - `a`: Square [`CsrMatrix`] to factorize.
    ///
    /// # Returns
    /// A ready-to-apply [`IlukPreconditioner`].
    ///
    /// # Errors
    /// Propagates all errors from [`Self::from_csr_with_config`].
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        Self::from_csr_with_config(client, a, &IlukConfig::default())
    }

    /// Analyze and factorize a square [`CsrMatrix`] with an explicit [`IlukConfig`].
    ///
    /// # Algorithm
    /// 1. Computes the symmetric ordering `P` requested by `config.ordering` and permutes the
    ///    sparsity pattern to `P A Pᵀ`.
    /// 2. Runs exact Saad Algorithm 10.5 symbolic level-of-fill analysis up to
    ///    `config.fill_level` (`k`).
    /// 3. Dispatches GPU numeric factorization to either the exact DAG wavefront backend or
    ///    Chow–Patel asynchronous `ParILU(k)` sweeps (`config.use_par_factor`), adding
    ///    `config.diag_shift` to diagonal entries if nonzero.
    ///
    /// # References
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Algorithm
    ///   10.5.
    /// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
    ///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
    ///
    /// # Parameters
    /// - `client`: Compute client used for symbolic upload and GPU numeric factorization.
    /// - `a`: Square [`CsrMatrix`] to factorize.
    /// - `config`: Fill level `k`, ordering, backend selection, and optional diagonal shift.
    ///
    /// # Returns
    /// A ready-to-apply [`IlukPreconditioner`] supporting zero-allocation [`Self::refactorize`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::NumericalBreakdown`] if a structural diagonal is missing (when
    ///   `config.diag_shift == 0.0`) or if numeric factorization encounters a zero pivot
    ///   `u_{ii} == 0`.
    /// - [`LibreSparseError::DeviceError`] or ordering errors propagated during setup.
    pub fn from_csr_with_config(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: &IlukConfig,
    ) -> Result<Self> {
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "IlukPreconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let (rp, ci) = a.pattern_to_host(client)?;
        let perm = resolve_square_ordering(n, &rp, &ci, &config.ordering)?;
        let (p_rp, p_ci, p_src_map) =
            build_permuted_csr_pattern(n, n, &rp, &ci, &perm, &perm)?;
        let (k_rp, k_ci, k_map) = symbolic_iluk_pattern(
            n,
            &p_rp,
            &p_ci,
            &p_src_map,
            config.fill_level,
            config.diag_shift != 0.0,
        )?;

        let backend = if config.use_par_factor {
            let par_cfg = ParIluConfig {
                sweeps: config.par_sweeps.max(1),
                apply_mode: ParIluApplyMode::ExactSpTrsv,
                diag_shift: config.diag_shift,
                ordering: Ordering::Natural,
            };
            IlukBackend::ParIlu(Box::new(ParIlu0Preconditioner::from_pattern_and_csr(
                client, a, &perm, &k_rp, &k_ci, &k_map, &par_cfg,
            )?))
        } else {
            IlukBackend::Wavefront(Box::new(WavefrontIlukInner::from_pattern(
                client,
                a,
                &perm,
                &k_rp,
                &k_ci,
                &k_map,
                config.diag_shift,
            )?))
        };

        Ok(Self {
            fill_level: config.fill_level,
            src_nnz: a.nnz(),
            backend,
        })
    }

    /// Recompute numeric `ILU(k)` factors on the GPU for an updated matrix `a` sharing the same
    /// sparsity pattern (**zero GPU allocations**).
    ///
    /// Reuses the precomputed symbolic fill pattern, ordering, and wavefront/ParILU schedules
    /// built during [`Self::from_csr_with_config`].
    ///
    /// # Parameters
    /// - `client`: Compute client used to run GPU refactorization kernels.
    /// - `a`: Updated square [`CsrMatrix`] with the exact same `pattern_id`, dimensions, and `nnz`
    ///   as the matrix analyzed in [`Self::from_csr_with_config`].
    ///
    /// # Returns
    /// `Ok(())` once `L`, `U`, and level-packed triangular solve buffers are updated.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions, `nnz`, or `pattern_id` do not match
    ///   analysis.
    /// - [`LibreSparseError::NumericalBreakdown`] if a zero pivot `u_{ii} == 0` is encountered.
    /// - [`LibreSparseError::DeviceError`] on GPU status readback failure.
    pub fn refactorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
        match &mut self.backend {
            IlukBackend::Wavefront(inner) => inner.refactorize(client, a),
            IlukBackend::ParIlu(par) => par.refactorize(client, a),
        }
    }

    /// Symbolic fill level `k` configured for this `ILU(k)` preconditioner.
    ///
    /// # Returns
    /// The fill level `k ≥ 0`.
    #[inline]
    pub fn fill_level(&self) -> usize {
        self.fill_level
    }

    /// Total stored nonzeros across `L` (strict lower) and `U` (diagonal + strict upper).
    ///
    /// # Returns
    /// Combined factor nonzero count `nnz(L + U - I)`.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        match &self.backend {
            IlukBackend::Wavefront(inner) => inner.lu_nnz,
            IlukBackend::ParIlu(par) => par.factor_nnz(),
        }
    }

    /// Fill ratio `nnz(L + U - I) / nnz(A)` relative to the input matrix `A`.
    ///
    /// # Returns
    /// Ratio of stored factor entries to original matrix nonzeros (`1.0` if `nnz(A) == 0`).
    #[inline]
    pub fn fill_ratio(&self) -> f64 {
        if self.src_nnz == 0 {
            1.0
        } else {
            (self.factor_nnz() as f64) / (self.src_nnz as f64)
        }
    }

    /// Number of DAG wavefront levels in the lower factor `L` for triangular solves.
    ///
    /// # Returns
    /// Count of triangular-solve dependency levels in `L`.
    #[inline]
    pub fn num_levels(&self) -> usize {
        match &self.backend {
            IlukBackend::Wavefront(inner) => inner.l_packed.num_levels(),
            IlukBackend::ParIlu(par) => par.num_levels(),
        }
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for IlukPreconditioner<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        match &self.backend {
            IlukBackend::Wavefront(inner) => inner.apply(client, r, z),
            IlukBackend::ParIlu(par) => par.apply(client, r, z),
        }
    }
}

// ============================================================================
// IlutPreconditioner: Saad Dual-Threshold ILUT(p, tau)
// ============================================================================

/// Saad dual-threshold Incomplete LU preconditioner `ILUT(p, τ)`
/// (`A ≈ D_r⁻¹ Q_rᵀ Pᵀ L U P D_c⁻¹`) for challenging general non-symmetric and indefinite sparse
/// matrices.
///
/// # Usage and Pairing
/// Use `IlutPreconditioner` when structural level-of-fill methods
/// ([`Ilu0Preconditioner`](crate::Ilu0Preconditioner), [`IlukPreconditioner`]) fail due to large
/// fill-in, poor numerical scaling, strong convection/indefiniteness, or structurally zero
/// diagonals (e.g., saddle-point, KKT, circuit, or chemical kinetics Jacobians). Because dropping
/// is driven by actual entry magnitudes (`τ · ‖A_{i,:}‖₂`) capped by `p` entries per row, `ILUT`
/// often achieves higher accuracy per nonzero than `ILU(k)`, and optional [`EquilibrationMethod`]
/// (including MC64 maximum-weight matching) eliminates zero diagonals before elimination.
///
/// Pairs naturally with [`GmresSolver`](crate::GmresSolver),
/// [`FgmresSolver`](crate::FgmresSolver), [`BiCgStabSolver`](crate::BiCgStabSolver), and
/// [`IdrsSolver`](crate::IdrsSolver). Note that because the sparsity pattern depends on numeric
/// values, `IlutPreconditioner` is rebuilt via [`Self::from_csr_with_config`] when matrix entries
/// change significantly.
///
/// # Implementation
/// Computes dual-threshold dropped `L` and `U` factors in `f64` using an `O(nnz)` sparse
/// accumulator with pivot stabilization, uploads the factors to GPU `LevelPackedTriangular`
/// storage, and fuses both MC64 row permutation `Q_r` and symmetric ordering `P` into GPU gather
/// permutations for zero-allocation [`Preconditioner::apply`].
///
/// # References
/// - Y. Saad (1994), *ILUT: A Dual Threshold Incomplete LU Factorization*, Numerical Linear
///   Algebra with Applications, 1(4):387–402.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 10.4.
pub struct IlutPreconditioner<R: Runtime, F: Float> {
    n: usize,
    src_nnz: usize,
    factor_nnz: usize,
    l_packed: LevelPackedTriangular<R, F>,
    u_packed: LevelPackedTriangular<R, F>,
    r_to_l_perm: Handle,
    l_to_u_perm: Handle,
    u_to_z_perm: Handle,
    equil: Option<EquilibrationResult<R, F>>,
    scratch_a: Handle,
    scratch_b: Handle,
    scratch_eq: Option<DeviceVec<R, F>>,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> IlutPreconditioner<R, F> {
    /// Factorize a square [`CsrMatrix`] using the default [`IlutConfig`] (`drop_tol = 1e-3`,
    /// `max_fill_per_row = 20`, `pivot_tol = 1e-12`, natural ordering, no equilibration).
    ///
    /// # Parameters
    /// - `client`: Compute client used to read the matrix and upload packed GPU factors.
    /// - `a`: Square [`CsrMatrix`] to factorize.
    ///
    /// # Returns
    /// A ready-to-apply [`IlutPreconditioner`].
    ///
    /// # Errors
    /// Propagates all errors from [`Self::from_csr_with_config`].
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        Self::from_csr_with_config(client, a, &IlutConfig::default())
    }

    /// Factorize a square [`CsrMatrix`] using Saad's dual-threshold `ILUT(p, τ)` with an explicit
    /// [`IlutConfig`].
    ///
    /// # Algorithm
    /// 1. If `config.equilibration` is not [`EquilibrationMethod::None`], equilibrates `A` on the
    ///    GPU into `Ã = Q_r D_r A D_c`.
    /// 2. Applies symmetric ordering `P` (`config.ordering`) to `Ã`.
    /// 3. Performs row-by-row IKJ Gaussian elimination in `f64` using an `O(nnz_row)` sparse
    ///    accumulator: multipliers `w_k = w_k / u_{kk}` smaller than `τ · ‖A_{i,:}‖₂` are dropped,
    ///    at most `p = config.max_fill_per_row` largest-magnitude entries are retained in each row
    ///    of `L` and `U`, and near-zero diagonals are stabilized via `config.pivot_tol`.
    /// 4. Uploads `L` and `U` to GPU `LevelPackedTriangular` structures with fused `(Q_r, P)`
    ///    gather permutations for zero-allocation GPU [`Preconditioner::apply`].
    ///
    /// # References
    /// - Y. Saad (1994), *ILUT: A Dual Threshold Incomplete LU Factorization*, Numer. Linear
    ///   Algebra Appl., 1(4):387–402.
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section
    ///   10.4.
    ///
    /// # Parameters
    /// - `client`: Compute client used for optional equilibration, host transfer, and uploading
    ///   GPU triangular-solve factors.
    /// - `a`: Square [`CsrMatrix`] to factorize.
    /// - `config`: Drop tolerance `τ`, per-row fill cap `p`, pivot stabilization threshold,
    ///   symmetric ordering, and equilibration method.
    ///
    /// # Returns
    /// A ready-to-apply [`IlutPreconditioner`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::DeviceError`] or errors propagated from equilibration, host transfer,
    ///   or ordering resolution.
    pub fn from_csr_with_config(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: &IlutConfig,
    ) -> Result<Self> {
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "IlutPreconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let src_nnz = a.nnz();

        // Optional GPU equilibration / MC64 matching: A_tilde = Q_r D_r A D_c.
        let (equil, a_work_owned) = if config.equilibration != EquilibrationMethod::None && n > 0 {
            let eq = equilibrate_csr(
                client,
                a,
                &EquilibrationConfig {
                    method: config.equilibration,
                    max_iters: 20,
                    tol: 1.0e-3,
                    symmetric: false,
                },
            )?;
            let a_scaled = eq.scale_csr(client, a)?;
            (Some(eq), Some(a_scaled))
        } else {
            (None, None)
        };
        let a_work = a_work_owned.as_ref().unwrap_or(a);

        // Read pattern & values of A_work to host and apply symmetric ordering P.
        let (rp, ci, vals_f) = a_work.to_host(client)?;
        let perm = resolve_square_ordering(n, &rp, &ci, &config.ordering)?;
        let inv_perm = invert_permutation(&perm);
        let (p_rp, p_ci, p_src_map) =
            build_permuted_csr_pattern(n, n, &rp, &ci, &perm, &perm)?;

        let drop_tol = config.drop_tol.max(0.0);
        let p_fill = config.max_fill_per_row;
        let pivot_tol = config.pivot_tol.max(1.0e-15);

        // Saad ILUT(p, tau) in f64 with O(nnz_row) sparse accumulator.
        let mut l_rp = Vec::with_capacity(n + 1);
        let mut l_ci = Vec::new();
        let mut l_vals_f64 = Vec::new();
        l_rp.push(0i32);

        let mut u_rp = Vec::with_capacity(n + 1);
        let mut u_ci = Vec::new();
        let mut u_vals_f64 = Vec::new();
        u_rp.push(0i32);

        let mut u_diag = vec![1.0_f64; n];
        let mut inv_diag_f = vec![<F as num_traits::NumCast>::from(1.0_f64).unwrap(); n];
        let mut u_strict_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);

        let mut w = vec![0.0_f64; n];
        let mut stamp = vec![0u32; n];
        let mut cur_stamp: u32 = 0;
        let mut active_l: Vec<usize> = Vec::new();
        let mut active_u: Vec<usize> = Vec::new();
        let mut heap: BinaryHeap<Reverse<usize>> = BinaryHeap::new();

        for row in 0..n {
            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                stamp.fill(0);
                cur_stamp = 1;
            }
            active_l.clear();
            active_u.clear();
            heap.clear();

            let start = p_rp[row] as usize;
            let end = p_rp[row + 1] as usize;
            let mut row_norm_sq = 0.0_f64;
            for p in start..end {
                let c = p_ci[p] as usize;
                let s = p_src_map[p] as usize;
                let v = num_traits::ToPrimitive::to_f64(&vals_f[s]).unwrap_or(0.0);
                row_norm_sq += v * v;
                if stamp[c] != cur_stamp {
                    stamp[c] = cur_stamp;
                    w[c] = v;
                    if c < row {
                        heap.push(Reverse(c));
                    } else if c > row {
                        active_u.push(c);
                    }
                } else {
                    w[c] += v;
                }
            }
            let row_norm = row_norm_sq.sqrt();
            let tol_i = drop_tol * row_norm;

            // Eliminate columns k < row in strictly increasing order.
            let mut prev_k = usize::MAX;
            while let Some(Reverse(k)) = heap.pop() {
                if k == prev_k {
                    continue;
                }
                prev_k = k;
                let wk = w[k] / u_diag[k];
                if wk.abs() < tol_i {
                    w[k] = 0.0;
                    continue;
                }
                w[k] = wk;
                active_l.push(k);
                for &(j, u_kj) in &u_strict_rows[k] {
                    let delta = -wk * u_kj;
                    if stamp[j] != cur_stamp {
                        stamp[j] = cur_stamp;
                        w[j] = delta;
                        if j < row {
                            heap.push(Reverse(j));
                        } else if j > row {
                            active_u.push(j);
                        }
                    } else {
                        w[j] += delta;
                    }
                }
            }

            // Dual-threshold truncation for strict lower L (at most p_fill largest |w[k]|).
            if active_l.len() > p_fill {
                if p_fill == 0 {
                    active_l.clear();
                } else {
                    active_l.select_nth_unstable_by(p_fill - 1, |&a_idx, &b_idx| {
                        w[b_idx]
                            .abs()
                            .partial_cmp(&w[a_idx].abs())
                            .unwrap_or(core::cmp::Ordering::Equal)
                    });
                    active_l.truncate(p_fill);
                }
            }
            active_l.sort_unstable();
            for &c in &active_l {
                l_ci.push(c as i32);
                l_vals_f64.push(w[c]);
            }
            l_rp.push(l_ci.len() as i32);

            // Diagonal U[row, row] with pivot stabilization.
            let raw_diag = if stamp[row] == cur_stamp { w[row] } else { 0.0 };
            let min_piv = pivot_tol * row_norm.max(1.0);
            let diag = if raw_diag.abs() >= min_piv {
                raw_diag
            } else if raw_diag < 0.0 {
                -min_piv
            } else {
                min_piv
            };
            u_diag[row] = diag;
            inv_diag_f[row] = <F as num_traits::NumCast>::from(1.0 / diag).unwrap();

            // Dual-threshold truncation for strict upper U.
            active_u.retain(|&c| w[c].abs() >= tol_i);
            if active_u.len() > p_fill {
                if p_fill == 0 {
                    active_u.clear();
                } else {
                    active_u.select_nth_unstable_by(p_fill - 1, |&a_idx, &b_idx| {
                        w[b_idx]
                            .abs()
                            .partial_cmp(&w[a_idx].abs())
                            .unwrap_or(core::cmp::Ordering::Equal)
                    });
                    active_u.truncate(p_fill);
                }
            }
            active_u.sort_unstable();

            // Emit diagonal then strict-upper entries into CSR U.
            u_ci.push(row as i32);
            u_vals_f64.push(diag);
            let mut u_row_strict = Vec::with_capacity(active_u.len());
            for &c in &active_u {
                let v = w[c];
                u_ci.push(c as i32);
                u_vals_f64.push(v);
                u_row_strict.push((c, v));
            }
            u_strict_rows.push(u_row_strict);
            u_rp.push(u_ci.len() as i32);
        }

        let l_nnz = l_ci.len();
        let u_nnz = u_ci.len();
        let factor_nnz = l_nnz + u_nnz;

        let l_vals_f: Vec<F> = l_vals_f64
            .iter()
            .map(|&v| <F as num_traits::NumCast>::from(v).unwrap())
            .collect();
        let u_vals_f: Vec<F> = u_vals_f64
            .iter()
            .map(|&v| <F as num_traits::NumCast>::from(v).unwrap())
            .collect();

        let l_vals_h = if l_nnz == 0 {
            client.empty(size_of::<F>())
        } else {
            client.create_from_slice(F::as_bytes(&l_vals_f))
        };
        let u_vals_h = if u_nnz == 0 {
            client.empty(size_of::<F>())
        } else {
            client.create_from_slice(F::as_bytes(&u_vals_f))
        };
        let inv_diag_h = if n == 0 {
            client.empty(size_of::<F>())
        } else {
            client.create_from_slice(F::as_bytes(&inv_diag_f))
        };

        let l_packed = LevelPackedTriangular::<R, F>::from_csr_pattern(
            client,
            n,
            &l_rp,
            &l_ci,
            Uplo::Lower,
            true,
        );
        let u_packed = LevelPackedTriangular::<R, F>::from_csr_pattern(
            client,
            n,
            &u_rp,
            &u_ci,
            Uplo::Upper,
            false,
        );
        if n > 0 {
            l_packed.update_values(client, &l_vals_h, l_nnz.max(1), None);
            u_packed.update_values(client, &u_vals_h, u_nnz.max(1), Some(&inv_diag_h));
        }

        // Fuse both Q_r (if MC64 equilibrated) and symmetric P directly into r_to_l_perm!
        let r_to_l_vec: Vec<u32> = if let Some(ref eq) = equil {
            if let Some(ref q_row_perm) = eq.row_perm {
                l_packed
                    .perm_host()
                    .iter()
                    .map(|&ord| q_row_perm[perm[ord as usize]] as u32)
                    .collect()
            } else {
                l_packed
                    .perm_host()
                    .iter()
                    .map(|&ord| perm[ord as usize] as u32)
                    .collect()
            }
        } else {
            l_packed
                .perm_host()
                .iter()
                .map(|&ord| perm[ord as usize] as u32)
                .collect()
        };
        let l_inv = l_packed.inv_perm_host();
        let l_to_u_vec: Vec<u32> = u_packed
            .perm_host()
            .iter()
            .map(|&ord| l_inv[ord as usize])
            .collect();
        let u_inv = u_packed.inv_perm_host();
        let u_to_z_vec: Vec<u32> = (0..n).map(|orig| u_inv[inv_perm[orig]]).collect();

        let scratch_eq = if equil.is_some() {
            Some(DeviceVec::<R, F>::zeros(client, n))
        } else {
            None
        };

        Ok(Self {
            n,
            src_nnz,
            factor_nnz,
            l_packed,
            u_packed,
            r_to_l_perm: if n == 0 {
                client.empty(size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&r_to_l_vec))
            },
            l_to_u_perm: if n == 0 {
                client.empty(size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&l_to_u_vec))
            },
            u_to_z_perm: if n == 0 {
                client.empty(size_of::<u32>())
            } else {
                client.create_from_slice(u32::as_bytes(&u_to_z_vec))
            },
            equil,
            scratch_a: client.empty(n.max(1) * size_of::<F>()),
            scratch_b: client.empty(n.max(1) * size_of::<F>()),
            scratch_eq,
            _marker: PhantomData,
        })
    }

    /// Returns the total number of stored nonzeros across both triangular factors.
    ///
    /// Counts all strictly lower-triangular entries in `L` (whose unit diagonal is implicit)
    /// plus all diagonal and strictly upper-triangular entries in `U`.
    ///
    /// # Returns
    ///
    /// `nnz(L_strict) + nnz(U)` after threshold dropping and row-wise `p`-cap truncation.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        self.factor_nnz
    }

    /// Returns the storage fill ratio `nnz(L + U) / nnz(A)` relative to the input matrix.
    ///
    /// Values near `1.0` indicate memory usage comparable to `A` (similar to ILU(0)), whereas
    /// larger values reflect additional numerical fill retained under [`IlutConfig::drop_tol`]
    /// and [`IlutConfig::max_fill_per_row`].
    ///
    /// # Returns
    ///
    /// `self.factor_nnz() as f64 / nnz(A) as f64`, or `1.0` when `A` has zero stored nonzeros.
    #[inline]
    pub fn fill_ratio(&self) -> f64 {
        if self.src_nnz == 0 {
            1.0
        } else {
            (self.factor_nnz as f64) / (self.src_nnz as f64)
        }
    }

    /// Returns the number of DAG wavefront levels in the lower factor `L`.
    ///
    /// Each level corresponds to one GPU synchronization wave during the forward triangular
    /// solve `L y = r`; fewer levels expose greater intra-wave parallelism.
    ///
    /// # Returns
    ///
    /// Number of level-scheduled wavefronts in `L` (`0` for an empty matrix).
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.l_packed.num_levels()
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for IlutPreconditioner<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "IlutPreconditioner::apply",
                expected: self.n,
                actual: if r.len() != self.n { r.len() } else { z.len() },
            });
        }
        if self.n == 0 {
            return Ok(());
        }

        if let (Some(eq), Some(eq_buf)) = (&self.equil, &self.scratch_eq) {
            let mut eq_view = DeviceVec::<R, F>::from_handle(eq_buf.handle().clone(), self.n);
            eq.scale_rhs_no_perm(client, r, &mut eq_view)?;
            gather_perm_vec::<R, F>(
                client,
                eq_view.handle(),
                self.n,
                &self.r_to_l_perm,
                &self.scratch_a,
                self.n,
            );
            self.l_packed
                .solve_permuted(client, &self.scratch_a, &self.scratch_b);
            gather_perm_vec::<R, F>(
                client,
                &self.scratch_b,
                self.n,
                &self.l_to_u_perm,
                &self.scratch_a,
                self.n,
            );
            self.u_packed
                .solve_permuted(client, &self.scratch_a, &self.scratch_b);
            gather_perm_vec::<R, F>(
                client,
                &self.scratch_b,
                self.n,
                &self.u_to_z_perm,
                eq_view.handle(),
                self.n,
            );
            eq.unscale_solution(client, &eq_view, z)?;
        } else {
            gather_perm_vec::<R, F>(
                client,
                r.handle(),
                self.n,
                &self.r_to_l_perm,
                &self.scratch_a,
                self.n,
            );
            self.l_packed
                .solve_permuted(client, &self.scratch_a, &self.scratch_b);
            gather_perm_vec::<R, F>(
                client,
                &self.scratch_b,
                self.n,
                &self.l_to_u_perm,
                &self.scratch_a,
                self.n,
            );
            self.u_packed
                .solve_permuted(client, &self.scratch_a, &self.scratch_b);
            gather_perm_vec::<R, F>(
                client,
                &self.scratch_b,
                self.n,
                &self.u_to_z_perm,
                z.handle(),
                self.n,
            );
        }
        Ok(())
    }
}
