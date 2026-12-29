//! Portable GPU zero-fill incomplete factorization and block-diagonal preconditioners
//! implementing [`Preconditioner`].
//!
//! # Preconditioners
//! - [`Ic0Preconditioner`]: Level-scheduled wavefront GPU Incomplete Cholesky `IC(0)`
//!   (`A ≈ L Lᵀ`) for symmetric positive-definite (SPD) sparse matrices, pairing naturally with
//!   [`PcgSolver`](crate::PcgSolver) and [`MinresSolver`](crate::MinresSolver).
//! - [`Ilu0Preconditioner`]: Level-scheduled wavefront GPU Incomplete LU `ILU(0)` (`A ≈ L U`)
//!   for general non-symmetric sparse matrices, pairing naturally with
//!   [`GmresSolver`](crate::GmresSolver), [`BiCgStabSolver`](crate::BiCgStabSolver), and
//!   [`IdrsSolver`](crate::IdrsSolver).
//! - [`BlockJacobiPreconditioner`]: Fixed-size GPU block-diagonal Cholesky preconditioner
//!   (`3 × 3`, `6 × 6`, `9 × 9`, etc.) matching multi-DOF finite-element and bundle-adjustment
//!   block structures, pairing with [`PcgSolver`](crate::PcgSolver),
//!   [`MinresSolver`](crate::MinresSolver), [`CgnrSolver`](crate::CgnrSolver),
//!   [`LsqrSolver`](crate::LsqrSolver), and [`LsmrSolver`](crate::LsmrSolver).
//!
//! All factorizations and triangular solves execute on GPU with zero floating-point atomics,
//! zero per-apply allocations, and reusable zero-allocation numeric `refactorize` paths.
//!
//! # References
//! - J. A. Meijerink and H. A. van der Vorst (1977), *An Iterative Solution Method for Linear
//!   Systems of Which the Coefficient Matrix is a Symmetric M-Matrix*, Mathematics of Computation,
//!   31(137):148–162.
//! - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Chapter 10.
//! - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
//!   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.

use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::batched::{BatchedDenseMatrix, potrf_strided_batched};
use crate::descriptors::Uplo;
use crate::error::{LibreSparseError, Result};
use crate::spmm::CsrTransposePlan;
use crate::sptrsv::{LevelPackedTriangular, gather_perm_vec};
use crate::traits::Preconditioner;
use crate::types::{
    CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d, max_fused_workgroup_size,
};

/// Maximum wavefront level width fused into a single workgroup `sync_storage()` launch.
const FUSED_LEVEL_MAX_WIDTH: usize = 1024;

#[derive(Debug, Clone, Copy)]
enum FactorWaveGroup {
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

/// Build lower-triangular DAG wavefront schedule (same dependencies for both IC(0) and ILU(0)).
fn build_lower_wavefront_schedule(
    client: &Client,
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
) -> (usize, Vec<i32>, Handle, Handle, Vec<FactorWaveGroup>) {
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
    let fused_max_width = FUSED_LEVEL_MAX_WIDTH;

    let mut groups = Vec::new();
    let mut lvl = 0usize;
    while lvl < num_levels {
        let count = level_offsets[lvl + 1] - level_offsets[lvl];
        if count == 0 {
            lvl += 1;
            continue;
        }
        if count <= fused_max_width {
            let run_start = lvl;
            let mut run_max = count;
            while lvl < num_levels
                && (level_offsets[lvl + 1] - level_offsets[lvl]) <= fused_max_width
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
                groups.push(FactorWaveGroup::Fused {
                    lvl_start: run_start,
                    lvl_end: lvl,
                    threads,
                });
            } else {
                groups.push(FactorWaveGroup::Wide {
                    start: level_offsets[run_start],
                    count: level_offsets[run_start + 1] - level_offsets[run_start],
                });
            }
        } else {
            groups.push(FactorWaveGroup::Wide {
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
    (
        num_levels,
        rows_packed,
        level_rows,
        level_offsets_dev,
        groups,
    )
}

/// Gather values from source CSR `a.values` into pre-sorted factor CSR values buffer and reset
/// device breakdown `status[0] = 0` in the same launch.
#[cube(launch_unchecked)]
fn gather_factor_values_kernel<F: Float>(
    src_vals: &[F],
    map: &[i32],
    dst_vals: &mut [F],
    status: &mut [i32],
    nnz_u32: u32,
) {
    if ABSOLUTE_POS == 0 {
        status[0] = 0i32;
    }
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    while k < nnz {
        let src_idx = map[k] as usize;
        dst_vals[k] = src_vals[src_idx];
        k += stride;
    }
}

// ============================================================================
// GPU Wavefront IC(0) Preconditioner
// ============================================================================

#[cube]
fn ic0_factorize_row<F: Float>(
    row: usize,
    l_row_ptr: &[i32],
    entry_meta: &[u32],
    dot_pairs: &[u32],
    l_vals: &mut [F],
    inv_diag: &mut [F],
    status: &mut [i32],
) {
    let row_start = l_row_ptr[row] as usize;
    let row_end = l_row_ptr[row + 1] as usize;
    let row_diag = row_end - 1;
    let mut diag_sum = F::new(0.0_f32);

    let mut p = row_start;
    while p < row_diag {
        let base = p * 2;
        let j = entry_meta[base] as usize;
        let mut k = entry_meta[base + 1] as usize;
        let k_end = entry_meta[base + 3] as usize;

        let mut dot_val = F::new(0.0_f32);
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
    if d > F::new(0.0_f32) {
        let diag = F::sqrt(d);
        l_vals[row_diag] = diag;
        inv_diag[row] = F::new(1.0_f32) / diag;
    } else {
        status[0] = (row + 1) as i32;
        l_vals[row_diag] = F::new(1.0_f32);
        inv_diag[row] = F::new(1.0_f32);
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ic0_wide_level_kernel<F: Float>(
    l_row_ptr: &[i32],
    entry_meta: &[u32],
    dot_pairs: &[u32],
    l_vals: &mut [F],
    inv_diag: &mut [F],
    level_rows: &[i32],
    status: &mut [i32],
    level_start_u32: u32,
    level_count_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let start = level_start_u32 as usize;
    let count = level_count_u32 as usize;
    while idx < count {
        let row = level_rows[start + idx] as usize;
        ic0_factorize_row::<F>(
            row, l_row_ptr, entry_meta, dot_pairs, l_vals, inv_diag, status,
        );
        idx += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ic0_fused_levels_kernel<F: Float>(
    l_row_ptr: &[i32],
    entry_meta: &[u32],
    dot_pairs: &[u32],
    l_vals: &mut [F],
    inv_diag: &mut [F],
    level_rows: &[i32],
    level_offsets: &[u32],
    status: &mut [i32],
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] need_storage_sync: bool,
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
            ic0_factorize_row::<F>(
                row, l_row_ptr, entry_meta, dot_pairs, l_vals, inv_diag, status,
            );
            idx += block_dim;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        } else {
            sync_cube();
        }
        lvl += 1;
    }
}

/// GPU Incomplete Cholesky preconditioner with zero fill-in (`IC(0)`: `A ≈ L Lᵀ`).
///
/// # Usage and Pairing
/// `Ic0Preconditioner` preserves the lower-triangular sparsity pattern of `A` and produces a
/// symmetric positive-definite (SPD) preconditioner `M = L Lᵀ`, applying `M⁻¹ r = L⁻ᵀ (L⁻¹ r)`.
/// It is designed for **SPD sparse linear systems** (e.g., discretized elliptic PDEs, structural
/// mechanics, graph Laplacians) and pairs naturally with [`PcgSolver`](crate::PcgSolver) and
/// [`MinresSolver`](crate::MinresSolver) (when preconditioning symmetric indefinite systems using
/// an SPD auxiliary matrix). If `IC(0)` breaks down with a non-positive pivot or converges too
/// slowly, consider [`IckPreconditioner`](crate::IckPreconditioner) (higher level-of-fill or
/// diagonal shift) or [`AmgPreconditioner`](crate::AmgPreconditioner).
///
/// # Implementation
/// Symbolic analysis precomputes a DAG wavefront level schedule and a zero-branch inner-product
/// index table. Numeric factorization runs entirely on the GPU via super-level fused wavefronts
/// (zero floating-point atomics, zero inner divisions), and triangular solves execute via
/// division-free `LevelPackedTriangular` SpTRSV with zero per-apply allocations.
///
/// # References
/// - J. A. Meijerink and H. A. van der Vorst (1977), *An Iterative Solution Method for Linear
///   Systems of Which the Coefficient Matrix is a Symmetric M-Matrix*, Mathematics of Computation,
///   31(137):148–162.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 10.3.
/// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
pub struct Ic0Preconditioner<F: Float> {
    n: usize,
    src_nnz: usize,
    src_pattern_id: u64,
    l: CsrMatrix<F>,
    l_t: CsrMatrix<F>,
    l_transpose_plan: CsrTransposePlan,
    lower_map: Handle,
    entry_meta: Handle,
    entry_meta_len: usize,
    dot_pairs: Handle,
    dot_pairs_len: usize,
    inv_diag: Handle,
    level_rows: Handle,
    level_offsets_dev: Handle,
    num_levels: usize,
    groups: Vec<FactorWaveGroup>,
    l_packed: LevelPackedTriangular<F>,
    u_packed: LevelPackedTriangular<F>,
    l_to_u: Handle,
    status: Handle,
    scratch_a: Handle,
    scratch_b: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> Ic0Preconditioner<F> {
    /// Analyze the CSR sparsity pattern of an SPD matrix `a` and compute its initial GPU `IC(0)`
    /// factorization `A ≈ L Lᵀ`.
    ///
    /// # Algorithm
    /// Extracts the lower-triangular + diagonal CSR pattern of `a`, precomputes matched
    /// inner-product pairs and a lower-triangular DAG wavefront schedule, builds level-packed
    /// triangular solve structures for `L` and `Lᵀ`, and invokes [`Self::refactorize`] to compute
    /// the initial numeric factor on the GPU.
    ///
    /// # References
    /// - J. A. Meijerink and H. A. van der Vorst (1977), *An Iterative Solution Method for Linear
    ///   Systems of Which the Coefficient Matrix is a Symmetric M-Matrix*, Math. Comp., 31(137).
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Ch. 10.
    /// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
    ///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
    ///
    /// # Parameters
    /// - `client`: Compute client used to read the pattern, upload schedules, and factorize on GPU.
    /// - `a`: Square symmetric positive-definite [`CsrMatrix`] with an explicit diagonal entry in
    ///   every row. Only the lower triangle (including diagonal) is read.
    ///
    /// # Returns
    /// A ready-to-apply [`Ic0Preconditioner`] whose numeric factors can later be refreshed in place
    /// via [`Self::refactorize`] or [`Self::refactorize_unchecked`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::InvalidCsr`] if any row is missing a structural diagonal entry.
    /// - [`LibreSparseError::NotPositiveDefinite`] if a non-positive pivot `d ≤ 0` is encountered
    ///   during numeric factorization.
    /// - [`LibreSparseError::DeviceError`] on GPU readback or transfer failure.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "Ic0Preconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;

        // Build strictly sorted lower-triangular CSR pattern + source value index map.
        let mut l_row_ptr = Vec::with_capacity(n + 1);
        let mut l_col_ind = Vec::new();
        let mut lower_map = Vec::new();
        l_row_ptr.push(0i32);

        let mut row_entries: Vec<(i32, i32)> = Vec::new();
        for row in 0..n {
            row_entries.clear();
            let start = row_ptr[row] as usize;
            let end = row_ptr[row + 1] as usize;
            let mut has_diag = false;
            for (offset, &col) in col_ind[start..end].iter().enumerate() {
                let c = col as usize;
                if c <= row {
                    if c == row {
                        has_diag = true;
                    }
                    row_entries.push((col, (start + offset) as i32));
                }
            }
            if !has_diag {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "Ic0Preconditioner: missing diagonal entry at row {row}"
                )));
            }
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            for &(c, src_idx) in &row_entries {
                l_col_ind.push(c);
                lower_map.push(src_idx);
            }
            l_row_ptr.push(l_col_ind.len() as i32);
        }

        let l_nnz = l_col_ind.len();

        // Precompute zero-branch inner-product schedule: for every lower entry p=(row, j),
        // record all matched (pi, pj) pairs where col_ind[pi] == col_ind[pj] < j.
        let mut entry_meta = Vec::with_capacity(2 * (l_nnz + 1));
        let mut dot_pairs: Vec<u32> = Vec::new();
        for row in 0..n {
            let row_start = l_row_ptr[row] as usize;
            let row_end = l_row_ptr[row + 1] as usize;
            let row_diag = row_end - 1;
            for p in row_start..row_end {
                let j = l_col_ind[p] as usize;
                let pair_start = (dot_pairs.len() / 2) as u32;
                entry_meta.push(j as u32);
                entry_meta.push(pair_start);
                if p < row_diag {
                    let j_start = l_row_ptr[j] as usize;
                    let j_diag = (l_row_ptr[j + 1] as usize) - 1;
                    let mut pi = row_start;
                    let mut pj = j_start;
                    while pi < p && pj < j_diag {
                        let ci = l_col_ind[pi];
                        let cj = l_col_ind[pj];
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
            }
        }
        entry_meta.push(0u32);
        entry_meta.push((dot_pairs.len() / 2) as u32);

        let entry_meta_len = entry_meta.len();
        let dot_pairs_len = dot_pairs.len().max(2);

        let l_rp_h = client.create_from_slice(i32::as_bytes(&l_row_ptr));
        let l_ci_h = if l_nnz == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&l_col_ind))
        };
        let l_val_h = client.empty(l_nnz.max(1) * size_of::<F>());
        let l = CsrMatrix::from_raw_parts_unchecked(n, n, l_nnz, l_rp_h, l_ci_h, l_val_h);

        let lower_map_h = if l_nnz == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&lower_map))
        };
        let entry_meta_h = client.create_from_slice(u32::as_bytes(&entry_meta));
        let dot_pairs_h = if dot_pairs.is_empty() {
            client.empty(2 * size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&dot_pairs))
        };
        let inv_diag = client.empty(n.max(1) * size_of::<F>());

        let (num_levels, _rows_packed, level_rows, level_offsets_dev, groups) =
            build_lower_wavefront_schedule(client, n, &l_row_ptr, &l_col_ind);

        let l_packed = LevelPackedTriangular::<F>::from_csr_pattern(
            client,
            n,
            &l_row_ptr,
            &l_col_ind,
            Uplo::Lower,
            false,
        );

        let l_transpose_plan = CsrTransposePlan::analyze(client, &l)?;
        let l_t = l_transpose_plan.transpose(client, &l)?;
        let (lt_rp, lt_ci) = l_t.pattern_to_host(client)?;
        let u_packed = LevelPackedTriangular::<F>::from_csr_pattern(
            client,
            n,
            &lt_rp,
            &lt_ci,
            Uplo::Upper,
            false,
        );

        let l_inv = l_packed.inv_perm_host();
        let l_to_u_vec: Vec<u32> = u_packed
            .perm_host()
            .iter()
            .map(|&orig| l_inv[orig as usize])
            .collect();
        let l_to_u = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&l_to_u_vec))
        };

        let status = client.empty(size_of::<i32>());
        let scratch_a = client.empty(n.max(1) * size_of::<F>());
        let scratch_b = client.empty(n.max(1) * size_of::<F>());

        let mut precond = Self {
            n,
            src_nnz: a.nnz(),
            src_pattern_id: a.pattern_id(),
            l,
            l_t,
            l_transpose_plan,
            lower_map: lower_map_h,
            entry_meta: entry_meta_h,
            entry_meta_len,
            dot_pairs: dot_pairs_h,
            dot_pairs_len,
            inv_diag,
            level_rows,
            level_offsets_dev,
            num_levels,
            groups,
            l_packed,
            u_packed,
            l_to_u,
            status,
            scratch_a,
            scratch_b,
        };
        precond.refactorize(client, a)?;
        Ok(precond)
    }

    /// Recompute the numeric `IC(0)` factor `L` asynchronously on the GPU without synchronizing
    /// with the host to inspect the positive-definiteness breakdown flag (zero GPU allocations).
    ///
    /// Mirrors `cusparseCsric02` device-only asynchronous semantics: gathers updated entries of
    /// `a`, runs the precomputed DAG wavefront kernels, updates `Lᵀ` and the level-packed
    /// triangular solve buffers, and returns immediately without a host readback. Call
    /// [`Self::check_status`] or [`Self::refactorize`] when host-side SPD verification is desired.
    ///
    /// # References
    /// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
    ///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
    ///
    /// # Parameters
    /// - `client`: Compute client used to enqueue GPU kernels.
    /// - `a`: Square [`CsrMatrix`] sharing the exact sparsity pattern (same `pattern_id`) as the
    ///   matrix originally passed to [`Self::from_csr`].
    ///
    /// # Returns
    /// `Ok(())` once the numeric factorization and triangular-solve update kernels are enqueued.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions, `nnz`, or `pattern_id` do not match
    ///   the symbolic analysis from [`Self::from_csr`].
    /// - Propagates errors from updating the transposed factor `Lᵀ`.
    pub fn refactorize_unchecked(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize_unchecked")?;
        if a.nrows() != self.n || a.ncols() != self.n || a.nnz() != self.src_nnz {
            return Err(LibreSparseError::InvalidCsr(
                "Ic0Preconditioner::refactorize: matrix dimensions/nnz do not match analysis"
                    .into(),
            ));
        }
        if a.pattern_id() != self.src_pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "Ic0Preconditioner::refactorize: matrix sparsity pattern does not match the matrix passed to from_csr; update values via update_values() or re-run from_csr()"
                    .into(),
            ));
        }
        if self.n == 0 {
            return Ok(());
        }

        let l_nnz = self.l.nnz();
        let (cc_g, cd_g) = launch_config_1d(l_nnz);
        unsafe {
            gather_factor_values_kernel::launch_unchecked::<F>(
                client,
                cc_g,
                cd_g,
                a.values_arg(),
                BufferArg::from_raw_parts(self.lower_map.clone(), l_nnz.max(1)),
                self.l.values_arg(),
                BufferArg::from_raw_parts(self.status.clone(), 1),
                l_nnz as u32,
            );
        }

        let need_storage_sync = !crate::context::is_cuda_or_hip(client);
        for &group in &self.groups {
            match group {
                FactorWaveGroup::Fused {
                    lvl_start,
                    lvl_end,
                    threads,
                } => unsafe {
                    ic0_fused_levels_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        self.l.row_ptr_arg(),
                        BufferArg::from_raw_parts(self.entry_meta.clone(), self.entry_meta_len),
                        BufferArg::from_raw_parts(self.dot_pairs.clone(), self.dot_pairs_len),
                        self.l.values_arg(),
                        BufferArg::from_raw_parts(self.inv_diag.clone(), self.n),
                        BufferArg::from_raw_parts(self.level_rows.clone(), self.n),
                        BufferArg::from_raw_parts(
                            self.level_offsets_dev.clone(),
                            self.num_levels + 1,
                        ),
                        BufferArg::from_raw_parts(self.status.clone(), 1),
                        lvl_start as u32,
                        lvl_end as u32,
                        need_storage_sync,
                    );
                },
                FactorWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        ic0_wide_level_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            self.l.row_ptr_arg(),
                            BufferArg::from_raw_parts(self.entry_meta.clone(), self.entry_meta_len),
                            BufferArg::from_raw_parts(self.dot_pairs.clone(), self.dot_pairs_len),
                            self.l.values_arg(),
                            BufferArg::from_raw_parts(self.inv_diag.clone(), self.n),
                            BufferArg::from_raw_parts(self.level_rows.clone(), self.n),
                            BufferArg::from_raw_parts(self.status.clone(), 1),
                            start as u32,
                            count as u32,
                        );
                    }
                }
            }
        }

        // Update L^T and level-packed coalesced factors on GPU (zero allocations).
        self.l_transpose_plan
            .update_values(client, &self.l, &mut self.l_t)?;
        self.l_packed.update_values(
            client,
            self.l.values_handle(),
            self.l.nnz(),
            Some(&self.inv_diag),
        );
        self.u_packed.update_values(
            client,
            self.l_t.values_handle(),
            self.l_t.nnz(),
            Some(&self.inv_diag),
        );
        Ok(())
    }

    /// Synchronize and read back the device positive-definiteness status flag from the most recent
    /// `IC(0)` factorization.
    ///
    /// # Parameters
    /// - `client`: Compute client used to read the 4-byte status flag from device memory.
    ///
    /// # Returns
    /// `Ok(())` if all computed Cholesky pivots were strictly positive.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotPositiveDefinite`] with the 1-based failing `pivot` row index if
    ///   any diagonal pivot satisfied `d ≤ 0`.
    /// - [`LibreSparseError::DeviceError`] if reading the device flag fails.
    pub fn check_status(&self, client: &Client) -> Result<()> {
        crate::context::require_float_support::<F>(client, "check_status")?;
        if self.n == 0 {
            return Ok(());
        }
        let st_bytes = client
            .read_one(self.status.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let pivot = i32::from_bytes(&st_bytes)[0];
        if pivot > 0 {
            return Err(LibreSparseError::NotPositiveDefinite {
                pivot: pivot as usize,
            });
        }
        Ok(())
    }

    /// Recompute the numeric `IC(0)` factor on the GPU from an updated matrix `a` sharing the same
    /// sparsity pattern (zero GPU allocations) and verify positive-definiteness on the host.
    ///
    /// Equivalent to calling [`Self::refactorize_unchecked`] followed by [`Self::check_status`].
    ///
    /// # References
    /// - J. A. Meijerink and H. A. van der Vorst (1977), *An Iterative Solution Method for Linear
    ///   Systems of Which the Coefficient Matrix is a Symmetric M-Matrix*, Math. Comp., 31(137).
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Ch. 10.
    ///
    /// # Parameters
    /// - `client`: Compute client used to run factorization kernels and read the status flag.
    /// - `a`: Square [`CsrMatrix`] with the same sparsity pattern as the matrix passed to
    ///   [`Self::from_csr`].
    ///
    /// # Returns
    /// `Ok(())` if numeric refactorization succeeded with all strictly positive pivots.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions, `nnz`, or `pattern_id` do not match
    ///   analysis.
    /// - [`LibreSparseError::NotPositiveDefinite`] if a non-positive pivot `d ≤ 0` is encountered.
    /// - [`LibreSparseError::DeviceError`] on GPU readback failure.
    pub fn refactorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        self.refactorize_unchecked(client, a)?;
        self.check_status(client)
    }

    /// Number of DAG wavefront levels in the `IC(0)` factorization schedule.
    ///
    /// # Returns
    /// Count of dependency levels `num_levels` (fewer levels imply greater GPU parallelism).
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }

    /// Borrow the computed lower-triangular `IC(0)` factor `L` in CSR format.
    ///
    /// # Returns
    /// Shared reference to the device-resident lower-triangular [`CsrMatrix`] `L`.
    #[inline]
    pub fn factor_l(&self) -> &CsrMatrix<F> {
        &self.l
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for Ic0Preconditioner<F> {
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if self.n == 0 {
            return Ok(());
        }
        gather_perm_vec::<F>(
            client,
            r.handle(),
            self.n,
            self.l_packed.perm_dev(),
            &self.scratch_a,
            self.n,
        );
        self.l_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<F>(
            client,
            &self.scratch_b,
            self.n,
            &self.l_to_u,
            &self.scratch_a,
            self.n,
        );
        self.u_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<F>(
            client,
            &self.scratch_b,
            self.n,
            self.u_packed.inv_perm_dev(),
            z.handle(),
            self.n,
        );
        Ok(())
    }
}

// ============================================================================
// GPU Wavefront ILU(0) Preconditioner
// ============================================================================

#[cube]
fn ilu0_factorize_pos<F: Float>(
    pos: usize,
    row_info: &[u32],
    lower_meta: &[u32],
    upd_pairs: &[u32],
    lu_vals: &mut [F],
    inv_diag: &mut [F],
    status: &mut [i32],
) {
    let rb = pos * 4;
    let row = row_info[rb] as usize;
    let mut e = row_info[rb + 1] as usize;
    let e_end = row_info[rb + 2] as usize;
    let diag_i = row_info[rb + 3] as usize;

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
    if u_ii == F::new(0.0_f32) {
        status[0] = (row + 1) as i32;
        lu_vals[diag_i] = F::new(1.0_f32);
        inv_diag[row] = F::new(1.0_f32);
    } else {
        inv_diag[row] = F::new(1.0_f32) / u_ii;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ilu0_wide_level_kernel<F: Float>(
    row_info: &[u32],
    lower_meta: &[u32],
    upd_pairs: &[u32],
    lu_vals: &mut [F],
    inv_diag: &mut [F],
    status: &mut [i32],
    level_start_u32: u32,
    level_count_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let start = level_start_u32 as usize;
    let count = level_count_u32 as usize;
    while idx < count {
        ilu0_factorize_pos::<F>(
            start + idx,
            row_info,
            lower_meta,
            upd_pairs,
            lu_vals,
            inv_diag,
            status,
        );
        idx += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ilu0_fused_levels_kernel<F: Float>(
    row_info: &[u32],
    lower_meta: &[u32],
    upd_pairs: &[u32],
    lu_vals: &mut [F],
    inv_diag: &mut [F],
    level_offsets: &[u32],
    status: &mut [i32],
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] need_storage_sync: bool,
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
            ilu0_factorize_pos::<F>(
                start + idx,
                row_info,
                lower_meta,
                upd_pairs,
                lu_vals,
                inv_diag,
                status,
            );
            idx += block_dim;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        } else {
            sync_cube();
        }
        lvl += 1;
    }
}

/// GPU Incomplete LU preconditioner with zero fill-in (`ILU(0)`: `A ≈ L U`) for general
/// non-symmetric sparse matrices.
///
/// # Usage and Pairing
/// `Ilu0Preconditioner` preserves the sparsity pattern of `A`, computing a unit lower-triangular
/// factor `L` and non-unit upper-triangular factor `U` such that `M = L U ≈ A`, and applies
/// `M⁻¹ r = U⁻¹ (L⁻¹ r)`. It is the standard general-purpose sparse preconditioner for
/// **non-symmetric** (or indefinite) linear systems—such as convection-diffusion, CFD, circuit
/// simulation, and Jacobian solves—pairing naturally with [`GmresSolver`](crate::GmresSolver),
/// [`FgmresSolver`](crate::FgmresSolver), [`BiCgStabSolver`](crate::BiCgStabSolver), and
/// [`IdrsSolver`](crate::IdrsSolver). Do **not** pair `Ilu0Preconditioner` with
/// [`PcgSolver`](crate::PcgSolver) or [`MinresSolver`](crate::MinresSolver), which require an SPD
/// preconditioner. When `ILU(0)` stagnates or suffers small pivots, upgrade to
/// [`IlukPreconditioner`](crate::IlukPreconditioner) or
/// [`IlutPreconditioner`](crate::IlutPreconditioner).
///
/// # Implementation
/// Stores unit lower `L` and non-unit upper `U` in a single combined CSR buffer (zero matrix
/// splitting, zero transpose), factorizes on the GPU via super-level fused DAG wavefronts with
/// precomputed zero-branch elimination schedules, and applies `U⁻¹ (L⁻¹ r)` via division-free
/// `LevelPackedTriangular` SpTRSV with zero per-apply allocations.
///
/// # References
/// - J. A. Meijerink and H. A. van der Vorst (1977), *An Iterative Solution Method for Linear
///   Systems of Which the Coefficient Matrix is a Symmetric M-Matrix*, Mathematics of Computation,
///   31(137):148–162.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 10.3.2.
/// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
pub struct Ilu0Preconditioner<F: Float> {
    n: usize,
    src_nnz: usize,
    src_pattern_id: u64,
    lu: CsrMatrix<F>,
    src_map: Handle,
    row_info: Handle,
    row_info_len: usize,
    lower_meta: Handle,
    lower_meta_len: usize,
    upd_pairs: Handle,
    upd_pairs_len: usize,
    inv_diag: Handle,
    level_offsets_dev: Handle,
    num_levels: usize,
    groups: Vec<FactorWaveGroup>,
    l_packed: LevelPackedTriangular<F>,
    u_packed: LevelPackedTriangular<F>,
    l_to_u: Handle,
    status: Handle,
    scratch_a: Handle,
    scratch_b: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> Ilu0Preconditioner<F> {
    /// Analyze the CSR sparsity pattern of a square matrix `a` and compute its initial GPU
    /// `ILU(0)` factorization `A ≈ L U`.
    ///
    /// # Algorithm
    /// Sorts column indices per row, verifies explicit diagonal presence, precomputes the
    /// zero-branch IKJ elimination update-pair schedule and lower-triangular DAG wavefronts,
    /// builds level-packed triangular solve structures for unit `L` and non-unit `U`, and invokes
    /// [`Self::refactorize`] to compute the initial numeric factors on the GPU.
    ///
    /// # References
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Algorithm
    ///   10.4.
    /// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
    ///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
    ///
    /// # Parameters
    /// - `client`: Compute client used to read the pattern, upload schedules, and factorize on GPU.
    /// - `a`: Square [`CsrMatrix`] with a structural diagonal entry in every row.
    ///
    /// # Returns
    /// A ready-to-apply [`Ilu0Preconditioner`] whose numeric factors can later be refreshed in
    /// place via [`Self::refactorize`] or [`Self::refactorize_unchecked`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::InvalidCsr`] if any row is missing a structural diagonal entry.
    /// - [`LibreSparseError::NumericalBreakdown`] if a zero pivot `u_{ii} == 0` is encountered
    ///   during numeric factorization.
    /// - [`LibreSparseError::DeviceError`] on GPU readback or transfer failure.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "Ilu0Preconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;

        let mut lu_row_ptr = Vec::with_capacity(n + 1);
        let mut lu_col_ind = Vec::with_capacity(a.nnz());
        let mut src_map = Vec::with_capacity(a.nnz());
        let mut diag_ptr = vec![0i32; n];
        lu_row_ptr.push(0i32);

        let mut row_entries: Vec<(i32, i32)> = Vec::new();
        for (row, dp) in diag_ptr.iter_mut().enumerate() {
            row_entries.clear();
            let start = row_ptr[row] as usize;
            let end = row_ptr[row + 1] as usize;
            for (offset, &col) in col_ind[start..end].iter().enumerate() {
                row_entries.push((col, (start + offset) as i32));
            }
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            let mut found_diag = false;
            for &(c, src_idx) in &row_entries {
                if c as usize == row {
                    *dp = lu_col_ind.len() as i32;
                    found_diag = true;
                }
                lu_col_ind.push(c);
                src_map.push(src_idx);
            }
            if !found_diag {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "Ilu0Preconditioner: missing diagonal entry at row {row}"
                )));
            }
            lu_row_ptr.push(lu_col_ind.len() as i32);
        }

        let (num_levels, rows_packed, _level_rows, level_offsets_dev, groups) =
            build_lower_wavefront_schedule(client, n, &lu_row_ptr, &lu_col_ind);

        // Precompute zero-branch elimination schedule in coalesced wavefront-level order:
        // row_info[4*pos..4*pos+4] = [row, lower_start, lower_end, diag_i]
        // lower_meta[3*e..3*e+3]   = [pk, k, upd_start] (plus sentinel)
        // upd_pairs[2*u..2*u+2]    = [pi, pj] where col_ind[pi] == col_ind[pj] > k.
        let mut row_info = Vec::with_capacity(4 * n);
        let mut lower_meta: Vec<u32> = Vec::new();
        let mut upd_pairs: Vec<u32> = Vec::new();
        for &row_i32 in &rows_packed {
            let row = row_i32 as usize;
            let row_start = lu_row_ptr[row] as usize;
            let row_end = lu_row_ptr[row + 1] as usize;
            let diag_i = diag_ptr[row] as usize;
            let lower_start = (lower_meta.len() / 3) as u32;
            for pk in row_start..diag_i {
                let k = lu_col_ind[pk] as usize;
                let diag_k = diag_ptr[k] as usize;
                let k_end = lu_row_ptr[k + 1] as usize;
                let upd_start = (upd_pairs.len() / 2) as u32;
                let mut pi = pk + 1;
                let mut pj = diag_k + 1;
                while pi < row_end && pj < k_end {
                    let ci = lu_col_ind[pi];
                    let cj = lu_col_ind[pj];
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
            row_info.push(row as u32);
            row_info.push(lower_start);
            row_info.push(lower_end);
            row_info.push(diag_i as u32);
        }
        lower_meta.push(0u32);
        lower_meta.push(0u32);
        lower_meta.push((upd_pairs.len() / 2) as u32);

        let row_info_len = row_info.len().max(4);
        let lower_meta_len = lower_meta.len();
        let upd_pairs_len = upd_pairs.len().max(2);

        let nnz = lu_col_ind.len();
        let rp_h = client.create_from_slice(i32::as_bytes(&lu_row_ptr));
        let ci_h = if nnz == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&lu_col_ind))
        };
        let val_h = client.empty(nnz.max(1) * size_of::<F>());
        let lu = CsrMatrix::from_raw_parts_unchecked(n, n, nnz, rp_h, ci_h, val_h);

        let src_map_h = if nnz == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&src_map))
        };
        let row_info_h = if row_info.is_empty() {
            client.empty(4 * size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&row_info))
        };
        let lower_meta_h = client.create_from_slice(u32::as_bytes(&lower_meta));
        let upd_pairs_h = if upd_pairs.is_empty() {
            client.empty(2 * size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&upd_pairs))
        };
        let inv_diag = client.empty(n.max(1) * size_of::<F>());

        let l_packed = LevelPackedTriangular::<F>::from_csr_pattern(
            client,
            n,
            &lu_row_ptr,
            &lu_col_ind,
            Uplo::Lower,
            true,
        );
        let u_packed = LevelPackedTriangular::<F>::from_csr_pattern(
            client,
            n,
            &lu_row_ptr,
            &lu_col_ind,
            Uplo::Upper,
            false,
        );

        let l_inv = l_packed.inv_perm_host();
        let l_to_u_vec: Vec<u32> = u_packed
            .perm_host()
            .iter()
            .map(|&orig| l_inv[orig as usize])
            .collect();
        let l_to_u = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&l_to_u_vec))
        };

        let status = client.empty(size_of::<i32>());
        let scratch_a = client.empty(n.max(1) * size_of::<F>());
        let scratch_b = client.empty(n.max(1) * size_of::<F>());

        let mut precond = Self {
            n,
            src_nnz: a.nnz(),
            src_pattern_id: a.pattern_id(),
            lu,
            src_map: src_map_h,
            row_info: row_info_h,
            row_info_len,
            lower_meta: lower_meta_h,
            lower_meta_len,
            upd_pairs: upd_pairs_h,
            upd_pairs_len,
            inv_diag,
            level_offsets_dev,
            num_levels,
            groups,
            l_packed,
            u_packed,
            l_to_u,
            status,
            scratch_a,
            scratch_b,
        };
        precond.refactorize(client, a)?;
        Ok(precond)
    }

    /// Recompute the numeric `ILU(0)` factors `L` and `U` asynchronously on the GPU without
    /// synchronizing with the host to inspect the zero-pivot breakdown flag (zero GPU
    /// allocations).
    ///
    /// Mirrors `cusparseCsrilu02` device-only asynchronous semantics: gathers updated values of
    /// `a`, runs the precomputed DAG wavefront kernels, updates the level-packed `L` and `U`
    /// triangular solve buffers, and returns immediately without a host readback. Call
    /// [`Self::check_status`] or [`Self::refactorize`] when host-side zero-pivot verification is
    /// required.
    ///
    /// # References
    /// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
    ///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
    ///
    /// # Parameters
    /// - `client`: Compute client used to enqueue GPU kernels.
    /// - `a`: Square [`CsrMatrix`] sharing the exact sparsity pattern (same `pattern_id`) as the
    ///   matrix originally passed to [`Self::from_csr`].
    ///
    /// # Returns
    /// `Ok(())` once numeric factorization and triangular-solve update kernels are enqueued.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions, `nnz`, or `pattern_id` do not match
    ///   the symbolic analysis from [`Self::from_csr`].
    pub fn refactorize_unchecked(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize_unchecked")?;
        if a.nrows() != self.n || a.ncols() != self.n || a.nnz() != self.src_nnz {
            return Err(LibreSparseError::InvalidCsr(
                "Ilu0Preconditioner::refactorize: matrix dimensions/nnz do not match analysis"
                    .into(),
            ));
        }
        if a.pattern_id() != self.src_pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "Ilu0Preconditioner::refactorize: matrix sparsity pattern does not match the matrix passed to from_csr; update values via update_values() or re-run from_csr()"
                    .into(),
            ));
        }
        if self.n == 0 {
            return Ok(());
        }

        let nnz = self.lu.nnz();
        let (cc_g, cd_g) = launch_config_1d(nnz);
        unsafe {
            gather_factor_values_kernel::launch_unchecked::<F>(
                client,
                cc_g,
                cd_g,
                a.values_arg(),
                BufferArg::from_raw_parts(self.src_map.clone(), nnz.max(1)),
                self.lu.values_arg(),
                BufferArg::from_raw_parts(self.status.clone(), 1),
                nnz as u32,
            );
        }

        let need_storage_sync = !crate::context::is_cuda_or_hip(client);
        for &group in &self.groups {
            match group {
                FactorWaveGroup::Fused {
                    lvl_start,
                    lvl_end,
                    threads,
                } => unsafe {
                    ilu0_fused_levels_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        BufferArg::from_raw_parts(self.row_info.clone(), self.row_info_len),
                        BufferArg::from_raw_parts(self.lower_meta.clone(), self.lower_meta_len),
                        BufferArg::from_raw_parts(self.upd_pairs.clone(), self.upd_pairs_len),
                        self.lu.values_arg(),
                        BufferArg::from_raw_parts(self.inv_diag.clone(), self.n),
                        BufferArg::from_raw_parts(
                            self.level_offsets_dev.clone(),
                            self.num_levels + 1,
                        ),
                        BufferArg::from_raw_parts(self.status.clone(), 1),
                        lvl_start as u32,
                        lvl_end as u32,
                        need_storage_sync,
                    );
                },
                FactorWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        ilu0_wide_level_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            BufferArg::from_raw_parts(self.row_info.clone(), self.row_info_len),
                            BufferArg::from_raw_parts(self.lower_meta.clone(), self.lower_meta_len),
                            BufferArg::from_raw_parts(self.upd_pairs.clone(), self.upd_pairs_len),
                            self.lu.values_arg(),
                            BufferArg::from_raw_parts(self.inv_diag.clone(), self.n),
                            BufferArg::from_raw_parts(self.status.clone(), 1),
                            start as u32,
                            count as u32,
                        );
                    }
                }
            }
        }
        // Update level-packed coalesced L and U factors on GPU (zero allocations).
        self.l_packed
            .update_values(client, self.lu.values_handle(), self.lu.nnz(), None);
        self.u_packed.update_values(
            client,
            self.lu.values_handle(),
            self.lu.nnz(),
            Some(&self.inv_diag),
        );
        Ok(())
    }

    /// Synchronize and read back the device zero-pivot status flag from the most recent `ILU(0)`
    /// factorization.
    ///
    /// # Parameters
    /// - `client`: Compute client used to read the 4-byte status flag from device memory.
    ///
    /// # Returns
    /// `Ok(())` if all computed pivots `u_{ii}` were nonzero.
    ///
    /// # Errors
    /// - [`LibreSparseError::NumericalBreakdown`] if a zero pivot `u_{ii} == 0` occurred.
    /// - [`LibreSparseError::DeviceError`] if reading the device flag fails.
    pub fn check_status(&self, client: &Client) -> Result<()> {
        crate::context::require_float_support::<F>(client, "check_status")?;
        if self.n == 0 {
            return Ok(());
        }
        let st_bytes = client
            .read_one(self.status.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let pivot = i32::from_bytes(&st_bytes)[0];
        if pivot > 0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: format!("ILU(0) encountered zero pivot at row {}", pivot - 1),
            });
        }
        Ok(())
    }

    /// Recompute the numeric `ILU(0)` factors on the GPU from an updated matrix `a` sharing the
    /// same sparsity pattern (zero GPU allocations) and verify non-zero pivots on the host.
    ///
    /// Equivalent to calling [`Self::refactorize_unchecked`] followed by [`Self::check_status`].
    ///
    /// # References
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Ch. 10.
    /// - M. Naumov (2011), *Incomplete-LU and Cholesky Preconditioned Iterative Methods Using
    ///   CUSPARSE and CUBLAS*, NVIDIA Whitepaper.
    ///
    /// # Parameters
    /// - `client`: Compute client used to run factorization kernels and read the status flag.
    /// - `a`: Square [`CsrMatrix`] with the same sparsity pattern as the matrix passed to
    ///   [`Self::from_csr`].
    ///
    /// # Returns
    /// `Ok(())` if numeric refactorization succeeded with all nonzero pivots.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions, `nnz`, or `pattern_id` do not match
    ///   analysis.
    /// - [`LibreSparseError::NumericalBreakdown`] if a zero pivot `u_{ii} == 0` is encountered.
    /// - [`LibreSparseError::DeviceError`] on GPU readback failure.
    pub fn refactorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        self.refactorize_unchecked(client, a)?;
        self.check_status(client)
    }

    /// Number of DAG wavefront levels in the `ILU(0)` factorization schedule.
    ///
    /// # Returns
    /// Count of dependency levels `num_levels` (fewer levels imply greater GPU parallelism).
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }

    /// Borrow the combined `L + U - I` CSR matrix storing strictly lower `L` and upper `U`
    /// (including diagonal).
    ///
    /// # Returns
    /// Shared reference to the device-resident combined [`CsrMatrix`].
    #[inline]
    pub fn factor_lu(&self) -> &CsrMatrix<F> {
        &self.lu
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for Ilu0Preconditioner<F> {
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if self.n == 0 {
            return Ok(());
        }
        gather_perm_vec::<F>(
            client,
            r.handle(),
            self.n,
            self.l_packed.perm_dev(),
            &self.scratch_a,
            self.n,
        );
        self.l_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<F>(
            client,
            &self.scratch_b,
            self.n,
            &self.l_to_u,
            &self.scratch_a,
            self.n,
        );
        self.u_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<F>(
            client,
            &self.scratch_b,
            self.n,
            self.u_packed.inv_perm_dev(),
            z.handle(),
            self.n,
        );
        Ok(())
    }
}

// ============================================================================
// GPU Block-Jacobi Preconditioner (Fixed Block Size b, e.g. 3, 6, 9, 12, 16)
// ============================================================================

/// Extract fixed-size `b × b` diagonal blocks from a CSR matrix directly into a tightly packed
/// `BatchedDenseMatrix` (padding any incomplete final block with identity `1.0` on diagonal).
#[cube(launch_unchecked)]
fn extract_diag_blocks_kernel<F: Float>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    blocks: &mut [F],
    n_u32: u32,
    bsize_u32: u32,
    num_blocks_u32: u32,
) {
    let n = n_u32 as usize;
    let bs = bsize_u32 as usize;
    let num_blocks = num_blocks_u32 as usize;
    let stride = bs * bs;

    let mut blk = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while blk < num_blocks {
        let row0 = blk * bs;
        let out_base = blk * stride;

        // Zero block and place identity on any out-of-range tail diagonal entries.
        let mut c = 0usize;
        while c < bs {
            let mut r = 0usize;
            while r < bs {
                let mut init = F::new(0.0_f32);
                if r == c && row0 + r >= n {
                    init = F::new(1.0_f32);
                }
                blocks[out_base + r + c * bs] = init;
                r += 1;
            }
            c += 1;
        }

        // Fill entries within [row0, row0 + bs) x [row0, row0 + bs).
        let mut lr = 0usize;
        while lr < bs {
            let gr = row0 + lr;
            if gr < n {
                let start = row_ptr[gr] as usize;
                let end = row_ptr[gr + 1] as usize;
                let mut p = start;
                while p < end {
                    let gc = col_ind[p] as usize;
                    if gc >= row0 && gc < row0 + bs {
                        let lc = gc - row0;
                        blocks[out_base + lr + lc * bs] += values[p];
                    }
                    p += 1;
                }
            }
            lr += 1;
        }

        blk += gstride;
    }
}

/// Fused single-launch Block-Jacobi apply kernel handling arbitrary `n` (including partial tail block).
#[cube(launch_unchecked)]
fn block_jacobi_apply_kernel<F: Float>(
    l_blocks: &[F],
    r: &[F],
    z: &mut [F],
    n_u32: u32,
    bsize_u32: u32,
    num_blocks_u32: u32,
) {
    let n = n_u32 as usize;
    let bs = bsize_u32 as usize;
    let num_blocks = num_blocks_u32 as usize;
    let stride = bs * bs;

    let mut blk = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while blk < num_blocks {
        let row0 = blk * bs;
        let l_base = blk * stride;
        let mut local_n = bs;
        if row0 + local_n > n {
            local_n = n - row0;
        }

        // Forward substitution: L_b * y = r_b -> z_b.
        let mut i = 0usize;
        while i < local_n {
            let mut sum = r[row0 + i];
            let mut k = 0usize;
            while k < i {
                sum -= l_blocks[l_base + i + k * bs] * z[row0 + k];
                k += 1;
            }
            z[row0 + i] = sum / l_blocks[l_base + i + i * bs];
            i += 1;
        }

        // Backward substitution: L_b^T * z_b = y -> z_b.
        let mut step = 0usize;
        while step < local_n {
            let i = local_n - 1 - step;
            let mut sum = z[row0 + i];
            let mut k = i + 1;
            while k < local_n {
                sum -= l_blocks[l_base + k + i * bs] * z[row0 + k];
                k += 1;
            }
            z[row0 + i] = sum / l_blocks[l_base + i + i * bs];
            step += 1;
        }

        blk += gstride;
    }
}

/// GPU fixed-size SPD Block-Jacobi preconditioner (`M = block_diag(A)`).
///
/// Approximates a symmetric positive-definite (SPD) matrix `A` by its disjoint
/// `block_size × block_size` diagonal blocks `A_b`, factoring every block into its dense
/// Cholesky factor `A_b = L_b L_bᵀ` concurrently on the GPU.
///
/// # When to Use
///
/// - **Matrix class**: Symmetric positive-definite matrices whose strong couplings cluster
///   into fixed-size contiguous blocks along the diagonal — for example vector-valued PDEs
///   (linear elasticity with 3 DoFs/node, Stokes/CFD velocity blocks), coupled multiphysics
///   nodal systems, or bundle-adjustment / pose-graph Hessians (3×3, 6×6, or 9×9 blocks).
/// - **Paired solvers**: SPD-preserving, so it pairs directly with [`crate::PcgSolver`] /
///   [`crate::pcg_solve`], [`crate::MinresSolver`] / [`crate::minres_solve`],
///   [`crate::FcgSolver`], and [`crate::lobpcg_solve`], as well as general Krylov methods.
/// - **Performance trade-off**: Because diagonal blocks are completely independent, both
///   factorization ([`potrf_strided_batched`]) and application (`M⁻¹ r` via a single fused
///   forward+backward triangular solve launch) achieve `O(n / block_size)`-way embarrassingly
///   parallel GPU throughput with zero level-scheduling synchronization overhead. Compared to
///   scalar [`crate::JacobiPreconditioner`], it captures intra-block coupling; compared to
///   [`Ic0Preconditioner`], it trades off-block coupling for much faster GPU setup and apply.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM, 2003,
///   Section 10.2 (Block Preconditioners / Block Jacobi).
/// - R. Barrett et al., *Templates for the Solution of Linear Systems: Building Blocks for
///   Iterative Methods*, SIAM, 1994, Chapter 3 (Preconditioners).
pub struct BlockJacobiPreconditioner<F: Float> {
    n: usize,
    block_size: usize,
    factors: BatchedDenseMatrix<F>,
}

impl<F: Float + CubeElement> BlockJacobiPreconditioner<F> {
    /// Extracts `block_size × block_size` SPD diagonal blocks from CSR matrix `a` and computes
    /// their batched Cholesky factors on the GPU.
    ///
    /// # Algorithm
    ///
    /// 1. Allocates `num_blocks = ceil(n / block_size)` contiguous column-major dense blocks of
    ///    shape `block_size × block_size` in a [`BatchedDenseMatrix`].
    /// 2. Launches a GPU extraction kernel that reads the diagonal sub-blocks of `a`; if `n`
    ///    is not a multiple of `block_size`, the trailing out-of-range diagonal entries of the
    ///    final block are padded with `1` (identity) so Cholesky remains well-defined.
    /// 3. Factors all blocks concurrently in place via [`potrf_strided_batched`].
    ///
    /// For repeated factorizations with the same matrix dimension `n` and `block_size`, reuse
    /// the returned preconditioner with [`BlockJacobiPreconditioner::refactorize`] to avoid
    /// reallocating the batched factor buffer.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used for allocation and kernel dispatch.
    /// - `a`: Square `n × n` sparse [`CsrMatrix`] whose `block_size × block_size` diagonal
    ///   blocks are symmetric positive definite.
    /// - `block_size`: Side length of each square diagonal block (must be `>= 1`).
    ///
    /// # Returns
    ///
    /// A factored [`BlockJacobiPreconditioner`] ready for [`Preconditioner::apply`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidConfig`] if `block_size == 0`.
    /// - [`LibreSparseError::NotPositiveDefinite`] if any diagonal block is not SPD during
    ///   batched Cholesky factorization.
    /// - [`LibreSparseError::DeviceError`] if a device operation or status readback fails.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>, block_size: usize) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockJacobiPreconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        if block_size == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "BlockJacobiPreconditioner: block_size must be >= 1".into(),
            ));
        }
        let n = a.nrows();
        let num_blocks = n.div_ceil(block_size);
        let factors = BatchedDenseMatrix::uninit(client, num_blocks, block_size, block_size);
        let mut precond = Self {
            n,
            block_size,
            factors,
        };
        precond.refactorize(client, a)?;
        Ok(precond)
    }

    /// Re-extracts and re-factors the `block_size × block_size` diagonal blocks from an updated
    /// CSR matrix `a` on the GPU with **zero GPU allocations**.
    ///
    /// Unlike [`Ic0Preconditioner::refactorize`], this method does not require `a` to keep the
    /// exact same sparsity pattern — only the matrix dimension `n × n` must match.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch extraction and factorization kernels.
    /// - `a`: Updated `n × n` [`CsrMatrix`] with SPD diagonal blocks.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all diagonal blocks have been re-extracted and factored in place.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != n` or `a.ncols() != n`.
    /// - [`LibreSparseError::NotPositiveDefinite`] if any updated diagonal block is not SPD.
    /// - [`LibreSparseError::DeviceError`] if a device operation fails.
    pub fn refactorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        if a.nrows() != self.n || a.ncols() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockJacobiPreconditioner::refactorize",
                expected: self.n,
                actual: a.nrows(),
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        let num_blocks = self.factors.batch_count();
        let (cc, cd) = launch_config_1d(num_blocks);
        unsafe {
            extract_diag_blocks_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                self.factors.as_array_arg(),
                self.n as u32,
                self.block_size as u32,
                num_blocks as u32,
            );
        }
        potrf_strided_batched(client, &mut self.factors)
    }

    /// Constructs a Block-Jacobi preconditioner directly from pre-assembled SPD diagonal blocks,
    /// factoring them in place on the GPU via [`potrf_strided_batched`].
    ///
    /// Useful for matrix-free operators, BSR assemblies, or Levenberg–Marquardt normal equations
    /// where the diagonal blocks `Jᵀ J + λ I` are already available in batched dense form without
    /// forming a full [`CsrMatrix`].
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch batched Cholesky factorization.
    /// - `n`: Total vector dimension covered by the preconditioner. If `n` is not divisible by
    ///   `block_size`, the trailing unused entries of the last block should be padded with an
    ///   identity diagonal so the block remains SPD.
    /// - `blocks`: [`BatchedDenseMatrix`] of shape `(ceil(n / block_size), block_size, block_size)`
    ///   containing column-major SPD diagonal blocks; overwritten in place with their lower
    ///   Cholesky factors `L_b`.
    ///
    /// # Returns
    ///
    /// A factored [`BlockJacobiPreconditioner`] taking ownership of `blocks`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `blocks` are non-square (`nrows != ncols`) or
    ///   empty (`nrows == 0`).
    /// - [`LibreSparseError::DimensionMismatch`] if `blocks.batch_count() != n.div_ceil(block_size)`.
    /// - [`LibreSparseError::NotPositiveDefinite`] if any block fails Cholesky factorization.
    /// - [`LibreSparseError::DeviceError`] if a device operation fails.
    pub fn from_blocks(
        client: &Client,
        n: usize,
        mut blocks: BatchedDenseMatrix<F>,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_blocks")?;
        if blocks.nrows() != blocks.ncols() || blocks.nrows() == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "BlockJacobiPreconditioner::from_blocks requires non-empty square blocks".into(),
            ));
        }
        let block_size = blocks.nrows();
        let expected_blocks = n.div_ceil(block_size);
        if blocks.batch_count() != expected_blocks {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockJacobiPreconditioner::from_blocks batch_count",
                expected: expected_blocks,
                actual: blocks.batch_count(),
            });
        }
        potrf_strided_batched(client, &mut blocks)?;
        Ok(Self {
            n,
            block_size,
            factors: blocks,
        })
    }

    /// Returns the fixed diagonal block size `block_size` (`b × b`).
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Returns the number of factored diagonal blocks (`ceil(n / block_size)`).
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.factors.batch_count()
    }
}

impl<F: Float + CubeElement> Preconditioner<F> for BlockJacobiPreconditioner<F> {
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockJacobiPreconditioner::apply",
                expected: self.n,
                actual: if r.len() != self.n { r.len() } else { z.len() },
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        let num_blocks = self.factors.batch_count();
        let (cc, cd) = launch_config_1d(num_blocks);
        unsafe {
            block_jacobi_apply_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                self.factors.as_array_arg(),
                r.as_array_arg(),
                z.as_array_arg(),
                self.n as u32,
                self.block_size as u32,
                num_blocks as u32,
            );
        }
        Ok(())
    }
}
