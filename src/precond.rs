//! Portable GPU sparse and block-diagonal preconditioners implementing [`Preconditioner`]:
//! - [`Ic0Preconditioner`]: Level-scheduled wavefront GPU Incomplete Cholesky `IC(0)` ($A \approx L L^T$)
//! - [`Ilu0Preconditioner`]: Level-scheduled wavefront GPU Incomplete LU `ILU(0)` ($A \approx L U$)
//! - [`BlockJacobiPreconditioner`]: Fixed-size GPU block-diagonal Cholesky preconditioner ($3{\times}3$,
//!   $6{\times}6$, $9{\times}9$, etc., matching structured Bundle Adjustment & multi-DOF FEM blocks)
//!
//! All factorizations and applications execute on GPU with zero float atomics, zero per-apply
//! allocations, and reusable zero-allocation numeric `refactorize()`.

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
fn build_lower_wavefront_schedule<R: Runtime>(
    client: &ComputeClient<R>,
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
) -> (usize, Handle, Handle, Vec<FactorWaveGroup>) {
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
    (num_levels, level_rows, level_offsets_dev, groups)
}

/// Gather values from source CSR `a.values` into pre-sorted factor CSR values buffer and reset
/// device breakdown `status[0] = 0` in the same launch.
#[cube(launch_unchecked)]
fn gather_factor_values_kernel<F: Float>(
    src_vals: &Array<F>,
    map: &Array<i32>,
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
fn ic0_wide_level_kernel<F: Float>(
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
        ic0_factorize_row::<F>(row, l_row_ptr, entry_meta, dot_pairs, l_vals, inv_diag, status);
        idx += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ic0_fused_levels_kernel<F: Float>(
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
            ic0_factorize_row::<F>(row, l_row_ptr, entry_meta, dot_pairs, l_vals, inv_diag, status);
            idx += block_dim;
        }
        sync_storage();
        lvl += 1;
    }
}

/// GPU Incomplete Cholesky preconditioner with zero fill-in (`IC(0)`: $A \approx L L^T$).
///
/// Factorizes the lower triangle on GPU via super-level fused DAG wavefronts with precomputed
/// zero-branch inner-product schedules (zero atomics, zero inner divisions) and applies
/// $M^{-1} r = L^{-T} (L^{-1} r)$ via division-free SpTRSV with zero allocations.
pub struct Ic0Preconditioner<R: Runtime, F: Float> {
    n: usize,
    src_nnz: usize,
    src_pattern_id: u64,
    l: CsrMatrix<R, F>,
    l_t: CsrMatrix<R, F>,
    l_transpose_plan: CsrTransposePlan<R>,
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
    l_packed: LevelPackedTriangular<R, F>,
    u_packed: LevelPackedTriangular<R, F>,
    l_to_u: Handle,
    status: Handle,
    scratch_a: Handle,
    scratch_b: Handle,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Ic0Preconditioner<R, F> {
    /// Analyze the CSR pattern of SPD matrix `a` and compute its initial GPU `IC(0)` factorization.
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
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

        let (num_levels, level_rows, level_offsets_dev, groups) =
            build_lower_wavefront_schedule(client, n, &l_row_ptr, &l_col_ind);

        let l_packed = LevelPackedTriangular::<R, F>::from_csr_pattern(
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
        let u_packed = LevelPackedTriangular::<R, F>::from_csr_pattern(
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

    /// Recompute the numeric `IC(0)` factor asynchronously on GPU without synchronizing with the
    /// host to check the breakdown flag (matches `cusparseCsric02` async device-only semantics;
    /// zero GPU allocations).
    ///
    /// Call [`Self::check_status`] or [`Self::refactorize`] when host-side SPD verification is
    /// required.
    pub fn refactorize_unchecked(
        &mut self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
    ) -> Result<()> {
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
            gather_factor_values_kernel::launch_unchecked::<F, R>(
                client,
                cc_g,
                cd_g,
                a.values_arg(),
                ArrayArg::from_raw_parts(self.lower_map.clone(), l_nnz.max(1)),
                self.l.values_arg(),
                ArrayArg::from_raw_parts(self.status.clone(), 1),
                l_nnz as u32,
            );
        }

        for &group in &self.groups {
            match group {
                FactorWaveGroup::Fused {
                    lvl_start,
                    lvl_end,
                    threads,
                } => unsafe {
                    ic0_fused_levels_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        self.l.row_ptr_arg(),
                        ArrayArg::from_raw_parts(self.entry_meta.clone(), self.entry_meta_len),
                        ArrayArg::from_raw_parts(self.dot_pairs.clone(), self.dot_pairs_len),
                        self.l.values_arg(),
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
                FactorWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        ic0_wide_level_kernel::launch_unchecked::<F, R>(
                            client,
                            cc,
                            cd,
                            self.l.row_ptr_arg(),
                            ArrayArg::from_raw_parts(self.entry_meta.clone(), self.entry_meta_len),
                            ArrayArg::from_raw_parts(self.dot_pairs.clone(), self.dot_pairs_len),
                            self.l.values_arg(),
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

    /// Read back the device breakdown flag from the most recent factorization.
    pub fn check_status(&self, client: &ComputeClient<R>) -> Result<()> {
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

    /// Recompute the numeric `IC(0)` factor on GPU from an updated matrix `a` sharing the same
    /// sparsity pattern (zero GPU allocations) and verify positive-definiteness on the host.
    pub fn refactorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
        self.refactorize_unchecked(client, a)?;
        self.check_status(client)
    }

    /// Number of DAG wavefront levels in the `IC(0)` factor.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }

    /// Access the computed lower triangular `IC(0)` factor `L`.
    #[inline]
    pub fn factor_l(&self) -> &CsrMatrix<R, F> {
        &self.l
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for Ic0Preconditioner<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if self.n == 0 {
            return Ok(());
        }
        gather_perm_vec::<R, F>(
            client,
            r.handle(),
            self.n,
            self.l_packed.perm_dev(),
            &self.scratch_a,
            self.n,
        );
        self.l_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<R, F>(
            client,
            &self.scratch_b,
            self.n,
            &self.l_to_u,
            &self.scratch_a,
            self.n,
        );
        self.u_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<R, F>(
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
fn ilu0_factorize_row<F: Float>(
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
fn ilu0_wide_level_kernel<F: Float>(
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
        ilu0_factorize_row::<F>(
            row, row_info, lower_meta, upd_pairs, lu_vals, inv_diag, status,
        );
        idx += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ilu0_fused_levels_kernel<F: Float>(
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
            ilu0_factorize_row::<F>(
                row, row_info, lower_meta, upd_pairs, lu_vals, inv_diag, status,
            );
            idx += block_dim;
        }
        sync_storage();
        lvl += 1;
    }
}

/// GPU Incomplete LU preconditioner with zero fill-in (`ILU(0)`: $A \approx L U$) for general
/// non-symmetric sparse matrices.
///
/// Stores unit lower `L` and non-unit upper `U` in a single combined CSR matrix (zero splitting,
/// zero transpose), factorizes on GPU via super-level fused wavefronts with precomputed
/// zero-branch update schedules, and applies $M^{-1} r = U^{-1} (L^{-1} r)$ with zero inner
/// divisions and zero allocations.
pub struct Ilu0Preconditioner<R: Runtime, F: Float> {
    n: usize,
    src_nnz: usize,
    src_pattern_id: u64,
    lu: CsrMatrix<R, F>,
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
    groups: Vec<FactorWaveGroup>,
    l_packed: LevelPackedTriangular<R, F>,
    u_packed: LevelPackedTriangular<R, F>,
    l_to_u: Handle,
    status: Handle,
    scratch_a: Handle,
    scratch_b: Handle,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Ilu0Preconditioner<R, F> {
    /// Analyze the CSR pattern of `a` and compute its initial GPU `ILU(0)` factorization.
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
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

        // Precompute zero-branch elimination schedule:
        // row_info[3*r..3*r+3] = [lower_start, lower_end, diag_i]
        // lower_meta[3*e..3*e+3] = [pk, k, upd_start] (plus sentinel)
        // upd_pairs[2*u..2*u+2] = [pi, pj] where col_ind[pi] == col_ind[pj] > k.
        let mut row_info = Vec::with_capacity(3 * n);
        let mut lower_meta: Vec<u32> = Vec::new();
        let mut upd_pairs: Vec<u32> = Vec::new();
        for (row, &dp_i) in diag_ptr.iter().enumerate() {
            let row_start = lu_row_ptr[row] as usize;
            let row_end = lu_row_ptr[row + 1] as usize;
            let diag_i = dp_i as usize;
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
            client.empty(3 * size_of::<u32>())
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

        let (num_levels, level_rows, level_offsets_dev, groups) =
            build_lower_wavefront_schedule(client, n, &lu_row_ptr, &lu_col_ind);
        let l_packed = LevelPackedTriangular::<R, F>::from_csr_pattern(
            client,
            n,
            &lu_row_ptr,
            &lu_col_ind,
            Uplo::Lower,
            true,
        );
        let u_packed = LevelPackedTriangular::<R, F>::from_csr_pattern(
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

    /// Recompute the numeric `ILU(0)` factor asynchronously on GPU without synchronizing with the
    /// host to check the zero-pivot flag (matches `cusparseCsrilu02` async device-only semantics;
    /// zero GPU allocations).
    ///
    /// Call [`Self::check_status`] or [`Self::refactorize`] when host-side zero-pivot verification
    /// is required.
    pub fn refactorize_unchecked(
        &mut self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
    ) -> Result<()> {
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
            gather_factor_values_kernel::launch_unchecked::<F, R>(
                client,
                cc_g,
                cd_g,
                a.values_arg(),
                ArrayArg::from_raw_parts(self.src_map.clone(), nnz.max(1)),
                self.lu.values_arg(),
                ArrayArg::from_raw_parts(self.status.clone(), 1),
                nnz as u32,
            );
        }

        for &group in &self.groups {
            match group {
                FactorWaveGroup::Fused {
                    lvl_start,
                    lvl_end,
                    threads,
                } => unsafe {
                    ilu0_fused_levels_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        ArrayArg::from_raw_parts(self.row_info.clone(), self.row_info_len),
                        ArrayArg::from_raw_parts(self.lower_meta.clone(), self.lower_meta_len),
                        ArrayArg::from_raw_parts(self.upd_pairs.clone(), self.upd_pairs_len),
                        self.lu.values_arg(),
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
                FactorWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        ilu0_wide_level_kernel::launch_unchecked::<F, R>(
                            client,
                            cc,
                            cd,
                            ArrayArg::from_raw_parts(self.row_info.clone(), self.row_info_len),
                            ArrayArg::from_raw_parts(self.lower_meta.clone(), self.lower_meta_len),
                            ArrayArg::from_raw_parts(self.upd_pairs.clone(), self.upd_pairs_len),
                            self.lu.values_arg(),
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

    /// Read back the device zero-pivot status from the most recent factorization.
    pub fn check_status(&self, client: &ComputeClient<R>) -> Result<()> {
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

    /// Recompute the numeric `ILU(0)` factor on GPU from an updated matrix `a` sharing the same
    /// sparsity pattern (zero GPU allocations) and verify non-zero pivots on the host.
    pub fn refactorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
        self.refactorize_unchecked(client, a)?;
        self.check_status(client)
    }

    /// Number of DAG wavefront levels in the `ILU(0)` factor.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }

    /// Access the combined `L + U` CSR matrix.
    #[inline]
    pub fn factor_lu(&self) -> &CsrMatrix<R, F> {
        &self.lu
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for Ilu0Preconditioner<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if self.n == 0 {
            return Ok(());
        }
        gather_perm_vec::<R, F>(
            client,
            r.handle(),
            self.n,
            self.l_packed.perm_dev(),
            &self.scratch_a,
            self.n,
        );
        self.l_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<R, F>(
            client,
            &self.scratch_b,
            self.n,
            &self.l_to_u,
            &self.scratch_a,
            self.n,
        );
        self.u_packed
            .solve_permuted(client, &self.scratch_a, &self.scratch_b);
        gather_perm_vec::<R, F>(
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
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    blocks: &mut Array<F>,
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
                let mut init = F::new(0.0);
                if r == c && row0 + r >= n {
                    init = F::new(1.0);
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
    l_blocks: &Array<F>,
    r: &Array<F>,
    z: &mut Array<F>,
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
/// Extracts `block_size × block_size` diagonal blocks on GPU, factors them concurrently via
/// [`potrf_strided_batched`], and applies $M^{-1} r$ in a single fused forward+backward solve launch.
pub struct BlockJacobiPreconditioner<R: Runtime, F: Float> {
    n: usize,
    block_size: usize,
    factors: BatchedDenseMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement> BlockJacobiPreconditioner<R, F> {
    /// Extract `block_size × block_size` SPD diagonal blocks from CSR matrix `a` and factor them on GPU.
    pub fn from_csr(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        block_size: usize,
    ) -> Result<Self> {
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

    /// Re-extract and re-factor diagonal blocks from an updated `a` on GPU (zero allocations).
    pub fn refactorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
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
            extract_diag_blocks_kernel::launch_unchecked::<F, R>(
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

    /// Construct directly from pre-built SPD diagonal blocks (factored in-place on GPU).
    pub fn from_blocks(
        client: &ComputeClient<R>,
        n: usize,
        mut blocks: BatchedDenseMatrix<R, F>,
    ) -> Result<Self> {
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

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.factors.batch_count()
    }
}

impl<R: Runtime, F: Float + CubeElement> Preconditioner<R, F> for BlockJacobiPreconditioner<R, F> {
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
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
            block_jacobi_apply_kernel::launch_unchecked::<F, R>(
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
