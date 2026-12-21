//! Level-scheduled (DAG wavefront) GPU sparse triangular solve (`SpTRSV`) for CSR matrices.
//!
//! Solves $L x = b$ (`Uplo::Lower`) or $U x = b$ (`Uplo::Upper`) with either unit or non-unit
//! diagonal directly on GPU. Consecutive narrow/medium wavefront levels are fused into a single
//! workgroup kernel launch synchronized via `sync_storage()` (eliminating per-level launch
//! latency), while wide wavefront levels dispatch across all SMs — with zero atomic operations
//! and deterministic execution across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.

use core::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::descriptors::{Diag, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::{
    CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d, max_fused_workgroup_size,
};

/// Maximum wavefront level width fused into a single workgroup `sync_storage()` super-level launch.
/// Keeping this at 1024 preserves multi-SM parallelism on wide 3D wavefront levels while allowing
/// 1024-thread backends (CUDA / Vulkan SPIR-V) to run fused 257..=1024 runs at 1 row/thread.
const FUSED_LEVEL_MAX_WIDTH: usize = 1024;

#[derive(Debug, Clone, Copy)]
enum WavefrontGroup {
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

/// Precomputed DAG wavefront schedule for GPU CSR sparse triangular solve.
pub struct CsrTriangularAnalysis<R: Runtime> {
    n: usize,
    uplo: Uplo,
    sorted: bool,
    num_levels: usize,
    expected_pattern_id: Option<u64>,
    level_rows: Handle,
    level_offsets_dev: Handle,
    groups: Vec<WavefrontGroup>,
    _marker: PhantomData<R>,
}

impl<R: Runtime> CsrTriangularAnalysis<R> {
    /// Analyze a device-resident square [`CsrMatrix`] for either a lower (`Uplo::Lower`) or upper
    /// (`Uplo::Upper`) triangular solve, downloading only its index structure (`row_ptr`,
    /// `col_ind`) and binding the schedule to `a`'s sparsity pattern identity.
    pub fn analyze_csr<F: Float + CubeElement>(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        uplo: Uplo,
    ) -> Result<Self> {
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrTriangularAnalysis::analyze_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;
        let mut analysis = Self::analyze(client, a.nrows(), &row_ptr, &col_ind, uplo)?;
        analysis.expected_pattern_id = Some(a.pattern_id());
        Ok(analysis)
    }

    /// Analyze a square 0-based CSR sparsity pattern `(n, row_ptr, col_ind)` for either a lower
    /// (`Uplo::Lower`) or upper (`Uplo::Upper`) triangular solve and upload the wavefront row
    /// schedule to device.
    ///
    /// Entries outside the active triangle (`col > row` for `Lower`, `col < row` for `Upper`) are
    /// ignored so full symmetric CSR matrices can be analyzed directly.
    pub fn analyze(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        uplo: Uplo,
    ) -> Result<Self> {
        if row_ptr.len() != n + 1 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "CsrTriangularAnalysis: row_ptr length {} != n + 1 ({})",
                row_ptr.len(),
                n + 1
            )));
        }
        if row_ptr[0] != 0 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "CsrTriangularAnalysis: 0-based CSR requires row_ptr[0] == 0, got {}",
                row_ptr[0]
            )));
        }
        let nnz_i32 = row_ptr[n];
        if nnz_i32 < 0 || col_ind.len() != nnz_i32 as usize {
            return Err(LibreSparseError::InvalidCsr(format!(
                "CsrTriangularAnalysis: col_ind length {} != row_ptr[n] ({})",
                col_ind.len(),
                nnz_i32
            )));
        }
        for i in 0..n {
            if row_ptr[i + 1] < row_ptr[i] {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "CsrTriangularAnalysis: row_ptr is not monotonic at row {i}: {} > {}",
                    row_ptr[i],
                    row_ptr[i + 1]
                )));
            }
        }
        let n_i32 = n as i32;
        for (idx, &c) in col_ind.iter().enumerate() {
            if c < 0 || c >= n_i32 {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "CsrTriangularAnalysis: col_ind[{idx}] = {c} out of bounds [0, {n})"
                )));
            }
        }

        let mut row_level = vec![0usize; n];
        let mut max_level = 0usize;
        let mut sorted = true;

        match uplo {
            Uplo::Lower => {
                for row in 0..n {
                    let start = row_ptr[row] as usize;
                    let end = row_ptr[row + 1] as usize;
                    let mut lvl = 0usize;
                    let mut prev_c = -1i32;
                    for &c in &col_ind[start..end] {
                        if c <= prev_c {
                            sorted = false;
                        }
                        prev_c = c;
                        let col = c as usize;
                        if col < row {
                            lvl = lvl.max(row_level[col] + 1);
                        }
                    }
                    row_level[row] = lvl;
                    max_level = max_level.max(lvl);
                }
            }
            Uplo::Upper => {
                for row in (0..n).rev() {
                    let start = row_ptr[row] as usize;
                    let end = row_ptr[row + 1] as usize;
                    let mut lvl = 0usize;
                    let mut prev_c = -1i32;
                    for &c in &col_ind[start..end] {
                        if c <= prev_c {
                            sorted = false;
                        }
                        prev_c = c;
                        let col = c as usize;
                        if col > row && col < n {
                            lvl = lvl.max(row_level[col] + 1);
                        }
                    }
                    row_level[row] = lvl;
                    max_level = max_level.max(lvl);
                }
            }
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

        // Partition levels into fused single-CTA runs (count <= fused_max_width) and
        // multi-CTA wide levels.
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
                        .clamp(WORKGROUP_SIZE as usize, max_wg)
                        as u32;
                    groups.push(WavefrontGroup::Fused {
                        lvl_start: run_start,
                        lvl_end: lvl,
                        threads,
                    });
                } else {
                    groups.push(WavefrontGroup::Wide {
                        start: level_offsets[run_start],
                        count: level_offsets[run_start + 1] - level_offsets[run_start],
                    });
                }
            } else {
                groups.push(WavefrontGroup::Wide {
                    start: level_offsets[lvl],
                    count,
                });
                lvl += 1;
            }
        }

        let level_offsets_u32: Vec<u32> = level_offsets.iter().map(|&v| v as u32).collect();
        let level_rows = if n == 0 {
            client.empty(core::mem::size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&rows_packed))
        };
        let level_offsets_dev = client.create_from_slice(u32::as_bytes(&level_offsets_u32));

        Ok(Self {
            n,
            uplo,
            sorted,
            num_levels,
            expected_pattern_id: None,
            level_rows,
            level_offsets_dev,
            groups,
            _marker: PhantomData,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Active triangle (`Uplo::Lower` or `Uplo::Upper`).
    #[inline]
    pub fn uplo(&self) -> Uplo {
        self.uplo
    }

    /// Number of sequential wavefront levels in the dependency DAG.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn solve_sptrsv_row<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    b: &Array<F>,
    x: &mut Array<F>,
    row: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] is_sorted: bool,
) {
    let row_i32 = row as i32;
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;

    let mut sum = b[row];
    let mut diag = F::new(1.0);
    if comptime!(is_sorted && !is_lower) {
        let mut idx = end;
        while idx > start {
            idx -= 1;
            let col_i32 = col_ind[idx];
            if col_i32 > row_i32 {
                sum -= values[idx] * x[col_i32 as usize];
            } else {
                if col_i32 == row_i32 {
                    diag = values[idx];
                }
                idx = start;
            }
        }
    } else {
        let mut idx = start;
        while idx < end {
            let col_i32 = col_ind[idx];
            if comptime!(is_lower) {
                if col_i32 < row_i32 {
                    sum -= values[idx] * x[col_i32 as usize];
                    idx += 1;
                } else if col_i32 == row_i32 {
                    diag = values[idx];
                    if comptime!(is_sorted) {
                        idx = end;
                    } else {
                        idx += 1;
                    }
                } else if comptime!(is_sorted) {
                    idx = end;
                } else {
                    idx += 1;
                }
            } else {
                if col_i32 > row_i32 {
                    sum -= values[idx] * x[col_i32 as usize];
                } else if col_i32 == row_i32 {
                    diag = values[idx];
                }
                idx += 1;
            }
        }
    }

    if comptime!(is_unit) {
        x[row] = sum;
    } else {
        x[row] = sum / diag;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sptrsv_fused_levels_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    level_rows: &Array<i32>,
    level_offsets: &Array<u32>,
    b: &Array<F>,
    x: &mut Array<F>,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] is_sorted: bool,
) {
    let tid0 = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;

    while lvl < lvl_end {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;

        let mut k = tid0;
        while k < count {
            let row = level_rows[start + k] as usize;
            solve_sptrsv_row(
                row_ptr, col_ind, values, b, x, row, is_lower, is_unit, is_sorted,
            );
            k += stride;
        }
        sync_storage();
        lvl += 1;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sptrsv_level_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    level_rows: &Array<i32>,
    b: &Array<F>,
    x: &mut Array<F>,
    level_start_u32: u32,
    level_count_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] is_sorted: bool,
) {
    let mut tid = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let level_start = level_start_u32 as usize;
    let count = level_count_u32 as usize;

    while tid < count {
        let row = level_rows[level_start + tid] as usize;
        solve_sptrsv_row(
            row_ptr, col_ind, values, b, x, row, is_lower, is_unit, is_sorted,
        );
        tid += stride;
    }
}

/// Level-scheduled GPU CSR sparse triangular solve: computes `x = T^{-1} b` where `T` is the
/// lower (`Uplo::Lower`) or upper (`Uplo::Upper`) triangle of `a` matching `analysis`.
pub fn csr_sptrsv<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    analysis: &CsrTriangularAnalysis<R>,
    diag: Diag,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    let n = analysis.dim();
    if let Some(expected_id) = analysis.expected_pattern_id
        && a.pattern_id() != expected_id
    {
        return Err(LibreSparseError::InvalidCsr(
            "csr_sptrsv: CSR sparsity pattern does not match CsrTriangularAnalysis (re-analyze or update values in place)".to_string(),
        ));
    }
    if a.nrows() != n || a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_sptrsv (matrix A vs analysis)",
            expected: n,
            actual: a.nrows(),
        });
    }
    if b.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_sptrsv (b length)",
            expected: n,
            actual: b.len(),
        });
    }
    if x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_sptrsv (x length)",
            expected: n,
            actual: x.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }

    let is_lower = analysis.uplo() == Uplo::Lower;
    let is_unit = diag == Diag::Unit;
    let is_sorted = analysis.sorted;
    let offsets_len = analysis.num_levels + 1;

    for &group in &analysis.groups {
        match group {
            WavefrontGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => unsafe {
                csr_sptrsv_fused_levels_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(threads),
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    ArrayArg::from_raw_parts(analysis.level_rows.clone(), n),
                    ArrayArg::from_raw_parts(analysis.level_offsets_dev.clone(), offsets_len),
                    b.as_array_arg(),
                    x.as_array_arg(),
                    lvl_start as u32,
                    lvl_end as u32,
                    is_lower,
                    is_unit,
                    is_sorted,
                );
            },
            WavefrontGroup::Wide { start, count } => {
                let (cc, cd) = launch_config_1d(count);
                unsafe {
                    csr_sptrsv_level_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.values_arg(),
                        ArrayArg::from_raw_parts(analysis.level_rows.clone(), n),
                        b.as_array_arg(),
                        x.as_array_arg(),
                        start as u32,
                        count as u32,
                        is_lower,
                        is_unit,
                        is_sorted,
                    );
                }
            }
        }
    }

    Ok(())
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn solve_sptrsv_row_inv_diag<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    inv_diag: &Array<F>,
    b: &Array<F>,
    x: &mut Array<F>,
    row: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_sorted: bool,
) {
    let row_i32 = row as i32;
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;

    let mut sum = b[row];
    if comptime!(is_sorted && !is_lower) {
        let mut idx = end;
        while idx > start {
            idx -= 1;
            let col_i32 = col_ind[idx];
            if col_i32 > row_i32 {
                sum -= values[idx] * x[col_i32 as usize];
            } else {
                idx = start;
            }
        }
    } else {
        let mut idx = start;
        while idx < end {
            let col_i32 = col_ind[idx];
            if comptime!(is_lower) {
                if col_i32 < row_i32 {
                    sum -= values[idx] * x[col_i32 as usize];
                    idx += 1;
                } else if comptime!(is_sorted) {
                    idx = end;
                } else {
                    idx += 1;
                }
            } else {
                if col_i32 > row_i32 {
                    sum -= values[idx] * x[col_i32 as usize];
                }
                idx += 1;
            }
        }
    }
    x[row] = sum * inv_diag[row];
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sptrsv_fused_inv_diag_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    inv_diag: &Array<F>,
    level_rows: &Array<i32>,
    level_offsets: &Array<u32>,
    b: &Array<F>,
    x: &mut Array<F>,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_sorted: bool,
) {
    let tid0 = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;

    while lvl < lvl_end {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;

        let mut k = tid0;
        while k < count {
            let row = level_rows[start + k] as usize;
            solve_sptrsv_row_inv_diag(
                row_ptr, col_ind, values, inv_diag, b, x, row, is_lower, is_sorted,
            );
            k += stride;
        }
        sync_storage();
        lvl += 1;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sptrsv_level_inv_diag_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    inv_diag: &Array<F>,
    level_rows: &Array<i32>,
    b: &Array<F>,
    x: &mut Array<F>,
    level_start_u32: u32,
    level_count_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_sorted: bool,
) {
    let mut tid = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let level_start = level_start_u32 as usize;
    let count = level_count_u32 as usize;

    while tid < count {
        let row = level_rows[level_start + tid] as usize;
        solve_sptrsv_row_inv_diag(
            row_ptr, col_ind, values, inv_diag, b, x, row, is_lower, is_sorted,
        );
        tid += stride;
    }
}

/// Division-free SpTRSV using a precomputed reciprocal diagonal vector `inv_diag[i] = 1 / T[i, i]`.
pub(crate) fn csr_sptrsv_inv_diag<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    analysis: &CsrTriangularAnalysis<R>,
    inv_diag: &Handle,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    let n = analysis.dim();
    if n == 0 {
        return Ok(());
    }
    let is_lower = analysis.uplo() == Uplo::Lower;
    let is_sorted = analysis.sorted;
    let offsets_len = analysis.num_levels + 1;

    for &group in &analysis.groups {
        match group {
            WavefrontGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => unsafe {
                csr_sptrsv_fused_inv_diag_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(threads),
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    ArrayArg::from_raw_parts(inv_diag.clone(), n),
                    ArrayArg::from_raw_parts(analysis.level_rows.clone(), n),
                    ArrayArg::from_raw_parts(analysis.level_offsets_dev.clone(), offsets_len),
                    b.as_array_arg(),
                    x.as_array_arg(),
                    lvl_start as u32,
                    lvl_end as u32,
                    is_lower,
                    is_sorted,
                );
            },
            WavefrontGroup::Wide { start, count } => {
                let (cc, cd) = launch_config_1d(count);
                unsafe {
                    csr_sptrsv_level_inv_diag_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.values_arg(),
                        ArrayArg::from_raw_parts(inv_diag.clone(), n),
                        ArrayArg::from_raw_parts(analysis.level_rows.clone(), n),
                        b.as_array_arg(),
                        x.as_array_arg(),
                        start as u32,
                        count as u32,
                        is_lower,
                        is_sorted,
                    );
                }
            }
        }
    }
    Ok(())
}
