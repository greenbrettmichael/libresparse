//! Level-scheduled (DAG wavefront) GPU sparse triangular solve (`SpTRSV`) for CSR matrices.
//!
//! Solves `L x = b` ([`Uplo::Lower`]) or `U x = b` ([`Uplo::Upper`]) with either unit
//! ([`Diag::Unit`]) or non-unit ([`Diag::NonUnit`]) diagonal directly on the GPU. Consecutive
//! narrow and medium wavefront levels (`width ≤ 1024`) are fused into a single workgroup kernel
//! launch synchronized via `sync_storage()` (eliminating per-level launch latency), while wide
//! wavefront levels dispatch across all SMs—with zero atomic operations and bit-deterministic
//! execution across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//!
//! # References
//! - Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the Preconditioned
//!   Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
//! - Liu, Li, Lu & Vinter (2016), *A Synchronization-Free Algorithm for Parallel Sparse Triangular
//!   Solves*, Euro-Par 2016, LNCS 9833, pp. 617–630.
//! - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.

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
pub(crate) enum WavefrontGroup {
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

/// Precomputed DAG level-set wavefront schedule for GPU CSR sparse triangular solve
/// ([`csr_sptrsv`]).
///
/// Partitions the rows of a triangular CSR sparsity pattern into topological dependency levels
/// (wavefronts) whose rows can be solved concurrently without race conditions, and groups
/// consecutive narrow/medium levels into fused single-CTA launches to eliminate host launch
/// overhead.
///
/// # Common Use Cases
/// - **Preconditioned Krylov solvers** (`PCG`, `GMRES`, `BiCGSTAB`, `FGMRES`): amortizing DAG
///   analysis once so every `IC(0)`, `ILU(0)`, `ILU(k)`, or `ILUT` triangular solve sweep runs
///   with zero allocations and zero host synchronization.
/// - **Symmetric Gauss-Seidel / SSOR smoothers**: executing repeated forward/backward triangular
///   sweeps on a fixed mesh or algebraic multigrid level.
/// - **Multiple right-hand sides & nonlinear iterations**: reusing the same schedule whenever
///   matrix values change on an invariant sparsity pattern.
///
/// # References
/// - Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the Preconditioned
///   Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
/// - Liu, Li, Lu & Vinter (2016), *A Synchronization-Free Algorithm for Parallel Sparse Triangular
///   Solves*, Euro-Par 2016.
/// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub struct CsrTriangularAnalysis<R: Runtime> {
    pub(crate) n: usize,
    pub(crate) uplo: Uplo,
    pub(crate) sorted: bool,
    pub(crate) num_levels: usize,
    pub(crate) expected_pattern_id: Option<u64>,
    pub(crate) level_rows: Handle,
    pub(crate) level_offsets_dev: Handle,
    pub(crate) groups: Vec<WavefrontGroup>,
    _marker: PhantomData<R>,
}

impl<R: Runtime> CsrTriangularAnalysis<R> {
    /// Analyze a device-resident square [`CsrMatrix`] for a lower (`L x = b`) or upper
    /// (`U x = b`) sparse triangular solve.
    ///
    /// Downloads only the index structure (`row_ptr`, `col_ind`) to build the topological
    /// wavefront schedule and binds this analysis to `a`'s sparsity pattern identity so
    /// [`csr_sptrsv`] can detect mismatched patterns.
    ///
    /// # Algorithm
    /// Calls `a.pattern_to_host(client)` and delegates DAG level-set construction and super-level
    /// fusion to [`Self::analyze`], recording `a.pattern_id()`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Square `n × n` 0-based [`CsrMatrix`]. Entries outside the selected triangle
    ///   (`col > row` for [`Uplo::Lower`], `col < row` for [`Uplo::Upper`]) are ignored, so
    ///   combined `L + U` or full symmetric matrices can be analyzed directly.
    /// - `uplo`: Active triangle selector ([`Uplo::Lower`] or [`Uplo::Upper`]).
    ///
    /// # Returns
    /// A [`CsrTriangularAnalysis`] ready for repeated calls to [`csr_sptrsv`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != a.ncols()`.
    /// - [`LibreSparseError::DeviceError`] if reading `a`'s sparsity pattern from device fails.
    /// - [`LibreSparseError::InvalidCsr`] if the downloaded CSR pattern fails structural
    ///   validation.
    ///
    /// # References
    /// - Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the Preconditioned
    ///   Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
    /// - Liu, Li, Lu & Vinter (2016), *A Synchronization-Free Algorithm for Parallel Sparse
    ///   Triangular Solves*, Euro-Par 2016.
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

    /// Analyze a host 0-based square CSR sparsity pattern `(n, row_ptr, col_ind)` for either a
    /// lower (`L x = b`) or upper (`U x = b`) triangular solve and upload the wavefront schedule
    /// to the GPU.
    ///
    /// Entries outside the active triangle (`col > row` for [`Uplo::Lower`], `col < row` for
    /// [`Uplo::Upper`]) are ignored so full symmetric or combined `L + U` CSR patterns can be
    /// analyzed directly.
    ///
    /// # Algorithm
    /// 1. Validates 0-based CSR invariants and checks whether every row has strictly ascending
    ///    column indices (enabling early loop termination during [`csr_sptrsv`]).
    /// 2. Computes each row's topological DAG depth: `level[i] = max_{j ∈ dep(i)} (level[j] + 1)`
    ///    (forward sweep `0..n` for [`Uplo::Lower`], backward sweep `(0..n).rev()` for
    ///    [`Uplo::Upper`]).
    /// 3. Packs row indices contiguously by level into `level_rows` and `level_offsets` on device.
    /// 4. Groups consecutive narrow/medium levels (`width ≤ 1024`) into fused single-CTA runs
    ///    synchronized via `sync_storage()`, while dispatching wide levels across multiple CTAs.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `n`: Matrix dimension (number of rows and columns).
    /// - `row_ptr`: 0-based CSR row-offset slice of length `n + 1`, monotonic with
    ///   `row_ptr[0] == 0` and `row_ptr[n] == col_ind.len()`.
    /// - `col_ind`: 0-based CSR column-index slice with entries in `0..n`.
    /// - `uplo`: Active triangle selector ([`Uplo::Lower`] or [`Uplo::Upper`]).
    ///
    /// # Returns
    /// A [`CsrTriangularAnalysis`] containing the device-resident wavefront schedule.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr.len() != n + 1`, `row_ptr[0] != 0`,
    ///   `row_ptr` is non-monotonic, `col_ind.len() != row_ptr[n]`, or any column index is out of
    ///   bounds `0..n`.
    ///
    /// # References
    /// - Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the Preconditioned
    ///   Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
    /// - Liu, Li, Lu & Vinter (2016), *A Synchronization-Free Algorithm for Parallel Sparse
    ///   Triangular Solves*, Euro-Par 2016.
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

    /// Returns the order `n` of the analyzed square sparse triangular matrix.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Returns the active triangular part ([`Uplo::Lower`] or [`Uplo::Upper`]) for which the
    /// dependency DAG was constructed.
    #[inline]
    pub fn uplo(&self) -> Uplo {
        self.uplo
    }

    /// Returns the number of sequential wavefront levels in the triangular dependency DAG.
    ///
    /// Equal to the length of the longest dependency chain in the active triangle (or `0` for
    /// an empty matrix). Smaller values expose more parallel work per wavefront.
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

/// Solves a sparse triangular linear system `T x = b` on the GPU using level-scheduled
/// wavefront execution.
///
/// Here `T` is the lower (`Uplo::Lower`, forward substitution `L x = b`) or upper
/// (`Uplo::Upper`, backward substitution `U x = b`) triangular part of `a`, matching the
/// triangle analyzed in `analysis`. Entries outside the active triangle are ignored, allowing
/// packed `LU` factors (such as ILU(0) or ILU(k)) stored in a single CSR matrix to be solved
/// directly without splitting.
///
/// For each wavefront group in `analysis`, narrow consecutive levels are executed inside a
/// single workgroup using `sync_storage()` barriers (`WavefrontGroup::Fused`) to amortize
/// kernel-launch overhead, while wide levels are dispatched across the full GPU grid
/// (`WavefrontGroup::Wide`). When `analysis` determined that CSR column indices are sorted per
/// row, the solver short-circuits each row scan upon reaching the diagonal.
///
/// # Parameters
/// - `client`: Active CubeCL compute client used to enqueue the triangular solve kernels.
/// - `a`: Square `n × n` CSR matrix whose active triangle defines `T`.
/// - `analysis`: Precomputed [`CsrTriangularAnalysis`] matching `a`'s sparsity pattern and
///   desired triangle (`Uplo::Lower` or `Uplo::Upper`).
/// - `diag`: Diagonal convention — [`Diag::Unit`] assumes an implicit unit diagonal (`1.0`)
///   and skips division by `a[i, i]`; [`Diag::NonUnit`] divides each row's residual by the
///   stored diagonal entry `a[i, i]`.
/// - `b`: Right-hand-side device vector of length `n`.
/// - `x`: Output solution device vector of length `n` (overwritten in place; must not alias
///   `b` if `b` is still read by later rows, though each row only reads `b[row]` once).
///
/// # Returns
/// `Ok(())` after all wavefront solve kernels have been enqueued into `client`.
///
/// # Errors
/// - [`LibreSparseError::InvalidCsr`] if `analysis` was built via
///   [`CsrTriangularAnalysis::analyze_csr`] and `a`'s structural pattern ID does not match the
///   analyzed matrix.
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not `n × n`, or if `b.len() != n` or
///   `x.len() != n`, where `n = analysis.dim()`.
///
/// # References
/// - M. Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the
///   Preconditioned Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
/// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter (2016), *A Synchronization-Free
///   Algorithm for Parallel Sparse Triangular Solves*, Euro-Par 2016.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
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

// ============================================================================
// Level-Packed Coalesced Triangular Factor (for Preconditioner Apply)
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum PackedWaveGroup {
    FusedRing {
        lvl_start: usize,
        lvl_end: usize,
        threads: u32,
        ring_cap: usize,
    },
    FusedGlobal {
        lvl_start: usize,
        lvl_end: usize,
        threads: u32,
    },
    Wide {
        start: usize,
        count: usize,
    },
}

/// Gather `dst[i] = src[perm[i]]` across `n` elements (100% coalesced writes).
#[cube(launch_unchecked)]
fn gather_perm_vec_kernel<F: Float>(
    src: &Array<F>,
    perm: &Array<u32>,
    dst: &mut Array<F>,
    n_u32: u32,
) {
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        let s = perm[i] as usize;
        dst[i] = src[s];
        i += stride;
    }
}

/// Gather `dst[i] = src[perm[i]]` for device handles (`perm.len() == dst_len`).
pub(crate) fn gather_perm_vec<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &Handle,
    src_len: usize,
    perm: &Handle,
    dst: &Handle,
    dst_len: usize,
) {
    if dst_len == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(dst_len);
    unsafe {
        gather_perm_vec_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            ArrayArg::from_raw_parts(src.clone(), src_len.max(1)),
            ArrayArg::from_raw_parts(perm.clone(), dst_len),
            ArrayArg::from_raw_parts(dst.clone(), dst_len),
            dst_len as u32,
        );
    }
}

/// Single-CTA fused level-packed SpTRSV using a circular SMEM ring buffer (`sync_cube()` only,
/// zero global fence). Safe whenever `off[lvl + 1] - min_dep_from[lvl] <= ring_cap` for all
/// `lvl` in `[0, lvl_end)` (verified at analysis time).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sptrsv_packed_fused_ring_kernel<F: Float>(
    row_ptr: &Array<u32>,
    col_pos: &Array<u32>,
    values: &Array<F>,
    inv_diag: &Array<F>,
    level_offsets: &Array<u32>,
    b_perm: &Array<F>,
    x_perm: &mut Array<F>,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_unit: bool,
    #[comptime] ring_cap: usize,
) {
    let mut ring = SharedMemory::<F>::new(ring_cap);
    let mask = comptime!(ring_cap - 1usize);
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
            let pos = start + k;
            let p_start = row_ptr[pos] as usize;
            let p_end = row_ptr[pos + 1] as usize;
            let mut sum = b_perm[pos];
            let mut p = p_start;
            while p < p_end {
                let cpos = col_pos[p] as usize;
                sum -= values[p] * ring[cpos & mask];
                p += 1;
            }
            let val = if comptime!(is_unit) {
                sum
            } else {
                sum * inv_diag[pos]
            };
            ring[pos & mask] = val;
            x_perm[pos] = val;
            k += stride;
        }
        sync_cube();
        lvl += 1;
    }
}

/// Single-CTA fused level-packed SpTRSV backed by global `x_perm` + `sync_storage()`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sptrsv_packed_fused_global_kernel<F: Float>(
    row_ptr: &Array<u32>,
    col_pos: &Array<u32>,
    values: &Array<F>,
    inv_diag: &Array<F>,
    level_offsets: &Array<u32>,
    b_perm: &Array<F>,
    x_perm: &mut Array<F>,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_unit: bool,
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
            let pos = start + k;
            let p_start = row_ptr[pos] as usize;
            let p_end = row_ptr[pos + 1] as usize;
            let mut sum = b_perm[pos];
            let mut p = p_start;
            while p < p_end {
                let cpos = col_pos[p] as usize;
                sum -= values[p] * x_perm[cpos];
                p += 1;
            }
            let val = if comptime!(is_unit) {
                sum
            } else {
                sum * inv_diag[pos]
            };
            x_perm[pos] = val;
            k += stride;
        }
        sync_storage();
        lvl += 1;
    }
}

/// Multi-CTA wide level kernel for level-packed strictly-triangular CSR.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sptrsv_packed_wide_kernel<F: Float>(
    row_ptr: &Array<u32>,
    col_pos: &Array<u32>,
    values: &Array<F>,
    inv_diag: &Array<F>,
    b_perm: &Array<F>,
    x_perm: &mut Array<F>,
    level_start_u32: u32,
    level_count_u32: u32,
    #[comptime] is_unit: bool,
) {
    let start = level_start_u32 as usize;
    let count = level_count_u32 as usize;
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while k < count {
        let pos = start + k;
        let p_start = row_ptr[pos] as usize;
        let p_end = row_ptr[pos + 1] as usize;
        let mut sum = b_perm[pos];
        let mut p = p_start;
        while p < p_end {
            let cpos = col_pos[p] as usize;
            sum -= values[p] * x_perm[cpos];
            p += 1;
        }
        let val = if comptime!(is_unit) {
            sum
        } else {
            sum * inv_diag[pos]
        };
        x_perm[pos] = val;
        k += stride;
    }
}

/// Level-ordered, strictly off-diagonal packed triangular CSR factor for coalesced GPU SpTRSV.
///
/// Reorders rows into DAG wavefront level order so all row pointers, column positions, values,
/// RHS reads, and solution writes are unit-stride within every level. When dependencies stay
/// within an 8 KB circular SMEM window (`2048` for `f32`, `1024` for `f64`), fused runs execute
/// entirely out of shared memory with `sync_cube()` (zero global fences).
pub(crate) struct LevelPackedTriangular<R: Runtime, F: Float> {
    n: usize,
    nnz_strict: usize,
    is_unit: bool,
    perm_host: Vec<u32>,
    inv_perm_host: Vec<u32>,
    perm_dev: Handle,
    inv_perm_dev: Handle,
    row_ptr: Handle,
    col_pos: Handle,
    val_src_map: Handle,
    values: Handle,
    inv_diag: Handle,
    level_offsets_dev: Handle,
    num_levels: usize,
    groups: Vec<PackedWaveGroup>,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement> LevelPackedTriangular<R, F> {
    pub(crate) fn from_csr_pattern(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        uplo: Uplo,
        is_unit: bool,
    ) -> Self {
        let mut row_level = vec![0usize; n];
        let mut max_level = 0usize;
        match uplo {
            Uplo::Lower => {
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
            }
            Uplo::Upper => {
                for row in (0..n).rev() {
                    let start = row_ptr[row] as usize;
                    let end = row_ptr[row + 1] as usize;
                    let mut lvl = 0usize;
                    for &c in &col_ind[start..end] {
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
        let mut perm_host = vec![0u32; n];
        let mut inv_perm_host = vec![0u32; n];
        for (row, &lvl) in row_level.iter().enumerate() {
            let pos = cursor[lvl];
            perm_host[pos] = row as u32;
            inv_perm_host[row] = pos as u32;
            cursor[lvl] += 1;
        }

        // Pack strictly lower or strictly upper entries in level order.
        let mut packed_rp = Vec::with_capacity(n + 1);
        let mut packed_cp = Vec::new();
        let mut val_src_map = Vec::new();
        packed_rp.push(0u32);
        for &orig_u32 in &perm_host {
            let row = orig_u32 as usize;
            let start = row_ptr[row] as usize;
            let end = row_ptr[row + 1] as usize;
            for (idx, &c) in col_ind[start..end].iter().enumerate() {
                let col = c as usize;
                let keep = match uplo {
                    Uplo::Lower => col < row,
                    Uplo::Upper => col > row && col < n,
                };
                if keep {
                    packed_cp.push(inv_perm_host[col]);
                    val_src_map.push((start + idx) as u32);
                }
            }
            packed_rp.push(packed_cp.len() as u32);
        }

        // Per-level minimum dependency column position (for SMEM ring-buffer safety proof).
        let mut min_col_lvl = vec![usize::MAX; num_levels];
        for (lvl, slot) in min_col_lvl.iter_mut().enumerate() {
            let s = level_offsets[lvl];
            let e = level_offsets[lvl + 1];
            let p0 = packed_rp[s] as usize;
            let p1 = packed_rp[e] as usize;
            let mut m = usize::MAX;
            for &cp in &packed_cp[p0..p1] {
                let c = cp as usize;
                if c < m {
                    m = c;
                }
            }
            *slot = m;
        }

        // 8 KB SMEM cap: 2048 elements for f32, 1024 elements for f64 (< 16 KB WebGPU limit).
        let ring_cap = if core::mem::size_of::<F>() <= 4 {
            2048usize
        } else {
            1024usize
        };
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
                        .clamp(WORKGROUP_SIZE as usize, max_wg)
                        as u32;
                    let can_ring = if run_start == 0 {
                        let mut ok = true;
                        let mut min_from = usize::MAX;
                        for l in (0..lvl).rev() {
                            min_from = min_from.min(min_col_lvl[l]);
                            if min_from != usize::MAX
                                && level_offsets[l + 1].saturating_sub(min_from) > ring_cap
                            {
                                ok = false;
                                break;
                            }
                        }
                        ok
                    } else {
                        false
                    };
                    if can_ring {
                        groups.push(PackedWaveGroup::FusedRing {
                            lvl_start: run_start,
                            lvl_end: lvl,
                            threads,
                            ring_cap,
                        });
                    } else {
                        groups.push(PackedWaveGroup::FusedGlobal {
                            lvl_start: run_start,
                            lvl_end: lvl,
                            threads,
                        });
                    }
                } else {
                    groups.push(PackedWaveGroup::Wide {
                        start: level_offsets[run_start],
                        count: level_offsets[run_start + 1] - level_offsets[run_start],
                    });
                }
            } else {
                groups.push(PackedWaveGroup::Wide {
                    start: level_offsets[lvl],
                    count,
                });
                lvl += 1;
            }
        }

        let nnz_strict = packed_cp.len();
        let level_offsets_u32: Vec<u32> = level_offsets.iter().map(|&v| v as u32).collect();
        let perm_dev = if n == 0 {
            client.empty(core::mem::size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&perm_host))
        };
        let inv_perm_dev = if n == 0 {
            client.empty(core::mem::size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&inv_perm_host))
        };
        let row_ptr_h = client.create_from_slice(u32::as_bytes(&packed_rp));
        let col_pos_h = if nnz_strict == 0 {
            client.empty(core::mem::size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&packed_cp))
        };
        let val_src_map_h = if nnz_strict == 0 {
            client.empty(core::mem::size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&val_src_map))
        };
        let values = client.empty(nnz_strict.max(1) * core::mem::size_of::<F>());
        let inv_diag = client.empty(n.max(1) * core::mem::size_of::<F>());
        let level_offsets_dev = client.create_from_slice(u32::as_bytes(&level_offsets_u32));

        Self {
            n,
            nnz_strict,
            is_unit,
            perm_host,
            inv_perm_host,
            perm_dev,
            inv_perm_dev,
            row_ptr: row_ptr_h,
            col_pos: col_pos_h,
            val_src_map: val_src_map_h,
            values,
            inv_diag,
            level_offsets_dev,
            num_levels,
            groups,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn perm_host(&self) -> &[u32] {
        &self.perm_host
    }

    #[inline]
    pub(crate) fn inv_perm_host(&self) -> &[u32] {
        &self.inv_perm_host
    }

    #[inline]
    pub(crate) fn perm_dev(&self) -> &Handle {
        &self.perm_dev
    }

    #[inline]
    pub(crate) fn inv_perm_dev(&self) -> &Handle {
        &self.inv_perm_dev
    }

    #[inline]
    pub(crate) fn num_levels(&self) -> usize {
        self.num_levels
    }

    /// Update packed values (and optionally reciprocal diagonal) on GPU from `src_vals`
    /// without host roundtrips or allocations.
    pub(crate) fn update_values(
        &self,
        client: &ComputeClient<R>,
        src_vals: &Handle,
        src_nnz: usize,
        src_inv_diag: Option<&Handle>,
    ) {
        if self.nnz_strict > 0 {
            gather_perm_vec::<R, F>(
                client,
                src_vals,
                src_nnz,
                &self.val_src_map,
                &self.values,
                self.nnz_strict,
            );
        }
        if !self.is_unit
            && let Some(id_h) = src_inv_diag
            && self.n > 0
        {
            gather_perm_vec::<R, F>(
                client,
                id_h,
                self.n,
                &self.perm_dev,
                &self.inv_diag,
                self.n,
            );
        }
    }

    /// Solve `T_perm * x_perm = b_perm` where both vectors are already in this factor's level order.
    pub(crate) fn solve_permuted(
        &self,
        client: &ComputeClient<R>,
        b_perm: &Handle,
        x_perm: &Handle,
    ) {
        if self.n == 0 {
            return;
        }
        let n = self.n;
        let nnz = self.nnz_strict.max(1);
        let offsets_len = self.num_levels + 1;
        for &group in &self.groups {
            match group {
                PackedWaveGroup::FusedRing {
                    lvl_start,
                    lvl_end,
                    threads,
                    ring_cap,
                } => unsafe {
                    sptrsv_packed_fused_ring_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        ArrayArg::from_raw_parts(self.row_ptr.clone(), n + 1),
                        ArrayArg::from_raw_parts(self.col_pos.clone(), nnz),
                        ArrayArg::from_raw_parts(self.values.clone(), nnz),
                        ArrayArg::from_raw_parts(self.inv_diag.clone(), n),
                        ArrayArg::from_raw_parts(self.level_offsets_dev.clone(), offsets_len),
                        ArrayArg::from_raw_parts(b_perm.clone(), n),
                        ArrayArg::from_raw_parts(x_perm.clone(), n),
                        lvl_start as u32,
                        lvl_end as u32,
                        self.is_unit,
                        ring_cap,
                    );
                },
                PackedWaveGroup::FusedGlobal {
                    lvl_start,
                    lvl_end,
                    threads,
                } => unsafe {
                    sptrsv_packed_fused_global_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        ArrayArg::from_raw_parts(self.row_ptr.clone(), n + 1),
                        ArrayArg::from_raw_parts(self.col_pos.clone(), nnz),
                        ArrayArg::from_raw_parts(self.values.clone(), nnz),
                        ArrayArg::from_raw_parts(self.inv_diag.clone(), n),
                        ArrayArg::from_raw_parts(self.level_offsets_dev.clone(), offsets_len),
                        ArrayArg::from_raw_parts(b_perm.clone(), n),
                        ArrayArg::from_raw_parts(x_perm.clone(), n),
                        lvl_start as u32,
                        lvl_end as u32,
                        self.is_unit,
                    );
                },
                PackedWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        sptrsv_packed_wide_kernel::launch_unchecked::<F, R>(
                            client,
                            cc,
                            cd,
                            ArrayArg::from_raw_parts(self.row_ptr.clone(), n + 1),
                            ArrayArg::from_raw_parts(self.col_pos.clone(), nnz),
                            ArrayArg::from_raw_parts(self.values.clone(), nnz),
                            ArrayArg::from_raw_parts(self.inv_diag.clone(), n),
                            ArrayArg::from_raw_parts(b_perm.clone(), n),
                            ArrayArg::from_raw_parts(x_perm.clone(), n),
                            start as u32,
                            count as u32,
                            self.is_unit,
                        );
                    }
                }
            }
        }
    }
}

