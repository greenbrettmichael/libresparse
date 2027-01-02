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

/// Maximum wavefront level width fused into a single workgroup super-level launch (`1024`).
/// Levels wider than this dispatch across multiple SMs (via a single cooperative multi-CTA
/// kernel on CUDA/HIP or multi-CTA `Wide` launches on Vulkan/WebGPU).
const FUSED_LEVEL_MAX_WIDTH: usize = 1024;

pub(crate) struct CoopSchedule {
    pub(crate) padded_n: usize,
    pub(crate) edge_meta_coop: Handle,
    pub(crate) pad_offsets_dev: Handle,
    pub(crate) scratch: Handle,
    pub(crate) barrier: Handle,
}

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
/// (wavefronts) whose rows can be solved concurrently without race conditions, packs row and
/// off-diagonal index metadata in contiguous level order for coalesced GPU loads, and groups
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
pub struct CsrTriangularAnalysis {
    pub(crate) n: usize,
    pub(crate) nnz_strict: usize,
    pub(crate) uplo: Uplo,
    pub(crate) sorted: bool,
    pub(crate) num_levels: usize,
    pub(crate) max_level_width: usize,
    pub(crate) expected_pattern_id: Option<u64>,
    pub(crate) level_rows: Handle,
    pub(crate) packed_rp: Handle,
    /// Interleaved `[col, val_idx]` pairs (`2 * nnz_strict` `u32`s) in contiguous level order.
    pub(crate) edge_meta: Handle,
    /// Interleaved `[cpos = inv_perm[col], val_idx]` pairs (`2 * nnz_strict` `u32`s) in level
    /// order for circular SMEM ring-buffer fused solves (`Some` when `ring_min_span <= 2048`).
    pub(crate) edge_meta_ring: Option<Handle>,
    /// Minimum power-of-two ring capacity bound (`max_{l} (level_offsets[l+1] - min_dep_from[l])`)
    /// across the initial fused run (`lvl_start == 0`), or `usize::MAX` if unsuitable.
    pub(crate) ring_min_span: usize,
    /// Interleaved `[row, diag_idx]` pairs (`2 * n` `u32`s, `diag_idx = u32::MAX` if absent).
    pub(crate) row_meta: Handle,
    /// Interleaved `[row, diag_idx, p_start, p_end]` quads (`4 * n` `u32`s) for single 128-bit
    /// row metadata loads in fused ring/packed SpTRSV and SpSM kernels.
    pub(crate) row_meta4: Handle,
    pub(crate) level_offsets_dev: Handle,
    pub(crate) coop: Option<CoopSchedule>,
    pub(crate) groups: Vec<WavefrontGroup>,
    _marker: PhantomData<()>,
}

impl CsrTriangularAnalysis {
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
        client: &Client,
        a: &CsrMatrix<F>,
        uplo: Uplo,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr")?;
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
        client: &Client,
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
        let mut rows_packed = vec![0u32; n];
        let mut inv_perm = vec![0u32; n];
        for (row, &lvl) in row_level.iter().enumerate() {
            let pos = cursor[lvl];
            rows_packed[pos] = row as u32;
            inv_perm[row] = pos as u32;
            cursor[lvl] += 1;
        }

        // Pack strictly-triangular off-diagonal edges and row/diagonal metadata in level order
        // so all structural loads are 100% coalesced and branch-free inside solve kernels.
        let mut packed_rp_host = Vec::with_capacity(n + 1);
        let mut edge_meta_host = Vec::with_capacity(col_ind.len());
        let mut row_meta_host = Vec::with_capacity(n * 2);
        let mut row_meta4_host = Vec::with_capacity(n * 4);
        packed_rp_host.push(0u32);
        for &row_u32 in &rows_packed {
            let row = row_u32 as usize;
            let start = row_ptr[row] as usize;
            let end = row_ptr[row + 1] as usize;
            let p_start = (edge_meta_host.len() / 2) as u32;
            let mut diag_idx = u32::MAX;
            for (local_i, &c) in col_ind[start..end].iter().enumerate() {
                let col = c as usize;
                let idx = (start + local_i) as u32;
                let keep = match uplo {
                    Uplo::Lower => col < row,
                    Uplo::Upper => col > row && col < n,
                };
                if keep {
                    edge_meta_host.push(col as u32);
                    edge_meta_host.push(idx);
                } else if col == row {
                    diag_idx = idx;
                }
            }
            let p_end = (edge_meta_host.len() / 2) as u32;
            packed_rp_host.push(p_end);
            row_meta_host.push(row_u32);
            row_meta_host.push(diag_idx);
            row_meta4_host.push(row_u32);
            row_meta4_host.push(diag_idx);
            row_meta4_host.push(p_start);
            row_meta4_host.push(p_end);
        }
        let nnz_strict = edge_meta_host.len() / 2;

        let max_wg = max_fused_workgroup_size(client) as usize;
        let min_wg = (client.properties().hardware.plane_size_max as usize)
            .max(64)
            .min(WORKGROUP_SIZE as usize)
            .min(max_wg);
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
                    let threads = run_max.next_power_of_two().clamp(min_wg, max_wg) as u32;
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

        // Compute the minimum circular SMEM ring-buffer span across the initial fused run
        // (`lvl_start == 0`). When `ring_min_span <= 2048`, fused `csr_sptrsv` / `csr_spsm` can
        // read every dependency from shared memory with `sync_cube()` only (zero global fences
        // and zero global `x` reads).
        let mut ring_min_span = usize::MAX;
        if let Some(&WavefrontGroup::Fused {
            lvl_start: 0,
            lvl_end,
            ..
        }) = groups.first()
        {
            let mut min_col_lvl = vec![usize::MAX; lvl_end];
            for (l, slot) in min_col_lvl.iter_mut().enumerate() {
                let s = level_offsets[l];
                let e = level_offsets[l + 1];
                let p0 = packed_rp_host[s] as usize;
                let p1 = packed_rp_host[e] as usize;
                let mut m = usize::MAX;
                for &[col, _] in &edge_meta_host.as_chunks::<2>().0[p0..p1] {
                    let cp = inv_perm[col as usize] as usize;
                    if cp < m {
                        m = cp;
                    }
                }
                *slot = m;
            }
            let mut max_span = 0usize;
            let mut min_from = usize::MAX;
            for l in (0..lvl_end).rev() {
                min_from = min_from.min(min_col_lvl[l]);
                if min_from != usize::MAX {
                    let span = level_offsets[l + 1].saturating_sub(min_from);
                    if span > max_span {
                        max_span = span;
                    }
                }
            }
            if max_span <= 2048 {
                ring_min_span = max_span;
            }
        }

        let mut sorted = true;
        for row in 0..n {
            let start = row_ptr[row] as usize;
            let end = row_ptr[row + 1] as usize;
            if col_ind[start..end].windows(2).any(|w| w[0] >= w[1]) {
                sorted = false;
                break;
            }
        }

        let max_level_width = counts.iter().copied().max().unwrap_or(0);
        let level_offsets_u32: Vec<u32> = level_offsets.iter().map(|&v| v as u32).collect();
        let level_rows = if rows_packed.is_empty() {
            client.create_from_slice(u32::as_bytes(&[0u32]))
        } else {
            client.create_from_slice(u32::as_bytes(&rows_packed))
        };
        let packed_rp = client.create_from_slice(u32::as_bytes(&packed_rp_host));
        let edge_meta = if edge_meta_host.is_empty() {
            client.create_from_slice(u32::as_bytes(&[0u32, 0u32]))
        } else {
            client.create_from_slice(u32::as_bytes(&edge_meta_host))
        };
        let edge_meta_ring = if ring_min_span <= 2048 {
            let mut ring_host = Vec::with_capacity(edge_meta_host.len());
            for &[col, val_idx] in edge_meta_host.as_chunks::<2>().0 {
                ring_host.push(inv_perm[col as usize]);
                ring_host.push(val_idx);
            }
            if ring_host.is_empty() {
                Some(client.create_from_slice(u32::as_bytes(&[0u32, 0u32])))
            } else {
                Some(client.create_from_slice(u32::as_bytes(&ring_host)))
            }
        } else {
            None
        };
        let row_meta = if row_meta_host.is_empty() {
            client.create_from_slice(u32::as_bytes(&[0u32, 0u32]))
        } else {
            client.create_from_slice(u32::as_bytes(&row_meta_host))
        };
        let row_meta4 = if row_meta4_host.is_empty() {
            client.create_from_slice(u32::as_bytes(&[0u32; 4]))
        } else {
            client.create_from_slice(u32::as_bytes(&row_meta4_host))
        };
        let level_offsets_dev = client.create_from_slice(u32::as_bytes(&level_offsets_u32));

        // On CUDA/HIP with wide wavefronts (> 1024), build a 32-element (128B f32 / 256B f64)
        // cache-line-aligned level-padded coordinate map so the single-launch multi-CTA
        // cooperative kernel can read/write `x_lvl` with plain non-atomic loads/stores and zero
        // stale L1 cache lines across levels.
        let coop = if crate::context::is_cuda_or_hip(client)
            && num_levels > 1
            && max_level_width > FUSED_LEVEL_MAX_WIDTH
            && groups.len() > 1
        {
            let mut pad_offsets = Vec::with_capacity(num_levels + 1);
            pad_offsets.push(0u32);
            let mut cur_pad = 0usize;
            for &c in &counts {
                cur_pad += (c + 31) & !31;
                pad_offsets.push(cur_pad as u32);
            }
            let padded_n = cur_pad.max(1);
            let mut row_pad_pos = vec![0u32; n];
            for l in 0..num_levels {
                let s = level_offsets[l];
                let e = level_offsets[l + 1];
                let p0 = pad_offsets[l];
                for (k, &row_u32) in rows_packed[s..e].iter().enumerate() {
                    row_pad_pos[row_u32 as usize] = p0 + k as u32;
                }
            }
            let mut edge_meta_coop_host = Vec::with_capacity(edge_meta_host.len());
            for &[col, val_idx] in edge_meta_host.as_chunks::<2>().0 {
                edge_meta_coop_host.push(row_pad_pos[col as usize]);
                edge_meta_coop_host.push(val_idx);
            }
            let edge_meta_coop = if edge_meta_coop_host.is_empty() {
                client.create_from_slice(u32::as_bytes(&[0u32, 0u32]))
            } else {
                client.create_from_slice(u32::as_bytes(&edge_meta_coop_host))
            };
            let pad_offsets_dev = client.create_from_slice(u32::as_bytes(&pad_offsets));
            let scratch = client.empty(padded_n * 8);
            let barrier = client.create_from_slice(u32::as_bytes(&[0u32]));
            Some(CoopSchedule {
                padded_n,
                edge_meta_coop,
                pad_offsets_dev,
                scratch,
                barrier,
            })
        } else {
            None
        };

        Ok(Self {
            n,
            nnz_strict,
            uplo,
            sorted,
            num_levels,
            max_level_width,
            expected_pattern_id: None,
            level_rows,
            packed_rp,
            edge_meta,
            edge_meta_ring,
            ring_min_span,
            row_meta,
            row_meta4,
            level_offsets_dev,
            coop,
            groups,
            _marker: PhantomData,
        })
    }

    /// Returns the smallest power-of-two circular SMEM ring capacity in `[256, max_cap]` that
    /// safely covers every dependency in the initial fused run (`lvl_start == 0`), or `None`.
    #[inline]
    pub(crate) fn select_ring_cap(&self, max_cap: usize) -> Option<usize> {
        if self.edge_meta_ring.is_none() || self.ring_min_span > max_cap {
            return None;
        }
        let cap = self.ring_min_span.max(256).next_power_of_two();
        if cap <= max_cap { Some(cap) } else { None }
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
fn solve_sptrsv_packed_pos<F: Float>(
    packed_rp: &[u32],
    edge_meta: &[u32],
    row_meta: &[u32],
    values: &[F],
    b: &[F],
    x: &mut [F],
    pos: usize,
    #[comptime] is_unit: bool,
) {
    let row = row_meta[pos * 2] as usize;
    let p_start = packed_rp[pos] as usize;
    let p_end = packed_rp[pos + 1] as usize;

    let mut sum = b[row];
    let mut p = p_start;
    while p < p_end {
        let e = p * 2;
        let col = edge_meta[e] as usize;
        let vi = edge_meta[e + 1] as usize;
        sum -= values[vi] * x[col];
        p += 1;
    }

    if comptime!(is_unit) {
        x[row] = sum;
    } else {
        let diag_idx = row_meta[pos * 2 + 1];
        if diag_idx != 0xFFFF_FFFFu32 {
            x[row] = sum / values[diag_idx as usize];
        } else {
            x[row] = sum;
        }
    }
}

/// Single-CTA fused level-set SpTRSV using level-packed coalesced index metadata (`7` storage
/// buffers: WGSL/Vulkan/CUDA safe; uses `sync_cube()` on CUDA/HIP and `sync_storage()` elsewhere).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sptrsv_fused_packed_kernel<F: Float>(
    packed_rp: &[u32],
    edge_meta: &[u32],
    row_meta: &[u32],
    level_offsets: &[u32],
    values: &[F],
    b: &[F],
    x: &mut [F],
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_unit: bool,
    #[comptime] need_storage_sync: bool,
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
            solve_sptrsv_packed_pos(
                packed_rp,
                edge_meta,
                row_meta,
                values,
                b,
                x,
                start + k,
                is_unit,
            );
            k += stride;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        } else {
            sync_cube();
        }
        lvl += 1;
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn solve_sptrsv_ring_pos<F: Float>(
    edge_meta_ring: &[Vector<u32, Const<2>>],
    row_meta4: &[Vector<u32, Const<4>>],
    values: &[F],
    b: &[F],
    x: &mut [F],
    ring: &mut Shared<[F]>,
    pos: usize,
    #[comptime] is_unit: bool,
    #[comptime] mask: usize,
) {
    let rm = row_meta4[pos];
    let row = rm.extract(0usize) as usize;
    let diag_idx = rm.extract(1usize);
    let p_start = rm.extract(2usize) as usize;
    let p_end = rm.extract(3usize) as usize;

    // Pre-issue b[row] and values[diag_idx] before off-diagonal loads so all independent global
    // reads overlap across the wavefront critical path.
    let mut sum = b[row];
    let diag_val = if comptime!(is_unit) {
        F::new(1.0_f32)
    } else if diag_idx != 0xFFFF_FFFFu32 {
        values[diag_idx as usize]
    } else {
        F::new(1.0_f32)
    };

    let mut p = p_start;
    while p + 1usize < p_end {
        let em0 = edge_meta_ring[p];
        let em1 = edge_meta_ring[p + 1usize];
        let c0 = (em0.extract(0usize) as usize) & mask;
        let vi0 = em0.extract(1usize) as usize;
        let c1 = (em1.extract(0usize) as usize) & mask;
        let vi1 = em1.extract(1usize) as usize;
        let v0 = values[vi0];
        let v1 = values[vi1];
        let r0 = ring[c0];
        let r1 = ring[c1];
        sum -= v0 * r0;
        sum -= v1 * r1;
        p += 2usize;
    }
    if p < p_end {
        let em = edge_meta_ring[p];
        let c0 = (em.extract(0usize) as usize) & mask;
        let vi = em.extract(1usize) as usize;
        sum -= values[vi] * ring[c0];
    }

    let val = if comptime!(is_unit) {
        sum
    } else {
        sum / diag_val
    };
    ring[pos & mask] = val;
    x[row] = val;
}

/// Single-CTA fused level-set SpTRSV using a circular shared-memory ring buffer (`sync_cube()`
/// only — zero `sync_storage()` global fences and zero global `x` reads across wavefront levels).
///
/// Uses `6` storage buffers (WebGPU/Vulkan/CUDA/HIP/Metal safe) with a single 128-bit
/// `Vector<u32, Const<4>>` row descriptor load (`[row, diag_idx, p_start, p_end]`), 64-bit
/// `Vector<u32, Const<2>>` edge descriptors, optional SLM caching of `level_offsets`, pre-issued
/// diagonal loads, and 2× unrolled off-diagonal edge loads to minimize serialized memory latency
/// across sequential wavefronts. Safe whenever `lvl_start == 0` and
/// `level_offsets[l + 1] - min_dep_from[l] <= ring_cap` for all `l < lvl_end`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sptrsv_fused_ring_kernel<F: Float>(
    edge_meta_ring: &[Vector<u32, Const<2>>],
    row_meta4: &[Vector<u32, Const<4>>],
    level_offsets: &[u32],
    values: &[F],
    b: &[F],
    x: &mut [F],
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_unit: bool,
    #[comptime] ring_cap: usize,
    #[comptime] s_off_cap: usize,
    #[comptime] cache_offsets: bool,
    #[comptime] single_pass: bool,
) {
    let mut ring = Shared::<[F]>::new_slice(ring_cap);
    let mut s_off = Shared::<[u32]>::new_slice(s_off_cap);
    let mask = comptime!(ring_cap - 1usize);
    let tid0 = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let lvl_start = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;
    let n_levels = lvl_end - lvl_start;

    if comptime!(cache_offsets) {
        let mut i = tid0;
        while i <= n_levels {
            s_off[i] = level_offsets[lvl_start + i];
            i += stride;
        }
        sync_cube();
    }

    let mut start = if comptime!(cache_offsets) {
        s_off[0] as usize
    } else {
        level_offsets[lvl_start] as usize
    };
    let mut step = 0usize;
    while step < n_levels {
        let end = if comptime!(cache_offsets) {
            s_off[step + 1usize] as usize
        } else {
            level_offsets[lvl_start + step + 1usize] as usize
        };
        let count = end - start;

        if comptime!(single_pass) {
            if tid0 < count {
                solve_sptrsv_ring_pos(
                    edge_meta_ring,
                    row_meta4,
                    values,
                    b,
                    x,
                    &mut ring,
                    start + tid0,
                    is_unit,
                    mask,
                );
            }
        } else {
            let mut k = tid0;
            while k < count {
                solve_sptrsv_ring_pos(
                    edge_meta_ring,
                    row_meta4,
                    values,
                    b,
                    x,
                    &mut ring,
                    start + k,
                    is_unit,
                    mask,
                );
                k += stride;
            }
        }
        sync_cube();
        start = end;
        step += 1usize;
    }
}

/// Single-launch multi-CTA cooperative level-set SpTRSV for CUDA/HIP when `max_level_width > 1024`.
///
/// Launches `num_ctas <= min(sm_count, 16)` resident workgroups and reads/writes per-level values
/// through a 32-element (128B f32 / 256B f64) cache-line-padded `x_lvl` scratch buffer so every
/// level's writes live in strictly disjoint cache lines from all earlier levels — enabling plain
/// non-atomic loads/stores with zero float RMW atomics and zero stale L1 lines across levels.
/// Synchronizes levels via `sync_storage()` (`__threadfence(); __syncthreads();`) plus a
/// single-word sense-reversing atomic grid barrier. Strictly gated to CUDA/HIP.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sptrsv_coop_packed_kernel<F: Float>(
    packed_rp: &[u32],
    edge_meta_coop: &[u32],
    row_meta: &[u32],
    level_offsets: &[u32],
    pad_offsets: &[u32],
    values: &[F],
    b: &[F],
    x: &mut [F],
    x_lvl: &mut [F],
    barrier: &mut [Atomic<u32>],
    num_levels_u32: u32,
    #[comptime] is_unit: bool,
) {
    let tid0 = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let num_ctas = CUBE_COUNT_X;
    let num_levels = num_levels_u32 as usize;

    let mut local_sense = 0u32;
    if UNIT_POS_X == 0u32 {
        local_sense = barrier[0].load() >> 31u32;
    }

    let mut lvl = 0usize;
    while lvl < num_levels {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;
        let pad_start = pad_offsets[lvl] as usize;

        let mut k = tid0;
        while k < count {
            let pos = start + k;
            let row = row_meta[pos * 2] as usize;
            let p_start = packed_rp[pos] as usize;
            let p_end = packed_rp[pos + 1] as usize;

            let mut sum = b[row];
            let mut p = p_start;
            while p < p_end {
                let e = p * 2;
                let dep = edge_meta_coop[e] as usize;
                let vi = edge_meta_coop[e + 1] as usize;
                sum -= values[vi] * x_lvl[dep];
                p += 1;
            }

            let val = if comptime!(is_unit) {
                sum
            } else {
                let diag_idx = row_meta[pos * 2 + 1];
                if diag_idx != 0xFFFF_FFFFu32 {
                    sum / values[diag_idx as usize]
                } else {
                    sum
                }
            };
            x_lvl[pad_start + k] = val;
            x[row] = val;
            k += stride;
        }

        if lvl + 1 < num_levels {
            sync_storage();
            if UNIT_POS_X == 0u32 {
                let next_sense = 1u32 - local_sense;
                let prev = barrier[0].fetch_add(1u32);
                if (prev & 0x7FFF_FFFFu32) + 1u32 == num_ctas {
                    barrier[0].store(next_sense << 31u32);
                } else {
                    while (barrier[0].load() >> 31u32) != next_sense {}
                }
                local_sense = next_sense;
            }
            sync_cube();
        }
        lvl += 1;
    }
}

/// Multi-CTA wide-level SpTRSV using level-packed coalesced index metadata (`6` storage buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sptrsv_wide_packed_kernel<F: Float>(
    packed_rp: &[u32],
    edge_meta: &[u32],
    row_meta: &[u32],
    values: &[F],
    b: &[F],
    x: &mut [F],
    level_start_u32: u32,
    level_count_u32: u32,
    #[comptime] is_unit: bool,
) {
    let mut tid = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let level_start = level_start_u32 as usize;
    let count = level_count_u32 as usize;

    while tid < count {
        solve_sptrsv_packed_pos(
            packed_rp,
            edge_meta,
            row_meta,
            values,
            b,
            x,
            level_start + tid,
            is_unit,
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
/// single workgroup using `sync_cube()` (CUDA/HIP) or `sync_storage()` (Vulkan/WebGPU) barriers
/// (`WavefrontGroup::Fused`) to amortize kernel-launch overhead, while wide levels are dispatched
/// across the full GPU grid (`WavefrontGroup::Wide`). Level-packed metadata built during analysis
/// eliminates structural pointer chasing and inner-loop column branching.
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
pub fn csr_sptrsv<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
    analysis: &CsrTriangularAnalysis,
    diag: Diag,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_sptrsv")?;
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

    let is_unit = diag == Diag::Unit;
    let offsets_len = analysis.num_levels + 1;
    let edge_meta_len = (analysis.nnz_strict * 2).max(2);
    let row_meta_len = (n * 2).max(2);
    let is_cuda_hip = crate::context::is_cuda_or_hip(client);
    let need_storage_sync = !is_cuda_hip;

    // On CUDA/HIP, when wide wavefronts (`> 1024`) would otherwise require multiple host
    // launches, dispatch a single persistent multi-CTA cooperative level-set kernel with
    // cache-line-isolated `x_lvl` scratch (zero float atomics, zero per-call allocation).
    if is_cuda_hip && let Some(coop) = &analysis.coop {
        let sm_count = client
            .properties()
            .hardware
            .num_streaming_multiprocessors
            .unwrap_or(16)
            .max(1) as usize;
        let want_ctas = analysis
            .max_level_width
            .div_ceil(WORKGROUP_SIZE as usize)
            .max(1);
        let num_ctas = want_ctas.min(sm_count).min(16);
        if num_ctas >= 2 {
            unsafe {
                csr_sptrsv_coop_packed_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(num_ctas as u32, 1, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    BufferArg::from_raw_parts(analysis.packed_rp.clone(), n + 1),
                    BufferArg::from_raw_parts(coop.edge_meta_coop.clone(), edge_meta_len),
                    BufferArg::from_raw_parts(analysis.row_meta.clone(), row_meta_len),
                    BufferArg::from_raw_parts(analysis.level_offsets_dev.clone(), offsets_len),
                    BufferArg::from_raw_parts(coop.pad_offsets_dev.clone(), offsets_len),
                    a.values_arg(),
                    b.as_array_arg(),
                    x.as_array_arg(),
                    BufferArg::from_raw_parts(coop.scratch.clone(), coop.padded_n),
                    BufferArg::from_raw_parts(coop.barrier.clone(), 1),
                    analysis.num_levels as u32,
                    is_unit,
                );
            }
            return Ok(());
        }
    }

    let max_ring_cap = if core::mem::size_of::<F>() <= 4 {
        2048usize
    } else {
        1024usize
    };
    let ring_cap_opt = analysis.select_ring_cap(max_ring_cap);
    let edge_meta_vec2_len = analysis.nnz_strict.max(1);
    let row_meta_vec4_len = n.max(1);

    for &group in &analysis.groups {
        match group {
            WavefrontGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => {
                if lvl_start == 0
                    && let (Some(ring_cap), Some(ring_h)) = (ring_cap_opt, &analysis.edge_meta_ring)
                {
                    let cache_offsets = (lvl_end - lvl_start) <= 512;
                    let s_off_cap = if cache_offsets { 513usize } else { 1usize };
                    let single_pass = analysis.max_level_width <= threads as usize;
                    unsafe {
                        csr_sptrsv_fused_ring_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(threads),
                            BufferArg::from_raw_parts(ring_h.clone(), edge_meta_vec2_len),
                            BufferArg::from_raw_parts(
                                analysis.row_meta4.clone(),
                                row_meta_vec4_len,
                            ),
                            BufferArg::from_raw_parts(
                                analysis.level_offsets_dev.clone(),
                                offsets_len,
                            ),
                            a.values_arg(),
                            b.as_array_arg(),
                            x.as_array_arg(),
                            lvl_start as u32,
                            lvl_end as u32,
                            is_unit,
                            ring_cap,
                            s_off_cap,
                            cache_offsets,
                            single_pass,
                        );
                    }
                } else {
                    unsafe {
                        csr_sptrsv_fused_packed_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(threads),
                            BufferArg::from_raw_parts(analysis.packed_rp.clone(), n + 1),
                            BufferArg::from_raw_parts(analysis.edge_meta.clone(), edge_meta_len),
                            BufferArg::from_raw_parts(analysis.row_meta.clone(), row_meta_len),
                            BufferArg::from_raw_parts(
                                analysis.level_offsets_dev.clone(),
                                offsets_len,
                            ),
                            a.values_arg(),
                            b.as_array_arg(),
                            x.as_array_arg(),
                            lvl_start as u32,
                            lvl_end as u32,
                            is_unit,
                            need_storage_sync,
                        );
                    }
                }
            }
            WavefrontGroup::Wide { start, count } => {
                let (cc, cd) = launch_config_1d(count);
                unsafe {
                    csr_sptrsv_wide_packed_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        BufferArg::from_raw_parts(analysis.packed_rp.clone(), n + 1),
                        BufferArg::from_raw_parts(analysis.edge_meta.clone(), edge_meta_len),
                        BufferArg::from_raw_parts(analysis.row_meta.clone(), row_meta_len),
                        a.values_arg(),
                        b.as_array_arg(),
                        x.as_array_arg(),
                        start as u32,
                        count as u32,
                        is_unit,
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
fn gather_perm_vec_kernel<F: Float>(src: &[F], perm: &[u32], dst: &mut [F], n_u32: u32) {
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
pub(crate) fn gather_perm_vec<F: Float + CubeElement>(
    client: &Client,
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
        gather_perm_vec_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            BufferArg::from_raw_parts(src.clone(), src_len.max(1)),
            BufferArg::from_raw_parts(perm.clone(), dst_len),
            BufferArg::from_raw_parts(dst.clone(), dst_len),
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
    row_ptr: &[u32],
    col_pos: &[u32],
    values: &[F],
    inv_diag: &[F],
    level_offsets: &[u32],
    b_perm: &[F],
    x_perm: &mut [F],
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_unit: bool,
    #[comptime] ring_cap: usize,
) {
    let mut ring = Shared::<[F]>::new_slice(ring_cap);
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

/// Single-CTA fused level-packed SpTRSV backed by global `x_perm`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sptrsv_packed_fused_global_kernel<F: Float>(
    row_ptr: &[u32],
    col_pos: &[u32],
    values: &[F],
    inv_diag: &[F],
    level_offsets: &[u32],
    b_perm: &[F],
    x_perm: &mut [F],
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_unit: bool,
    #[comptime] need_storage_sync: bool,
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
        if comptime!(need_storage_sync) {
            sync_storage();
        } else {
            sync_cube();
        }
        lvl += 1;
    }
}

/// Multi-CTA wide level kernel for level-packed strictly-triangular CSR.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sptrsv_packed_wide_kernel<F: Float>(
    row_ptr: &[u32],
    col_pos: &[u32],
    values: &[F],
    inv_diag: &[F],
    b_perm: &[F],
    x_perm: &mut [F],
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
pub(crate) struct LevelPackedTriangular<F: Float> {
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
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement> LevelPackedTriangular<F> {
    pub(crate) fn from_csr_pattern(
        client: &Client,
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
        let min_wg = (client.properties().hardware.plane_size_max as usize)
            .max(64)
            .min(WORKGROUP_SIZE as usize)
            .min(max_wg);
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
                    let threads = run_max.next_power_of_two().clamp(min_wg, max_wg) as u32;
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
        client: &Client,
        src_vals: &Handle,
        src_nnz: usize,
        src_inv_diag: Option<&Handle>,
    ) {
        if self.nnz_strict > 0 {
            gather_perm_vec::<F>(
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
            gather_perm_vec::<F>(client, id_h, self.n, &self.perm_dev, &self.inv_diag, self.n);
        }
    }

    /// Solve `T_perm * x_perm = b_perm` where both vectors are already in this factor's level order.
    pub(crate) fn solve_permuted(&self, client: &Client, b_perm: &Handle, x_perm: &Handle) {
        if self.n == 0 {
            return;
        }
        let n = self.n;
        let nnz = self.nnz_strict.max(1);
        let offsets_len = self.num_levels + 1;
        let need_storage_sync = !crate::context::is_cuda_or_hip(client);
        for &group in &self.groups {
            match group {
                PackedWaveGroup::FusedRing {
                    lvl_start,
                    lvl_end,
                    threads,
                    ring_cap,
                } => unsafe {
                    sptrsv_packed_fused_ring_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        BufferArg::from_raw_parts(self.row_ptr.clone(), n + 1),
                        BufferArg::from_raw_parts(self.col_pos.clone(), nnz),
                        BufferArg::from_raw_parts(self.values.clone(), nnz),
                        BufferArg::from_raw_parts(self.inv_diag.clone(), n),
                        BufferArg::from_raw_parts(self.level_offsets_dev.clone(), offsets_len),
                        BufferArg::from_raw_parts(b_perm.clone(), n),
                        BufferArg::from_raw_parts(x_perm.clone(), n),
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
                    sptrsv_packed_fused_global_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        BufferArg::from_raw_parts(self.row_ptr.clone(), n + 1),
                        BufferArg::from_raw_parts(self.col_pos.clone(), nnz),
                        BufferArg::from_raw_parts(self.values.clone(), nnz),
                        BufferArg::from_raw_parts(self.inv_diag.clone(), n),
                        BufferArg::from_raw_parts(self.level_offsets_dev.clone(), offsets_len),
                        BufferArg::from_raw_parts(b_perm.clone(), n),
                        BufferArg::from_raw_parts(x_perm.clone(), n),
                        lvl_start as u32,
                        lvl_end as u32,
                        self.is_unit,
                        need_storage_sync,
                    );
                },
                PackedWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        sptrsv_packed_wide_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            BufferArg::from_raw_parts(self.row_ptr.clone(), n + 1),
                            BufferArg::from_raw_parts(self.col_pos.clone(), nnz),
                            BufferArg::from_raw_parts(self.values.clone(), nnz),
                            BufferArg::from_raw_parts(self.inv_diag.clone(), n),
                            BufferArg::from_raw_parts(b_perm.clone(), n),
                            BufferArg::from_raw_parts(x_perm.clone(), n),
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
