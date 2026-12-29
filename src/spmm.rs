//! Deterministic GPU CSR transpose ([`csr_transpose`], [`CsrTransposePlan`]), transposed `SpMV`
//! ([`csr_spmv_op`]), and CSR × Dense sparse matrix-matrix multiplication ([`csr_spmm`]).
//!
//! All kernels are strictly bit-for-bit deterministic, use zero floating-point atomic operations,
//! and run portably across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//!
//! # References
//! - Bell & Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
//!   Throughput-Oriented Processors*, SC09.
//! - Greathouse & Daga (2014), *Efficient Sparse Matrix-Vector Multiplication on GPUs Using the
//!   CSR Storage Format*, SC14.
//! - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
//!   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
//! - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::radix_sort::{exclusive_scan_u32, grid_2d_for_blocks};
use crate::spmv::csr_spmv;
use crate::types::{
    CsrMatrix, DeviceVec, MAX_GRID_BLOCKS, WORKGROUP_SIZE, launch_config_1d, plane_reduction_dim,
};

// ============================================================================
// GPU CSR Transpose (Deterministic Counting Sort + Per-Row Sort)
// ============================================================================

const TRANSPOSE_BLOCK: usize = 256;

#[cube(launch_unchecked)]
fn zero_u32_kernel(buf: &mut [u32], len_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    while i < len {
        buf[i] = 0u32;
        i += stride;
    }
}

/// Pass 1: count nonzeros per column of `A` (= row lengths of `A^T`) via `u32` atomic histogram.
#[cube(launch_unchecked)]
fn transpose_count_cols_kernel(col_ind: &[i32], col_counts: &mut [Atomic<u32>], nnz_u32: u32) {
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    while k < nnz {
        let col = col_ind[k] as usize;
        col_counts[col].fetch_add(1u32);
        k += stride;
    }
}

/// Convert scanned `u32` row offsets into `t_row_ptr: i32` and initialize atomic write cursors.
#[cube(launch_unchecked)]
fn transpose_init_offsets_kernel(
    scanned: &[u32],
    t_row_ptr: &mut [i32],
    write_pos: &mut [u32],
    len_u32: u32,
) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    while r < len {
        let off = scanned[r];
        t_row_ptr[r] = off as i32;
        write_pos[r] = off;
        r += stride;
    }
}

/// Pass 3: scatter `(orig_row, k)` into `A^T` row buckets using CTA-bounded SMEM row lookup
/// (~1 KB SMEM, eliminates global binary searches across `row_ptr`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn transpose_scatter_kernel(
    row_ptr: &[i32],
    col_ind: &[i32],
    write_pos: &mut [Atomic<u32>],
    t_col_ind: &mut [i32],
    perm: &mut [u32],
    nrows_u32: u32,
    nnz_u32: u32,
    num_blocks_u32: u32,
    grid_x_u32: u32,
) {
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    if bid >= num_blocks_u32 as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let nrows = nrows_u32 as usize;
    let nnz = nnz_u32 as usize;
    let k_start = bid * TRANSPOSE_BLOCK;
    let mut k_end = k_start + TRANSPOSE_BLOCK;
    if k_end > nnz {
        k_end = nnz;
    }

    let mut s_bounds = Shared::<[u32]>::new_slice(2usize);
    let mut s_rp = Shared::<[i32]>::new_slice(TRANSPOSE_BLOCK + 1);

    // Find bounding source rows [r_start, r_end] for this CTA's contiguous nonzero slice.
    if tid == 0 {
        let target = k_start as i32;
        let mut lo = 0usize;
        let mut hi = nrows;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if row_ptr[mid] <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        s_bounds[0] = lo as u32;
    }
    if tid == 1 {
        let target = (k_end - 1) as i32;
        let mut lo = 0usize;
        let mut hi = nrows;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if row_ptr[mid] <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        s_bounds[1] = lo as u32;
    }
    sync_cube();

    let r_start = s_bounds[0] as usize;
    let r_end = s_bounds[1] as usize;
    let span = r_end - r_start + 1;

    if span <= TRANSPOSE_BLOCK {
        if tid < span {
            s_rp[tid] = row_ptr[r_start + tid];
        }
        if tid == 0 {
            s_rp[span] = row_ptr[r_start + span];
        }
    }
    sync_cube();

    let k = k_start + tid;
    if k < nnz {
        let target = k as i32;
        let orig_row = if span <= TRANSPOSE_BLOCK {
            let mut lo = 0usize;
            let mut hi = span;
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                if s_rp[mid] <= target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            r_start + lo
        } else {
            let mut lo = r_start;
            let mut hi = r_end + 1;
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                if row_ptr[mid] <= target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };

        let col = col_ind[k] as usize;
        let pos = write_pos[col].fetch_add(1u32) as usize;
        t_col_ind[pos] = orig_row as i32;
        perm[pos] = k as u32;
    }
}

#[cube]
fn sift_down_row_pairs(
    t_col_ind: &mut [i32],
    perm: &mut [u32],
    start: usize,
    root_in: usize,
    heap_len: usize,
) {
    let mut root = root_in;
    let val_c = t_col_ind[start + root];
    let val_p = perm[start + root];
    let mut done = false;
    while !done {
        let left = root * 2 + 1;
        if left >= heap_len {
            done = true;
        } else {
            let mut child = left;
            let mut child_c = t_col_ind[start + child];
            let mut child_p = perm[start + child];
            let right = left + 1;
            if right < heap_len {
                let rc = t_col_ind[start + right];
                let rp = perm[start + right];
                if rc > child_c || (rc == child_c && rp > child_p) {
                    child = right;
                    child_c = rc;
                    child_p = rp;
                }
            }
            if child_c > val_c || (child_c == val_c && child_p > val_p) {
                t_col_ind[start + root] = child_c;
                perm[start + root] = child_p;
                root = child;
            } else {
                done = true;
            }
        }
    }
    t_col_ind[start + root] = val_c;
    perm[start + root] = val_p;
}

/// Deterministically sort `(t_col_ind, perm)` ascending within a single transposed row `[start, end)`.
/// Uses insertion sort for typical sparse rows (`len <= 32`) and iterative in-place heapsort
/// (`O(len log len)` worst-case) for dense rows.
#[cube]
fn sort_row_pairs(t_col_ind: &mut [i32], perm: &mut [u32], start: usize, end: usize) {
    let len = end - start;
    if len > 1 {
        if len <= 32 {
            let mut i = 1usize;
            while i < len {
                let key_c = t_col_ind[start + i];
                let key_p = perm[start + i];
                let mut j = i;
                let mut shifting = true;
                while j > 0 && shifting {
                    let prev_c = t_col_ind[start + j - 1];
                    let prev_p = perm[start + j - 1];
                    if prev_c > key_c || (prev_c == key_c && prev_p > key_p) {
                        t_col_ind[start + j] = prev_c;
                        perm[start + j] = prev_p;
                        j -= 1;
                    } else {
                        shifting = false;
                    }
                }
                t_col_ind[start + j] = key_c;
                perm[start + j] = key_p;
                i += 1;
            }
        } else {
            let mut k = len / 2;
            while k > 0 {
                k -= 1;
                sift_down_row_pairs(t_col_ind, perm, start, k, len);
            }
            let mut heap_end = len - 1;
            while heap_end > 0 {
                let top_c = t_col_ind[start];
                let top_p = perm[start];
                let end_c = t_col_ind[start + heap_end];
                let end_p = perm[start + heap_end];
                t_col_ind[start] = end_c;
                perm[start] = end_p;
                t_col_ind[start + heap_end] = top_c;
                perm[start + heap_end] = top_p;
                sift_down_row_pairs(t_col_ind, perm, start, 0, heap_end);
                heap_end -= 1;
            }
        }
    }
}

/// Pass 4: sort each transposed row by `(t_col_ind, perm)` for bit-reproducible CSR.
#[cube(launch_unchecked)]
fn transpose_sort_rows_kernel(
    t_row_ptr: &[i32],
    t_col_ind: &mut [i32],
    perm: &mut [u32],
    t_nrows_u32: u32,
) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let t_nrows = t_nrows_u32 as usize;
    while r < t_nrows {
        let start = t_row_ptr[r] as usize;
        let end = t_row_ptr[r + 1] as usize;
        sort_row_pairs(t_col_ind, perm, start, end);
        r += stride;
    }
}

/// Single-launch value permutation kernel: `dst[k] = src[perm[k]]`.
#[cube(launch_unchecked)]
fn gather_values_perm_kernel<F: Float>(src: &[F], perm: &[u32], dst: &mut [F], nnz_u32: u32) {
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    while k < nnz {
        let p = perm[k] as usize;
        dst[k] = src[p];
        k += stride;
    }
}

/// Internal helper: perform counting-sort scatter of `A` into unsorted transposed `(t_row_ptr, t_col_ind, perm)`.
fn transpose_scatter_structure<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
) -> (Handle, Handle, Handle) {
    let m = a.nrows();
    let n = a.ncols();
    let nnz = a.nnz();

    let col_counts = client.empty((n + 1) * size_of::<u32>());
    let (cc_n, cd_n) = launch_config_1d(n + 1);
    let (cc_z, cd_z) = launch_config_1d(nnz);
    unsafe {
        zero_u32_kernel::launch_unchecked(
            client,
            cc_n.clone(),
            cd_n,
            BufferArg::from_raw_parts(col_counts.clone(), n + 1),
            (n + 1) as u32,
        );
        transpose_count_cols_kernel::launch_unchecked(
            client,
            cc_z,
            cd_z,
            a.col_ind_arg(),
            BufferArg::from_raw_parts(col_counts.clone(), n + 1),
            nnz as u32,
        );
    }

    let scanned = client.empty((n + 1) * size_of::<u32>());
    exclusive_scan_u32(client, &col_counts, &scanned, n + 1);

    let t_row_ptr = client.empty((n + 1) * size_of::<i32>());
    let write_pos = client.empty((n + 1) * size_of::<u32>());
    unsafe {
        transpose_init_offsets_kernel::launch_unchecked(
            client,
            cc_n,
            cd_n,
            BufferArg::from_raw_parts(scanned, n + 1),
            BufferArg::from_raw_parts(t_row_ptr.clone(), n + 1),
            BufferArg::from_raw_parts(write_pos.clone(), n + 1),
            (n + 1) as u32,
        );
    }

    let t_col_ind = client.empty(nnz * size_of::<i32>());
    let perm = client.empty(nnz * size_of::<u32>());
    let num_blocks = nnz.div_ceil(TRANSPOSE_BLOCK);
    let (grid, gx) = grid_2d_for_blocks(num_blocks);
    unsafe {
        transpose_scatter_kernel::launch_unchecked(
            client,
            grid,
            CubeDim::new_1d(TRANSPOSE_BLOCK as u32),
            a.row_ptr_arg(),
            a.col_ind_arg(),
            BufferArg::from_raw_parts(write_pos, n + 1),
            BufferArg::from_raw_parts(t_col_ind.clone(), nnz),
            BufferArg::from_raw_parts(perm.clone(), nnz),
            m as u32,
            nnz as u32,
            num_blocks as u32,
            gx,
        );
    }

    (t_row_ptr, t_col_ind, perm)
}

/// Precomputed symbolic GPU CSR transpose plan (`A → Aᵀ`).
///
/// Captures the exact transposed CSR index arrays (`t_row_ptr`, `t_col_ind`) and value-gather
/// permutation `perm` so that repeated numeric transpositions of matrices sharing the same
/// sparsity pattern avoid re-running histogram, prefix-scan, scatter, and per-row sorting passes.
///
/// # Common Use Cases
/// - **Nonlinear least squares & optimization** (Gauss-Newton / Levenberg-Marquardt): updating
///   `Jᵀ` in place every iteration before forming `Jᵀ J` or computing `Jᵀ r`.
/// - **Algebraic multigrid (AMG)**: repeatedly forming Galerkin triple products `Pᵀ A P` when
///   operator coefficients evolve on a fixed mesh.
/// - **Transpose Krylov solvers** (`CGNR`, `LSQR`, `LSMR`): amortizing `Aᵀ` construction across
///   many matrix-vector products.
///
/// With a precomputed plan, [`CsrTransposePlan::update_values`] refreshes `Aᵀ` in a single
/// coalesced gather kernel (`dst[k] = src[perm[k]]`) with zero allocations and zero host
/// synchronization.
///
/// # References
/// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
/// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub struct CsrTransposePlan {
    src_nrows: usize,
    src_ncols: usize,
    nnz: usize,
    src_pattern_id: u64,
    t_row_ptr: Handle,
    t_col_ind: Handle,
    perm: Handle,
    _marker: PhantomData<()>,
}

impl CsrTransposePlan {
    /// Analyze the CSR sparsity pattern of `a` entirely on the GPU and build a reusable
    /// transpose plan (`A → Aᵀ`).
    ///
    /// # Algorithm
    /// Runs a 4-pass deterministic GPU counting-sort pipeline with zero host-side sorting:
    /// 1. **Column histogram**: counts entries per column of `A` (= row lengths of `Aᵀ`) using
    ///    `u32` integer atomics.
    /// 2. **Prefix scan**: computes `t_row_ptr` via an exclusive `u32` scan.
    /// 3. **CTA-bounded SMEM scatter**: locates source rows via a shared-memory `row_ptr` slice
    ///    and scatters `(orig_row, orig_idx)` pairs into `Aᵀ` row buckets.
    /// 4. **Per-row deterministic sort**: sorts `(t_col_ind, perm)` ascending within each row of
    ///    `Aᵀ` using insertion sort (`len ≤ 32`) or iterative in-place heapsort (`len > 32`),
    ///    guaranteeing sorted CSR columns and a bit-reproducible gather permutation.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Source 0-based `m × n` [`CsrMatrix`] whose sparsity pattern will be analyzed.
    ///
    /// # Returns
    /// A [`CsrTransposePlan`] bound to `a`'s dimensions and sparsity pattern identity.
    ///
    /// # Errors
    /// Currently infallible for valid [`CsrMatrix`] inputs; returns `Result` for API consistency.
    ///
    /// # References
    /// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
    ///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
    pub fn analyze<F: Float + CubeElement>(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        let m = a.nrows();
        let n = a.ncols();
        let nnz = a.nnz();

        if nnz == 0 {
            let zeros = vec![0i32; n + 1];
            let t_row_ptr = client.create_from_slice(i32::as_bytes(&zeros));
            let t_col_ind = client.empty(size_of::<i32>());
            let perm = client.empty(size_of::<u32>());
            return Ok(Self {
                src_nrows: m,
                src_ncols: n,
                nnz: 0,
                src_pattern_id: a.pattern_id(),
                t_row_ptr,
                t_col_ind,
                perm,
                _marker: PhantomData,
            });
        }

        let (t_row_ptr, t_col_ind, perm) = transpose_scatter_structure(client, a);
        let (cc_r, cd_r) = launch_config_1d(n);
        unsafe {
            transpose_sort_rows_kernel::launch_unchecked(
                client,
                cc_r,
                cd_r,
                BufferArg::from_raw_parts(t_row_ptr.clone(), n + 1),
                BufferArg::from_raw_parts(t_col_ind.clone(), nnz),
                BufferArg::from_raw_parts(perm.clone(), nnz),
                n as u32,
            );
        }

        Ok(Self {
            src_nrows: m,
            src_ncols: n,
            nnz,
            src_pattern_id: a.pattern_id(),
            t_row_ptr,
            t_col_ind,
            perm,
            _marker: PhantomData,
        })
    }

    /// Number of rows in the transposed matrix (`src_ncols`).
    #[inline]
    pub fn transposed_nrows(&self) -> usize {
        self.src_ncols
    }

    #[inline]
    pub(crate) fn row_ptr_handle(&self) -> &Handle {
        &self.t_row_ptr
    }

    #[inline]
    pub(crate) fn col_ind_handle(&self) -> &Handle {
        &self.t_col_ind
    }

    #[inline]
    pub(crate) fn row_ptr_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.t_row_ptr.clone(), self.src_ncols + 1) }
    }

    #[inline]
    pub(crate) fn col_ind_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.t_col_ind.clone(), self.nnz.max(1)) }
    }

    #[inline]
    pub(crate) fn perm_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.perm.clone(), self.nnz.max(1)) }
    }

    /// Number of columns in the transposed matrix (`src_nrows`).
    #[inline]
    pub fn transposed_ncols(&self) -> usize {
        self.src_nrows
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Allocate and return `Aᵀ`, sharing this plan's structural buffers (`t_row_ptr`, `t_col_ind`)
    /// and gathering numeric values from `a` in a single GPU launch.
    ///
    /// # Algorithm
    /// Launches a 1D gather kernel (`dst[k] = src[perm[k]]`) over all `nnz` entries using the
    /// precomputed deterministic permutation, avoiding any re-sorting or host synchronization.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Source [`CsrMatrix`] matching this plan's dimensions, nonzero count, and sparsity
    ///   pattern identity.
    ///
    /// # Returns
    /// A newly allocated `n × m` [`CsrMatrix`] representing `Aᵀ` with strictly sorted column
    /// indices per row.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s shape, nonzero count, or `pattern_id` does not
    ///   match the matrix originally analyzed by [`Self::analyze`].
    ///
    /// # References
    /// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
    ///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
    pub fn transpose<F: Float + CubeElement>(
        &self,
        client: &Client,
        a: &CsrMatrix<F>,
    ) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "transpose")?;
        if a.pattern_id() != self.src_pattern_id
            || a.nrows() != self.src_nrows
            || a.ncols() != self.src_ncols
            || a.nnz() != self.nnz
        {
            return Err(LibreSparseError::InvalidCsr(format!(
                "CsrTransposePlan::transpose: matrix shape ({}, {}, nnz={}) or sparsity pattern does not match plan ({}, {}, nnz={})",
                a.nrows(),
                a.ncols(),
                a.nnz(),
                self.src_nrows,
                self.src_ncols,
                self.nnz
            )));
        }
        let t_vals = client.empty(self.nnz.max(1) * size_of::<F>());
        if self.nnz > 0 {
            let (cc, cd) = launch_config_1d(self.nnz);
            unsafe {
                gather_values_perm_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.values_arg(),
                    BufferArg::from_raw_parts(self.perm.clone(), self.nnz),
                    BufferArg::from_raw_parts(t_vals.clone(), self.nnz),
                    self.nnz as u32,
                );
            }
        }
        Ok(CsrMatrix::from_raw_parts_unchecked(
            self.src_ncols,
            self.src_nrows,
            self.nnz,
            self.t_row_ptr.clone(),
            self.t_col_ind.clone(),
            t_vals,
        ))
    }

    /// Update an existing transposed matrix `a_t`'s values in place from `a` with zero GPU
    /// allocations and zero host synchronization.
    ///
    /// # Algorithm
    /// Executes the single-launch coalesced permutation gather kernel (`dst[k] = src[perm[k]]`)
    /// directly into `a_t`'s device values buffer, ideal for inner loops of nonlinear solvers or
    /// time-stepping discretizations with constant sparsity patterns.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Source [`CsrMatrix`] with updated numeric values and matching sparsity pattern.
    /// - `a_t`: Pre-allocated transposed [`CsrMatrix`] (typically produced by [`Self::transpose`])
    ///   whose values buffer is overwritten in place.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if either `a` or `a_t` does not match this plan's
    ///   dimensions, nonzero count, or source sparsity pattern identity.
    ///
    /// # References
    /// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
    ///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
    pub fn update_values<F: Float + CubeElement>(
        &self,
        client: &Client,
        a: &CsrMatrix<F>,
        a_t: &mut CsrMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        if a.pattern_id() != self.src_pattern_id
            || a.nrows() != self.src_nrows
            || a.ncols() != self.src_ncols
            || a.nnz() != self.nnz
        {
            return Err(LibreSparseError::InvalidCsr(
                "CsrTransposePlan::update_values: source matrix does not match plan".into(),
            ));
        }
        if a_t.nrows() != self.src_ncols || a_t.ncols() != self.src_nrows || a_t.nnz() != self.nnz {
            return Err(LibreSparseError::InvalidCsr(
                "CsrTransposePlan::update_values: destination transposed matrix does not match plan"
                    .into(),
            ));
        }
        if self.nnz > 0 {
            let (cc, cd) = launch_config_1d(self.nnz);
            unsafe {
                gather_values_perm_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.values_arg(),
                    BufferArg::from_raw_parts(self.perm.clone(), self.nnz),
                    a_t.values_arg(),
                    self.nnz as u32,
                );
            }
        }
        Ok(())
    }
}

/// Deterministically transpose a 0-based [`CsrMatrix`] (`A → Aᵀ`) entirely on the GPU.
///
/// Convenience one-shot wrapper that builds a [`CsrTransposePlan`] via
/// [`CsrTransposePlan::analyze`] and immediately applies [`CsrTransposePlan::transpose`]. When
/// transposing matrices with the same sparsity pattern repeatedly, construct a
/// [`CsrTransposePlan`] once and call [`CsrTransposePlan::update_values`] instead.
///
/// # Algorithm
/// Uses the 4-pass deterministic GPU counting-sort, exclusive prefix-scan, SMEM-bounded scatter,
/// and per-row sort pipeline followed by a single coalesced value gather, guaranteeing strictly
/// sorted column indices in every row of `Aᵀ`.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Source 0-based `m × n` [`CsrMatrix`].
///
/// # Returns
/// A newly allocated `n × m` [`CsrMatrix`] equal to `Aᵀ` with sorted CSR column indices.
///
/// # Errors
/// Propagates any error from [`CsrTransposePlan::analyze`] or [`CsrTransposePlan::transpose`].
///
/// # References
/// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
pub fn csr_transpose<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_transpose")?;
    let plan = CsrTransposePlan::analyze(client, a)?;
    plan.transpose(client, a)
}

/// Deterministic CSR sparse matrix-vector multiplication with optional transpose:
/// `y ← α op(A) x + β y`.
///
/// Supports both [`Transpose::NoTrans`] (`op(A) = A`) and [`Transpose::Trans`] (`op(A) = Aᵀ`)
/// with zero floating-point atomics and bit-reproducible output.
///
/// # Algorithm
/// - For [`Transpose::NoTrans`], dispatches directly to [`csr_spmv`].
/// - For [`Transpose::Trans`], lazily builds and caches the symbolic [`CsrTransposePlan`]
///   (`t_row_ptr`, `t_col_ind`, `perm`) on `a` once per matrix instance and executes a fused
///   zero-allocation permutation-gather `SpMV` kernel directly over `a`'s live values buffer
///   (zero floating-point atomics, bit-reproducible output, always reflecting in-place numeric
///   updates such as [`CsrMatrix::update_values`] or [`crate::csr_scale_cols`]).
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `trans`: Operation selector ([`Transpose::NoTrans`] for `A`, [`Transpose::Trans`] for `Aᵀ`).
/// - `alpha`: Scalar multiplier `α` applied to `op(A) x`.
/// - `a`: Device-resident 0-based `m × n` [`CsrMatrix`].
/// - `x`: Input device vector of length `n` (`NoTrans`) or `m` (`Trans`).
/// - `beta`: Scalar multiplier `β` applied to prior `y` values (overwrite semantics when `0`).
/// - `y`: Output device vector of length `m` (`NoTrans`) or `n` (`Trans`), updated in place.
///
/// # Returns
/// `Ok(())` on success, updating `y ← α op(A) x + β y` on device.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len()` does not match `op(A).ncols` or
///   `y.len()` does not match `op(A).nrows`.
///
/// # References
/// - Bell & Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC09.
/// - Greathouse & Daga (2014), *Efficient Sparse Matrix-Vector Multiplication on GPUs Using the
///   CSR Storage Format*, SC14.
/// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub fn csr_spmv_op<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    alpha: F,
    a: &CsrMatrix<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_spmv_op")?;
    match trans {
        Transpose::NoTrans => csr_spmv(client, alpha, a, x, beta, y),
        Transpose::Trans => {
            if a.nrows() != x.len() {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "csr_spmv_op(Trans) x length vs A.nrows",
                    expected: a.nrows(),
                    actual: x.len(),
                });
            }
            if a.ncols() != y.len() {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "csr_spmv_op(Trans) y length vs A.ncols",
                    expected: a.ncols(),
                    actual: y.len(),
                });
            }
            if a.ncols() == 0 {
                return Ok(());
            }
            let plan = a.cached_transpose_plan(client)?;
            crate::spmv::csr_spmv_perm(
                client,
                alpha,
                a.ncols(),
                a.nnz(),
                plan.row_ptr_arg(),
                plan.col_ind_arg(),
                plan.perm_arg(),
                a.values_arg(),
                x,
                beta,
                y,
            )
        }
    }
}

// ============================================================================
// CSR × Dense SpMM (`C <- alpha * op(A) * B + beta * C`, Column-Major B & C)
// ============================================================================

/// Row-coalesced 1-column-per-thread SpMM kernel (`n < 4` or fallback).
#[cube(launch_unchecked)]
fn csr_spmm_col1_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let row = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let col = CUBE_POS_Y as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    if row >= m || col >= n {
        terminate!();
    }
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;
    let b_col_off = col * ldb;

    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;
    let mut acc = F::new(0.0_f32);
    let mut p = start;
    while p < end {
        let k = col_ind[p] as usize;
        acc += values[p] * b[b_col_off + k];
        p += 1;
    }

    let c_idx = row + col * ldc;
    if comptime!(beta_is_zero) {
        c[c_idx] = alpha * acc;
    } else {
        c[c_idx] = alpha * acc + beta * c[c_idx];
    }
}

/// Row-coalesced 4-column register-tiled SpMM kernel:
/// each thread processes 1 row across 4 consecutive columns of `B`/`C`, reusing every `(col, val)`
/// load of `A` 4× and achieving 100% coalesced stores into column-major `C`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_spmm_col4_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let row = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let col0 = (CUBE_POS_Y as usize) * 4;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    if row >= m || col0 >= n {
        terminate!();
    }
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;

    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;

    if col0 + 3 < n {
        let bo0 = col0 * ldb;
        let bo1 = bo0 + ldb;
        let bo2 = bo1 + ldb;
        let bo3 = bo2 + ldb;
        let mut a0 = F::new(0.0_f32);
        let mut a1 = F::new(0.0_f32);
        let mut a2 = F::new(0.0_f32);
        let mut a3 = F::new(0.0_f32);
        let mut p = start;
        while p < end {
            let k = col_ind[p] as usize;
            let v = values[p];
            a0 += v * b[bo0 + k];
            a1 += v * b[bo1 + k];
            a2 += v * b[bo2 + k];
            a3 += v * b[bo3 + k];
            p += 1;
        }
        let co0 = row + col0 * ldc;
        let co1 = co0 + ldc;
        let co2 = co1 + ldc;
        let co3 = co2 + ldc;
        if comptime!(beta_is_zero) {
            c[co0] = alpha * a0;
            c[co1] = alpha * a1;
            c[co2] = alpha * a2;
            c[co3] = alpha * a3;
        } else {
            c[co0] = alpha * a0 + beta * c[co0];
            c[co1] = alpha * a1 + beta * c[co1];
            c[co2] = alpha * a2 + beta * c[co2];
            c[co3] = alpha * a3 + beta * c[co3];
        }
    } else {
        let mut j = col0;
        while j < n {
            let bo = j * ldb;
            let mut acc = F::new(0.0_f32);
            let mut p = start;
            while p < end {
                let k = col_ind[p] as usize;
                acc += values[p] * b[bo + k];
                p += 1;
            }
            let co = row + j * ldc;
            if comptime!(beta_is_zero) {
                c[co] = alpha * acc;
            } else {
                c[co] = alpha * acc + beta * c[co];
            }
            j += 1;
        }
    }
}

/// Row-coalesced 8-column register-tiled SpMM kernel:
/// reuses every `(col, val)` load of `A` 8× with 100% coalesced column-major writes to `C`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_spmm_col8_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let row = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let col0 = (CUBE_POS_Y as usize) * 8;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    if row >= m || col0 >= n {
        terminate!();
    }
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;

    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;

    if col0 + 7 < n {
        let bo0 = col0 * ldb;
        let bo1 = bo0 + ldb;
        let bo2 = bo1 + ldb;
        let bo3 = bo2 + ldb;
        let bo4 = bo3 + ldb;
        let bo5 = bo4 + ldb;
        let bo6 = bo5 + ldb;
        let bo7 = bo6 + ldb;
        let mut a0 = F::new(0.0_f32);
        let mut a1 = F::new(0.0_f32);
        let mut a2 = F::new(0.0_f32);
        let mut a3 = F::new(0.0_f32);
        let mut a4 = F::new(0.0_f32);
        let mut a5 = F::new(0.0_f32);
        let mut a6 = F::new(0.0_f32);
        let mut a7 = F::new(0.0_f32);
        let mut p = start;
        while p < end {
            let k = col_ind[p] as usize;
            let v = values[p];
            a0 += v * b[bo0 + k];
            a1 += v * b[bo1 + k];
            a2 += v * b[bo2 + k];
            a3 += v * b[bo3 + k];
            a4 += v * b[bo4 + k];
            a5 += v * b[bo5 + k];
            a6 += v * b[bo6 + k];
            a7 += v * b[bo7 + k];
            p += 1;
        }
        let co0 = row + col0 * ldc;
        let co1 = co0 + ldc;
        let co2 = co1 + ldc;
        let co3 = co2 + ldc;
        let co4 = co3 + ldc;
        let co5 = co4 + ldc;
        let co6 = co5 + ldc;
        let co7 = co6 + ldc;
        if comptime!(beta_is_zero) {
            c[co0] = alpha * a0;
            c[co1] = alpha * a1;
            c[co2] = alpha * a2;
            c[co3] = alpha * a3;
            c[co4] = alpha * a4;
            c[co5] = alpha * a5;
            c[co6] = alpha * a6;
            c[co7] = alpha * a7;
        } else {
            c[co0] = alpha * a0 + beta * c[co0];
            c[co1] = alpha * a1 + beta * c[co1];
            c[co2] = alpha * a2 + beta * c[co2];
            c[co3] = alpha * a3 + beta * c[co3];
            c[co4] = alpha * a4 + beta * c[co4];
            c[co5] = alpha * a5 + beta * c[co5];
            c[co6] = alpha * a6 + beta * c[co6];
            c[co7] = alpha * a7 + beta * c[co7];
        }
    } else {
        let mut j = col0;
        while j < n {
            let bo = j * ldb;
            let mut acc = F::new(0.0_f32);
            let mut p = start;
            while p < end {
                let k = col_ind[p] as usize;
                acc += values[p] * b[bo + k];
                p += 1;
            }
            let co = row + j * ldc;
            if comptime!(beta_is_zero) {
                c[co] = alpha * acc;
            } else {
                c[co] = alpha * acc + beta * c[co];
            }
            j += 1;
        }
    }
}

/// Sub-warp CSR-Vector SpMM for high-degree rows (`avg_nnz >= 24`) on 32-lane plane backends:
/// `lanes` consecutive threads cooperatively stream row `r` across `4` columns of `B`/`C` and
/// reduce deterministically via `plane_shuffle_xor`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_spmm_subwarp_col4_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    #[comptime] lanes: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let lanes_usize = lanes as usize;
    let rows_per_block = (CUBE_DIM_X / lanes) as usize;
    let sub_lane = (UNIT_POS_X % lanes) as usize;
    let local_row = (UNIT_POS_X / lanes) as usize;

    let row = (CUBE_POS_X as usize) * rows_per_block + local_row;
    let col0 = (CUBE_POS_Y as usize) * 4;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;

    if col0 >= n {
        terminate!();
    }

    let valid_row = row < m;
    let mut start = 0usize;
    let mut end = 0usize;
    if valid_row {
        start = row_ptr[row] as usize;
        end = row_ptr[row + 1] as usize;
    }

    if col0 + 3 < n {
        let bo0 = col0 * ldb;
        let bo1 = bo0 + ldb;
        let bo2 = bo1 + ldb;
        let bo3 = bo2 + ldb;
        let mut a0 = F::new(0.0_f32);
        let mut a1 = F::new(0.0_f32);
        let mut a2 = F::new(0.0_f32);
        let mut a3 = F::new(0.0_f32);
        if valid_row {
            let mut p = start + sub_lane;
            while p < end {
                let k = col_ind[p] as usize;
                let v = values[p];
                a0 += v * b[bo0 + k];
                a1 += v * b[bo1 + k];
                a2 += v * b[bo2 + k];
                a3 += v * b[bo3 + k];
                p += lanes_usize;
            }
        }
        if comptime!(lanes >= 32) {
            a0 += plane_shuffle_xor(a0, 16u32);
            a1 += plane_shuffle_xor(a1, 16u32);
            a2 += plane_shuffle_xor(a2, 16u32);
            a3 += plane_shuffle_xor(a3, 16u32);
        }
        if comptime!(lanes >= 16) {
            a0 += plane_shuffle_xor(a0, 8u32);
            a1 += plane_shuffle_xor(a1, 8u32);
            a2 += plane_shuffle_xor(a2, 8u32);
            a3 += plane_shuffle_xor(a3, 8u32);
        }
        if comptime!(lanes >= 8) {
            a0 += plane_shuffle_xor(a0, 4u32);
            a1 += plane_shuffle_xor(a1, 4u32);
            a2 += plane_shuffle_xor(a2, 4u32);
            a3 += plane_shuffle_xor(a3, 4u32);
        }
        a0 += plane_shuffle_xor(a0, 2u32);
        a1 += plane_shuffle_xor(a1, 2u32);
        a2 += plane_shuffle_xor(a2, 2u32);
        a3 += plane_shuffle_xor(a3, 2u32);
        a0 += plane_shuffle_xor(a0, 1u32);
        a1 += plane_shuffle_xor(a1, 1u32);
        a2 += plane_shuffle_xor(a2, 1u32);
        a3 += plane_shuffle_xor(a3, 1u32);

        if valid_row && sub_lane == 0 {
            let co0 = row + col0 * ldc;
            let co1 = co0 + ldc;
            let co2 = co1 + ldc;
            let co3 = co2 + ldc;
            if comptime!(beta_is_zero) {
                c[co0] = alpha * a0;
                c[co1] = alpha * a1;
                c[co2] = alpha * a2;
                c[co3] = alpha * a3;
            } else {
                c[co0] = alpha * a0 + beta * c[co0];
                c[co1] = alpha * a1 + beta * c[co1];
                c[co2] = alpha * a2 + beta * c[co2];
                c[co3] = alpha * a3 + beta * c[co3];
            }
        }
    } else {
        let mut j = col0;
        while j < n {
            let bo = j * ldb;
            let mut acc = F::new(0.0_f32);
            if valid_row {
                let mut p = start + sub_lane;
                while p < end {
                    let k = col_ind[p] as usize;
                    acc += values[p] * b[bo + k];
                    p += lanes_usize;
                }
            }
            if comptime!(lanes >= 32) {
                acc += plane_shuffle_xor(acc, 16u32);
            }
            if comptime!(lanes >= 16) {
                acc += plane_shuffle_xor(acc, 8u32);
            }
            if comptime!(lanes >= 8) {
                acc += plane_shuffle_xor(acc, 4u32);
            }
            acc += plane_shuffle_xor(acc, 2u32);
            acc += plane_shuffle_xor(acc, 1u32);
            if valid_row && sub_lane == 0 {
                let co = row + j * ldc;
                if comptime!(beta_is_zero) {
                    c[co] = alpha * acc;
                } else {
                    c[co] = alpha * acc + beta * c[co];
                }
            }
            j += 1;
        }
    }
}

/// Deterministic GPU CSR × Dense sparse matrix-matrix multiplication (`SpMM`):
/// `C ← α op(A) B + β C`.
///
/// Multiplies a 0-based [`CsrMatrix`] (optionally transposed) by a column-major [`DenseMatrix`]
/// `B`, accumulating into column-major `C` with zero floating-point atomics and bit-reproducible
/// results across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
///
/// # Algorithm
/// When `trans_a == Transpose::Trans`, `Aᵀ` is formed deterministically on the GPU via
/// [`csr_transpose`] first. The SpMM dispatcher then selects the fastest zero-atomic tiled kernel
/// based on the mean row degree (`avg_nnz = nnz / m`), right-hand-side width `n = B.ncols()`,
/// grid bounds, and hardware 32-lane subgroup support:
/// - **Sub-warp CSR-Vector 4-column register-tiled kernel** (`avg_nnz ≥ 24`, `n ≥ 4`, 32-lane
///   plane backends): assigns `lanes ∈ {8, 16, 32}` threads per row to stream `A` cooperatively
///   across 4 consecutive columns of `B`/`C` and reduces via fixed-order `plane_shuffle_xor`.
/// - **8-column / 4-column register-tiled row-coalesced kernels** (`n ≥ 8` or `n ≥ 4`): each
///   thread accumulates 8 or 4 consecutive columns of one row of `C` in registers, reusing every
///   `(col_ind, value)` load of `A` 8× or 4× while issuing 100%-coalesced column-major stores.
/// - **1-column-per-thread fallback** (`n < 4` or grids exceeding `MAX_GRID_BLOCKS`).
///
/// Strictly enforces BLAS `β == 0` overwrite semantics (never reads uninitialized or `NaN` prior
/// entries of `C`).
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `trans_a`: Transpose selector for `A` ([`Transpose::NoTrans`] or [`Transpose::Trans`]).
/// - `alpha`: Scalar multiplier `α` applied to `op(A) B`.
/// - `a`: Device-resident 0-based [`CsrMatrix`] such that `op(A)` has shape `m × k`.
/// - `b`: Column-major dense matrix of shape `k × n` ([`DenseMatrix`]).
/// - `beta`: Scalar multiplier `β` applied to prior `C` entries (overwrite semantics when `0`).
/// - `c`: Column-major dense output matrix of shape `m × n`, updated in place.
///
/// # Returns
/// `Ok(())` on success, leaving `C ← α op(A) B + β C` on device. Returns immediately if `m == 0`
/// or `n == 0`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != op(A).ncols`,
///   `c.nrows() != op(A).nrows`, or `c.ncols() != b.ncols()`.
///
/// # References
/// - Bell & Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC09.
/// - Greathouse & Daga (2014), *Efficient Sparse Matrix-Vector Multiplication on GPUs Using the
///   CSR Storage Format*, SC14.
/// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub fn csr_spmm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans_a: Transpose,
    alpha: F,
    a: &CsrMatrix<F>,
    b: &DenseMatrix<F>,
    beta: F,
    c: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_spmm")?;
    let (m, k) = match trans_a {
        Transpose::NoTrans => (a.nrows(), a.ncols()),
        Transpose::Trans => (a.ncols(), a.nrows()),
    };
    let n = b.ncols();

    if b.nrows() != k {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spmm B.nrows vs op(A).ncols",
            expected: k,
            actual: b.nrows(),
        });
    }
    if c.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spmm C.nrows vs op(A).nrows",
            expected: m,
            actual: c.nrows(),
        });
    }
    if c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spmm C.ncols vs B.ncols",
            expected: n,
            actual: c.ncols(),
        });
    }
    if m == 0 || n == 0 {
        return Ok(());
    }

    let a_owned;
    let a_eff = match trans_a {
        Transpose::NoTrans => a,
        Transpose::Trans => {
            a_owned = csr_transpose(client, a)?;
            &a_owned
        }
    };

    let beta_is_zero = beta == <F as num_traits::Zero>::zero();
    let avg_nnz = a_eff.nnz() / m.max(1);
    let has_plane32 = plane_reduction_dim(client) == Some(32);

    // High-degree rows: use sub-warp cooperative streaming on 32-lane plane backends.
    if has_plane32 && avg_nnz >= 24 && n >= 4 {
        let lanes: u32 = if avg_nnz >= 64 {
            32
        } else if avg_nnz >= 32 {
            16
        } else {
            8
        };
        let rows_per_block = (WORKGROUP_SIZE / lanes) as usize;
        let gx = m.div_ceil(rows_per_block) as u32;
        let gy = n.div_ceil(4) as u32;
        if gx <= MAX_GRID_BLOCKS && gy <= MAX_GRID_BLOCKS {
            unsafe {
                csr_spmm_subwarp_col4_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(gx, gy, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    a_eff.row_ptr_arg(),
                    a_eff.col_ind_arg(),
                    a_eff.values_arg(),
                    b.as_array_arg(),
                    c.as_array_arg(),
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
                    m as u32,
                    n as u32,
                    b.ld() as u32,
                    c.ld() as u32,
                    lanes,
                    beta_is_zero,
                );
            }
            return Ok(());
        }
    }

    let gx = m.div_ceil(WORKGROUP_SIZE as usize) as u32;
    if n >= 8 && gx <= MAX_GRID_BLOCKS && n.div_ceil(8) as u32 <= MAX_GRID_BLOCKS {
        let gy = n.div_ceil(8) as u32;
        unsafe {
            csr_spmm_col8_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a_eff.row_ptr_arg(),
                a_eff.col_ind_arg(),
                a_eff.values_arg(),
                b.as_array_arg(),
                c.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                m as u32,
                n as u32,
                b.ld() as u32,
                c.ld() as u32,
                beta_is_zero,
            );
        }
    } else if n >= 4 && gx <= MAX_GRID_BLOCKS && n.div_ceil(4) as u32 <= MAX_GRID_BLOCKS {
        let gy = n.div_ceil(4) as u32;
        unsafe {
            csr_spmm_col4_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a_eff.row_ptr_arg(),
                a_eff.col_ind_arg(),
                a_eff.values_arg(),
                b.as_array_arg(),
                c.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                m as u32,
                n as u32,
                b.ld() as u32,
                c.ld() as u32,
                beta_is_zero,
            );
        }
    } else {
        let gy = n as u32;
        unsafe {
            csr_spmm_col1_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a_eff.row_ptr_arg(),
                a_eff.col_ind_arg(),
                a_eff.values_arg(),
                b.as_array_arg(),
                c.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                m as u32,
                n as u32,
                b.ld() as u32,
                c.ld() as u32,
                beta_is_zero,
            );
        }
    }

    Ok(())
}
