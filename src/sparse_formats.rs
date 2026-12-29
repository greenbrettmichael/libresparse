//! Specialized GPU-native sparse matrix formats: `SELL-C-σ` ([`SellCsMatrix`]) and
//! `Blocked-ELL` ([`BlockedEllMatrix`], `CUSPARSE_FORMAT_BLOCKED_ELL` parity).
//!
//! While CSR is the universal interchange format, its variable row lengths cause warp
//! divergence and uncoalesced column/value loads on irregular matrices, and its scalar layout
//! leaves BLAS-3 register and shared-memory reuse unexploited on block-structured matrices.
//! This module provides two complementary GPU-friendly formats:
//!
//! - **`SELL-C-σ` ([`SellCsMatrix`])**: Sliced ELLPACK with local descending row-length
//!   sorting inside windows of height `σ`. Ideal for memory-bandwidth-bound `SpMV` and `SpMM`
//!   on unstructured FEM meshes, power-law graphs, and general irregular sparsity patterns
//!   where standard ELLPACK would incur excessive padding overhead.
//! - **`Blocked-ELL` ([`BlockedEllMatrix`])**: Fixed-size `b × b` dense blocks stored in
//!   NVIDIA `cuSPARSE`-compatible row-major padded ELL layout. Ideal for block-pruned deep
//!   learning weights, vector-valued PDEs, and multi-DOF finite-element operators where
//!   shared-memory caching (`SpMV`) and `16 × 32` SMEM-tiled BLAS-3 kernels (`SpMM`) yield
//!   dramatically higher arithmetic intensity than scalar CSR.
//!
//! Both formats stay strictly within portable WebGPU limits (`≤ 8` storage buffers per kernel,
//! `< 16 KB` shared memory, workgroup-uniform `sync_cube()` barriers) so the same kernels run
//! across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL (`wgpu`).
//!
//! # References
//! - M. Kreutzer, G. Hager, G. Wellein, H. Fehske, and A. R. Bishop (2014), *A Unified Sparse
//!   Matrix Data Format for Efficient General Sparse Matrix-Vector Multiplication on Modern
//!   Processors with Wide SIMD Units*, SIAM J. Sci. Comput. 36(5), C401–C423.
//! - N. Bell and M. Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
//!   Throughput-Oriented Processors*, SC '09.

use std::collections::BTreeSet;

use cubecl::prelude::*;

use crate::bsr::BsrMatrix;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::traits::LinearOperator;
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d};

const MAX_GRID_X: usize = 32_768;

#[inline]
fn grid_2d_for_blocks(num_blocks: usize) -> CubeCount {
    let gx = num_blocks.clamp(1, MAX_GRID_X);
    let gy = num_blocks.div_ceil(gx).max(1);
    CubeCount::Static(gx as u32, gy as u32, 1)
}

#[inline]
fn grid_2d_for_threads(total_threads: usize, block_size: u32) -> (CubeCount, CubeDim) {
    let blocks = total_threads.div_ceil(block_size as usize).max(1);
    (grid_2d_for_blocks(blocks), CubeDim::new_1d(block_size))
}

// ============================================================================
// 1. SELL-C-σ (Sliced ELLPACK with Local Row-Length Sorting)
// ============================================================================

/// Configuration parameters controlling the slice geometry and local row-length sorting
/// window of a [`SellCsMatrix`] (`SELL-C-σ`).
///
/// Tuning `(slice_size, sigma)` balances memory coalescing against zero-padding overhead and
/// cache locality of the input vector `x`:
/// - `slice_size` (`C`) should match the hardware SIMD/warp width (default `32`).
/// - Larger `sigma` (`σ`) reduces padding on skewed degree distributions (e.g., power-law
///   graphs) at the cost of permuting rows further apart, which can slightly reduce `x`-vector
///   cache locality on spatially ordered meshes.
///
/// # References
/// - M. Kreutzer et al. (2014), *A Unified Sparse Matrix Data Format for Efficient General
///   Sparse Matrix-Vector Multiplication on Modern Processors with Wide SIMD Units*, SIAM J.
///   Sci. Comput. 36(5), C401–C423.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SellCsConfig {
    /// Slice height `C` — number of consecutive rows grouped into each column-major ELLPACK
    /// slice (default `32`, matching GPU warp width; must be `>= 1`).
    pub slice_size: usize,
    /// Local row-length sorting window height `σ` (default `256`).
    ///
    /// Rows inside each contiguous window of `σ` rows are sorted by descending nonzero count
    /// before slicing into groups of `C`. Setting `sigma = 1` disables row permutation
    /// (pure `SELL-C`), whereas `sigma = usize::MAX` sorts the entire matrix globally.
    pub sigma: usize,
}

impl Default for SellCsConfig {
    fn default() -> Self {
        Self {
            slice_size: 32,
            sigma: 256,
        }
    }
}

/// GPU-native `SELL-C-σ` (Sliced ELLPACK) sparse matrix (`CUSPARSE_FORMAT_SLICED_ELLPACK`
/// parity).
///
/// Commonly used to accelerate repeated memory-bandwidth-bound `SpMV` and `SpMM` operations
/// (for example inside Krylov solvers via its [`LinearOperator`] implementation) on
/// unstructured FEM/FVM meshes, power-law graphs, and irregular sparse matrices where
/// CSR suffers from warp divergence and plain ELLPACK wastes memory on long outlier rows.
///
/// Rows are optionally sorted by descending nonzero count within windows of height `σ`,
/// partitioned into slices of height `C`, and stored column-major within each slice `s` at
/// offset `slice_offsets[s] + j * C + lane`. Padding slots carry sentinel column index `-1`
/// and value `0.0`. Because all `C` lanes in a slice iterate over the same `slice_width`
/// slots with stride-1 loads, warps achieve 100%-coalesced reads of `col_ind` and `values`
/// with zero loop-trip divergence.
///
/// # References
/// - M. Kreutzer, G. Hager, G. Wellein, H. Fehske, and A. R. Bishop (2014), *A Unified Sparse
///   Matrix Data Format for Efficient General Sparse Matrix-Vector Multiplication on Modern
///   Processors with Wide SIMD Units*, SIAM J. Sci. Comput. 36(5), C401–C423.
pub struct SellCsMatrix<F: Float> {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    slice_size: usize,
    sigma: usize,
    num_slices: usize,
    sell_values_size: usize,
    has_perm: bool,
    slice_offsets: DeviceVec<i32>,
    col_ind: DeviceVec<i32>,
    values: DeviceVec<F>,
    row_perm: DeviceVec<i32>,
    row_perm_host: Vec<usize>,
}

impl<F: Float + CubeElement> SellCsMatrix<F> {
    /// Returns the number of logical rows `m` of the matrix.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of logical columns `n` of the matrix.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the number of stored structural nonzeros (excluding zero-padding slots).
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Returns the slice height `C`.
    pub fn slice_size(&self) -> usize {
        self.slice_size
    }

    /// Returns the effective sorting window height `σ` (`>= 1`).
    pub fn sigma(&self) -> usize {
        self.sigma
    }

    /// Returns the number of slices `ceil(nrows / C)`.
    pub fn num_slices(&self) -> usize {
        self.num_slices
    }

    /// Returns the total number of allocated value/column slots across all slices (including
    /// padding slots).
    pub fn padded_len(&self) -> usize {
        self.sell_values_size
    }

    /// Returns the storage fill ratio `padded_len / nnz` (`1.0` indicates zero padding
    /// overhead; also returns `1.0` when `nnz == 0`).
    pub fn fill_ratio(&self) -> f64 {
        if self.nnz == 0 {
            1.0
        } else {
            self.sell_values_size as f64 / self.nnz as f64
        }
    }

    /// Returns the host-side row permutation mapping `row_perm[sorted_row] = original_row`
    /// (length `nrows`).
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm_host
    }

    /// Converts a device [`CsrMatrix`] into a [`SellCsMatrix`] using the default
    /// [`SellCsConfig`] (`C = 32`, `σ = 256`).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Source device CSR matrix.
    ///
    /// # Returns
    /// A newly allocated device [`SellCsMatrix`] representing `a`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading the CSR pattern to the host fails.
    /// - [`LibreSparseError::InvalidConfig`] if the padded `SELL-C-σ` buffer size overflows
    ///   `usize`.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        csr_to_sellcs_with_config(client, a, SellCsConfig::default())
    }

    /// Converts a device [`CsrMatrix`] into a [`SellCsMatrix`] with an explicit
    /// [`SellCsConfig`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Source device CSR matrix.
    /// - `config`: Slice height `C` and sorting window `σ` settings.
    ///
    /// # Returns
    /// A newly allocated device [`SellCsMatrix`] representing `a`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config.slice_size == 0` or if the padded
    ///   buffer length overflows `usize`.
    /// - [`LibreSparseError::DeviceError`] if reading the CSR pattern to the host fails.
    pub fn from_csr_with_config(
        client: &Client,
        a: &CsrMatrix<F>,
        config: SellCsConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr_with_config")?;
        csr_to_sellcs_with_config(client, a, config)
    }

    /// Converts this [`SellCsMatrix`] back into a device [`CsrMatrix`] containing the exact
    /// non-padded structural entries in sorted column order per row.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    ///
    /// # Returns
    /// A device [`CsrMatrix`] with the same logical dimensions and structural nonzeros.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if downloading the `SELL-C-σ` buffers to the host
    ///   fails.
    /// - [`LibreSparseError::InvalidCsr`] if reconstructing the resulting CSR matrix fails
    ///   validation.
    pub fn to_csr(&self, client: &Client) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_csr")?;
        sellcs_to_csr(client, self)
    }
}

/// GPU fill kernel: packs CSR `(row_ptr, col_ind, values)` into column-major `SELL-C-σ` slices.
/// Storage buffers: 7 (`csr_rp`, `csr_ci`, `csr_vals`, `slice_offsets`, `row_perm`, `sell_ci`, `sell_vals`).
#[cube(launch_unchecked)]
fn csr_to_sellcs_kernel<F: Float + CubeElement>(
    csr_rp: &[i32],
    csr_ci: &[i32],
    csr_vals: &[F],
    slice_offsets: &[i32],
    row_perm: &[i32],
    sell_ci: &mut [i32],
    sell_vals: &mut [F],
    nrows: u32,
    slice_size: u32,
    num_slices: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c = slice_size as usize;
    let total_lanes = (num_slices as usize) * c;
    if tid >= total_lanes {
        terminate!();
    }
    let s = tid / c;
    let lane = tid % c;
    let base = slice_offsets[s] as usize;
    let next_base = slice_offsets[s + 1] as usize;
    let width = (next_base - base) / c;
    if width == 0 {
        terminate!();
    }

    let n = nrows as usize;
    if tid < n {
        let orig_r = row_perm[tid] as usize;
        let rs = csr_rp[orig_r] as usize;
        let re = csr_rp[orig_r + 1] as usize;
        let rlen = re - rs;
        let mut j = 0usize;
        while j < rlen {
            let dst = base + j * c + lane;
            sell_ci[dst] = csr_ci[rs + j];
            sell_vals[dst] = csr_vals[rs + j];
            j += 1;
        }
        while j < width {
            let dst = base + j * c + lane;
            sell_ci[dst] = -1i32;
            sell_vals[dst] = F::new(0.0_f32);
            j += 1;
        }
    } else {
        let mut j = 0usize;
        while j < width {
            let dst = base + j * c + lane;
            sell_ci[dst] = -1i32;
            sell_vals[dst] = F::new(0.0_f32);
            j += 1;
        }
    }
}

/// Coalesced zero-divergence `SELL-C-σ` SpMV (`y <- alpha * A * x + beta * y`).
/// Storage buffers: 6 (`slice_offsets`, `sell_ci`, `sell_vals`, `row_perm`, `x`, `y`).
#[cube(launch_unchecked)]
fn sellcs_spmv_kernel<F: Float + CubeElement>(
    slice_offsets: &[i32],
    sell_ci: &[i32],
    sell_vals: &[F],
    row_perm: &[i32],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    slice_size: u32,
    has_perm: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid >= nrows as usize {
        terminate!();
    }
    let c = slice_size as usize;
    let s = tid / c;
    let lane = tid % c;
    let base = slice_offsets[s] as usize;
    let next_base = slice_offsets[s + 1] as usize;
    let width = (next_base - base) / c;

    let mut acc = F::new(0.0_f32);
    let mut j = 0usize;
    while j < width {
        let idx = base + j * c + lane;
        let col = sell_ci[idx];
        if col >= 0i32 {
            acc += sell_vals[idx] * x[col as usize];
        }
        j += 1;
    }

    let out_row = if has_perm != 0u32 {
        row_perm[tid] as usize
    } else {
        tid
    };
    if beta == F::new(0.0_f32) {
        y[out_row] = alpha * acc;
    } else {
        y[out_row] = alpha * acc + beta * y[out_row];
    }
}

/// Register-tiled (`TILE_K = 4`) coalesced `SELL-C-σ` SpMM (`C <- alpha * A * B + beta * C`).
/// Storage buffers: 6 (`slice_offsets`, `sell_ci`, `sell_vals`, `row_perm`, `b`, `c_out`).
#[cube(launch_unchecked)]
fn sellcs_spmm_kernel<F: Float + CubeElement>(
    slice_offsets: &[i32],
    sell_ci: &[i32],
    sell_vals: &[F],
    row_perm: &[i32],
    b: &[F],
    c_out: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    ncols_a: u32,
    k_cols: u32,
    slice_size: u32,
    has_perm: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let r = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let k0 = (CUBE_POS_Y as usize) * 4usize;
    let n = nrows as usize;
    let kc = k_cols as usize;
    if r >= n || k0 >= kc {
        terminate!();
    }
    let c = slice_size as usize;
    let s = r / c;
    let lane = r % c;
    let base = slice_offsets[s] as usize;
    let next_base = slice_offsets[s + 1] as usize;
    let width = (next_base - base) / c;
    let ldb = ncols_a as usize;

    let mut a0 = F::new(0.0_f32);
    let mut a1 = F::new(0.0_f32);
    let mut a2 = F::new(0.0_f32);
    let mut a3 = F::new(0.0_f32);
    let has1 = k0 + 1 < kc;
    let has2 = k0 + 2 < kc;
    let has3 = k0 + 3 < kc;

    let mut j = 0usize;
    while j < width {
        let idx = base + j * c + lane;
        let col = sell_ci[idx];
        if col >= 0i32 {
            let v = sell_vals[idx];
            let cu = col as usize;
            a0 += v * b[cu + k0 * ldb];
            if has1 {
                a1 += v * b[cu + (k0 + 1) * ldb];
            }
            if has2 {
                a2 += v * b[cu + (k0 + 2) * ldb];
            }
            if has3 {
                a3 += v * b[cu + (k0 + 3) * ldb];
            }
        }
        j += 1;
    }

    let out_row = if has_perm != 0u32 {
        row_perm[r] as usize
    } else {
        r
    };
    let i0 = out_row + k0 * n;
    if beta == F::new(0.0_f32) {
        c_out[i0] = alpha * a0;
        if has1 {
            c_out[out_row + (k0 + 1) * n] = alpha * a1;
        }
        if has2 {
            c_out[out_row + (k0 + 2) * n] = alpha * a2;
        }
        if has3 {
            c_out[out_row + (k0 + 3) * n] = alpha * a3;
        }
    } else {
        c_out[i0] = alpha * a0 + beta * c_out[i0];
        if has1 {
            let i1 = out_row + (k0 + 1) * n;
            c_out[i1] = alpha * a1 + beta * c_out[i1];
        }
        if has2 {
            let i2 = out_row + (k0 + 2) * n;
            c_out[i2] = alpha * a2 + beta * c_out[i2];
        }
        if has3 {
            let i3 = out_row + (k0 + 3) * n;
            c_out[i3] = alpha * a3 + beta * c_out[i3];
        }
    }
}

/// Converts a device [`CsrMatrix`] into a [`SellCsMatrix`] (`SELL-C-σ`) using the default
/// [`SellCsConfig`] (`C = 32`, `σ = 256`).
///
/// Convenience wrapper around [`csr_to_sellcs_with_config`].
///
/// # Parameters
/// - `client`: Active CubeCL compute client used to enqueue the GPU packing kernel.
/// - `a`: Source device CSR matrix.
///
/// # Returns
/// A newly allocated device [`SellCsMatrix`] with column-major slices of height `32` and local
/// descending row-length sorting within windows of `256` rows.
///
/// # Errors
/// - [`LibreSparseError::DeviceError`] if reading the CSR row offsets to the host fails.
/// - [`LibreSparseError::InvalidConfig`] if the padded `SELL-C-σ` buffer size overflows `usize`.
///
/// # References
/// - M. Kreutzer, G. Hager, G. Wellein, H. Fehske, and A. R. Bishop (2014), *A Unified Sparse
///   Matrix Data Format for Efficient General Sparse Matrix-Vector Multiplication on Modern
///   Processors with Wide SIMD Units*, SIAM J. Sci. Comput. 36(5), C401–C423.
pub fn csr_to_sellcs<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
) -> Result<SellCsMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_to_sellcs")?;
    csr_to_sellcs_with_config(client, a, SellCsConfig::default())
}

/// Converts a device [`CsrMatrix`] into a [`SellCsMatrix`] (`SELL-C-σ`) with explicit slice
/// height `C` and sorting window `σ`.
///
/// The host computes the local descending row-length permutation within each window of `σ`
/// rows and the per-slice prefix offsets `slice_offsets`, then a single GPU packing kernel
/// scatters the CSR column indices and numeric values into column-major slices (padding
/// shorter rows in each slice with column index `-1` and value `0.0`).
///
/// # Parameters
/// - `client`: Active CubeCL compute client used to enqueue the GPU packing kernel.
/// - `a`: Source device CSR matrix.
/// - `config`: [`SellCsConfig`] specifying `slice_size` (`C >= 1`) and sorting window `sigma`
///   (`0` is clamped to `1`).
///
/// # Returns
/// A newly allocated device [`SellCsMatrix`] representing `a`.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `config.slice_size == 0` or if the total padded
///   slot count overflows `usize`.
/// - [`LibreSparseError::DeviceError`] if reading the CSR row pointers to the host fails.
///
/// # References
/// - M. Kreutzer, G. Hager, G. Wellein, H. Fehske, and A. R. Bishop (2014), *A Unified Sparse
///   Matrix Data Format for Efficient General Sparse Matrix-Vector Multiplication on Modern
///   Processors with Wide SIMD Units*, SIAM J. Sci. Comput. 36(5), C401–C423.
pub fn csr_to_sellcs_with_config<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
    config: SellCsConfig,
) -> Result<SellCsMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_to_sellcs_with_config")?;
    if config.slice_size == 0 {
        return Err(LibreSparseError::InvalidConfig(
            "SellCsConfig::slice_size must be >= 1".into(),
        ));
    }
    let nrows = a.nrows();
    let ncols = a.ncols();
    let nnz = a.nnz();
    let c = config.slice_size;
    let sigma = config.sigma.max(1);

    if nrows == 0 {
        return Ok(SellCsMatrix {
            nrows: 0,
            ncols,
            nnz: 0,
            slice_size: c,
            sigma,
            num_slices: 0,
            sell_values_size: 0,
            has_perm: false,
            slice_offsets: DeviceVec::from_slice(client, &[0i32]),
            col_ind: DeviceVec::uninit(client, 1),
            values: DeviceVec::uninit(client, 1),
            row_perm: DeviceVec::from_slice(client, &[0i32]),
            row_perm_host: Vec::new(),
        });
    }

    let (rp, _) = a.pattern_to_host(client)?;
    let mut row_perm_host: Vec<usize> = (0..nrows).collect();
    let mut has_perm = false;

    if sigma > 1 {
        let win = sigma.min(nrows);
        for chunk in row_perm_host.chunks_mut(win) {
            chunk.sort_by(|&r1, &r2| {
                let l1 = rp[r1 + 1] - rp[r1];
                let l2 = rp[r2 + 1] - rp[r2];
                l2.cmp(&l1)
            });
        }
        has_perm = row_perm_host.iter().enumerate().any(|(i, &r)| i != r);
    }

    let num_slices = nrows.div_ceil(c);
    let mut slice_offsets_host = Vec::with_capacity(num_slices + 1);
    slice_offsets_host.push(0i32);
    let mut total_slots = 0usize;
    for s in 0..num_slices {
        let r_start = s * c;
        let r_end = (r_start + c).min(nrows);
        let mut max_w = 0usize;
        for &orig_r in &row_perm_host[r_start..r_end] {
            let len = (rp[orig_r + 1] - rp[orig_r]) as usize;
            if len > max_w {
                max_w = len;
            }
        }
        total_slots = total_slots.checked_add(max_w * c).ok_or_else(|| {
            LibreSparseError::InvalidConfig("SELL-C-sigma buffer overflow".into())
        })?;
        slice_offsets_host.push(total_slots as i32);
    }

    let row_perm_i32: Vec<i32> = row_perm_host.iter().map(|&r| r as i32).collect();
    let slice_offsets = DeviceVec::from_slice(client, &slice_offsets_host);
    let row_perm = DeviceVec::from_slice(client, &row_perm_i32);
    let alloc_len = total_slots.max(1);
    let col_ind = DeviceVec::<i32>::uninit(client, alloc_len);
    let values = DeviceVec::<F>::uninit(client, alloc_len);

    if total_slots > 0 {
        let total_lanes = num_slices * c;
        let (cnt, dim) = grid_2d_for_threads(total_lanes, WORKGROUP_SIZE);
        unsafe {
            csr_to_sellcs_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                slice_offsets.as_arg(),
                row_perm.as_arg(),
                col_ind.as_arg(),
                values.as_arg(),
                nrows as u32,
                c as u32,
                num_slices as u32,
            );
        }
    }

    Ok(SellCsMatrix {
        nrows,
        ncols,
        nnz,
        slice_size: c,
        sigma,
        num_slices,
        sell_values_size: total_slots,
        has_perm,
        slice_offsets,
        col_ind,
        values,
        row_perm,
        row_perm_host,
    })
}

/// Converts a device [`SellCsMatrix`] back into a device [`CsrMatrix`] containing the exact
/// non-padded structural entries in ascending column order per row.
///
/// Downloads the `SELL-C-σ` slice offsets, column indices, and values to the host, un-permutes
/// rows via `row_perm`, drops padding slots (`col_ind < 0`), sorts columns within each row,
/// and uploads the resulting CSR matrix back to the device.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Source `SELL-C-σ` matrix on device.
///
/// # Returns
/// A newly constructed device [`CsrMatrix`] with the same logical dimensions and structural
/// nonzeros as `a`.
///
/// # Errors
/// - [`LibreSparseError::DeviceError`] if reading the `SELL-C-σ` device buffers to the host
///   fails.
/// - [`LibreSparseError::InvalidCsr`] if reconstructing the CSR matrix fails validation.
pub fn sellcs_to_csr<F: Float + CubeElement>(
    client: &Client,
    a: &SellCsMatrix<F>,
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "sellcs_to_csr")?;
    let nrows = a.nrows;
    let ncols = a.ncols;
    if nrows == 0 || a.sell_values_size == 0 {
        return CsrMatrix::from_host(client, nrows, ncols, &vec![0i32; nrows + 1], &[], &[]);
    }
    let slice_offsets = a.slice_offsets.to_vec(client)?;
    let sell_ci = a.col_ind.to_vec(client)?;
    let sell_vals = a.values.to_vec(client)?;
    let c = a.slice_size;

    let mut rows: Vec<Vec<(i32, F)>> = vec![Vec::new(); nrows];
    for (sorted_r, &orig_r) in a.row_perm_host.iter().enumerate().take(nrows) {
        let s = sorted_r / c;
        let lane = sorted_r % c;
        let base = slice_offsets[s] as usize;
        let width = (slice_offsets[s + 1] as usize - base) / c;
        for j in 0..width {
            let idx = base + j * c + lane;
            let col = sell_ci[idx];
            if col >= 0 {
                rows[orig_r].push((col, sell_vals[idx]));
            }
        }
    }

    let mut row_ptr = Vec::with_capacity(nrows + 1);
    let mut col_ind = Vec::with_capacity(a.nnz);
    let mut values = Vec::with_capacity(a.nnz);
    row_ptr.push(0i32);
    for r in &mut rows {
        r.sort_unstable_by_key(|&(col, _)| col);
        for &(col, val) in r.iter() {
            col_ind.push(col);
            values.push(val);
        }
        row_ptr.push(col_ind.len() as i32);
    }
    CsrMatrix::from_host(client, nrows, ncols, &row_ptr, &col_ind, &values)
}

/// Computes the GPU `SELL-C-σ` sparse matrix-vector product `y ← α A x + β y`.
///
/// Assigns one thread per sorted row so that all `C` lanes in a slice perform coalesced
/// stride-1 reads of `col_ind` and `values` across `slice_width` uniform iterations, writing
/// the accumulated result to the un-permuted row `row_perm[tid]`. Respects BLAS `β == 0`
/// overwrite semantics without reading `y`.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: `m × n` sparse matrix in `SELL-C-σ` format.
/// - `x`: Input device vector of length `n`.
/// - `y`: Input/output device vector of length `m` (overwritten in place).
/// - `alpha`: Scalar multiplier `α`.
/// - `beta`: Scalar multiplier `β` applied to the prior contents of `y` (skipped when `0`).
///
/// # Returns
/// `Ok(())` after enqueuing the GPU SpMV kernel.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != a.ncols()` or
///   `y.len() != a.nrows()`.
///
/// # References
/// - M. Kreutzer, G. Hager, G. Wellein, H. Fehske, and A. R. Bishop (2014), *A Unified Sparse
///   Matrix Data Format for Efficient General Sparse Matrix-Vector Multiplication on Modern
///   Processors with Wide SIMD Units*, SIAM J. Sci. Comput. 36(5), C401–C423.
pub fn sellcs_spmv<F: Float + CubeElement>(
    client: &Client,
    a: &SellCsMatrix<F>,
    x: &DeviceVec<F>,
    y: &mut DeviceVec<F>,
    alpha: F,
    beta: F,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "sellcs_spmv")?;
    if x.len() != a.ncols {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sellcs_spmv (x.len vs a.ncols)",
            expected: a.ncols,
            actual: x.len(),
        });
    }
    if y.len() != a.nrows {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sellcs_spmv (y.len vs a.nrows)",
            expected: a.nrows,
            actual: y.len(),
        });
    }
    if a.nrows == 0 {
        return Ok(());
    }
    let (cnt, dim) = grid_2d_for_threads(a.nrows, WORKGROUP_SIZE);
    unsafe {
        sellcs_spmv_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            a.slice_offsets.as_arg(),
            a.col_ind.as_arg(),
            a.values.as_arg(),
            a.row_perm.as_arg(),
            x.as_arg(),
            y.as_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            a.nrows as u32,
            a.slice_size as u32,
            u32::from(a.has_perm),
        );
    }
    Ok(())
}

/// Computes the GPU `SELL-C-σ` sparse matrix-vector product with an optional transpose:
/// `y ← α op(A) x + β y`.
///
/// For [`Transpose::NoTrans`], dispatches directly to [`sellcs_spmv`]. For
/// [`Transpose::Trans`], converts `a` via [`sellcs_to_csr`] and invokes
/// [`crate::csr_spmv_op`].
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `op`: Transpose selector ([`Transpose::NoTrans`] for `A`, [`Transpose::Trans`] for `Aᵀ`).
/// - `a`: `m × n` sparse matrix in `SELL-C-σ` format.
/// - `x`: Input device vector of length `n` (`NoTrans`) or `m` (`Trans`).
/// - `y`: Input/output device vector of length `m` (`NoTrans`) or `n` (`Trans`).
/// - `alpha`: Scalar multiplier `α`.
/// - `beta`: Scalar multiplier `β`.
///
/// # Returns
/// `Ok(())` after enqueuing the SpMV operation.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x` or `y` does not match `op(A)`.
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if `op` is
///   [`Transpose::Trans`] and converting `a` to CSR fails.
///
/// # References
/// - M. Kreutzer et al. (2014), *A Unified Sparse Matrix Data Format for Efficient General
///   Sparse Matrix-Vector Multiplication on Modern Processors with Wide SIMD Units*, SIAM J.
///   Sci. Comput. 36(5), C401–C423.
pub fn sellcs_spmv_op<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: Transpose,
    a: &SellCsMatrix<F>,
    x: &DeviceVec<F>,
    y: &mut DeviceVec<F>,
    alpha: F,
    beta: F,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "sellcs_spmv_op")?;
    match op {
        Transpose::NoTrans => sellcs_spmv(client, a, x, y, alpha, beta),
        Transpose::Trans => {
            let csr = sellcs_to_csr(client, a)?;
            crate::spmm::csr_spmv_op(client, Transpose::Trans, alpha, &csr, x, beta, y)
        }
    }
}

/// Computes the GPU `SELL-C-σ` sparse-matrix times dense-matrix product
/// `C ← α A B + β C`, where `B` and `C` are column-major [`DenseMatrix`] operands.
///
/// Uses a register-tiled (`TILE_K = 4`) coalesced kernel in which each thread computes 4
/// consecutive output columns of one sorted row, reusing every loaded `(col_ind, value)` pair
/// four times across `B`. Respects BLAS `β == 0` overwrite semantics.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: `m × n` sparse matrix in `SELL-C-σ` format.
/// - `b`: `n × k` column-major dense input matrix.
/// - `c_out`: `m × k` column-major dense output matrix (updated in place).
/// - `alpha`: Scalar multiplier `α`.
/// - `beta`: Scalar multiplier `β` applied to the prior contents of `c_out` (skipped when `0`).
///
/// # Returns
/// `Ok(())` after enqueuing the GPU SpMM kernel.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != a.ncols()`,
///   `c_out.nrows() != a.nrows()`, or `c_out.ncols() != b.ncols()`.
///
/// # References
/// - M. Kreutzer et al. (2014), *A Unified Sparse Matrix Data Format for Efficient General
///   Sparse Matrix-Vector Multiplication on Modern Processors with Wide SIMD Units*, SIAM J.
///   Sci. Comput. 36(5), C401–C423.
pub fn sellcs_spmm<F: Float + CubeElement>(
    client: &Client,
    a: &SellCsMatrix<F>,
    b: &DenseMatrix<F>,
    c_out: &mut DenseMatrix<F>,
    alpha: F,
    beta: F,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "sellcs_spmm")?;
    if b.nrows() != a.ncols {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sellcs_spmm (b.nrows vs a.ncols)",
            expected: a.ncols,
            actual: b.nrows(),
        });
    }
    if c_out.nrows() != a.nrows || c_out.ncols() != b.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sellcs_spmm (c shape)",
            expected: a.nrows * b.ncols(),
            actual: c_out.nrows() * c_out.ncols(),
        });
    }
    let k = b.ncols();
    if a.nrows == 0 || k == 0 {
        return Ok(());
    }
    let gx = a.nrows.div_ceil(WORKGROUP_SIZE as usize).max(1) as u32;
    let gy = k.div_ceil(4).max(1) as u32;
    unsafe {
        sellcs_spmm_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.slice_offsets.as_arg(),
            a.col_ind.as_arg(),
            a.values.as_arg(),
            a.row_perm.as_arg(),
            b.as_array_arg(),
            c_out.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            a.nrows as u32,
            a.ncols as u32,
            k as u32,
            a.slice_size as u32,
            u32::from(a.has_perm),
        );
    }
    Ok(())
}

impl<F: Float + CubeElement + num_traits::Float> LinearOperator<F> for SellCsMatrix<F> {
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        sellcs_spmv(client, self, x, y, F::new(1.0), F::new(0.0))
    }

    fn apply_mat(&self, client: &Client, x: &DenseMatrix<F>, y: &mut DenseMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        sellcs_spmm(client, self, x, y, F::new(1.0), F::new(0.0))
    }
}

// ============================================================================
// 2. Blocked-ELL (`CUSPARSE_FORMAT_BLOCKED_ELL` Parity)
// ============================================================================

/// GPU-native `Blocked-ELL` sparse matrix (`CUSPARSE_FORMAT_BLOCKED_ELL` parity).
///
/// Commonly used for block-pruned deep-learning weight matrices, multi-DOF finite-element
/// discretizations, and structured block-sparse operators with uniform or near-uniform block
/// density per block row (especially `block_size` multiples of `16`, such as `16`, `32`, or
/// `64`). Unlike [`BsrMatrix`], every block row stores a fixed padded width of
/// `max_blocks_per_row` blocks (`ell_cols = max_blocks_per_row * block_size`), enabling
/// branch-free indexing, shared-memory `x`-vector reuse in [`blocked_ell_spmv`], and
/// 100%-coalesced `16 × 32` SMEM-tiled BLAS-3 block-GEMM in [`blocked_ell_spmm`].
///
/// Matches the exact NVIDIA `cuSPARSE` row-major value layout:
/// - `ell_col_ind[br * max_blocks_per_row + s]` holds the block column index (`-1` if empty).
/// - `ell_values[r * ell_cols + s * block_size + lc]` holds entry
///   `(r, bc * block_size + lc)`, where `r = br * block_size + lr` and
///   `ell_cols = max_blocks_per_row * block_size`.
///
/// Implements [`LinearOperator`] so a `BlockedEllMatrix` can be passed directly into Krylov
/// solvers.
///
/// # References
/// - N. Bell and M. Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC '09.
pub struct BlockedEllMatrix<F: Float> {
    nrows: usize,
    ncols: usize,
    block_size: usize,
    num_block_rows: usize,
    num_block_cols: usize,
    max_blocks_per_row: usize,
    ell_cols: usize,
    nnz_blocks: usize,
    ell_col_ind: DeviceVec<i32>,
    ell_values: DeviceVec<F>,
}

impl<F: Float + CubeElement> BlockedEllMatrix<F> {
    /// Constructs a [`BlockedEllMatrix`] directly from host `ell_col_ind` and row-major
    /// `ell_values` arrays matching the `cuSPARSE` `CUSPARSE_FORMAT_BLOCKED_ELL` layout.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `nrows`: Logical number of scalar rows `m`.
    /// - `ncols`: Logical number of scalar columns `n`.
    /// - `block_size`: Dense block dimension `b >= 1` (`ellBlockSize`).
    /// - `ell_cols`: Padded column width `max_blocks_per_row * block_size` (must be a multiple
    ///   of `block_size`).
    /// - `ell_col_ind`: Block column index table of length
    ///   `ceil(nrows / block_size) * (ell_cols / block_size)`; negative entries (`-1`) mark
    ///   inactive padding slots.
    /// - `ell_values`: Row-major padded value array of length
    ///   `ceil(nrows / block_size) * block_size * ell_cols`.
    ///
    /// # Returns
    /// A GPU-resident [`BlockedEllMatrix`] owning device copies of `ell_col_ind` and
    /// `ell_values`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `block_size == 0` or `ell_cols` is not a
    ///   multiple of `block_size`.
    /// - [`LibreSparseError::DimensionMismatch`] if `ell_col_ind.len()` or `ell_values.len()`
    ///   does not match the expected padded sizes.
    pub fn from_host(
        client: &Client,
        nrows: usize,
        ncols: usize,
        block_size: usize,
        ell_cols: usize,
        ell_col_ind: &[i32],
        ell_values: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
        if block_size == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "BlockedEllMatrix: block_size must be >= 1".into(),
            ));
        }
        if !ell_cols.is_multiple_of(block_size) {
            return Err(LibreSparseError::InvalidConfig(format!(
                "BlockedEllMatrix: ell_cols ({ell_cols}) must be a multiple of block_size ({block_size})"
            )));
        }
        let num_block_rows = nrows.div_ceil(block_size);
        let num_block_cols = ncols.div_ceil(block_size);
        let max_blocks_per_row = ell_cols / block_size;
        let expected_ci = num_block_rows * max_blocks_per_row;
        let expected_vals = num_block_rows * block_size * ell_cols;
        if ell_col_ind.len() != expected_ci {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockedEllMatrix::from_host (ell_col_ind)",
                expected: expected_ci,
                actual: ell_col_ind.len(),
            });
        }
        if ell_values.len() != expected_vals {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockedEllMatrix::from_host (ell_values)",
                expected: expected_vals,
                actual: ell_values.len(),
            });
        }
        let nnz_blocks = ell_col_ind.iter().filter(|&&bc| bc >= 0).count();
        let ci_dev = if ell_col_ind.is_empty() {
            DeviceVec::from_slice(client, &[-1i32])
        } else {
            DeviceVec::from_slice(client, ell_col_ind)
        };
        let vals_dev = if ell_values.is_empty() {
            DeviceVec::zeros(client, 1)
        } else {
            DeviceVec::from_slice(client, ell_values)
        };
        Ok(Self {
            nrows,
            ncols,
            block_size,
            num_block_rows,
            num_block_cols,
            max_blocks_per_row,
            ell_cols,
            nnz_blocks,
            ell_col_ind: ci_dev,
            ell_values: vals_dev,
        })
    }

    /// Converts a device [`CsrMatrix`] into a [`BlockedEllMatrix`] with dense block dimension
    /// `block_size`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Source device CSR matrix.
    /// - `block_size`: Dense block dimension `b >= 1`.
    ///
    /// # Returns
    /// A newly allocated device [`BlockedEllMatrix`] covering all nonzeros of `a`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `block_size == 0`.
    /// - [`LibreSparseError::DeviceError`] if reading the CSR pattern to the host fails.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>, block_size: usize) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        csr_to_blocked_ell(client, a, block_size)
    }

    /// Converts a device [`BsrMatrix`] directly into a [`BlockedEllMatrix`] on the GPU,
    /// preserving `a.block_size()`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Source device BSR matrix.
    ///
    /// # Returns
    /// A newly allocated device [`BlockedEllMatrix`] with the same block pattern and values.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading the BSR block pattern to the host fails.
    pub fn from_bsr(client: &Client, a: &BsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_bsr")?;
        bsr_to_blocked_ell(client, a)
    }

    /// Returns the logical scalar row count `m`.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the logical scalar column count `n`.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the dense square block dimension `block_size` (`ellBlockSize`).
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Returns the number of block rows `ceil(nrows / block_size)`.
    pub fn num_block_rows(&self) -> usize {
        self.num_block_rows
    }

    /// Returns the number of block columns `ceil(ncols / block_size)`.
    pub fn num_block_cols(&self) -> usize {
        self.num_block_cols
    }

    /// Returns the maximum number of blocks stored per block row (`ell_cols / block_size`).
    pub fn max_blocks_per_row(&self) -> usize {
        self.max_blocks_per_row
    }

    /// Returns the padded scalar column width `ell_cols = max_blocks_per_row * block_size`.
    pub fn ell_cols(&self) -> usize {
        self.ell_cols
    }

    /// Returns the number of active (`ell_col_ind >= 0`) dense blocks.
    pub fn nnz_blocks(&self) -> usize {
        self.nnz_blocks
    }

    /// Returns the ratio of allocated block slots to active blocks
    /// `(num_block_rows * max_blocks_per_row) / nnz_blocks` (`1.0` for uniform block-sparse
    /// matrices or when `nnz_blocks == 0`).
    pub fn block_fill_ratio(&self) -> f64 {
        if self.nnz_blocks == 0 {
            1.0
        } else {
            (self.num_block_rows * self.max_blocks_per_row) as f64 / self.nnz_blocks as f64
        }
    }

    /// Downloads `ell_col_ind` and row-major `ell_values` back to host memory.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    ///
    /// # Returns
    /// A tuple `(ell_col_ind, ell_values)` truncated to the exact logical padded lengths
    /// `num_block_rows * max_blocks_per_row` and `num_block_rows * block_size * ell_cols`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading the device buffers fails.
    pub fn to_host(&self, client: &Client) -> Result<(Vec<i32>, Vec<F>)> {
        crate::context::require_float_support::<F>(client, "to_host")?;
        let mut ci = self.ell_col_ind.to_vec(client)?;
        let mut vals = self.ell_values.to_vec(client)?;
        ci.truncate(self.num_block_rows * self.max_blocks_per_row);
        vals.truncate(self.num_block_rows * self.block_size * self.ell_cols);
        Ok((ci, vals))
    }

    /// Converts this [`BlockedEllMatrix`] back to a device [`CsrMatrix`], omitting exact
    /// numerical zeros and sorting column indices within each row.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    ///
    /// # Returns
    /// A newly constructed device [`CsrMatrix`] with dimensions `nrows × ncols`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if downloading the `Blocked-ELL` buffers fails.
    /// - [`LibreSparseError::InvalidCsr`] if reconstructing the resulting CSR matrix fails
    ///   validation.
    pub fn to_csr(&self, client: &Client) -> Result<CsrMatrix<F>>
    where
        F: num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "to_csr")?;
        blocked_ell_to_csr(client, self)
    }
}

/// GPU scatter kernel: fills row-major `BlockedEllMatrix::ell_values` from CSR using sorted
/// `ell_col_ind` per block row (binary search over `max_blocks_per_row` slots).
/// Storage buffers: 5 (`csr_rp`, `csr_ci`, `csr_vals`, `ell_col_ind`, `ell_values`).
#[cube(launch_unchecked)]
fn csr_to_blocked_ell_kernel<F: Float + CubeElement>(
    csr_rp: &[i32],
    csr_ci: &[i32],
    csr_vals: &[F],
    ell_col_ind: &[i32],
    ell_values: &mut [F],
    nrows: u32,
    block_size: u32,
    max_blocks_per_row: u32,
    ell_cols: u32,
) {
    let r = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if r >= nrows as usize {
        terminate!();
    }
    let bs = block_size as usize;
    let mb = max_blocks_per_row as usize;
    let ec = ell_cols as usize;
    let br = r / bs;
    let ci_base = br * mb;
    let val_base = r * ec;

    let rs = csr_rp[r] as usize;
    let re = csr_rp[r + 1] as usize;
    let mut k = rs;
    while k < re {
        let col = csr_ci[k] as usize;
        let bc = (col / bs) as i32;
        let lc = col % bs;
        // Binary search in sorted valid prefix of ell_col_ind[ci_base .. ci_base + mb].
        let mut lo = 0usize;
        let mut hi = mb;
        let mut found = mb;
        while lo < hi && found == mb {
            let mid = (lo + hi) / 2;
            let v = ell_col_ind[ci_base + mid];
            if v == bc {
                found = mid;
            } else if v < 0i32 || v > bc {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        if found < mb {
            ell_values[val_base + found * bs + lc] += csr_vals[k];
        }
        k += 1;
    }
}

/// GPU conversion kernel: copies `BsrMatrix` dense blocks into `BlockedEllMatrix::ell_values`.
/// Storage buffers: 4 (`bsr_rp`, `bsr_vals`, `ell_values` via slot mapping).
#[cube(launch_unchecked)]
fn bsr_to_blocked_ell_kernel<F: Float + CubeElement>(
    bsr_rp: &[i32],
    bsr_vals: &[F],
    ell_values: &mut [F],
    num_block_rows: u32,
    block_size: u32,
    ell_cols: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let nbr = num_block_rows as usize;
    let bs = block_size as usize;
    let ec = ell_cols as usize;
    let total_rows = nbr * bs;
    if tid >= total_rows {
        terminate!();
    }
    let br = tid / bs;
    let lr = tid % bs;
    let b_start = bsr_rp[br] as usize;
    let b_end = bsr_rp[br + 1] as usize;
    let nblks = b_end - b_start;
    let bs2 = bs * bs;
    let row_base = tid * ec;

    let mut s = 0usize;
    while s < nblks {
        let blk_off = (b_start + s) * bs2;
        let mut lc = 0usize;
        while lc < bs {
            // BsrMatrix stores blocks row-major: blk_off + lr * bs + lc.
            ell_values[row_base + s * bs + lc] = bsr_vals[blk_off + lr * bs + lc];
            lc += 1;
        }
        s += 1;
    }
}

/// SMEM-cached `Blocked-ELL` SpMV for `block_size <= 32` (`y <- alpha * A * x + beta * y`).
///
/// One CTA of `bs` threads (or `min(256, multiple of bs)`) processes one block row per `bs`-lane
/// group: the `bs` lanes cooperatively load `s_x[bs]` once per block slot and reuse it across all
/// `bs` rows, cutting `x` global reads by `block_size ×` while keeping `ell_values` sequential.
/// Storage buffers: 4 (`ell_col_ind`, `ell_values`, `x`, `y`).
#[cube(launch_unchecked)]
fn blocked_ell_spmv_smem_kernel<F: Float + CubeElement>(
    ell_col_ind: &[i32],
    ell_values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    ncols: u32,
    num_block_rows: u32,
    max_blocks_per_row: u32,
    ell_cols: u32,
    #[comptime] bs: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let br = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if br >= num_block_rows as usize {
        terminate!();
    }
    let lr = UNIT_POS_X as usize; // 0..bs
    let bsu = bs as usize;
    let n = nrows as usize;
    let nc = ncols as usize;
    let mb = max_blocks_per_row as usize;
    let ec = ell_cols as usize;
    let r = br * bsu + lr;

    let mut s_x = Shared::<[F]>::new_slice(bs as usize);
    let mut acc = F::new(0.0_f32);
    let ci_base = br * mb;
    let row_base = r * ec;

    let mut s = 0usize;
    while s < mb {
        let bc = ell_col_ind[ci_base + s];
        let mut xval = F::new(0.0_f32);
        if bc >= 0i32 {
            let gx = (bc as usize) * bsu + lr;
            if gx < nc {
                xval = x[gx];
            }
        }
        s_x[lr] = xval;
        sync_cube();

        if bc >= 0i32 && r < n {
            let vbase = row_base + s * bsu;
            let mut lc = 0usize;
            while lc < bsu {
                acc += ell_values[vbase + lc] * s_x[lc];
                lc += 1;
            }
        }
        sync_cube();
        s += 1;
    }

    if r < n {
        if beta == F::new(0.0_f32) {
            y[r] = alpha * acc;
        } else {
            y[r] = alpha * acc + beta * y[r];
        }
    }
}

/// General `Blocked-ELL` SpMV for arbitrary `block_size` (`y <- alpha * A * x + beta * y`).
/// Storage buffers: 4 (`ell_col_ind`, `ell_values`, `x`, `y`).
#[cube(launch_unchecked)]
fn blocked_ell_spmv_general_kernel<F: Float + CubeElement>(
    ell_col_ind: &[i32],
    ell_values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    ncols: u32,
    block_size: u32,
    max_blocks_per_row: u32,
    ell_cols: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let r = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if r >= nrows as usize {
        terminate!();
    }
    let bs = block_size as usize;
    let nc = ncols as usize;
    let mb = max_blocks_per_row as usize;
    let ec = ell_cols as usize;
    let br = r / bs;
    let ci_base = br * mb;
    let row_base = r * ec;

    let mut acc = F::new(0.0_f32);
    let mut s = 0usize;
    while s < mb {
        let bc = ell_col_ind[ci_base + s];
        if bc >= 0i32 {
            let col0 = (bc as usize) * bs;
            let vbase = row_base + s * bs;
            let mut lc = 0usize;
            while lc < bs && col0 + lc < nc {
                acc += ell_values[vbase + lc] * x[col0 + lc];
                lc += 1;
            }
        }
        s += 1;
    }
    if beta == F::new(0.0_f32) {
        y[r] = alpha * acc;
    } else {
        y[r] = alpha * acc + beta * y[r];
    }
}

/// Register- and SMEM-tiled `Blocked-ELL` SpMM kernel (`BM ∈ {16, 32}`, `BN ∈ {32, 64}`, `BK = 16`).
///
/// - 256 threads (`16 × 16` tile `(tx, ty)`) compute a `BM × BN` output tile (`2`, `4`, or `8`
///   register-blocked outputs per thread) with full `#[unroll]` FMA accumulation.
/// - `A` (`ell_values`, row-major), `B` (col-major), and `C` (col-major) are ALL loaded/stored
///   with 100%-coalesced stride-1 warp transactions along `tx = UNIT_POS_X % 16`.
/// - Shared memory: `s_a[BM * 17] + s_b[BN * 17]` ≤ `13.1 KB` `f64` / `6.5 KB` `f32`
///   (bank-conflict-free, WGSL-safe).
/// - Storage buffers: 4 (`ell_col_ind`, `ell_values`, `b`, `c_out`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn blocked_ell_spmm_tiled_kernel<F: Float + CubeElement>(
    ell_col_ind: &[i32],
    ell_values: &[F],
    b: &[F],
    c_out: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    ncols: u32,
    k_cols: u32,
    block_size: u32,
    max_blocks_per_row: u32,
    ell_cols: u32,
    sub_rows_per_blk: u32,
    #[comptime] bm: usize,
    #[comptime] bn: usize,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tile_r = CUBE_POS_X as usize;
    let tile_j = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;

    let srpb = sub_rows_per_blk as usize;
    let br = tile_r / srpb;
    let sub_r = tile_r % srpb;
    let bs = block_size as usize;
    let n = nrows as usize;
    let nc = ncols as usize;
    let kc = k_cols as usize;
    let mb = max_blocks_per_row as usize;
    let ec = ell_cols as usize;

    let r0 = br * bs + sub_r * bm;
    let j0 = tile_j * bn;

    // Padded SMEM stride 17 avoids 16/32-way bank conflicts.
    let mut s_a = Shared::<[F]>::new_slice(bm * 17usize);
    let mut s_b = Shared::<[F]>::new_slice(bn * 17usize);

    let mut acc00 = F::new(0.0_f32);
    let mut acc01 = F::new(0.0_f32);
    let mut acc02 = F::new(0.0_f32);
    let mut acc03 = F::new(0.0_f32);
    let mut acc10 = F::new(0.0_f32);
    let mut acc11 = F::new(0.0_f32);
    let mut acc12 = F::new(0.0_f32);
    let mut acc13 = F::new(0.0_f32);
    let ci_base = br * mb;

    let ra0 = r0 + ty;
    let ra1 = r0 + ty + 16usize;
    let jb0 = j0 + ty;
    let jb1 = j0 + ty + 16usize;
    let jb2 = j0 + ty + 32usize;
    let jb3 = j0 + ty + 48usize;

    let a0_off = tx * 17usize;
    let a1_off = (tx + 16usize) * 17usize;
    let b0_off = ty * 17usize;
    let b1_off = (ty + 16usize) * 17usize;
    let b2_off = (ty + 32usize) * 17usize;
    let b3_off = (ty + 48usize) * 17usize;

    let mut s = 0usize;
    while s < mb {
        let bc = ell_col_ind[ci_base + s];
        if bc >= 0i32 {
            let col0 = (bc as usize) * bs;
            let s_off = s * bs;
            let mut kk = 0usize;
            while kk < bs {
                // Coalesced load of A[r0 + ty (+16), s*bs + kk + tx]
                let a_col = s_off + kk + tx;
                s_a[ty * 17usize + tx] = if ra0 < n {
                    ell_values[ra0 * ec + a_col]
                } else {
                    F::new(0.0_f32)
                };
                if comptime!(bm == 32) {
                    s_a[(ty + 16usize) * 17usize + tx] = if ra1 < n {
                        ell_values[ra1 * ec + a_col]
                    } else {
                        F::new(0.0_f32)
                    };
                }

                // Coalesced load of B[col0 + kk + tx, j0 + ty (+16/+32/+48)]
                let kb = col0 + kk + tx;
                let kb_ok = kb < nc;
                s_b[ty * 17usize + tx] = if kb_ok && jb0 < kc {
                    b[kb + jb0 * nc]
                } else {
                    F::new(0.0_f32)
                };
                s_b[(ty + 16usize) * 17usize + tx] = if kb_ok && jb1 < kc {
                    b[kb + jb1 * nc]
                } else {
                    F::new(0.0_f32)
                };
                if comptime!(bn == 64) {
                    s_b[(ty + 32usize) * 17usize + tx] = if kb_ok && jb2 < kc {
                        b[kb + jb2 * nc]
                    } else {
                        F::new(0.0_f32)
                    };
                    s_b[(ty + 48usize) * 17usize + tx] = if kb_ok && jb3 < kc {
                        b[kb + jb3 * nc]
                    } else {
                        F::new(0.0_f32)
                    };
                }
                sync_cube();

                #[unroll]
                for p in 0..16usize {
                    let av0 = s_a[a0_off + p];
                    let bv0 = s_b[b0_off + p];
                    let bv1 = s_b[b1_off + p];
                    acc00 = fma(av0, bv0, acc00);
                    acc01 = fma(av0, bv1, acc01);
                    if comptime!(bn == 64) {
                        let bv2 = s_b[b2_off + p];
                        let bv3 = s_b[b3_off + p];
                        acc02 = fma(av0, bv2, acc02);
                        acc03 = fma(av0, bv3, acc03);
                        if comptime!(bm == 32) {
                            let av1 = s_a[a1_off + p];
                            acc10 = fma(av1, bv0, acc10);
                            acc11 = fma(av1, bv1, acc11);
                            acc12 = fma(av1, bv2, acc12);
                            acc13 = fma(av1, bv3, acc13);
                        }
                    } else if comptime!(bm == 32) {
                        let av1 = s_a[a1_off + p];
                        acc10 = fma(av1, bv0, acc10);
                        acc11 = fma(av1, bv1, acc11);
                    }
                }
                sync_cube();
                kk += 16usize;
            }
        }
        s += 1;
    }

    let r_out0 = r0 + tx;
    let r_out1 = r0 + tx + 16usize;
    let c0 = j0 + ty;
    let c1 = j0 + ty + 16usize;
    let c2 = j0 + ty + 32usize;
    let c3 = j0 + ty + 48usize;

    if r_out0 < n {
        if c0 < kc {
            let idx = r_out0 + c0 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc00;
            } else {
                c_out[idx] = fma(alpha, acc00, beta * c_out[idx]);
            }
        }
        if c1 < kc {
            let idx = r_out0 + c1 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc01;
            } else {
                c_out[idx] = fma(alpha, acc01, beta * c_out[idx]);
            }
        }
        if comptime!(bn == 64) {
            if c2 < kc {
                let idx = r_out0 + c2 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc02;
                } else {
                    c_out[idx] = fma(alpha, acc02, beta * c_out[idx]);
                }
            }
            if c3 < kc {
                let idx = r_out0 + c3 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc03;
                } else {
                    c_out[idx] = fma(alpha, acc03, beta * c_out[idx]);
                }
            }
        }
    }

    if comptime!(bm == 32) && r_out1 < n {
        if c0 < kc {
            let idx = r_out1 + c0 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc10;
            } else {
                c_out[idx] = fma(alpha, acc10, beta * c_out[idx]);
            }
        }
        if c1 < kc {
            let idx = r_out1 + c1 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc11;
            } else {
                c_out[idx] = fma(alpha, acc11, beta * c_out[idx]);
            }
        }
        if comptime!(bn == 64) {
            if c2 < kc {
                let idx = r_out1 + c2 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc12;
                } else {
                    c_out[idx] = fma(alpha, acc12, beta * c_out[idx]);
                }
            }
            if c3 < kc {
                let idx = r_out1 + c3 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc13;
                } else {
                    c_out[idx] = fma(alpha, acc13, beta * c_out[idx]);
                }
            }
        }
    }
}

/// Full-warp-coalesced `Blocked-ELL` SpMM kernel (`BM = 32`, `BN ∈ {32, 64}`, `BK = 32`) for
/// `f32` (`size_of::<F>() <= 4`) when `block_size` is a multiple of `32`.
///
/// - 128 threads (4 warps/CTA) maximize CTA occupancy and halve barrier sync cost.
/// - Global loads use `32 × 4` thread mapping (`lx = tid % 32`, `ly = tid / 32`) for full 128-byte
///   warp-coalesced transactions on both `ell_values` and `B`.
/// - Compute and output stores use `8 × 16` thread mapping (`4 × 2` for `BN = 32`, `4 × 4` = 16
///   outputs/thread for `BN = 64` — achieving `2.0` FMAs per SMEM load) with `#[unroll]` 32-step
///   FMA accumulation and padded stride-33 SMEM (`8.25 KB` for `BN = 32`, `12.38 KB` for `BN = 64`
///   in `f32` — bank-conflict-free and WGSL-safe).
/// - Storage buffers: 4 (`ell_col_ind`, `ell_values`, `b`, `c_out`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn blocked_ell_spmm_tiled32_bk32_kernel<F: Float + CubeElement>(
    ell_col_ind: &[i32],
    ell_values: &[F],
    b: &[F],
    c_out: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    ncols: u32,
    k_cols: u32,
    block_size: u32,
    max_blocks_per_row: u32,
    ell_cols: u32,
    sub_rows_per_blk: u32,
    #[comptime] bn: usize,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tile_r = CUBE_POS_X as usize;
    let tile_j = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let lx = tid % 32usize;
    let ly = tid / 32usize; // 0..3
    let tx = tid % 8usize; // 0..7 (4 rows/thread, stride 8)
    let ty = tid / 8usize; // 0..15 (2 or 4 cols/thread, stride 16)

    let srpb = sub_rows_per_blk as usize;
    let br = tile_r / srpb;
    let sub_r = tile_r % srpb;
    let bs = block_size as usize;
    let n = nrows as usize;
    let nc = ncols as usize;
    let kc = k_cols as usize;
    let mb = max_blocks_per_row as usize;
    let ec = ell_cols as usize;

    let r0 = br * bs + sub_r * 32usize;
    let j0 = tile_j * bn;

    // Padded SMEM stride 33 avoids 32-way bank conflicts across both load and compute phases.
    let mut s_a = Shared::<[F]>::new_slice(32usize * 33usize);
    let mut s_b = Shared::<[F]>::new_slice(bn * 33usize);

    let mut acc00 = F::new(0.0_f32);
    let mut acc01 = F::new(0.0_f32);
    let mut acc02 = F::new(0.0_f32);
    let mut acc03 = F::new(0.0_f32);
    let mut acc10 = F::new(0.0_f32);
    let mut acc11 = F::new(0.0_f32);
    let mut acc12 = F::new(0.0_f32);
    let mut acc13 = F::new(0.0_f32);
    let mut acc20 = F::new(0.0_f32);
    let mut acc21 = F::new(0.0_f32);
    let mut acc22 = F::new(0.0_f32);
    let mut acc23 = F::new(0.0_f32);
    let mut acc30 = F::new(0.0_f32);
    let mut acc31 = F::new(0.0_f32);
    let mut acc32 = F::new(0.0_f32);
    let mut acc33 = F::new(0.0_f32);
    let ci_base = br * mb;

    let a0_off = tx * 33usize;
    let a1_off = (tx + 8usize) * 33usize;
    let a2_off = (tx + 16usize) * 33usize;
    let a3_off = (tx + 24usize) * 33usize;
    let b0_off = ty * 33usize;
    let b1_off = (ty + 16usize) * 33usize;
    let b2_off = (ty + 32usize) * 33usize;
    let b3_off = (ty + 48usize) * 33usize;

    let mut s = 0usize;
    while s < mb {
        let bc = ell_col_ind[ci_base + s];
        if bc >= 0i32 {
            let col0 = (bc as usize) * bs;
            let s_off = s * bs;
            let mut kk = 0usize;
            while kk < bs {
                // Full 32-lane coalesced load of A[r0 + ly + u*4, s*bs + kk + lx] (8 passes).
                let a_col = s_off + kk + lx;
                #[unroll]
                for u in 0..8usize {
                    let row_l = ly + u * 4usize;
                    let ra = r0 + row_l;
                    s_a[row_l * 33usize + lx] = if ra < n {
                        ell_values[ra * ec + a_col]
                    } else {
                        F::new(0.0_f32)
                    };
                }

                // Full 32-lane coalesced load of B[col0 + kk + lx, j0 + ly + u*4].
                let kb = col0 + kk + lx;
                let kb_ok = kb < nc;
                #[unroll]
                for u in 0..8usize {
                    let col_l = ly + u * 4usize;
                    let jb = j0 + col_l;
                    s_b[col_l * 33usize + lx] = if kb_ok && jb < kc {
                        b[kb + jb * nc]
                    } else {
                        F::new(0.0_f32)
                    };
                }
                if comptime!(bn == 64) {
                    #[unroll]
                    for u in 8..16usize {
                        let col_l = ly + u * 4usize;
                        let jb = j0 + col_l;
                        s_b[col_l * 33usize + lx] = if kb_ok && jb < kc {
                            b[kb + jb * nc]
                        } else {
                            F::new(0.0_f32)
                        };
                    }
                }
                sync_cube();

                #[unroll]
                for p in 0..32usize {
                    let av0 = s_a[a0_off + p];
                    let av1 = s_a[a1_off + p];
                    let av2 = s_a[a2_off + p];
                    let av3 = s_a[a3_off + p];
                    let bv0 = s_b[b0_off + p];
                    let bv1 = s_b[b1_off + p];
                    acc00 = fma(av0, bv0, acc00);
                    acc01 = fma(av0, bv1, acc01);
                    acc10 = fma(av1, bv0, acc10);
                    acc11 = fma(av1, bv1, acc11);
                    acc20 = fma(av2, bv0, acc20);
                    acc21 = fma(av2, bv1, acc21);
                    acc30 = fma(av3, bv0, acc30);
                    acc31 = fma(av3, bv1, acc31);
                    if comptime!(bn == 64) {
                        let bv2 = s_b[b2_off + p];
                        let bv3 = s_b[b3_off + p];
                        acc02 = fma(av0, bv2, acc02);
                        acc03 = fma(av0, bv3, acc03);
                        acc12 = fma(av1, bv2, acc12);
                        acc13 = fma(av1, bv3, acc13);
                        acc22 = fma(av2, bv2, acc22);
                        acc23 = fma(av2, bv3, acc23);
                        acc32 = fma(av3, bv2, acc32);
                        acc33 = fma(av3, bv3, acc33);
                    }
                }
                sync_cube();
                kk += 32usize;
            }
        }
        s += 1;
    }

    let r_out0 = r0 + tx;
    let r_out1 = r0 + tx + 8usize;
    let r_out2 = r0 + tx + 16usize;
    let r_out3 = r0 + tx + 24usize;
    let c0 = j0 + ty;
    let c1 = j0 + ty + 16usize;
    let c2 = j0 + ty + 32usize;
    let c3 = j0 + ty + 48usize;

    if r_out0 < n {
        if c0 < kc {
            let idx = r_out0 + c0 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc00;
            } else {
                c_out[idx] = fma(alpha, acc00, beta * c_out[idx]);
            }
        }
        if c1 < kc {
            let idx = r_out0 + c1 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc01;
            } else {
                c_out[idx] = fma(alpha, acc01, beta * c_out[idx]);
            }
        }
        if comptime!(bn == 64) {
            if c2 < kc {
                let idx = r_out0 + c2 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc02;
                } else {
                    c_out[idx] = fma(alpha, acc02, beta * c_out[idx]);
                }
            }
            if c3 < kc {
                let idx = r_out0 + c3 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc03;
                } else {
                    c_out[idx] = fma(alpha, acc03, beta * c_out[idx]);
                }
            }
        }
    }

    if r_out1 < n {
        if c0 < kc {
            let idx = r_out1 + c0 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc10;
            } else {
                c_out[idx] = fma(alpha, acc10, beta * c_out[idx]);
            }
        }
        if c1 < kc {
            let idx = r_out1 + c1 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc11;
            } else {
                c_out[idx] = fma(alpha, acc11, beta * c_out[idx]);
            }
        }
        if comptime!(bn == 64) {
            if c2 < kc {
                let idx = r_out1 + c2 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc12;
                } else {
                    c_out[idx] = fma(alpha, acc12, beta * c_out[idx]);
                }
            }
            if c3 < kc {
                let idx = r_out1 + c3 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc13;
                } else {
                    c_out[idx] = fma(alpha, acc13, beta * c_out[idx]);
                }
            }
        }
    }

    if r_out2 < n {
        if c0 < kc {
            let idx = r_out2 + c0 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc20;
            } else {
                c_out[idx] = fma(alpha, acc20, beta * c_out[idx]);
            }
        }
        if c1 < kc {
            let idx = r_out2 + c1 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc21;
            } else {
                c_out[idx] = fma(alpha, acc21, beta * c_out[idx]);
            }
        }
        if comptime!(bn == 64) {
            if c2 < kc {
                let idx = r_out2 + c2 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc22;
                } else {
                    c_out[idx] = fma(alpha, acc22, beta * c_out[idx]);
                }
            }
            if c3 < kc {
                let idx = r_out2 + c3 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc23;
                } else {
                    c_out[idx] = fma(alpha, acc23, beta * c_out[idx]);
                }
            }
        }
    }

    if r_out3 < n {
        if c0 < kc {
            let idx = r_out3 + c0 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc30;
            } else {
                c_out[idx] = fma(alpha, acc30, beta * c_out[idx]);
            }
        }
        if c1 < kc {
            let idx = r_out3 + c1 * n;
            if comptime!(beta_is_zero) {
                c_out[idx] = alpha * acc31;
            } else {
                c_out[idx] = fma(alpha, acc31, beta * c_out[idx]);
            }
        }
        if comptime!(bn == 64) {
            if c2 < kc {
                let idx = r_out3 + c2 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc32;
                } else {
                    c_out[idx] = fma(alpha, acc32, beta * c_out[idx]);
                }
            }
            if c3 < kc {
                let idx = r_out3 + c3 * n;
                if comptime!(beta_is_zero) {
                    c_out[idx] = alpha * acc33;
                } else {
                    c_out[idx] = fma(alpha, acc33, beta * c_out[idx]);
                }
            }
        }
    }
}

/// Register-tiled (`TILE_K = 4`) general `Blocked-ELL` SpMM for arbitrary `block_size`.
/// Storage buffers: 4 (`ell_col_ind`, `ell_values`, `b`, `c_out`).
#[cube(launch_unchecked)]
fn blocked_ell_spmm_general_kernel<F: Float + CubeElement>(
    ell_col_ind: &[i32],
    ell_values: &[F],
    b: &[F],
    c_out: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    ncols: u32,
    k_cols: u32,
    block_size: u32,
    max_blocks_per_row: u32,
    ell_cols: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let r = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let k0 = (CUBE_POS_Y as usize) * 4usize;
    let n = nrows as usize;
    let nc = ncols as usize;
    let kc = k_cols as usize;
    if r >= n || k0 >= kc {
        terminate!();
    }
    let bs = block_size as usize;
    let mb = max_blocks_per_row as usize;
    let ec = ell_cols as usize;
    let br = r / bs;
    let ci_base = br * mb;
    let row_base = r * ec;

    let mut a0 = F::new(0.0_f32);
    let mut a1 = F::new(0.0_f32);
    let mut a2 = F::new(0.0_f32);
    let mut a3 = F::new(0.0_f32);
    let has1 = k0 + 1 < kc;
    let has2 = k0 + 2 < kc;
    let has3 = k0 + 3 < kc;

    let mut s = 0usize;
    while s < mb {
        let bc = ell_col_ind[ci_base + s];
        if bc >= 0i32 {
            let col0 = (bc as usize) * bs;
            let vbase = row_base + s * bs;
            let mut lc = 0usize;
            while lc < bs && col0 + lc < nc {
                let v = ell_values[vbase + lc];
                let cu = col0 + lc;
                a0 += v * b[cu + k0 * nc];
                if has1 {
                    a1 += v * b[cu + (k0 + 1) * nc];
                }
                if has2 {
                    a2 += v * b[cu + (k0 + 2) * nc];
                }
                if has3 {
                    a3 += v * b[cu + (k0 + 3) * nc];
                }
                lc += 1;
            }
        }
        s += 1;
    }

    let i0 = r + k0 * n;
    if beta == F::new(0.0_f32) {
        c_out[i0] = alpha * a0;
        if has1 {
            c_out[r + (k0 + 1) * n] = alpha * a1;
        }
        if has2 {
            c_out[r + (k0 + 2) * n] = alpha * a2;
        }
        if has3 {
            c_out[r + (k0 + 3) * n] = alpha * a3;
        }
    } else {
        c_out[i0] = alpha * a0 + beta * c_out[i0];
        if has1 {
            let i1 = r + (k0 + 1) * n;
            c_out[i1] = alpha * a1 + beta * c_out[i1];
        }
        if has2 {
            let i2 = r + (k0 + 2) * n;
            c_out[i2] = alpha * a2 + beta * c_out[i2];
        }
        if has3 {
            let i3 = r + (k0 + 3) * n;
            c_out[i3] = alpha * a3 + beta * c_out[i3];
        }
    }
}

/// Converts a device [`CsrMatrix`] into a [`BlockedEllMatrix`] with dense block dimension
/// `block_size`.
///
/// The host determines the sorted set of active block columns per block row and allocates
/// `ell_col_ind` (padded with `-1`) and zero-initialized row-major `ell_values`, then a GPU
/// scatter kernel populates `ell_values` via binary search over each block row's sorted
/// block-column prefix. Matrix dimensions do not need to be exact multiples of `block_size`;
/// partial boundary blocks are zero-padded.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Source device CSR matrix of shape `m × n`.
/// - `block_size`: Dense square block dimension `b >= 1` (`ellBlockSize`).
///
/// # Returns
/// A GPU-resident [`BlockedEllMatrix`] representing `a`.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `block_size == 0`.
/// - [`LibreSparseError::DeviceError`] if reading the CSR sparsity pattern to the host fails.
///
/// # References
/// - N. Bell and M. Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC '09.
pub fn csr_to_blocked_ell<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
    block_size: usize,
) -> Result<BlockedEllMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_to_blocked_ell")?;
    if block_size == 0 {
        return Err(LibreSparseError::InvalidConfig(
            "csr_to_blocked_ell: block_size must be >= 1".into(),
        ));
    }
    let nrows = a.nrows();
    let ncols = a.ncols();
    let num_block_rows = nrows.div_ceil(block_size);
    let num_block_cols = ncols.div_ceil(block_size);
    if nrows == 0 || ncols == 0 {
        return Ok(BlockedEllMatrix {
            nrows,
            ncols,
            block_size,
            num_block_rows,
            num_block_cols,
            max_blocks_per_row: 0,
            ell_cols: 0,
            nnz_blocks: 0,
            ell_col_ind: DeviceVec::from_slice(client, &[-1i32]),
            ell_values: DeviceVec::zeros(client, 1),
        });
    }

    let (rp, ci) = a.pattern_to_host(client)?;
    let mut blk_sets: Vec<BTreeSet<i32>> = vec![BTreeSet::new(); num_block_rows];
    for r in 0..nrows {
        let br = r / block_size;
        let rs = rp[r] as usize;
        let re = rp[r + 1] as usize;
        for &col in &ci[rs..re] {
            blk_sets[br].insert(col / (block_size as i32));
        }
    }

    let max_blocks_per_row = blk_sets.iter().map(BTreeSet::len).max().unwrap_or(0);
    let ell_cols = max_blocks_per_row * block_size;
    let mut ell_col_ind_host = vec![-1i32; num_block_rows * max_blocks_per_row];
    let mut nnz_blocks = 0usize;
    for (br, set) in blk_sets.iter().enumerate() {
        for (slot, &bc) in set.iter().enumerate() {
            ell_col_ind_host[br * max_blocks_per_row + slot] = bc;
            nnz_blocks += 1;
        }
    }

    let ell_col_ind = if ell_col_ind_host.is_empty() {
        DeviceVec::from_slice(client, &[-1i32])
    } else {
        DeviceVec::from_slice(client, &ell_col_ind_host)
    };
    let val_len = num_block_rows * block_size * ell_cols;
    let ell_values = DeviceVec::<F>::zeros(client, val_len.max(1));

    if val_len > 0 && a.nnz() > 0 {
        let (cnt, dim) = grid_2d_for_threads(nrows, WORKGROUP_SIZE);
        unsafe {
            csr_to_blocked_ell_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                ell_col_ind.as_arg(),
                ell_values.as_arg(),
                nrows as u32,
                block_size as u32,
                max_blocks_per_row as u32,
                ell_cols as u32,
            );
        }
    }

    Ok(BlockedEllMatrix {
        nrows,
        ncols,
        block_size,
        num_block_rows,
        num_block_cols,
        max_blocks_per_row,
        ell_cols,
        nnz_blocks,
        ell_col_ind,
        ell_values,
    })
}

/// Converts a device [`BsrMatrix`] directly into a [`BlockedEllMatrix`] on the GPU without
/// downloading numeric block values.
///
/// Reads only the BSR block pattern `(row_ptr, col_ind)` to build the padded `ell_col_ind`
/// table, then launches a GPU copy kernel that transposes the block-by-block BSR value layout
/// into the `cuSPARSE` row-major `Blocked-ELL` layout.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Source device [`BsrMatrix`].
///
/// # Returns
/// A GPU-resident [`BlockedEllMatrix`] with the same block size, dimensions, and active block
/// count as `a`.
///
/// # Errors
/// - [`LibreSparseError::DeviceError`] if reading the BSR block pattern to the host fails.
pub fn bsr_to_blocked_ell<F: Float + CubeElement>(
    client: &Client,
    a: &BsrMatrix<F>,
) -> Result<BlockedEllMatrix<F>> {
    crate::context::require_float_support::<F>(client, "bsr_to_blocked_ell")?;
    let bs = a.block_size();
    let num_block_rows = a.num_block_rows();
    let num_block_cols = a.num_block_cols();
    let nrows = a.nrows();
    let ncols = a.ncols();
    let (rp, ci) = a.pattern_to_host(client)?;
    let max_blocks_per_row = (0..num_block_rows)
        .map(|br| (rp[br + 1] - rp[br]) as usize)
        .max()
        .unwrap_or(0);
    let ell_cols = max_blocks_per_row * bs;
    let mut ell_col_ind_host = vec![-1i32; num_block_rows * max_blocks_per_row];
    for br in 0..num_block_rows {
        let s = rp[br] as usize;
        let e = rp[br + 1] as usize;
        for (slot, &bc) in ci[s..e].iter().enumerate() {
            ell_col_ind_host[br * max_blocks_per_row + slot] = bc;
        }
    }

    let ell_col_ind = if ell_col_ind_host.is_empty() {
        DeviceVec::from_slice(client, &[-1i32])
    } else {
        DeviceVec::from_slice(client, &ell_col_ind_host)
    };
    let val_len = num_block_rows * bs * ell_cols;
    let ell_values = DeviceVec::<F>::zeros(client, val_len.max(1));

    if val_len > 0 && a.nnzb() > 0 {
        let (cnt, dim) = launch_config_1d(num_block_rows * bs);
        unsafe {
            bsr_to_blocked_ell_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                a.row_ptr_arg(),
                a.values_arg(),
                ell_values.as_arg(),
                num_block_rows as u32,
                bs as u32,
                ell_cols as u32,
            );
        }
    }

    Ok(BlockedEllMatrix {
        nrows,
        ncols,
        block_size: bs,
        num_block_rows,
        num_block_cols,
        max_blocks_per_row,
        ell_cols,
        nnz_blocks: a.nnzb(),
        ell_col_ind,
        ell_values,
    })
}

/// Converts a device [`BlockedEllMatrix`] back to a device [`CsrMatrix`], omitting exact
/// numerical zeros and sorting column indices in ascending order per row.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Source device `Blocked-ELL` matrix.
///
/// # Returns
/// A newly constructed device [`CsrMatrix`] of shape `a.nrows() × a.ncols()`.
///
/// # Errors
/// - [`LibreSparseError::DeviceError`] if downloading `ell_col_ind` or `ell_values` fails.
/// - [`LibreSparseError::InvalidCsr`] if reconstructing the resulting CSR matrix fails
///   validation.
pub fn blocked_ell_to_csr<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &BlockedEllMatrix<F>,
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "blocked_ell_to_csr")?;
    let (ci, vals) = a.to_host(client)?;
    let bs = a.block_size;
    let mb = a.max_blocks_per_row;
    let ec = a.ell_cols;
    let zero = <F as num_traits::Zero>::zero();

    let mut row_ptr = Vec::with_capacity(a.nrows + 1);
    let mut col_ind = Vec::new();
    let mut csr_vals = Vec::new();
    row_ptr.push(0i32);

    let mut row_entries: Vec<(i32, F)> = Vec::new();
    for r in 0..a.nrows {
        row_entries.clear();
        let br = r / bs;
        for s in 0..mb {
            let bc = ci[br * mb + s];
            if bc < 0 {
                continue;
            }
            let col0 = (bc as usize) * bs;
            let vbase = r * ec + s * bs;
            for lc in 0..bs {
                let col = col0 + lc;
                if col >= a.ncols {
                    break;
                }
                let v = vals[vbase + lc];
                if v != zero {
                    row_entries.push((col as i32, v));
                }
            }
        }
        row_entries.sort_unstable_by_key(|&(c, _)| c);
        for &(c, v) in &row_entries {
            col_ind.push(c);
            csr_vals.push(v);
        }
        row_ptr.push(col_ind.len() as i32);
    }

    CsrMatrix::from_host(client, a.nrows, a.ncols, &row_ptr, &col_ind, &csr_vals)
}

/// Computes the GPU `Blocked-ELL` sparse matrix-vector product `y ← α A x + β y`.
///
/// For `4 ≤ block_size ≤ 32` (with at least one block column), dispatches a shared-memory
/// cooperative kernel where `block_size` threads per block row load each `x` block into
/// shared memory once and reuse it across all `block_size` rows (cutting global `x` traffic
/// by `block_size ×`). For other block sizes, falls back to a general 1-thread-per-row
/// coalesced kernel. Respects BLAS `β == 0` overwrite semantics.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: `m × n` sparse matrix in `Blocked-ELL` format.
/// - `x`: Input device vector of length `n`.
/// - `y`: Input/output device vector of length `m` (updated in place).
/// - `alpha`: Scalar multiplier `α`.
/// - `beta`: Scalar multiplier `β` applied to prior entries of `y` (skipped when `0`).
///
/// # Returns
/// `Ok(())` after enqueuing the GPU SpMV kernel.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != a.ncols()` or
///   `y.len() != a.nrows()`.
///
/// # References
/// - N. Bell and M. Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC '09.
pub fn blocked_ell_spmv<F: Float + CubeElement>(
    client: &Client,
    a: &BlockedEllMatrix<F>,
    x: &DeviceVec<F>,
    y: &mut DeviceVec<F>,
    alpha: F,
    beta: F,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "blocked_ell_spmv")?;
    if x.len() != a.ncols {
        return Err(LibreSparseError::DimensionMismatch {
            context: "blocked_ell_spmv (x.len vs a.ncols)",
            expected: a.ncols,
            actual: x.len(),
        });
    }
    if y.len() != a.nrows {
        return Err(LibreSparseError::DimensionMismatch {
            context: "blocked_ell_spmv (y.len vs a.nrows)",
            expected: a.nrows,
            actual: y.len(),
        });
    }
    if a.nrows == 0 {
        return Ok(());
    }
    if a.block_size <= 32 && a.block_size >= 4 && a.max_blocks_per_row > 0 {
        unsafe {
            blocked_ell_spmv_smem_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(a.num_block_rows),
                CubeDim::new_1d(a.block_size as u32),
                a.ell_col_ind.as_arg(),
                a.ell_values.as_arg(),
                x.as_arg(),
                y.as_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                a.nrows as u32,
                a.ncols as u32,
                a.num_block_rows as u32,
                a.max_blocks_per_row as u32,
                a.ell_cols as u32,
                a.block_size as u32,
            );
        }
    } else {
        let (cnt, dim) = grid_2d_for_threads(a.nrows, WORKGROUP_SIZE);
        unsafe {
            blocked_ell_spmv_general_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                a.ell_col_ind.as_arg(),
                a.ell_values.as_arg(),
                x.as_arg(),
                y.as_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                a.nrows as u32,
                a.ncols as u32,
                a.block_size as u32,
                a.max_blocks_per_row as u32,
                a.ell_cols as u32,
            );
        }
    }
    Ok(())
}

/// Computes the GPU `Blocked-ELL` sparse matrix-vector product with an optional transpose:
/// `y ← α op(A) x + β y`.
///
/// For [`Transpose::NoTrans`], dispatches directly to [`blocked_ell_spmv`]. For
/// [`Transpose::Trans`], converts `a` via [`blocked_ell_to_csr`] and invokes
/// [`crate::csr_spmv_op`].
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `op`: Transpose selector ([`Transpose::NoTrans`] for `A`, [`Transpose::Trans`] for `Aᵀ`).
/// - `a`: `m × n` sparse matrix in `Blocked-ELL` format.
/// - `x`: Input device vector of length `n` (`NoTrans`) or `m` (`Trans`).
/// - `y`: Input/output device vector of length `m` (`NoTrans`) or `n` (`Trans`).
/// - `alpha`: Scalar multiplier `α`.
/// - `beta`: Scalar multiplier `β`.
///
/// # Returns
/// `Ok(())` after enqueuing the SpMV operation.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x` or `y` does not match `op(A)`.
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if `op` is
///   [`Transpose::Trans`] and converting `a` to CSR fails.
///
/// # References
/// - N. Bell and M. Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC '09.
pub fn blocked_ell_spmv_op<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: Transpose,
    a: &BlockedEllMatrix<F>,
    x: &DeviceVec<F>,
    y: &mut DeviceVec<F>,
    alpha: F,
    beta: F,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "blocked_ell_spmv_op")?;
    match op {
        Transpose::NoTrans => blocked_ell_spmv(client, a, x, y, alpha, beta),
        Transpose::Trans => {
            let csr = blocked_ell_to_csr(client, a)?;
            crate::spmm::csr_spmv_op(client, Transpose::Trans, alpha, &csr, x, beta, y)
        }
    }
}

/// Computes the GPU `Blocked-ELL` sparse-matrix times dense-matrix product
/// `C ← α A B + β C`, where `B` and `C` are column-major [`DenseMatrix`] operands.
///
/// - For `f32` (`size_of::<F>() <= 4`) with `block_size` divisible by `32` (`32`, `64`, …),
///   dispatches a full-warp-coalesced `32 × BN × 32` (`BN ∈ {32, 64}`) SMEM-tiled BLAS-3
///   block-GEMM kernel (`≤ 12.4 KB` padded SMEM, WGSL-safe, full IEEE `f32` precision).
/// - For other `block_size` divisible by `16` (`16`, `32`, `64`, …), dispatches a 100%-coalesced
///   `16 × BN × 16` (`BN ∈ {32, 64}`) shared-memory-tiled BLAS-3 block-GEMM kernel (`≤ 10.9 KB`
///   `f64` / `5.5 KB` `f32` padded SMEM, bank-conflict-free and WGSL-safe).
/// - For arbitrary block sizes, falls back to a 4-column register-tiled (`TILE_K = 4`) coalesced
///   kernel.
///
/// Respects BLAS `β == 0` overwrite semantics.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: `m × n` sparse matrix in `Blocked-ELL` format.
/// - `b`: `n × k` column-major dense input matrix.
/// - `c_out`: `m × k` column-major dense output matrix (updated in place).
/// - `alpha`: Scalar multiplier `α`.
/// - `beta`: Scalar multiplier `β` applied to prior entries of `c_out` (skipped when `0`).
///
/// # Returns
/// `Ok(())` after enqueuing the GPU SpMM kernel.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != a.ncols()`,
///   `c_out.nrows() != a.nrows()`, or `c_out.ncols() != b.ncols()`.
///
/// # References
/// - N. Bell and M. Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC '09.
pub fn blocked_ell_spmm<F: Float + CubeElement>(
    client: &Client,
    a: &BlockedEllMatrix<F>,
    b: &DenseMatrix<F>,
    c_out: &mut DenseMatrix<F>,
    alpha: F,
    beta: F,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "blocked_ell_spmm")?;
    if b.nrows() != a.ncols {
        return Err(LibreSparseError::DimensionMismatch {
            context: "blocked_ell_spmm (b.nrows vs a.ncols)",
            expected: a.ncols,
            actual: b.nrows(),
        });
    }
    if c_out.nrows() != a.nrows || c_out.ncols() != b.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "blocked_ell_spmm (c shape)",
            expected: a.nrows * b.ncols(),
            actual: c_out.nrows() * c_out.ncols(),
        });
    }
    let k = b.ncols();
    if a.nrows == 0 || k == 0 {
        return Ok(());
    }

    let beta_is_zero = beta == F::new(0.0);
    if a.block_size.is_multiple_of(32) && core::mem::size_of::<F>() <= 4 && a.max_blocks_per_row > 0
    {
        let bn = if k > 32 { 64usize } else { 32usize };
        let sub_rows_per_blk = a.block_size / 32;
        let gx = (a.num_block_rows * sub_rows_per_blk).max(1) as u32;
        let gy = k.div_ceil(bn).max(1) as u32;
        unsafe {
            blocked_ell_spmm_tiled32_bk32_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(128),
                a.ell_col_ind.as_arg(),
                a.ell_values.as_arg(),
                b.as_array_arg(),
                c_out.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                a.nrows as u32,
                a.ncols as u32,
                k as u32,
                a.block_size as u32,
                a.max_blocks_per_row as u32,
                a.ell_cols as u32,
                sub_rows_per_blk as u32,
                bn,
                beta_is_zero,
            );
        }
    } else if a.block_size.is_multiple_of(16) && a.max_blocks_per_row > 0 {
        let bm = 16usize;
        let bn = if k > 32 { 64usize } else { 32usize };
        let sub_rows_per_blk = a.block_size / bm;
        let gx = (a.num_block_rows * sub_rows_per_blk).max(1) as u32;
        let gy = k.div_ceil(bn).max(1) as u32;
        unsafe {
            blocked_ell_spmm_tiled_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(256),
                a.ell_col_ind.as_arg(),
                a.ell_values.as_arg(),
                b.as_array_arg(),
                c_out.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                a.nrows as u32,
                a.ncols as u32,
                k as u32,
                a.block_size as u32,
                a.max_blocks_per_row as u32,
                a.ell_cols as u32,
                sub_rows_per_blk as u32,
                bm,
                bn,
                beta_is_zero,
            );
        }
    } else {
        let gx = a.nrows.div_ceil(WORKGROUP_SIZE as usize).max(1) as u32;
        let gy = k.div_ceil(4).max(1) as u32;
        unsafe {
            blocked_ell_spmm_general_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.ell_col_ind.as_arg(),
                a.ell_values.as_arg(),
                b.as_array_arg(),
                c_out.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                a.nrows as u32,
                a.ncols as u32,
                k as u32,
                a.block_size as u32,
                a.max_blocks_per_row as u32,
                a.ell_cols as u32,
            );
        }
    }
    Ok(())
}

impl<F: Float + CubeElement + num_traits::Float> LinearOperator<F> for BlockedEllMatrix<F> {
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        blocked_ell_spmv(client, self, x, y, F::new(1.0), F::new(0.0))
    }

    fn apply_mat(&self, client: &Client, x: &DenseMatrix<F>, y: &mut DenseMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        blocked_ell_spmm(client, self, x, y, F::new(1.0), F::new(0.0))
    }
}
