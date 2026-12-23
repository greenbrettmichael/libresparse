//! Specialized GPU-native sparse matrix formats: `SELL-C-σ` ([`SellCsMatrix`]) and
//! `Blocked-ELL` ([`BlockedEllMatrix`], `CUSPARSE_FORMAT_BLOCKED_ELL` parity).
//!
//! Both formats are designed for high-throughput, coalesced, low-divergence GPU `SpMV` and `SpMM`
//! on power-law graphs, unstructured FEM meshes, and block-pruned deep-learning weights across
//! CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL (`wgpu`), staying strictly within WebGPU limits
//! (`<= 8` storage buffers, `< 16 KB` shared memory, workgroup-uniform `sync_cube()`).

use std::collections::BTreeSet;

use cubecl::prelude::*;

use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::traits::LinearOperator;
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d};
use crate::bsr::BsrMatrix;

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

/// Configuration for building a [`SellCsMatrix`] (`SELL-C-σ`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SellCsConfig {
    /// Slice height `C` (default `32`, matching GPU warp width).
    pub slice_size: usize,
    /// Local row-length sorting window height `σ` (default `256`; `1` disables row permutation,
    /// `usize::MAX` sorts the entire matrix globally by descending row length).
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

/// GPU-native `SELL-C-σ` (Sliced ELLPACK) sparse matrix (`CUSPARSE_FORMAT_SLICED_ELLPACK` parity).
///
/// Rows are grouped into slices of height `C` (after optional local descending-length sorting
/// inside windows of height `σ`). Within slice `s`, entries are stored column-major at
/// `slice_offsets[s] + j * C + lane` so warp lanes perform 100%-coalesced stride-1 loads with
/// zero branch divergence across all `slice_width` iterations.
pub struct SellCsMatrix<R: Runtime, F: Float> {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    slice_size: usize,
    sigma: usize,
    num_slices: usize,
    sell_values_size: usize,
    has_perm: bool,
    slice_offsets: DeviceVec<R, i32>,
    col_ind: DeviceVec<R, i32>,
    values: DeviceVec<R, F>,
    row_perm: DeviceVec<R, i32>,
    row_perm_host: Vec<usize>,
}

impl<R: Runtime, F: Float + CubeElement> SellCsMatrix<R, F> {
    /// Number of logical rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of logical columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored structural nonzeros (excluding zero-padding).
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Slice height `C`.
    pub fn slice_size(&self) -> usize {
        self.slice_size
    }

    /// Sorting window height `σ`.
    pub fn sigma(&self) -> usize {
        self.sigma
    }

    /// Number of slices `ceil(nrows / C)`.
    pub fn num_slices(&self) -> usize {
        self.num_slices
    }

    /// Total number of allocated value/column slots across all slices (including padding).
    pub fn padded_len(&self) -> usize {
        self.sell_values_size
    }

    /// Storage fill ratio `padded_len / nnz` (`1.0` means zero padding overhead).
    pub fn fill_ratio(&self) -> f64 {
        if self.nnz == 0 {
            1.0
        } else {
            self.sell_values_size as f64 / self.nnz as f64
        }
    }

    /// Row permutation `row_perm[sorted_row] = original_row` (length `nrows`).
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm_host
    }

    /// Convert a device [`CsrMatrix`] into `SELL-C-σ` with default `C = 32, σ = 256`.
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        csr_to_sellcs_with_config(client, a, SellCsConfig::default())
    }

    /// Convert a device [`CsrMatrix`] into `SELL-C-σ` with explicit `(slice_size, sigma)`.
    pub fn from_csr_with_config(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: SellCsConfig,
    ) -> Result<Self> {
        csr_to_sellcs_with_config(client, a, config)
    }

    /// Download the `SELL-C-σ` matrix back into a CSR matrix on device.
    pub fn to_csr(&self, client: &ComputeClient<R>) -> Result<CsrMatrix<R, F>> {
        sellcs_to_csr(client, self)
    }
}

/// GPU fill kernel: packs CSR `(row_ptr, col_ind, values)` into column-major `SELL-C-σ` slices.
/// Storage buffers: 7 (`csr_rp`, `csr_ci`, `csr_vals`, `slice_offsets`, `row_perm`, `sell_ci`, `sell_vals`).
#[cube(launch_unchecked)]
fn csr_to_sellcs_kernel<F: Float + CubeElement>(
    csr_rp: &Array<i32>,
    csr_ci: &Array<i32>,
    csr_vals: &Array<F>,
    slice_offsets: &Array<i32>,
    row_perm: &Array<i32>,
    sell_ci: &mut Array<i32>,
    sell_vals: &mut Array<F>,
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
            sell_vals[dst] = F::new(0.0);
            j += 1;
        }
    } else {
        let mut j = 0usize;
        while j < width {
            let dst = base + j * c + lane;
            sell_ci[dst] = -1i32;
            sell_vals[dst] = F::new(0.0);
            j += 1;
        }
    }
}

/// Coalesced zero-divergence `SELL-C-σ` SpMV (`y <- alpha * A * x + beta * y`).
/// Storage buffers: 6 (`slice_offsets`, `sell_ci`, `sell_vals`, `row_perm`, `x`, `y`).
#[cube(launch_unchecked)]
fn sellcs_spmv_kernel<F: Float + CubeElement>(
    slice_offsets: &Array<i32>,
    sell_ci: &Array<i32>,
    sell_vals: &Array<F>,
    row_perm: &Array<i32>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows: u32,
    slice_size: u32,
    has_perm: u32,
) {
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

    let mut acc = F::new(0.0);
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
    if beta == F::new(0.0) {
        y[out_row] = alpha * acc;
    } else {
        y[out_row] = alpha * acc + beta * y[out_row];
    }
}

/// Register-tiled (`TILE_K = 4`) coalesced `SELL-C-σ` SpMM (`C <- alpha * A * B + beta * C`).
/// Storage buffers: 6 (`slice_offsets`, `sell_ci`, `sell_vals`, `row_perm`, `b`, `c_out`).
#[cube(launch_unchecked)]
fn sellcs_spmm_kernel<F: Float + CubeElement>(
    slice_offsets: &Array<i32>,
    sell_ci: &Array<i32>,
    sell_vals: &Array<F>,
    row_perm: &Array<i32>,
    b: &Array<F>,
    c_out: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows: u32,
    ncols_a: u32,
    k_cols: u32,
    slice_size: u32,
    has_perm: u32,
) {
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

    let mut a0 = F::new(0.0);
    let mut a1 = F::new(0.0);
    let mut a2 = F::new(0.0);
    let mut a3 = F::new(0.0);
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
    if beta == F::new(0.0) {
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

/// Convert a device [`CsrMatrix`] into [`SellCsMatrix`] (`SELL-C-σ`) with default `C = 32, σ = 256`.
pub fn csr_to_sellcs<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> Result<SellCsMatrix<R, F>> {
    csr_to_sellcs_with_config(client, a, SellCsConfig::default())
}

/// Convert a device [`CsrMatrix`] into [`SellCsMatrix`] (`SELL-C-σ`) with custom configuration.
pub fn csr_to_sellcs_with_config<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    config: SellCsConfig,
) -> Result<SellCsMatrix<R, F>> {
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
        total_slots = total_slots
            .checked_add(max_w * c)
            .ok_or_else(|| LibreSparseError::InvalidConfig("SELL-C-sigma buffer overflow".into()))?;
        slice_offsets_host.push(total_slots as i32);
    }

    let row_perm_i32: Vec<i32> = row_perm_host.iter().map(|&r| r as i32).collect();
    let slice_offsets = DeviceVec::from_slice(client, &slice_offsets_host);
    let row_perm = DeviceVec::from_slice(client, &row_perm_i32);
    let alloc_len = total_slots.max(1);
    let col_ind = DeviceVec::<R, i32>::uninit(client, alloc_len);
    let values = DeviceVec::<R, F>::uninit(client, alloc_len);

    if total_slots > 0 {
        let total_lanes = num_slices * c;
        let (cnt, dim) = grid_2d_for_threads(total_lanes, WORKGROUP_SIZE);
        unsafe {
            csr_to_sellcs_kernel::launch_unchecked::<F, R>(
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

/// Convert a [`SellCsMatrix`] back to a device [`CsrMatrix`] (exact non-padded structural entries).
pub fn sellcs_to_csr<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &SellCsMatrix<R, F>,
) -> Result<CsrMatrix<R, F>> {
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
    for sorted_r in 0..nrows {
        let s = sorted_r / c;
        let lane = sorted_r % c;
        let base = slice_offsets[s] as usize;
        let width = (slice_offsets[s + 1] as usize - base) / c;
        let orig_r = a.row_perm_host[sorted_r];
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

/// GPU `SELL-C-σ` SpMV: `y <- alpha * A * x + beta * y`.
pub fn sellcs_spmv<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &SellCsMatrix<R, F>,
    x: &DeviceVec<R, F>,
    y: &mut DeviceVec<R, F>,
    alpha: F,
    beta: F,
) -> Result<()> {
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
        sellcs_spmv_kernel::launch_unchecked::<F, R>(
            client,
            cnt,
            dim,
            a.slice_offsets.as_arg(),
            a.col_ind.as_arg(),
            a.values.as_arg(),
            a.row_perm.as_arg(),
            x.as_arg(),
            y.as_arg(),
            alpha,
            beta,
            a.nrows as u32,
            a.slice_size as u32,
            u32::from(a.has_perm),
        );
    }
    Ok(())
}

/// GPU `SELL-C-σ` SpMV with transpose selector (`y <- alpha * op(A) * x + beta * y`).
pub fn sellcs_spmv_op<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: Transpose,
    a: &SellCsMatrix<R, F>,
    x: &DeviceVec<R, F>,
    y: &mut DeviceVec<R, F>,
    alpha: F,
    beta: F,
) -> Result<()> {
    match op {
        Transpose::NoTrans => sellcs_spmv(client, a, x, y, alpha, beta),
        Transpose::Trans => {
            let csr = sellcs_to_csr(client, a)?;
            crate::spmm::csr_spmv_op(client, Transpose::Trans, alpha, &csr, x, beta, y)
        }
    }
}

/// GPU `SELL-C-σ` SpMM: `C <- alpha * A * B + beta * C` (`B` and `C` column-major).
pub fn sellcs_spmm<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &SellCsMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    c_out: &mut DenseMatrix<R, F>,
    alpha: F,
    beta: F,
) -> Result<()> {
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
        sellcs_spmm_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.slice_offsets.as_arg(),
            a.col_ind.as_arg(),
            a.values.as_arg(),
            a.row_perm.as_arg(),
            b.as_array_arg(),
            c_out.as_array_arg(),
            alpha,
            beta,
            a.nrows as u32,
            a.ncols as u32,
            k as u32,
            a.slice_size as u32,
            u32::from(a.has_perm),
        );
    }
    Ok(())
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> LinearOperator<R, F>
    for SellCsMatrix<R, F>
{
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        sellcs_spmv(client, self, x, y, F::new(1.0), F::new(0.0))
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        sellcs_spmm(client, self, x, y, F::new(1.0), F::new(0.0))
    }
}

// ============================================================================
// 2. Blocked-ELL (`CUSPARSE_FORMAT_BLOCKED_ELL` Parity)
// ============================================================================

/// GPU-native `Blocked-ELL` sparse matrix (`CUSPARSE_FORMAT_BLOCKED_ELL` parity).
///
/// Stores fixed `block_size × block_size` dense blocks per block row in the exact NVIDIA
/// `cuSPARSE` row-major value layout:
/// - `ell_col_ind[br * max_blocks_per_row + s]` holds the block column index (`-1` if empty).
/// - `ell_values[r * ell_cols + s * block_size + lc]` holds entry `(r, bc * block_size + lc)`,
///   where `ell_cols = max_blocks_per_row * block_size`.
pub struct BlockedEllMatrix<R: Runtime, F: Float> {
    nrows: usize,
    ncols: usize,
    block_size: usize,
    num_block_rows: usize,
    num_block_cols: usize,
    max_blocks_per_row: usize,
    ell_cols: usize,
    nnz_blocks: usize,
    ell_col_ind: DeviceVec<R, i32>,
    ell_values: DeviceVec<R, F>,
}

impl<R: Runtime, F: Float + CubeElement> BlockedEllMatrix<R, F> {
    /// Construct a [`BlockedEllMatrix`] directly from host `ell_col_ind` and row-major `ell_values`.
    pub fn from_host(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        block_size: usize,
        ell_cols: usize,
        ell_col_ind: &[i32],
        ell_values: &[F],
    ) -> Result<Self> {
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

    /// Convert a device [`CsrMatrix`] into [`BlockedEllMatrix`] with block dimension `block_size`.
    pub fn from_csr(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        block_size: usize,
    ) -> Result<Self> {
        csr_to_blocked_ell(client, a, block_size)
    }

    /// Convert a device [`BsrMatrix`] directly into [`BlockedEllMatrix`].
    pub fn from_bsr(client: &ComputeClient<R>, a: &BsrMatrix<R, F>) -> Result<Self> {
        bsr_to_blocked_ell(client, a)
    }

    /// Logical row count.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Logical column count.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Dense block dimension `block_size` (`ellBlockSize`).
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of block rows `ceil(nrows / block_size)`.
    pub fn num_block_rows(&self) -> usize {
        self.num_block_rows
    }

    /// Number of block columns `ceil(ncols / block_size)`.
    pub fn num_block_cols(&self) -> usize {
        self.num_block_cols
    }

    /// Maximum blocks stored per block row (`ell_cols / block_size`).
    pub fn max_blocks_per_row(&self) -> usize {
        self.max_blocks_per_row
    }

    /// Padded column width `ell_cols = max_blocks_per_row * block_size`.
    pub fn ell_cols(&self) -> usize {
        self.ell_cols
    }

    /// Number of active (`ell_col_ind >= 0`) blocks.
    pub fn nnz_blocks(&self) -> usize {
        self.nnz_blocks
    }

    /// Ratio of allocated block slots to active blocks (`1.0` for uniform block-sparse matrices).
    pub fn block_fill_ratio(&self) -> f64 {
        if self.nnz_blocks == 0 {
            1.0
        } else {
            (self.num_block_rows * self.max_blocks_per_row) as f64 / self.nnz_blocks as f64
        }
    }

    /// Download `ell_col_ind` and `ell_values` to host.
    pub fn to_host(&self, client: &ComputeClient<R>) -> Result<(Vec<i32>, Vec<F>)> {
        let mut ci = self.ell_col_ind.to_vec(client)?;
        let mut vals = self.ell_values.to_vec(client)?;
        ci.truncate(self.num_block_rows * self.max_blocks_per_row);
        vals.truncate(self.num_block_rows * self.block_size * self.ell_cols);
        Ok((ci, vals))
    }

    /// Convert back to a device [`CsrMatrix`] (dropping exact zeros).
    pub fn to_csr(&self, client: &ComputeClient<R>) -> Result<CsrMatrix<R, F>>
    where
        F: num_traits::Float,
    {
        blocked_ell_to_csr(client, self)
    }
}

/// GPU scatter kernel: fills row-major `BlockedEllMatrix::ell_values` from CSR using sorted
/// `ell_col_ind` per block row (binary search over `max_blocks_per_row` slots).
/// Storage buffers: 5 (`csr_rp`, `csr_ci`, `csr_vals`, `ell_col_ind`, `ell_values`).
#[cube(launch_unchecked)]
fn csr_to_blocked_ell_kernel<F: Float + CubeElement>(
    csr_rp: &Array<i32>,
    csr_ci: &Array<i32>,
    csr_vals: &Array<F>,
    ell_col_ind: &Array<i32>,
    ell_values: &mut Array<F>,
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
        while lo < hi {
            let mid = (lo + hi) / 2;
            let v = ell_col_ind[ci_base + mid];
            if v == bc {
                found = mid;
                break;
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
    bsr_rp: &Array<i32>,
    bsr_vals: &Array<F>,
    ell_values: &mut Array<F>,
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
    ell_col_ind: &Array<i32>,
    ell_values: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows: u32,
    ncols: u32,
    num_block_rows: u32,
    max_blocks_per_row: u32,
    ell_cols: u32,
    #[comptime] bs: u32,
) {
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

    let mut s_x = SharedMemory::<F>::new(bs as usize);
    let mut acc = F::new(0.0);
    let ci_base = br * mb;
    let row_base = r * ec;

    let mut s = 0usize;
    while s < mb {
        let bc = ell_col_ind[ci_base + s];
        let mut xval = F::new(0.0);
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
        if beta == F::new(0.0) {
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
    ell_col_ind: &Array<i32>,
    ell_values: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows: u32,
    ncols: u32,
    block_size: u32,
    max_blocks_per_row: u32,
    ell_cols: u32,
) {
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

    let mut acc = F::new(0.0);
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
    if beta == F::new(0.0) {
        y[r] = alpha * acc;
    } else {
        y[r] = alpha * acc + beta * y[r];
    }
}

/// SMEM-tiled BLAS-3 `Blocked-ELL` SpMM for `block_size` divisible by `16` (`C <- alpha * A * B + beta * C`).
///
/// CTA = `16 × 16` (`256` threads) computing a `16 × 32` tile of `C` (`2` columns per thread):
/// - `A` (`ell_values`, row-major), `B` (col-major), and `C` (col-major) are ALL loaded/stored
///   with 100%-coalesced stride-1 warp transactions along `tx = UNIT_POS_X % 16`.
/// - Shared memory: `s_a[16 * 17] + s_b[32 * 17]` = `6.5 KB` `f64` / `3.26 KB` `f32` (bank-conflict-free, WGSL-safe).
/// - Storage buffers: 4 (`ell_col_ind`, `ell_values`, `b`, `c_out`).
#[cube(launch_unchecked)]
fn blocked_ell_spmm_tiled16_kernel<F: Float + CubeElement>(
    ell_col_ind: &Array<i32>,
    ell_values: &Array<F>,
    b: &Array<F>,
    c_out: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows: u32,
    ncols: u32,
    k_cols: u32,
    block_size: u32,
    max_blocks_per_row: u32,
    ell_cols: u32,
    sub_rows_per_blk: u32,
) {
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

    let r0 = br * bs + sub_r * 16usize;
    let j0 = tile_j * 32usize;

    // Padded SMEM stride 17 avoids 16/32-way bank conflicts.
    let mut s_a = SharedMemory::<F>::new(16usize * 17usize);
    let mut s_b = SharedMemory::<F>::new(32usize * 17usize);

    let mut acc0 = F::new(0.0);
    let mut acc1 = F::new(0.0);
    let ci_base = br * mb;

    let mut s = 0usize;
    while s < mb {
        let bc = ell_col_ind[ci_base + s];
        if bc >= 0i32 {
            let col0 = (bc as usize) * bs;
            let mut kk = 0usize;
            while kk < bs {
                // Coalesced load of A[r0 + ty, s*bs + kk + tx]
                let ra = r0 + ty;
                s_a[ty * 17usize + tx] = if ra < n {
                    ell_values[ra * ec + s * bs + kk + tx]
                } else {
                    F::new(0.0)
                };
                // Coalesced load of B[col0 + kk + tx, j0 + ty] and B[col0 + kk + tx, j0 + ty + 16]
                let kb = col0 + kk + tx;
                let jb0 = j0 + ty;
                let jb1 = j0 + ty + 16usize;
                s_b[ty * 17usize + tx] = if kb < nc && jb0 < kc {
                    b[kb + jb0 * nc]
                } else {
                    F::new(0.0)
                };
                s_b[(ty + 16usize) * 17usize + tx] = if kb < nc && jb1 < kc {
                    b[kb + jb1 * nc]
                } else {
                    F::new(0.0)
                };
                sync_cube();

                let a_off = tx * 17usize;
                let b0_off = ty * 17usize;
                let b1_off = (ty + 16usize) * 17usize;
                let mut p = 0usize;
                while p < 16usize {
                    let av = s_a[a_off + p];
                    acc0 += av * s_b[b0_off + p];
                    acc1 += av * s_b[b1_off + p];
                    p += 1;
                }
                sync_cube();
                kk += 16usize;
            }
        }
        s += 1;
    }

    let r_out = r0 + tx;
    let c0 = j0 + ty;
    let c1 = j0 + ty + 16usize;
    if r_out < n {
        if c0 < kc {
            let idx0 = r_out + c0 * n;
            if beta == F::new(0.0) {
                c_out[idx0] = alpha * acc0;
            } else {
                c_out[idx0] = alpha * acc0 + beta * c_out[idx0];
            }
        }
        if c1 < kc {
            let idx1 = r_out + c1 * n;
            if beta == F::new(0.0) {
                c_out[idx1] = alpha * acc1;
            } else {
                c_out[idx1] = alpha * acc1 + beta * c_out[idx1];
            }
        }
    }
}

/// Register-tiled (`TILE_K = 4`) general `Blocked-ELL` SpMM for arbitrary `block_size`.
/// Storage buffers: 4 (`ell_col_ind`, `ell_values`, `b`, `c_out`).
#[cube(launch_unchecked)]
fn blocked_ell_spmm_general_kernel<F: Float + CubeElement>(
    ell_col_ind: &Array<i32>,
    ell_values: &Array<F>,
    b: &Array<F>,
    c_out: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows: u32,
    ncols: u32,
    k_cols: u32,
    block_size: u32,
    max_blocks_per_row: u32,
    ell_cols: u32,
) {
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

    let mut a0 = F::new(0.0);
    let mut a1 = F::new(0.0);
    let mut a2 = F::new(0.0);
    let mut a3 = F::new(0.0);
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
    if beta == F::new(0.0) {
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

/// Convert a device [`CsrMatrix`] into [`BlockedEllMatrix`] with dense block size `block_size`.
pub fn csr_to_blocked_ell<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    block_size: usize,
) -> Result<BlockedEllMatrix<R, F>> {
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
    let ell_values = DeviceVec::<R, F>::zeros(client, val_len.max(1));

    if val_len > 0 && a.nnz() > 0 {
        let (cnt, dim) = grid_2d_for_threads(nrows, WORKGROUP_SIZE);
        unsafe {
            csr_to_blocked_ell_kernel::launch_unchecked::<F, R>(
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

/// Convert a device [`BsrMatrix`] directly into [`BlockedEllMatrix`] on the GPU.
pub fn bsr_to_blocked_ell<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &BsrMatrix<R, F>,
) -> Result<BlockedEllMatrix<R, F>> {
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
    let ell_values = DeviceVec::<R, F>::zeros(client, val_len.max(1));

    if val_len > 0 && a.nnzb() > 0 {
        let (cnt, dim) = launch_config_1d(num_block_rows * bs);
        unsafe {
            bsr_to_blocked_ell_kernel::launch_unchecked::<F, R>(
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

/// Convert a [`BlockedEllMatrix`] back to a device [`CsrMatrix`] (omitting exact zeros).
pub fn blocked_ell_to_csr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &BlockedEllMatrix<R, F>,
) -> Result<CsrMatrix<R, F>> {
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

/// GPU `Blocked-ELL` SpMV: `y <- alpha * A * x + beta * y`.
pub fn blocked_ell_spmv<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &BlockedEllMatrix<R, F>,
    x: &DeviceVec<R, F>,
    y: &mut DeviceVec<R, F>,
    alpha: F,
    beta: F,
) -> Result<()> {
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
            blocked_ell_spmv_smem_kernel::launch_unchecked::<F, R>(
                client,
                grid_2d_for_blocks(a.num_block_rows),
                CubeDim::new_1d(a.block_size as u32),
                a.ell_col_ind.as_arg(),
                a.ell_values.as_arg(),
                x.as_arg(),
                y.as_arg(),
                alpha,
                beta,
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
            blocked_ell_spmv_general_kernel::launch_unchecked::<F, R>(
                client,
                cnt,
                dim,
                a.ell_col_ind.as_arg(),
                a.ell_values.as_arg(),
                x.as_arg(),
                y.as_arg(),
                alpha,
                beta,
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

/// GPU `Blocked-ELL` SpMV with transpose selector (`y <- alpha * op(A) * x + beta * y`).
pub fn blocked_ell_spmv_op<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: Transpose,
    a: &BlockedEllMatrix<R, F>,
    x: &DeviceVec<R, F>,
    y: &mut DeviceVec<R, F>,
    alpha: F,
    beta: F,
) -> Result<()> {
    match op {
        Transpose::NoTrans => blocked_ell_spmv(client, a, x, y, alpha, beta),
        Transpose::Trans => {
            let csr = blocked_ell_to_csr(client, a)?;
            crate::spmm::csr_spmv_op(client, Transpose::Trans, alpha, &csr, x, beta, y)
        }
    }
}

/// GPU `Blocked-ELL` SpMM: `C <- alpha * A * B + beta * C` (`B` and `C` column-major).
///
/// For `block_size` divisible by `16` (`16`, `32`, `64`, …), dispatches the 100%-coalesced
/// `16 × 32` SMEM-tiled BLAS-3 block-GEMM kernel (`6.5 KB` `f64` / `3.26 KB` `f32` SMEM).
pub fn blocked_ell_spmm<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &BlockedEllMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    c_out: &mut DenseMatrix<R, F>,
    alpha: F,
    beta: F,
) -> Result<()> {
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

    if a.block_size.is_multiple_of(16) && a.max_blocks_per_row > 0 {
        let sub_rows_per_blk = a.block_size / 16;
        let gx = (a.num_block_rows * sub_rows_per_blk).max(1) as u32;
        let gy = k.div_ceil(32).max(1) as u32;
        unsafe {
            blocked_ell_spmm_tiled16_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(256),
                a.ell_col_ind.as_arg(),
                a.ell_values.as_arg(),
                b.as_array_arg(),
                c_out.as_array_arg(),
                alpha,
                beta,
                a.nrows as u32,
                a.ncols as u32,
                k as u32,
                a.block_size as u32,
                a.max_blocks_per_row as u32,
                a.ell_cols as u32,
                sub_rows_per_blk as u32,
            );
        }
    } else {
        let gx = a.nrows.div_ceil(WORKGROUP_SIZE as usize).max(1) as u32;
        let gy = k.div_ceil(4).max(1) as u32;
        unsafe {
            blocked_ell_spmm_general_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.ell_col_ind.as_arg(),
                a.ell_values.as_arg(),
                b.as_array_arg(),
                c_out.as_array_arg(),
                alpha,
                beta,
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

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> LinearOperator<R, F>
    for BlockedEllMatrix<R, F>
{
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        blocked_ell_spmv(client, self, x, y, F::new(1.0), F::new(0.0))
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        blocked_ell_spmm(client, self, x, y, F::new(1.0), F::new(0.0))
    }
}
