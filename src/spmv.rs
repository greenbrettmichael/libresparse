//! Deterministic CSR sparse matrix-vector multiplication (SpMV) and fused SpMV-dot.

use cubecl::prelude::*;

use crate::blas1::{
    DotScratch, MAX_REDUCE_BLOCKS, REDUCE_BLOCK_SIZE, block_reduce_sum, finish_reduce_sum,
    plane_reduce_params,
};
use crate::error::{LibreSparseError, Result};
use crate::types::{
    CsrMatrix, DeviceScalar, DeviceVec, MAX_GRID_BLOCKS, WORKGROUP_SIZE, launch_config_1d,
    plane_reduction_dim,
};

#[cube(launch_unchecked)]
fn csr_spmv_scalar_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows: u32,
    #[comptime] beta_is_zero: bool,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nrows as usize;

    while row < limit {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;

        // Strict sequential left-to-right accumulation per row guarantees bit-identical
        // determinism across repeated runs.
        let mut acc = F::new(0.0);
        let mut idx = start;
        while idx < end {
            let col = col_ind[idx] as usize;
            acc += values[idx] * x[col];
            idx += 1;
        }

        if comptime!(beta_is_zero) {
            y[row] = alpha * acc;
        } else {
            y[row] = alpha * acc + beta * y[row];
        }

        row += stride;
    }
}

/// Deterministic sub-warp CSR-Vector SpMV: assigns `lanes` consecutive threads per row
/// (`lanes` in {4, 8, 16, 32}) for coalesced `col_ind`/`values` loads and fixed-order
/// butterfly `plane_shuffle_xor` reduction.
#[cube(launch_unchecked)]
fn csr_spmv_subwarp_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows: u32,
    padded_nrows: u32,
    #[comptime] lanes: u32,
    #[comptime] beta_is_zero: bool,
) {
    let lanes_usize = lanes as usize;
    let rows_per_block = (CUBE_DIM_X / lanes) as usize;
    let sub_lane = (UNIT_POS_X % lanes) as usize;
    let local_row = (UNIT_POS_X / lanes) as usize;

    let mut row = (CUBE_POS_X as usize) * rows_per_block + local_row;
    let stride = (CUBE_COUNT_X as usize) * rows_per_block;
    let limit = nrows as usize;
    let padded_limit = padded_nrows as usize;

    while row < padded_limit {
        let mut acc = F::new(0.0);
        if row < limit {
            let start = row_ptr[row] as usize;
            let end = row_ptr[row + 1] as usize;
            let mut idx = start + sub_lane;
            while idx < end {
                let col = col_ind[idx] as usize;
                acc += values[idx] * x[col];
                idx += lanes_usize;
            }
        }

        // Uniform butterfly reduction across the `lanes` threads owning each row.
        if comptime!(lanes >= 32) {
            acc += plane_shuffle_xor(acc, 16u32);
        }
        if comptime!(lanes >= 16) {
            acc += plane_shuffle_xor(acc, 8u32);
        }
        if comptime!(lanes >= 8) {
            acc += plane_shuffle_xor(acc, 4u32);
        }
        if comptime!(lanes >= 4) {
            acc += plane_shuffle_xor(acc, 2u32);
        }
        if comptime!(lanes >= 2) {
            acc += plane_shuffle_xor(acc, 1u32);
        }

        if row < limit && sub_lane == 0 {
            if comptime!(beta_is_zero) {
                y[row] = alpha * acc;
            } else {
                y[row] = alpha * acc + beta * y[row];
            }
        }

        row += stride;
    }
}

/// Fused CSR SpMV + inner product: computes `y <- A * x` and reduces `x^T y` per workgroup.
#[cube(launch_unchecked)]
fn csr_spmv_and_dot_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    dot_out: &mut Array<F>,
    nrows: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nrows as usize;

    let mut dot_acc = F::new(0.0);
    while row < limit {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;

        let mut acc = F::new(0.0);
        let mut idx = start;
        while idx < end {
            let col = col_ind[idx] as usize;
            acc += values[idx] * x[col];
            idx += 1;
        }

        y[row] = acc;
        dot_acc += x[row] * acc;
        row += stride;
    }

    let total = block_reduce_sum::<F>(dot_acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        dot_out[CUBE_POS_X as usize] = total;
    }
}

/// Choose sub-warp lane count for CSR-Vector SpMV, or `None` to use the 1-thread-per-row kernel.
#[inline]
fn choose_spmv_subwarp_lanes<R: Runtime>(
    client: &ComputeClient<R>,
    nrows: usize,
    nnz: usize,
) -> Option<u32> {
    let plane_dim = plane_reduction_dim(client)?;
    if nrows == 0 || nnz == 0 {
        return None;
    }
    let avg_nnz = nnz / nrows;
    let lanes = if avg_nnz >= 24 && plane_dim >= 32 {
        32
    } else if avg_nnz >= 12 && plane_dim >= 16 {
        16
    } else if avg_nnz >= 8 && plane_dim >= 8 {
        8
    } else {
        return None;
    };
    Some(lanes)
}

/// Deterministic CSR sparse matrix-vector product: `y <- alpha * A * x + beta * y`.
///
/// Uses fixed-order per-row accumulation (1-thread-per-row for L2-resident/short-row matrices
/// and coalesced sub-warp CSR-Vector with deterministic butterfly reduction for wider or
/// DRAM-bound matrices), ensuring bit-reproducible results across runs. When `beta == 0`, `y`
/// is overwritten without reading its prior values (matching BLAS/cuSPARSE semantics for
/// uninitialized or NaN outputs).
pub fn csr_spmv<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    alpha: F,
    a: &CsrMatrix<R, F>,
    x: &DeviceVec<R, F>,
    beta: F,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    if x.len() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spmv (x vs A.ncols)",
            expected: a.ncols(),
            actual: x.len(),
        });
    }
    if y.len() != a.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spmv (y vs A.nrows)",
            expected: a.nrows(),
            actual: y.len(),
        });
    }
    let nrows = a.nrows();
    if nrows == 0 {
        return Ok(());
    }

    let beta_is_zero = beta == F::new(0.0);

    if let Some(lanes) = choose_spmv_subwarp_lanes(client, nrows, a.nnz()) {
        let rows_per_block = (WORKGROUP_SIZE / lanes) as usize;
        let blocks = (nrows as u64)
            .div_ceil(rows_per_block as u64)
            .clamp(1, MAX_GRID_BLOCKS as u64) as u32;
        let padded_nrows = nrows.div_ceil(rows_per_block) * rows_per_block;
        unsafe {
            csr_spmv_subwarp_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                x.as_array_arg(),
                y.as_array_arg(),
                alpha,
                beta,
                nrows as u32,
                padded_nrows as u32,
                lanes,
                beta_is_zero,
            );
        }
        return Ok(());
    }

    let (cube_count, cube_dim) = launch_config_1d(nrows);
    unsafe {
        csr_spmv_scalar_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            x.as_array_arg(),
            y.as_array_arg(),
            alpha,
            beta,
            nrows as u32,
            beta_is_zero,
        );
    }

    Ok(())
}

/// Fused CSR SpMV + inner product for square matrices: computes `y <- A * x` and `dot_out <- x^T y`
/// without re-reading `y` from device memory.
pub(crate) fn csr_spmv_and_dot<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    x: &DeviceVec<R, F>,
    y: &mut DeviceVec<R, F>,
    dot_out: &mut DeviceScalar<R, F>,
    scratch: &mut DotScratch<R, F>,
) -> Result<()> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spmv_and_dot (CsrMatrix must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    if x.len() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spmv_and_dot (x vs A.ncols)",
            expected: a.ncols(),
            actual: x.len(),
        });
    }
    if y.len() != a.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spmv_and_dot (y vs A.nrows)",
            expected: a.nrows(),
            actual: y.len(),
        });
    }
    let nrows = a.nrows();
    if nrows == 0 {
        dot_out.set(client, F::new(0.0));
        return Ok(());
    }

    let block_size = REDUCE_BLOCK_SIZE as usize;
    let (use_plane, num_warps) = plane_reduce_params(client);

    let blocks = (nrows as u64)
        .div_ceil(REDUCE_BLOCK_SIZE as u64)
        .clamp(1, MAX_REDUCE_BLOCKS as u64) as u32;

    if blocks == 1 {
        unsafe {
            csr_spmv_and_dot_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                x.as_array_arg(),
                y.as_array_arg(),
                dot_out.as_array_arg(),
                nrows as u32,
                block_size,
                use_plane,
                num_warps,
            );
        }
        return Ok(());
    }

    scratch.ensure_capacity(client, blocks as usize);
    unsafe {
        csr_spmv_and_dot_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            x.as_array_arg(),
            y.as_array_arg(),
            scratch.buf_a.as_array_arg(),
            nrows as u32,
            block_size,
            use_plane,
            num_warps,
        );
    }
    finish_reduce_sum(client, blocks as usize, dot_out, scratch);
    Ok(())
}
