//! Deterministic CSR sparse matrix-vector multiplication (`SpMV`) and fused `SpMV`-dot kernels.
//!
//! Provides bit-reproducible GPU `SpMV` for both 32-bit-index ([`CsrMatrix`]) and 64-bit-index
//! ([`CsrMatrix64`]) Compressed Sparse Row matrices across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//! Depending on row degree and hardware subgroup width, [`csr_spmv`] selects either a
//! 1-thread-per-row CSR-Scalar kernel or a coalesced sub-warp CSR-Vector kernel with fixed-order
//! butterfly reductions, avoiding floating-point atomics altogether.

use cubecl::prelude::*;

use crate::blas1::{
    DotScratch, MAX_REDUCE_BLOCKS, REDUCE_BLOCK_SIZE, block_reduce_sum, finish_reduce_sum,
    plane_reduce_params,
};
use crate::error::{LibreSparseError, Result};
use crate::traits::LinearOperator;
use crate::types::{
    CsrMatrix, CsrMatrix64, DeviceScalar, DeviceVec, MAX_GRID_BLOCKS, WORKGROUP_SIZE,
    launch_config_1d, plane_reduction_dim,
};

#[cube(launch_unchecked)]
fn csr_spmv_scalar_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nrows as usize;

    while row < limit {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;

        // Strict sequential left-to-right accumulation per row guarantees bit-identical
        // determinism across repeated runs.
        let mut acc = F::new(0.0_f32);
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
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    padded_nrows: u32,
    #[comptime] lanes: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let lanes_usize = lanes as usize;
    let rows_per_block = (CUBE_DIM_X / lanes) as usize;
    let sub_lane = (UNIT_POS_X % lanes) as usize;
    let local_row = (UNIT_POS_X / lanes) as usize;

    let mut row = (CUBE_POS_X as usize) * rows_per_block + local_row;
    let stride = (CUBE_COUNT_X as usize) * rows_per_block;
    let limit = nrows as usize;
    let padded_limit = padded_nrows as usize;

    while row < padded_limit {
        let mut acc = F::new(0.0_f32);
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
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    dot_out: &mut [F],
    nrows: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nrows as usize;

    let mut dot_acc = F::new(0.0_f32);
    while row < limit {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;

        let mut acc = F::new(0.0_f32);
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

/// Workgroup size and shared-memory capacity for CSR-Stream SpMV (`128` rows/CTA, `4 KB` f32 /
/// `8 KB` f64 SMEM — well within WebGPU's 16 KB limit while maximizing GPU occupancy).
const STREAM_WG: usize = 128;
const STREAM_CAP: usize = 1024;

/// Deterministic CSR-Stream SpMV (Greathouse & Daga, SC14): one 128-thread workgroup cooperatively
/// streams `col_ind` and `values` for 128 consecutive rows using 100% unit-stride coalesced global
/// loads into shared memory, then reduces each row strictly left-to-right (zero atomics,
/// bit-reproducible). Automatically falls back per-block if a block exceeds `STREAM_CAP` nonzeros.
#[cube(launch_unchecked)]
fn csr_spmv_stream_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tid = UNIT_POS_X as usize;
    let limit = nrows as usize;
    let row_stride = (CUBE_COUNT_X as usize) * STREAM_WG;

    let mut s_rp = Shared::<[u32]>::new_slice(STREAM_WG + 1);
    let mut s_prods = Shared::<[F]>::new_slice(STREAM_CAP);

    let mut block_row = (CUBE_POS_X as usize) * STREAM_WG;
    while block_row < limit {
        let rem = limit - block_row;
        let rows_in_blk = if rem < STREAM_WG { rem } else { STREAM_WG };

        if tid < rows_in_blk {
            s_rp[tid] = row_ptr[block_row + tid] as u32;
        }
        if tid == 0 {
            s_rp[rows_in_blk] = row_ptr[block_row + rows_in_blk] as u32;
        }
        sync_cube();

        let base_nnz = s_rp[0] as usize;
        let end_nnz = s_rp[rows_in_blk] as usize;
        let blk_nnz = end_nnz - base_nnz;

        if blk_nnz <= STREAM_CAP {
            let mut k = tid;
            while k < blk_nnz {
                let g = base_nnz + k;
                let col = col_ind[g] as usize;
                s_prods[k] = values[g] * x[col];
                k += STREAM_WG;
            }
            sync_cube();

            if tid < rows_in_blk {
                let r_start = (s_rp[tid] as usize) - base_nnz;
                let r_end = (s_rp[tid + 1] as usize) - base_nnz;
                let mut acc = F::new(0.0_f32);
                let mut j = r_start;
                while j < r_end {
                    acc += s_prods[j];
                    j += 1;
                }
                let row = block_row + tid;
                if comptime!(beta_is_zero) {
                    y[row] = alpha * acc;
                } else {
                    y[row] = alpha * acc + beta * y[row];
                }
            }
        } else if tid < rows_in_blk {
            let r_start = s_rp[tid] as usize;
            let r_end = s_rp[tid + 1] as usize;
            let mut acc = F::new(0.0_f32);
            let mut j = r_start;
            while j < r_end {
                let col = col_ind[j] as usize;
                acc = fma(values[j], x[col], acc);
                j += 1;
            }
            let row = block_row + tid;
            if comptime!(beta_is_zero) {
                y[row] = alpha * acc;
            } else {
                y[row] = alpha * acc + beta * y[row];
            }
        }

        let next_block_row = block_row + row_stride;
        if next_block_row < limit {
            sync_cube();
        }
        block_row = next_block_row;
    }
}

/// Choose sub-warp lane count for CSR-Vector SpMV, or `None` to use the 1-thread-per-row kernel.
#[inline]
fn choose_spmv_subwarp_lanes(client: &Client, nrows: usize, nnz: usize) -> Option<u32> {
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

/// Deterministic CSR sparse matrix-vector multiplication: `y ← α A x + β y`.
///
/// Computes the sparse matrix-vector product for a 0-based 32-bit-index [`CsrMatrix`] on the GPU
/// with strictly deterministic, bit-reproducible floating-point accumulation and zero float atomic
/// operations.
///
/// # Algorithm
/// The kernel dispatcher inspects the mean nonzeros per row (`avg_nnz = nnz / nrows`) and the
/// device's subgroup (warp/wavefront) shuffle width:
/// - **CSR-Scalar** (`avg_nnz < 2` or small matrices): assigns 1 thread per row with strict
///   left-to-right sequential accumulation.
/// - **CSR-Stream** (`2 ≤ avg_nnz < 8`): streams `col_ind` and `values` for 128 consecutive rows
///   with unit-stride coalesced loads into shared memory and performs deterministic left-to-right
///   row reductions.
/// - **Sub-warp CSR-Vector** (`avg_nnz ≥ 8` with subgroup width ≥ 8): assigns `lanes ∈ {8, 16, 32}`
///   consecutive threads per row to stream `col_ind` and `values` with unit-stride coalesced loads
///   and combines partial sums using a fixed-order butterfly `plane_shuffle_xor` reduction.
///
/// When `beta == 0`, `y` is overwritten without reading its prior contents, matching standard
/// BLAS/cuSPARSE semantics for uninitialized or `NaN`-containing output buffers.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `alpha`: Scalar multiplier `α` applied to `A x`.
/// - `a`: Device-resident 0-based `m × n` sparse matrix in CSR format ([`CsrMatrix`]).
/// - `x`: Input device vector of length `n = a.ncols()`.
/// - `beta`: Scalar multiplier `β` applied to the prior values of `y` (skipped when `0`).
/// - `y`: Output device vector of length `m = a.nrows()`, updated in place.
///
/// # Returns
/// `Ok(())` on success, leaving `y ← α A x + β y` on device. Returns immediately if
/// `a.nrows() == 0`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`.
///
/// # References
/// - Bell & Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC09.
/// - Greathouse & Daga (2014), *Efficient Sparse Matrix-Vector Multiplication on GPUs Using the
///   CSR Storage Format*, SC14.
/// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub fn csr_spmv<F: Float + CubeElement>(
    client: &Client,
    alpha: F,
    a: &CsrMatrix<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_spmv")?;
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
            csr_spmv_subwarp_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                x.as_array_arg(),
                y.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                nrows as u32,
                padded_nrows as u32,
                lanes,
                beta_is_zero,
            );
        }
        return Ok(());
    }

    let avg_nnz = a.nnz() / nrows;
    if nrows >= STREAM_WG && (2..=8).contains(&avg_nnz) {
        let blocks = (nrows as u64)
            .div_ceil(STREAM_WG as u64)
            .clamp(1, MAX_GRID_BLOCKS as u64) as u32;
        unsafe {
            csr_spmv_stream_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(STREAM_WG as u32),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                x.as_array_arg(),
                y.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                nrows as u32,
                beta_is_zero,
            );
        }
        return Ok(());
    }

    let (cube_count, cube_dim) = launch_config_1d(nrows);
    unsafe {
        csr_spmv_scalar_kernel::launch_unchecked::<F>(
            client,
            cube_count,
            cube_dim,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            x.as_array_arg(),
            y.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            nrows as u32,
            beta_is_zero,
        );
    }

    Ok(())
}

/// Fused CSR SpMV + inner product for square matrices: computes `y <- A * x` and `dot_out <- x^T y`
/// without re-reading `y` from device memory.
pub(crate) fn csr_spmv_and_dot<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
    x: &DeviceVec<F>,
    y: &mut DeviceVec<F>,
    dot_out: &mut DeviceScalar<F>,
    scratch: &mut DotScratch<F>,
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
            csr_spmv_and_dot_kernel::launch_unchecked::<F>(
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
        csr_spmv_and_dot_kernel::launch_unchecked::<F>(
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

/// Deterministic SpMV for 64-bit-index [`CsrMatrix64`]. Reads split little-endian `(lo, hi)` `u32`
/// pairs directly from the raw `i64` device buffers, avoiding WGSL `i64` shader restrictions when
/// `wide_index == false` (`nnz <= u32::MAX`) while supporting full 64-bit offsets on CUDA/Vulkan
/// when `wide_index == true`.
#[cube(launch_unchecked)]
fn csr_spmv_i64_kernel<F: Float + CubeElement>(
    row_ptr_u32: &[u32],
    col_ind_u32: &[u32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    #[comptime] beta_is_zero: bool,
    #[comptime] wide_index: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nrows as usize;

    while row < limit {
        let start = if comptime!(wide_index) {
            let lo = row_ptr_u32[row * 2] as u64;
            let hi = row_ptr_u32[row * 2 + 1] as u64;
            ((hi << 32u64) | lo) as usize
        } else {
            row_ptr_u32[row * 2] as usize
        };
        let end = if comptime!(wide_index) {
            let lo = row_ptr_u32[(row + 1) * 2] as u64;
            let hi = row_ptr_u32[(row + 1) * 2 + 1] as u64;
            ((hi << 32u64) | lo) as usize
        } else {
            row_ptr_u32[(row + 1) * 2] as usize
        };

        let mut acc = F::new(0.0_f32);
        let mut idx = start;
        while idx < end {
            let col = if comptime!(wide_index) {
                let lo = col_ind_u32[idx * 2] as u64;
                let hi = col_ind_u32[idx * 2 + 1] as u64;
                ((hi << 32u64) | lo) as usize
            } else {
                col_ind_u32[idx * 2] as usize
            };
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

/// Deterministic 64-bit-index CSR sparse matrix-vector multiplication: `y ← α A x + β y`.
///
/// Evaluates the sparse matrix-vector product for a 0-based 64-bit-index [`CsrMatrix64`]
/// (`i64` row pointers and column indices), supporting very large matrices whose nonzero count or
/// column dimension exceeds `u32::MAX` while remaining portable to WebGPU/WGSL.
///
/// # Algorithm
/// Launches a 1-thread-per-row CSR-Scalar kernel with strict left-to-right sequential accumulation
/// for bit-reproducible results. Device index buffers (`i64`) are read as little-endian `(lo, hi)`
/// `u32` pairs:
/// - When `a.nnz() <= u32::MAX` and `a.ncols() <= u32::MAX`, the kernel uses only the low 32-bit
///   word (`wide_index = false`), avoiding 64-bit integer instructions not supported in WGSL.
/// - When either dimension or `nnz` exceeds `u32::MAX`, the kernel reconstructs full 64-bit
///   offsets `(hi << 32) | lo` (`wide_index = true`) on CUDA/Vulkan backends.
///
/// When `beta == 0`, prior values of `y` are not read (matching BLAS/cuSPARSE overwrite semantics).
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `alpha`: Scalar multiplier `α` applied to `A x`.
/// - `a`: Device-resident 0-based `m × n` sparse matrix with 64-bit indices ([`CsrMatrix64`]).
/// - `x`: Input device vector of length `n = a.ncols()`.
/// - `beta`: Scalar multiplier `β` applied to the prior values of `y` (skipped when `0`).
/// - `y`: Output device vector of length `m = a.nrows()`, updated in place.
///
/// # Returns
/// `Ok(())` on success, updating `y ← α A x + β y` on device. Returns immediately if
/// `a.nrows() == 0`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`.
///
/// # References
/// - Bell & Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC09.
/// - Greathouse & Daga (2014), *Efficient Sparse Matrix-Vector Multiplication on GPUs Using the
///   CSR Storage Format*, SC14.
/// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub fn csr_spmv_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: F,
    a: &CsrMatrix64<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_spmv_i64")?;
    if x.len() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spmv_i64 (x vs A.ncols)",
            expected: a.ncols(),
            actual: x.len(),
        });
    }
    if y.len() != a.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spmv_i64 (y vs A.nrows)",
            expected: a.nrows(),
            actual: y.len(),
        });
    }
    if a.nrows() == 0 {
        return Ok(());
    }

    let beta_is_zero = beta == F::new(0.0);
    let wide_index = a.nnz() > u32::MAX as usize || a.ncols() > u32::MAX as usize;
    let (cc, cd) = launch_config_1d(a.nrows());
    unsafe {
        csr_spmv_i64_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.row_ptr_u32_arg(),
            a.col_ind_u32_arg(),
            a.values_arg(),
            x.as_array_arg(),
            y.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            a.nrows() as u32,
            beta_is_zero,
            wide_index,
        );
    }
    Ok(())
}

impl<F: Float + CubeElement> LinearOperator<F> for CsrMatrix<F> {
    #[inline]
    fn nrows(&self) -> usize {
        CsrMatrix::nrows(self)
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if self.nrows() != self.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LinearOperator::apply (CsrMatrix must be square)",
                expected: self.nrows(),
                actual: self.ncols(),
            });
        }
        csr_spmv(client, F::new(1.0), self, x, F::new(0.0), y)
    }

    fn apply_mat(
        &self,
        client: &Client,
        x: &crate::dense::DenseMatrix<F>,
        y: &mut crate::dense::DenseMatrix<F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        if self.nrows() != self.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LinearOperator::apply_mat (CsrMatrix must be square)",
                expected: self.nrows(),
                actual: self.ncols(),
            });
        }
        crate::spmm::csr_spmm(
            client,
            crate::descriptors::Transpose::NoTrans,
            F::new(1.0),
            self,
            x,
            F::new(0.0),
            y,
        )
    }

    #[inline]
    fn as_csr(&self) -> Option<&CsrMatrix<F>> {
        Some(self)
    }
}

impl<F: Float + CubeElement + num_traits::Float> LinearOperator<F> for CsrMatrix64<F> {
    fn nrows(&self) -> usize {
        self.nrows()
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        crate::csr64::csr_spmv_op_i64(
            client,
            crate::Transpose::NoTrans,
            F::new(1.0),
            self,
            x,
            F::new(0.0),
            y,
        )
    }
}
