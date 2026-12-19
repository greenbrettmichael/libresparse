//! BLAS Level-2 column-major dense matrix-vector operations (`gemv`, `trsv`).

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_sum, plane_reduce_params};
use crate::dense::{DenseMatrix, Diag, RawBuf, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceVec, MAX_GRID_BLOCKS};

/// Rows processed per workgroup in 2D K-sliced `gemv` (NoTrans).
const GEMV_NT_ROWS: usize = 32;
/// Parallel K-slices per workgroup in `gemv` (NoTrans): `32 * 8 = 256` threads.
const GEMV_NT_KSLICES: usize = 8;
/// Padded row stride (`32 + 1`) to avoid shared-memory bank conflicts.
const GEMV_NT_STRIDE: usize = GEMV_NT_ROWS + 1;

/// Block size for blocked triangular solve `trsv`.
const TRSV_BLOCK_SIZE: usize = 32;

/// Padded stride (`32 + 1`) to eliminate shared-memory bank conflicts in 32x32 tiles.
const TRSV_SMEM_STRIDE: usize = TRSV_BLOCK_SIZE + 1;

#[cube(launch_unchecked)]
fn gemv_notrans_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    a_offset: u32,
    x_offset: u32,
    y_offset: u32,
    nrows: u32,
    ncols: u32,
    lda: u32,
    #[comptime] beta_is_zero: bool,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let m = nrows as usize;
    let n = ncols as usize;
    let ldu = lda as usize;
    let a_off = a_offset as usize;
    let x_off = x_offset as usize;
    let y_off = y_offset as usize;

    let mut partials = SharedMemory::<F>::new(GEMV_NT_KSLICES * GEMV_NT_STRIDE);

    let mut block_row = (CUBE_POS_X as usize) * GEMV_NT_ROWS;
    let grid_stride = (CUBE_COUNT_X as usize) * GEMV_NT_ROWS;

    while block_row < m {
        let row = block_row + tx;
        let mut acc = F::new(0.0);

        if row < m {
            let mut col = ty;
            let mut a_idx = a_off + row + ty * ldu;
            let col_step = GEMV_NT_KSLICES * ldu;
            while col < n {
                acc += a[a_idx] * x[x_off + col];
                a_idx += col_step;
                col += GEMV_NT_KSLICES;
            }
        }

        partials[ty * GEMV_NT_STRIDE + tx] = acc;
        sync_cube();

        if ty == 0 && row < m {
            let sum = partials[tx]
                + partials[GEMV_NT_STRIDE + tx]
                + partials[2 * GEMV_NT_STRIDE + tx]
                + partials[3 * GEMV_NT_STRIDE + tx]
                + partials[4 * GEMV_NT_STRIDE + tx]
                + partials[5 * GEMV_NT_STRIDE + tx]
                + partials[6 * GEMV_NT_STRIDE + tx]
                + partials[7 * GEMV_NT_STRIDE + tx];
            let yi = y_off + row;
            if comptime!(beta_is_zero) {
                y[yi] = alpha * sum;
            } else {
                y[yi] = alpha * sum + beta * y[yi];
            }
        }
        sync_cube();

        block_row += grid_stride;
    }
}

#[cube(launch_unchecked)]
fn gemv_trans_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    a_offset: u32,
    x_offset: u32,
    y_offset: u32,
    nrows: u32,
    ncols: u32,
    lda: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] beta_is_zero: bool,
) {
    let tid = UNIT_POS_X as usize;
    let m = nrows as usize;
    let n = ncols as usize;
    let ldu = lda as usize;
    let a_off = a_offset as usize;
    let x_off = x_offset as usize;
    let y_off = y_offset as usize;

    let mut col = CUBE_POS_X as usize;
    let col_stride = CUBE_COUNT_X as usize;

    while col < n {
        let col_base = a_off + col * ldu;
        let mut acc = F::new(0.0);
        let mut row = tid;
        while row < m {
            acc += a[col_base + row] * x[x_off + row];
            row += block_size;
        }

        let sum = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
        if tid == 0 {
            let yi = y_off + col;
            if comptime!(beta_is_zero) {
                y[yi] = alpha * sum;
            } else {
                y[yi] = alpha * sum + beta * y[yi];
            }
        }

        col += col_stride;
    }
}

#[cube(launch_unchecked)]
fn trsv_block_kernel<F: Float>(
    a: &Array<F>,
    x: &mut Array<F>,
    a_offset: u32,
    x_offset: u32,
    jb: u32,
    lda: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let tid = UNIT_POS_X as usize;
    let n = jb as usize;
    let ldu = lda as usize;
    let a_off = a_offset as usize;
    let x_off = x_offset as usize;

    let mut sa = SharedMemory::<F>::new(TRSV_BLOCK_SIZE * TRSV_SMEM_STRIDE);
    let mut sx = SharedMemory::<F>::new(TRSV_BLOCK_SIZE);

    // Load op(A_kk)[row, col] into sa[col * TRSV_SMEM_STRIDE + row].
    // Thread `tid` loads row `tid` across all columns `c in 0..n`.
    if tid < n {
        sx[tid] = x[x_off + tid];
        let mut c = 0usize;
        while c < n {
            let val = if comptime!(is_trans) {
                a[a_off + c + tid * ldu]
            } else {
                a[a_off + tid + c * ldu]
            };
            sa[c * TRSV_SMEM_STRIDE + tid] = val;
            c += 1;
        }
    }
    sync_cube();

    if comptime!(is_lower) {
        let mut c = 0usize;
        while c < n {
            if comptime!(!is_unit) {
                if tid == 0 {
                    sx[c] = sx[c] / sa[c * TRSV_SMEM_STRIDE + c];
                }
                sync_cube();
            }
            let xc = sx[c];
            if tid > c && tid < n {
                sx[tid] -= sa[c * TRSV_SMEM_STRIDE + tid] * xc;
            }
            sync_cube();
            c += 1;
        }
    } else {
        let mut step = 0usize;
        while step < n {
            let c = n - 1 - step;
            if comptime!(!is_unit) {
                if tid == 0 {
                    sx[c] = sx[c] / sa[c * TRSV_SMEM_STRIDE + c];
                }
                sync_cube();
            }
            let xc = sx[c];
            if tid < c {
                sx[tid] -= sa[c * TRSV_SMEM_STRIDE + tid] * xc;
            }
            sync_cube();
            step += 1;
        }
    }

    if tid < n {
        x[x_off + tid] = sx[tid];
    }
}

/// Internal submatrix `gemv`: `y[y_off..] <- alpha * op(A[a_off..]) * x[x_off..] + beta * y[y_off..]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    nrows: usize,
    ncols: usize,
    alpha: F,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    x: RawBuf<'_>,
    x_offset: usize,
    beta: F,
    y: RawBuf<'_>,
    y_offset: usize,
) {
    let y_len = match trans {
        Transpose::NoTrans => nrows,
        Transpose::Trans => ncols,
    };
    if y_len == 0 {
        return;
    }

    let beta_is_zero = beta == F::new(0.0);

    match trans {
        Transpose::NoTrans => {
            let blocks = (nrows as u64)
                .div_ceil(GEMV_NT_ROWS as u64)
                .clamp(1, MAX_GRID_BLOCKS as u64) as u32;
            unsafe {
                gemv_notrans_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_2d(GEMV_NT_ROWS as u32, GEMV_NT_KSLICES as u32),
                    a.as_arg(),
                    x.as_arg(),
                    y.as_arg(),
                    alpha,
                    beta,
                    a_offset as u32,
                    x_offset as u32,
                    y_offset as u32,
                    nrows as u32,
                    ncols as u32,
                    lda as u32,
                    beta_is_zero,
                );
            }
        }
        Transpose::Trans => {
            let blocks = (ncols as u64).clamp(1, MAX_GRID_BLOCKS as u64) as u32;
            let (use_plane, num_warps) = plane_reduce_params(client);
            unsafe {
                gemv_trans_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    a.as_arg(),
                    x.as_arg(),
                    y.as_arg(),
                    alpha,
                    beta,
                    a_offset as u32,
                    x_offset as u32,
                    y_offset as u32,
                    nrows as u32,
                    ncols as u32,
                    lda as u32,
                    REDUCE_BLOCK_SIZE as usize,
                    use_plane,
                    num_warps,
                    beta_is_zero,
                );
            }
        }
    }
}

/// Column-major dense matrix-vector product:
/// $y \leftarrow \alpha \operatorname{op}(A) x + \beta y$.
///
/// Follows BLAS `beta == 0` overwrite semantics (does not read `y` when `beta == 0`, so NaNs in
/// uninitialized output buffers are safely overwritten).
pub fn gemv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    alpha: F,
    a: &DenseMatrix<R, F>,
    x: &DeviceVec<R, F>,
    beta: F,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    let (expected_x, expected_y) = match trans {
        Transpose::NoTrans => (a.ncols(), a.nrows()),
        Transpose::Trans => (a.nrows(), a.ncols()),
    };
    if x.len() != expected_x {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemv (x length)",
            expected: expected_x,
            actual: x.len(),
        });
    }
    if y.len() != expected_y {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemv (y length)",
            expected: expected_y,
            actual: y.len(),
        });
    }

    gemv_submatrix(
        client,
        trans,
        a.nrows(),
        a.ncols(),
        alpha,
        a.raw_buf(),
        0,
        a.ld(),
        RawBuf::new(x.handle(), x.len()),
        0,
        beta,
        RawBuf::new(y.handle(), y.len()),
        0,
    );
    Ok(())
}

/// Internal blocked `trsv` operating on an `n x n` submatrix of `A` and length-`n` slice of `x`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trsv_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    n: usize,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    x: RawBuf<'_>,
    x_offset: usize,
) {
    if n == 0 {
        return;
    }

    let op_is_lower = matches!(
        (uplo, trans),
        (Uplo::Lower, Transpose::NoTrans) | (Uplo::Upper, Transpose::Trans)
    );
    let is_trans = trans == Transpose::Trans;
    let is_unit = diag == Diag::Unit;

    if op_is_lower {
        let mut k = 0usize;
        while k < n {
            let jb = TRSV_BLOCK_SIZE.min(n - k);
            unsafe {
                trsv_block_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(TRSV_BLOCK_SIZE as u32),
                    a.as_arg(),
                    x.as_arg(),
                    (a_offset + k + k * lda) as u32,
                    (x_offset + k) as u32,
                    jb as u32,
                    lda as u32,
                    true,
                    is_trans,
                    is_unit,
                );
            }
            let rem = n - (k + jb);
            if rem > 0 {
                match trans {
                    Transpose::NoTrans => {
                        gemv_submatrix(
                            client,
                            Transpose::NoTrans,
                            rem,
                            jb,
                            F::new(-1.0),
                            a,
                            a_offset + (k + jb) + k * lda,
                            lda,
                            x,
                            x_offset + k,
                            F::new(1.0),
                            x,
                            x_offset + k + jb,
                        );
                    }
                    Transpose::Trans => {
                        gemv_submatrix(
                            client,
                            Transpose::Trans,
                            jb,
                            rem,
                            F::new(-1.0),
                            a,
                            a_offset + k + (k + jb) * lda,
                            lda,
                            x,
                            x_offset + k,
                            F::new(1.0),
                            x,
                            x_offset + k + jb,
                        );
                    }
                }
            }
            k += jb;
        }
    } else {
        let num_blocks = n.div_ceil(TRSV_BLOCK_SIZE);
        for b in (0..num_blocks).rev() {
            let k = b * TRSV_BLOCK_SIZE;
            let jb = TRSV_BLOCK_SIZE.min(n - k);
            unsafe {
                trsv_block_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(TRSV_BLOCK_SIZE as u32),
                    a.as_arg(),
                    x.as_arg(),
                    (a_offset + k + k * lda) as u32,
                    (x_offset + k) as u32,
                    jb as u32,
                    lda as u32,
                    false,
                    is_trans,
                    is_unit,
                );
            }
            if k > 0 {
                match trans {
                    Transpose::NoTrans => {
                        gemv_submatrix(
                            client,
                            Transpose::NoTrans,
                            k,
                            jb,
                            F::new(-1.0),
                            a,
                            a_offset + k * lda,
                            lda,
                            x,
                            x_offset + k,
                            F::new(1.0),
                            x,
                            x_offset,
                        );
                    }
                    Transpose::Trans => {
                        gemv_submatrix(
                            client,
                            Transpose::Trans,
                            jb,
                            k,
                            F::new(-1.0),
                            a,
                            a_offset + k,
                            lda,
                            x,
                            x_offset + k,
                            F::new(1.0),
                            x,
                            x_offset,
                        );
                    }
                }
            }
        }
    }
}

/// Blocked in-place triangular solve: solve $\operatorname{op}(A)\, x = b$, overwriting `x` with
/// the solution.
///
/// Only the triangle specified by `uplo` is accessed. When `diag == Diag::Unit`, the diagonal of
/// `A` is treated as `1.0` and is not read.
pub fn trsv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    a: &DenseMatrix<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsv (matrix A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    if x.len() != a.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsv (x length)",
            expected: a.nrows(),
            actual: x.len(),
        });
    }
    trsv_submatrix::<R, F>(
        client,
        uplo,
        trans,
        diag,
        a.nrows(),
        a.raw_buf(),
        0,
        a.ld(),
        RawBuf::new(x.handle(), x.len()),
        0,
    );
    Ok(())
}
