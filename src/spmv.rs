//! Deterministic CSR sparse matrix-vector multiplication (SpMV).

use cubecl::prelude::*;

use crate::error::{LibreSparseError, Result};
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

#[cube(launch)]
fn csr_spmv_kernel<F: Float + CubeElement>(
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

        if beta_is_zero {
            y[row] = alpha * acc;
        } else {
            y[row] = alpha * acc + beta * y[row];
        }

        row += stride;
    }
}

/// Deterministic CSR sparse matrix-vector product: `y <- alpha * A * x + beta * y`.
///
/// Uses one thread per row with fixed-order sequential accumulation over each row's non-zeros,
/// ensuring bit-reproducible results across runs. When `beta == 0`, `y` is overwritten without
/// reading its prior values (matching BLAS/cuSPARSE semantics for uninitialized or NaN outputs).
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
    if a.nrows() == 0 {
        return Ok(());
    }

    let beta_is_zero = beta == F::new(0.0);
    let (cube_count, cube_dim) = launch_config_1d(a.nrows());
    csr_spmv_kernel::launch::<F, R>(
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
        a.nrows() as u32,
        beta_is_zero,
    );

    Ok(())
}
