//! Block-Sparse Row (`BSR`) matrix container and GPU kernels (`bsr_spmv`, `bsr_spmv_op`,
//! `bsr_transpose`, `CsrMatrix <-> BsrMatrix` conversions).
//!
//! Each nonzero block has fixed size `block_size x block_size` stored in **row-major** order
//! (`values[(blk * b + r) * b + c]`), matching `CUSPARSE_DIRECTION_ROW`. This eliminates
//! `b^2 - 1` index loads per block relative to scalar CSR and integrates directly with
//! [`LinearOperator`](crate::pcg::LinearOperator) for Krylov solvers (`pcg_solve`, `gmres_solve`,
//! `bicgstab_solve`, `minres_solve`).

use core::marker::PhantomData;
use core::mem::size_of;
use std::collections::BTreeMap;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::plane_reduce_params;
use crate::dense::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::pcg::LinearOperator;
use crate::spmm::CsrTransposePlan;
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

/// GPU-resident Block-Sparse Row (BSR) matrix with fixed `block_size x block_size` row-major
/// dense micro-blocks.
#[derive(Debug)]
pub struct BsrMatrix<R: Runtime, F: Float + CubeElement> {
    num_block_rows: usize,
    num_block_cols: usize,
    block_size: usize,
    nnzb: usize,
    row_ptr: Handle,
    col_ind: Handle,
    values: Handle,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement> BsrMatrix<R, F> {
    /// Validate host 0-based BSR arrays and upload them to the GPU.
    ///
    /// - `row_ptr`: length `num_block_rows + 1`, monotonic, `row_ptr[0] == 0`,
    ///   `row_ptr[num_block_rows] == nnzb`.
    /// - `col_ind`: length `nnzb`, each in `0..num_block_cols`.
    /// - `values`: length `nnzb * block_size * block_size`, each `block_size x block_size` block
    ///   stored in row-major order.
    #[allow(clippy::too_many_arguments)]
    pub fn from_host(
        client: &ComputeClient<R>,
        num_block_rows: usize,
        num_block_cols: usize,
        block_size: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
        if block_size == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "BsrMatrix block_size must be >= 1".to_string(),
            ));
        }
        if row_ptr.len() != num_block_rows + 1 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "BSR row_ptr length {} != num_block_rows + 1 ({})",
                row_ptr.len(),
                num_block_rows + 1
            )));
        }
        if row_ptr[0] != 0 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "BSR requires row_ptr[0] == 0, got {}",
                row_ptr[0]
            )));
        }
        let nnzb = col_ind.len();
        if row_ptr[num_block_rows] as usize != nnzb {
            return Err(LibreSparseError::InvalidCsr(format!(
                "BSR row_ptr[mb] ({}) != nnzb ({nnzb})",
                row_ptr[num_block_rows]
            )));
        }
        let expected_vals = nnzb
            .checked_mul(block_size)
            .and_then(|v| v.checked_mul(block_size))
            .ok_or_else(|| LibreSparseError::InvalidCsr("BSR values length overflow".to_string()))?;
        if values.len() != expected_vals {
            return Err(LibreSparseError::InvalidCsr(format!(
                "BSR values length {} != nnzb * b^2 ({expected_vals})",
                values.len()
            )));
        }
        for i in 0..num_block_rows {
            if row_ptr[i + 1] < row_ptr[i] {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "BSR row_ptr not monotonic at block row {i}"
                )));
            }
        }
        let nb_i32 = num_block_cols as i32;
        for (idx, &c) in col_ind.iter().enumerate() {
            if c < 0 || c >= nb_i32 {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "BSR col_ind[{idx}] = {c} out of bounds [0, {num_block_cols})"
                )));
            }
        }

        let row_ptr_h = client.create_from_slice(i32::as_bytes(row_ptr));
        let col_ind_h = if col_ind.is_empty() {
            client.create_from_slice(i32::as_bytes(&[0i32]))
        } else {
            client.create_from_slice(i32::as_bytes(col_ind))
        };
        let values_h = if values.is_empty() {
            client.create_from_slice(F::as_bytes(&[F::new(0.0)]))
        } else {
            client.create_from_slice(F::as_bytes(values))
        };

        Ok(Self {
            num_block_rows,
            num_block_cols,
            block_size,
            nnzb,
            row_ptr: row_ptr_h,
            col_ind: col_ind_h,
            values: values_h,
            _marker: PhantomData,
        })
    }

    pub(crate) fn from_raw_parts_unchecked(
        num_block_rows: usize,
        num_block_cols: usize,
        block_size: usize,
        nnzb: usize,
        row_ptr: Handle,
        col_ind: Handle,
        values: Handle,
    ) -> Self {
        Self {
            num_block_rows,
            num_block_cols,
            block_size,
            nnzb,
            row_ptr,
            col_ind,
            values,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn num_block_rows(&self) -> usize {
        self.num_block_rows
    }

    #[inline]
    pub fn num_block_cols(&self) -> usize {
        self.num_block_cols
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.num_block_rows * self.block_size
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.num_block_cols * self.block_size
    }

    #[inline]
    pub fn nnzb(&self) -> usize {
        self.nnzb
    }

    #[inline]
    pub fn nnz_stored(&self) -> usize {
        self.nnzb * self.block_size * self.block_size
    }

    #[inline]
    pub fn row_ptr_handle(&self) -> &Handle {
        &self.row_ptr
    }

    #[inline]
    pub fn col_ind_handle(&self) -> &Handle {
        &self.col_ind
    }

    #[inline]
    pub fn values_handle(&self) -> &Handle {
        &self.values
    }

    #[inline]
    pub(crate) fn row_ptr_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.row_ptr.clone(), self.num_block_rows + 1) }
    }

    #[inline]
    pub(crate) fn col_ind_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.col_ind.clone(), self.nnzb.max(1)) }
    }

    #[inline]
    pub(crate) fn values_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.values.clone(), self.nnz_stored().max(1)) }
    }

    /// Download `(row_ptr, col_ind, values)` back to the host.
    pub fn to_host(&self, client: &ComputeClient<R>) -> Result<(Vec<i32>, Vec<i32>, Vec<F>)> {
        let rp_bytes = client
            .read_one(self.row_ptr.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let row_ptr = i32::from_bytes(&rp_bytes)[..self.num_block_rows + 1].to_vec();

        if self.nnzb == 0 {
            return Ok((row_ptr, Vec::new(), Vec::new()));
        }

        let ci_bytes = client
            .read_one(self.col_ind.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let col_ind = i32::from_bytes(&ci_bytes)[..self.nnzb].to_vec();

        let val_bytes = client
            .read_one(self.values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let values = F::from_bytes(&val_bytes)[..self.nnz_stored()].to_vec();

        Ok((row_ptr, col_ind, values))
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> BsrMatrix<R, F> {
    /// Convert a scalar [`CsrMatrix`] whose dimensions are divisible by `block_size` into a
    /// [`BsrMatrix`] with sorted block column indices.
    pub fn from_csr(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        block_size: usize,
    ) -> Result<Self> {
        if block_size == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "BsrMatrix::from_csr block_size must be >= 1".to_string(),
            ));
        }
        if !a.nrows().is_multiple_of(block_size) || !a.ncols().is_multiple_of(block_size) {
            return Err(LibreSparseError::InvalidConfig(format!(
                "BsrMatrix::from_csr requires nrows ({}) and ncols ({}) divisible by block_size ({block_size})",
                a.nrows(),
                a.ncols()
            )));
        }

        let mb = a.nrows() / block_size;
        let nb = a.ncols() / block_size;
        let b2 = block_size * block_size;
        let (rp, ci, vals) = a.to_host(client)?;

        let mut b_rp = Vec::with_capacity(mb + 1);
        let mut b_ci = Vec::new();
        let mut b_vals = Vec::new();
        b_rp.push(0i32);

        for br in 0..mb {
            let mut row_blocks: BTreeMap<usize, Vec<F>> = BTreeMap::new();
            for lr in 0..block_size {
                let row = br * block_size + lr;
                let s = rp[row] as usize;
                let e = rp[row + 1] as usize;
                for idx in s..e {
                    let col = ci[idx] as usize;
                    let bc = col / block_size;
                    let lc = col % block_size;
                    let blk = row_blocks
                        .entry(bc)
                        .or_insert_with(|| vec![F::new(0.0); b2]);
                    blk[lr * block_size + lc] += vals[idx];
                }
            }
            for (bc, blk) in row_blocks {
                b_ci.push(bc as i32);
                b_vals.extend_from_slice(&blk);
            }
            b_rp.push(b_ci.len() as i32);
        }

        Self::from_host(client, mb, nb, block_size, &b_rp, &b_ci, &b_vals)
    }

    /// Convert this [`BsrMatrix`] back to a scalar [`CsrMatrix`] (omitting exact zero entries).
    pub fn to_csr(&self, client: &ComputeClient<R>) -> Result<CsrMatrix<R, F>> {
        let b = self.block_size;
        let mb = self.num_block_rows;
        let (b_rp, b_ci, b_vals) = self.to_host(client)?;
        let zero = F::new(0.0);

        let mut rp = Vec::with_capacity(self.nrows() + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);

        for br in 0..mb {
            let bs = b_rp[br] as usize;
            let be = b_rp[br + 1] as usize;
            for lr in 0..b {
                for (offset, &bc_i32) in b_ci[bs..be].iter().enumerate() {
                    let blk = bs + offset;
                    let bc = bc_i32 as usize;
                    let base = blk * b * b + lr * b;
                    for lc in 0..b {
                        let v = b_vals[base + lc];
                        if v != zero {
                            ci.push((bc * b + lc) as i32);
                            vals.push(v);
                        }
                    }
                }
                rp.push(ci.len() as i32);
            }
        }

        CsrMatrix::from_host(client, self.nrows(), self.ncols(), &rp, &ci, &vals)
    }
}

// ============================================================================
// GPU Kernels
// ============================================================================

/// Deterministic BSR SpMV kernel: 1 thread per output row `out_row = brow * b + lr`.
///
/// Uses compile-time `b_const` when `b_const > 0` to unroll the inner `b`-wide dot product and
/// keep `x` slices in L1 across the `b` adjacent threads sharing each block row.
#[cube(launch_unchecked)]
fn bsr_spmv_row_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows: u32,
    b_dyn: u32,
    #[comptime] b_const: u32,
    #[comptime] beta_is_zero: bool,
) {
    let b = b_dyn as usize;
    let b2 = b * b;

    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nrows as usize;

    while row < limit {
        let brow = row / b;
        let lr = row - brow * b;
        let start = row_ptr[brow] as usize;
        let end = row_ptr[brow + 1] as usize;

        let mut acc = F::new(0.0);
        let mut blk = start;
        while blk < end {
            let x_base = (col_ind[blk] as usize) * b;
            let v_base = blk * b2 + lr * b;
            if comptime!(b_const > 0u32) {
                #[unroll]
                for c in 0..b_const {
                    let cu = c as usize;
                    acc += values[v_base + cu] * x[x_base + cu];
                }
            } else {
                let mut c = 0usize;
                while c < b {
                    acc += values[v_base + c] * x[x_base + c];
                    c += 1;
                }
            }
            blk += 1;
        }

        if comptime!(beta_is_zero) {
            y[row] = alpha * acc;
        } else {
            y[row] = alpha * acc + beta * y[row];
        }

        row += stride;
    }
}

/// Gather & transpose `b x b` row-major blocks according to a CSR block-transpose permutation:
/// `dst_vals[dst_blk * b^2 + r * b + c] = src_vals[perm[dst_blk] * b^2 + c * b + r]`.
#[cube(launch_unchecked)]
fn bsr_transpose_blocks_kernel<F: Float>(
    src_vals: &Array<F>,
    perm: &Array<u32>,
    dst_vals: &mut Array<F>,
    nnzb: u32,
    b_u32: u32,
) {
    let b = b_u32 as usize;
    let b2 = b * b;
    let total = (nnzb as usize) * b2;

    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let dst_blk = idx / b2;
        let rem = idx - dst_blk * b2;
        let r = rem / b;
        let c = rem - r * b;
        let src_blk = perm[dst_blk] as usize;
        dst_vals[idx] = src_vals[src_blk * b2 + c * b + r];
        idx += stride;
    }
}

/// Coalesced half-warp (16 threads per `4x4` block row) BSR SpMV kernel for 32-lane plane
/// backends (CUDA and Vulkan SPIR-V).
///
/// Adjacent lanes `0..16` read all 16 contiguous elements of each `4x4` row-major block with
/// 100% unit-stride coalescing, then reduce each 4-lane row group via 2 `plane_shuffle_xor`
/// instructions with zero shared memory and zero workgroup barriers.
#[cube(launch_unchecked)]
fn bsr_spmv_b4_warp_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    num_block_rows: u32,
    #[comptime] beta_is_zero: bool,
) {
    let gtid = ABSOLUTE_POS;
    let lane16 = gtid & 15usize;
    let lr = lane16 >> 2usize;
    let lc = lane16 & 3usize;
    let total_groups = ((CUBE_COUNT_X * CUBE_DIM_X) as usize) >> 4usize;
    let mb = num_block_rows as usize;

    let mut brow = gtid >> 4usize;
    while brow < mb {
        let start = row_ptr[brow] as usize;
        let end = row_ptr[brow + 1] as usize;
        let mut acc = F::new(0.0);
        let mut blk = start;
        while blk < end {
            let bc = col_ind[blk] as usize;
            acc += values[(blk << 4usize) + lane16] * x[(bc << 2usize) + lc];
            blk += 1;
        }
        acc += plane_shuffle_xor(acc, 2u32);
        acc += plane_shuffle_xor(acc, 1u32);
        if lc == 0 {
            let out_row = (brow << 2usize) + lr;
            if comptime!(beta_is_zero) {
                y[out_row] = alpha * acc;
            } else {
                y[out_row] = alpha * acc + beta * y[out_row];
            }
        }
        brow += total_groups;
    }
}

/// Deterministic BSR matrix-vector multiplication: $y \leftarrow \alpha A x + \beta y$.
pub fn bsr_spmv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: F,
    a: &BsrMatrix<R, F>,
    x: &DeviceVec<R, F>,
    beta: F,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    if x.len() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bsr_spmv (x vs A.ncols)",
            expected: a.ncols(),
            actual: x.len(),
        });
    }
    if y.len() != a.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bsr_spmv (y vs A.nrows)",
            expected: a.nrows(),
            actual: y.len(),
        });
    }
    let nrows = a.nrows();
    if nrows == 0 {
        return Ok(());
    }

    let b = a.block_size();
    let beta_is_zero = beta == F::new(0.0);
    let (use_plane, _) = plane_reduce_params(client);

    if b == 4 && use_plane {
        let total_threads = a.num_block_rows() * 16;
        let (cc, cd) = launch_config_1d(total_threads);
        unsafe {
            bsr_spmv_b4_warp_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                x.as_array_arg(),
                y.as_array_arg(),
                alpha,
                beta,
                a.num_block_rows() as u32,
                beta_is_zero,
            );
        }
        return Ok(());
    }

    let b_const = match b {
        1 | 2 | 3 | 4 | 6 | 8 | 9 => b as u32,
        _ => 0u32,
    };
    let (cc, cd) = launch_config_1d(nrows);

    unsafe {
        bsr_spmv_row_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            x.as_array_arg(),
            y.as_array_arg(),
            alpha,
            beta,
            nrows as u32,
            b as u32,
            b_const,
            beta_is_zero,
        );
    }
    Ok(())
}

/// Deterministic GPU BSR transpose: computes $A^T$ in BSR format with sorted block columns and
/// transposed `b x b` blocks.
pub fn bsr_transpose<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &BsrMatrix<R, F>,
) -> Result<BsrMatrix<R, F>> {
    let mb = a.num_block_rows();
    let nb = a.num_block_cols();
    let b = a.block_size();
    let nnzb = a.nnzb();

    // Reuse our 1-pass deterministic GPU CSR transpose plan on the block sparsity structure.
    let dummy_vals = client.empty(nnzb.max(1) * size_of::<f32>());
    let block_csr = CsrMatrix::<R, f32>::from_raw_parts_unchecked(
        mb,
        nb,
        nnzb,
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        dummy_vals,
    );
    let plan = CsrTransposePlan::analyze(client, &block_csr);

    let dst_vals = client.empty(a.nnz_stored().max(1) * size_of::<F>());
    if nnzb > 0 {
        let total = nnzb * b * b;
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            bsr_transpose_blocks_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a.values_arg(),
                plan.perm_arg(),
                ArrayArg::from_raw_parts(dst_vals.clone(), total),
                nnzb as u32,
                b as u32,
            );
        }
    }

    Ok(BsrMatrix::from_raw_parts_unchecked(
        nb,
        mb,
        b,
        nnzb,
        plan.row_ptr_handle().clone(),
        plan.col_ind_handle().clone(),
        dst_vals,
    ))
}

/// Deterministic BSR SpMV supporting both [`Transpose::NoTrans`] and [`Transpose::Trans`]:
/// $y \leftarrow \alpha \operatorname{op}(A) x + \beta y$.
pub fn bsr_spmv_op<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    alpha: F,
    a: &BsrMatrix<R, F>,
    x: &DeviceVec<R, F>,
    beta: F,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    match trans {
        Transpose::NoTrans => bsr_spmv(client, alpha, a, x, beta, y),
        Transpose::Trans => {
            let at = bsr_transpose(client, a)?;
            bsr_spmv(client, alpha, &at, x, beta, y)
        }
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> LinearOperator<R, F>
    for BsrMatrix<R, F>
{
    fn nrows(&self) -> usize {
        self.nrows()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        bsr_spmv(client, F::new(1.0), self, x, F::new(0.0), y)
    }
}
