//! Block-Sparse Row (`BSR`) matrix container and GPU kernels:
//! - SpMV & transpose ([`bsr_spmv`], [`bsr_spmv_op`], [`bsr_transpose`],
//!   [`BsrMatrix::from_csr`], [`BsrMatrix::to_csr`])
//! - BSR × Dense SpMM ([`bsr_spmm`])
//! - Level-scheduled GPU BSR triangular solve ([`BsrTriangularAnalysis`], [`bsr_sptrsv`])
//! - Wavefront GPU block incomplete-factorization preconditioners
//!   ([`BsrIc0Preconditioner`], [`BsrIlu0Preconditioner`])
//! - Deterministic GPU BSR × BSR SpGEMM & Gram product ([`BsrSpgemmPlan`], [`bsr_spgemm`],
//!   [`bsr_gram`])
//!
//! Each nonzero block has fixed size `b × b` (`b = block_size`) stored in **row-major** order
//! (`values[(blk * b + r) * b + c]`), matching `CUSPARSE_DIRECTION_ROW`. Grouping coupled
//! degrees of freedom (such as 3D displacement fields, 6-DOF rigid-body poses, or multi-species
//! CFD state vectors) into dense micro-blocks amortizes column-index fetches by a factor of
//! `b²`, enables register-unrolled micro-kernels, and integrates directly with
//! [`LinearOperator`] and [`Preconditioner`].
//!
//! # References
//! - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
//! - N. Bell and M. Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
//!   Throughput-Oriented Processors*, SC '09.
//! - F. G. Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and
//!   Permuted Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
//! - M. Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the
//!   Preconditioned Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.

use core::marker::PhantomData;
use core::mem::size_of;
use std::collections::BTreeMap;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::plane_reduce_params;
use crate::dense::DenseMatrix;
use crate::descriptors::{Diag, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::spgemm::csr_spgemm;
use crate::spmm::CsrTransposePlan;
use crate::traits::{LinearOperator, Preconditioner};
use crate::types::{
    CsrMatrix, DeviceVec, MAX_GRID_BLOCKS, WORKGROUP_SIZE, launch_config_1d,
    max_fused_workgroup_size,
};

/// GPU-resident Block-Sparse Row (`BSR`) matrix with fixed `b × b` row-major dense
/// micro-blocks.
///
/// Commonly used for multi-DOF finite-element mechanics (`b = 3` for 3D elasticity, `b = 4`
/// for Stokes/Navier-Stokes, `b = 6` for structural shells/robotics poses), coupled
/// multiphysics PDEs, and block-structured normal equations. Storing one block column index
/// per `b × b` dense tile cuts index traffic by `b² ×` relative to scalar [`CsrMatrix`] and
/// exposes register-unrolled `SpMV`, `SpMM`, `SpTRSV`, `SpGEMM`, and block-incomplete
/// factorization preconditioners ([`BsrIc0Preconditioner`], [`BsrIlu0Preconditioner`]).
///
/// Implements [`LinearOperator`] so a `BsrMatrix` can be passed directly into Krylov solvers
/// such as [`crate::pcg_solve`], [`crate::gmres_solve`], and [`crate::bicgstab_solve`].
#[derive(Debug)]
pub struct BsrMatrix<F: Float + CubeElement> {
    num_block_rows: usize,
    num_block_cols: usize,
    block_size: usize,
    nnzb: usize,
    row_ptr: Handle,
    col_ind: Handle,
    values: Handle,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement> BsrMatrix<F> {
    /// Validates host 0-based BSR arrays and uploads them to the GPU.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `num_block_rows`: Number of block rows `m_b` (scalar rows = `m_b * block_size`).
    /// - `num_block_cols`: Number of block columns `n_b` (scalar columns = `n_b * block_size`).
    /// - `block_size`: Dense micro-block dimension `b >= 1`.
    /// - `row_ptr`: Monotonic block-row pointer array of length `num_block_rows + 1` with
    ///   `row_ptr[0] == 0` and `row_ptr[num_block_rows] == col_ind.len()`.
    /// - `col_ind`: Block column index array of length `nnzb`, with every entry in
    ///   `0..num_block_cols`.
    /// - `values`: Flattened dense block values of length `nnzb * block_size * block_size`,
    ///   where block `blk` is stored row-major at `values[(blk * b + r) * b + c]`.
    ///
    /// # Returns
    /// A GPU-resident [`BsrMatrix`] owning device copies of `row_ptr`, `col_ind`, and `values`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `block_size == 0`.
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr` has the wrong length, does not start at
    ///   `0`, is non-monotonic, disagrees with `col_ind.len()`, if any `col_ind` entry is out of
    ///   bounds, or if `values.len() != nnzb * block_size²` (or overflows `usize`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_host(
        client: &Client,
        num_block_rows: usize,
        num_block_cols: usize,
        block_size: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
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
            .ok_or_else(|| {
                LibreSparseError::InvalidCsr("BSR values length overflow".to_string())
            })?;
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

    /// Returns the number of block rows `m_b` (`nrows() / block_size()`).
    #[inline]
    pub fn num_block_rows(&self) -> usize {
        self.num_block_rows
    }

    /// Returns the number of block columns `n_b` (`ncols() / block_size()`).
    #[inline]
    pub fn num_block_cols(&self) -> usize {
        self.num_block_cols
    }

    /// Returns the dense square block dimension `b`.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Returns the logical scalar row count `m = num_block_rows * block_size`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.num_block_rows * self.block_size
    }

    /// Returns the logical scalar column count `n = num_block_cols * block_size`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.num_block_cols * self.block_size
    }

    /// Returns the number of stored nonzero `b × b` blocks (`nnzb`).
    #[inline]
    pub fn nnzb(&self) -> usize {
        self.nnzb
    }

    /// Returns the total number of stored scalar values `nnzb * block_size²` (including explicit
    /// zeros within stored blocks).
    #[inline]
    pub fn nnz_stored(&self) -> usize {
        self.nnzb * self.block_size * self.block_size
    }

    #[inline]
    pub(crate) fn row_ptr_handle(&self) -> &Handle {
        &self.row_ptr
    }

    #[inline]
    pub(crate) fn col_ind_handle(&self) -> &Handle {
        &self.col_ind
    }

    #[inline]
    pub(crate) fn row_ptr_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.row_ptr.clone(), self.num_block_rows + 1) }
    }

    #[inline]
    pub(crate) fn col_ind_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.col_ind.clone(), self.nnzb.max(1)) }
    }

    #[inline]
    pub(crate) fn values_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.values.clone(), self.nnz_stored().max(1)) }
    }

    /// Downloads the complete BSR representation `(row_ptr, col_ind, values)` back to the host.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    ///
    /// # Returns
    /// A tuple `(row_ptr, col_ind, values)` with lengths `num_block_rows + 1`, `nnzb`, and
    /// `nnzb * block_size²`, respectively.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if any device-to-host read fails.
    pub fn to_host(&self, client: &Client) -> Result<(Vec<i32>, Vec<i32>, Vec<F>)> {
        crate::context::require_float_support::<F>(client, "to_host")?;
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

    /// Downloads only the block sparsity pattern `(row_ptr, col_ind)` to the host without
    /// transferring the numeric block values.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    ///
    /// # Returns
    /// A tuple `(row_ptr, col_ind)` of lengths `num_block_rows + 1` and `nnzb`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading `row_ptr` or `col_ind` fails.
    pub fn pattern_to_host(&self, client: &Client) -> Result<(Vec<i32>, Vec<i32>)> {
        crate::context::require_float_support::<F>(client, "pattern_to_host")?;
        let rp_bytes = client
            .read_one(self.row_ptr.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let row_ptr = i32::from_bytes(&rp_bytes)[..self.num_block_rows + 1].to_vec();
        if self.nnzb == 0 {
            return Ok((row_ptr, Vec::new()));
        }
        let ci_bytes = client
            .read_one(self.col_ind.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let col_ind = i32::from_bytes(&ci_bytes)[..self.nnzb].to_vec();
        Ok((row_ptr, col_ind))
    }

    /// Replaces the numeric block values from a host slice while preserving the existing block
    /// sparsity structure (`row_ptr`, `col_ind`).
    ///
    /// Enables fast numeric updates between nonlinear iterations or time steps so previously
    /// analyzed plans ([`BsrTriangularAnalysis`], [`BsrSpgemmPlan`]) and preconditioner
    /// symbolic schedules ([`BsrIc0Preconditioner::refactorize`],
    /// [`BsrIlu0Preconditioner::refactorize`]) can be reused without re-analysis.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `values`: Replacement row-major block values of length `nnzb * block_size²`.
    ///
    /// # Returns
    /// `Ok(())` after uploading the replacement values to the device.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `values.len() != self.nnz_stored()`.
    pub fn update_values(&mut self, client: &Client, values: &[F]) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        let expected = self.nnz_stored();
        if values.len() != expected {
            return Err(LibreSparseError::InvalidCsr(format!(
                "BsrMatrix::update_values length {} != nnzb * b^2 ({expected})",
                values.len()
            )));
        }
        if expected > 0 {
            self.values = client.create_from_slice(F::as_bytes(values));
        }
        Ok(())
    }
}

impl<F: Float + CubeElement + num_traits::Float> BsrMatrix<F> {
    /// Converts a scalar [`CsrMatrix`] whose dimensions are divisible by `block_size` into a
    /// [`BsrMatrix`] with sorted block column indices per block row.
    ///
    /// Any `b × b` tile containing at least one CSR entry becomes a stored dense row-major
    /// block (missing entries inside the block are zero-filled; duplicate coordinates are
    /// summed).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Source scalar CSR matrix with `a.nrows() % block_size == 0` and
    ///   `a.ncols() % block_size == 0`.
    /// - `block_size`: Dense block dimension `b >= 1`.
    ///
    /// # Returns
    /// A GPU-resident [`BsrMatrix`] representing `a`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `block_size == 0` or if `a.nrows()` or
    ///   `a.ncols()` is not divisible by `block_size`.
    /// - [`LibreSparseError::DeviceError`] if downloading `a` to the host fails.
    /// - [`LibreSparseError::InvalidCsr`] if constructing the resulting BSR matrix fails
    ///   validation.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>, block_size: usize) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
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

    /// Converts this [`BsrMatrix`] back to a scalar [`CsrMatrix`], omitting exact numerical
    /// zero entries inside blocks.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    ///
    /// # Returns
    /// A GPU-resident scalar [`CsrMatrix`] of shape `self.nrows() × self.ncols()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if downloading the BSR arrays to the host fails.
    /// - [`LibreSparseError::InvalidCsr`] if reconstructing the resulting CSR matrix fails
    ///   validation.
    pub fn to_csr(&self, client: &Client) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_csr")?;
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
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows: u32,
    b_dyn: u32,
    #[comptime] b_const: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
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

        let mut acc = F::new(0.0_f32);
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
    src_vals: &[F],
    perm: &[u32],
    dst_vals: &mut [F],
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
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    num_block_rows: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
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
        let mut acc = F::new(0.0_f32);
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

/// Computes the deterministic GPU BSR sparse matrix-vector product `y ← α A x + β y`.
///
/// For `block_size == 4` on 32-lane plane-capable backends (CUDA and Vulkan SPIR-V), dispatches
/// a coalesced half-warp kernel (16 threads per `4 × 4` block row) that reads all 16 contiguous
/// block elements with unit stride and reduces each 4-lane row group via `plane_shuffle_xor`
/// with zero shared memory. For all other block sizes and backends, dispatches a deterministic
/// 1-thread-per-row kernel with compile-time inner-loop unrolling for common block sizes
/// `b ∈ {1, 2, 3, 4, 6, 8, 9}`. Respects BLAS `β == 0` overwrite semantics.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: `m × n` [`BsrMatrix`].
/// - `x`: Input device vector of length `n`.
/// - `beta`: Scalar multiplier `β` applied to prior entries of `y` (skipped when `0`).
/// - `y`: Input/output device vector of length `m` (updated in place).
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
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
pub fn bsr_spmv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: F,
    a: &BsrMatrix<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "bsr_spmv")?;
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
            bsr_spmv_b4_warp_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                x.as_array_arg(),
                y.as_array_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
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
        bsr_spmv_row_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            x.as_array_arg(),
            y.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            nrows as u32,
            b as u32,
            b_const,
            beta_is_zero,
        );
    }
    Ok(())
}

/// Computes the deterministic GPU BSR transpose `Aᵀ` with sorted block column indices and
/// internally transposed `b × b` dense blocks.
///
/// Reuses [`CsrTransposePlan::analyze`] on the block sparsity structure to obtain the exact
/// transposed `(row_ptr, col_ind)` and gather permutation, then launches a single GPU kernel
/// that gathers and transposes each `b × b` row-major micro-block.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Source `m_b × n_b` [`BsrMatrix`] with block size `b`.
///
/// # Returns
/// A newly allocated `n_b × m_b` [`BsrMatrix`] representing `Aᵀ` with block size `b` and
/// sorted block columns per row.
///
/// # Errors
/// - [`LibreSparseError::DeviceError`] if analyzing the block-level transpose plan requires
///   a device read that fails.
///
/// # References
/// - F. G. Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and
///   Permuted Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
pub fn bsr_transpose<F: Float + CubeElement>(
    client: &Client,
    a: &BsrMatrix<F>,
) -> Result<BsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "bsr_transpose")?;
    let mb = a.num_block_rows();
    let nb = a.num_block_cols();
    let b = a.block_size();
    let nnzb = a.nnzb();

    // Reuse our 1-pass deterministic GPU CSR transpose plan on the block sparsity structure.
    let dummy_vals = client.empty(nnzb.max(1) * size_of::<f32>());
    let block_csr = CsrMatrix::<f32>::from_raw_parts_unchecked(
        mb,
        nb,
        nnzb,
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        dummy_vals,
    );
    let plan = CsrTransposePlan::analyze(client, &block_csr)?;

    let dst_vals = client.empty(a.nnz_stored().max(1) * size_of::<F>());
    if nnzb > 0 {
        let total = nnzb * b * b;
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            bsr_transpose_blocks_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.values_arg(),
                plan.perm_arg(),
                BufferArg::from_raw_parts(dst_vals.clone(), total),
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

/// Computes the deterministic GPU BSR sparse matrix-vector product with an optional transpose:
/// `y ← α op(A) x + β y`.
///
/// For [`Transpose::NoTrans`], calls [`bsr_spmv`] directly. For [`Transpose::Trans`],
/// forms `Aᵀ` via [`bsr_transpose`] and delegates to [`bsr_spmv`]. If `Aᵀ` is applied
/// repeatedly (e.g., inside least-squares Krylov solvers), precompute `bsr_transpose(client, a)`
/// once and invoke [`bsr_spmv`] on it directly to avoid repeated transpose overhead.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `trans`: Transpose selector ([`Transpose::NoTrans`] for `A`, [`Transpose::Trans`] for `Aᵀ`).
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: `m × n` [`BsrMatrix`].
/// - `x`: Input device vector of length `n` (`NoTrans`) or `m` (`Trans`).
/// - `beta`: Scalar multiplier `β`.
/// - `y`: Input/output device vector of length `m` (`NoTrans`) or `n` (`Trans`).
///
/// # Returns
/// `Ok(())` after enqueuing the GPU SpMV operation.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x` or `y` does not match `op(A)`.
/// - [`LibreSparseError::DeviceError`] if `trans` is [`Transpose::Trans`] and transposing `a`
///   fails.
///
/// # References
/// - N. Bell and M. Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC '09.
pub fn bsr_spmv_op<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    alpha: F,
    a: &BsrMatrix<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "bsr_spmv_op")?;
    match trans {
        Transpose::NoTrans => bsr_spmv(client, alpha, a, x, beta, y),
        Transpose::Trans => {
            let at = bsr_transpose(client, a)?;
            bsr_spmv(client, alpha, &at, x, beta, y)
        }
    }
}

impl<F: Float + CubeElement + num_traits::Float> LinearOperator<F> for BsrMatrix<F> {
    fn nrows(&self) -> usize {
        self.nrows()
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        bsr_spmv(client, F::new(1.0), self, x, F::new(0.0), y)
    }

    fn apply_mat(&self, client: &Client, x: &DenseMatrix<F>, y: &mut DenseMatrix<F>) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        bsr_spmm(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            self,
            x,
            F::new(0.0),
            y,
        )
    }
}

// ============================================================================
// BSR x Dense SpMM: C <- alpha * op(A) * B + beta * C
// ============================================================================

/// Register-tiled 4-column BSR SpMM kernel (column-major dense `B` and `C`).
///
/// Each thread computes 4 consecutive output columns of one scalar row `row = brow * b + lr`,
/// amortizing BSR index and block-value loads 4x with zero float atomics.
/// Helper macro to emit column-tiled BSR SpMM kernels (`col4`, `col8`, `col16`) with:
/// - Compile-time `bs` division/modulo when `b_const > 0` (`row / 4` -> shift, `row % 4` -> mask),
/// - Contiguous `b = 2, 3, 4` block-row value preloads + column-outer contiguous `B` loads so
///   PTX/SPIR-V vectorizes `values[v_base + 0..4]` and `b_mat[x_base + 0..4 + col*ldb]` into
///   128-bit `v4` loads,
/// - CTA-uniform `col0 + NC <= n` branchless fast path (zero per-column predicates in the hot loop).
macro_rules! define_bsr_spmm_coln_kernel {
    ($fn_name:ident, $nc:expr, [$(($idx:expr, $acc:ident, $valid:ident)),+]) => {
        #[cube(launch_unchecked)]
        #[allow(
            clippy::too_many_arguments,
            clippy::manual_is_multiple_of,
            unused_assignments
        )]
        fn $fn_name<F: Float + CubeElement>(
            row_ptr: &[i32],
            col_ind: &[i32],
            values: &[F],
            b_mat: &[F],
            c_mat: &mut [F],
            alpha: InputScalar,
            beta: InputScalar,
            m_u32: u32,
            n_u32: u32,
            ldb_u32: u32,
            ldc_u32: u32,
            b_dyn: u32,
            #[comptime] b_const: u32,
            #[comptime] beta_is_zero: bool,
        ) {
            let alpha = alpha.get::<F>();
            let beta = beta.get::<F>();
            let row = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
            let col0 = (CUBE_POS_Y * ($nc as u32)) as usize;
            let m = m_u32 as usize;
            let n = n_u32 as usize;
            if row >= m || col0 >= n {
                terminate!();
            }

            let mut bs = b_dyn as usize;
            let mut brow = 0usize;
            let mut lr = 0usize;
            if comptime!(b_const > 0u32) {
                bs = comptime!(b_const as usize);
                brow = row / comptime!(b_const as usize);
                lr = row - brow * comptime!(b_const as usize);
            } else {
                brow = row / bs;
                lr = row - brow * bs;
            }
            let b2 = bs * bs;
            let ldb = ldb_u32 as usize;
            let ldc = ldc_u32 as usize;
            let start = row_ptr[brow] as usize;
            let end = row_ptr[brow + 1usize] as usize;

            $(let mut $acc = F::new(0.0_f32);)+

            let b_base0 = col0 * ldb;
            let full_tile = col0 + $nc <= n;

            if full_tile {
                let mut blk = start;
                while blk < end {
                    let x_base = (col_ind[blk] as usize) * bs + b_base0;
                    let v_base = blk * b2 + lr * bs;
                    if comptime!(b_const == 4u32) {
                        let a0 = values[v_base];
                        let a1 = values[v_base + 1usize];
                        let a2 = values[v_base + 2usize];
                        let a3 = values[v_base + 3usize];
                        $(
                            let bp = x_base + ($idx as usize) * ldb;
                            $acc += a0 * b_mat[bp];
                            $acc += a1 * b_mat[bp + 1usize];
                            $acc += a2 * b_mat[bp + 2usize];
                            $acc += a3 * b_mat[bp + 3usize];
                        )+
                    } else if comptime!(b_const == 3u32) {
                        let a0 = values[v_base];
                        let a1 = values[v_base + 1usize];
                        let a2 = values[v_base + 2usize];
                        $(
                            let bp = x_base + ($idx as usize) * ldb;
                            $acc += a0 * b_mat[bp];
                            $acc += a1 * b_mat[bp + 1usize];
                            $acc += a2 * b_mat[bp + 2usize];
                        )+
                    } else if comptime!(b_const == 2u32) {
                        let a0 = values[v_base];
                        let a1 = values[v_base + 1usize];
                        $(
                            let bp = x_base + ($idx as usize) * ldb;
                            $acc += a0 * b_mat[bp];
                            $acc += a1 * b_mat[bp + 1usize];
                        )+
                    } else if comptime!(b_const > 0u32) {
                        #[unroll]
                        for lc in 0..b_const {
                            let lcu = lc as usize;
                            let av = values[v_base + lcu];
                            let kr = x_base + lcu;
                            $(
                                $acc += av * b_mat[kr + ($idx as usize) * ldb];
                            )+
                        }
                    } else {
                        let mut lc = 0usize;
                        while lc < bs {
                            let av = values[v_base + lc];
                            let kr = x_base + lc;
                            $(
                                $acc += av * b_mat[kr + ($idx as usize) * ldb];
                            )+
                            lc += 1usize;
                        }
                    }
                    blk += 1usize;
                }

                let c_base0 = row + col0 * ldc;
                if comptime!(beta_is_zero) {
                    $(
                        c_mat[c_base0 + ($idx as usize) * ldc] = alpha * $acc;
                    )+
                } else {
                    $(
                        let ci = c_base0 + ($idx as usize) * ldc;
                        c_mat[ci] = alpha * $acc + beta * c_mat[ci];
                    )+
                }
            } else {
                $(let $valid = col0 + ($idx as usize) < n;)+

                let mut blk = start;
                while blk < end {
                    let x_base = (col_ind[blk] as usize) * bs + b_base0;
                    let v_base = blk * b2 + lr * bs;
                    if comptime!(b_const == 4u32) {
                        let a0 = values[v_base];
                        let a1 = values[v_base + 1usize];
                        let a2 = values[v_base + 2usize];
                        let a3 = values[v_base + 3usize];
                        $(
                            if $valid {
                                let bp = x_base + ($idx as usize) * ldb;
                                $acc += a0 * b_mat[bp];
                                $acc += a1 * b_mat[bp + 1usize];
                                $acc += a2 * b_mat[bp + 2usize];
                                $acc += a3 * b_mat[bp + 3usize];
                            }
                        )+
                    } else if comptime!(b_const == 3u32) {
                        let a0 = values[v_base];
                        let a1 = values[v_base + 1usize];
                        let a2 = values[v_base + 2usize];
                        $(
                            if $valid {
                                let bp = x_base + ($idx as usize) * ldb;
                                $acc += a0 * b_mat[bp];
                                $acc += a1 * b_mat[bp + 1usize];
                                $acc += a2 * b_mat[bp + 2usize];
                            }
                        )+
                    } else if comptime!(b_const > 0u32) {
                        #[unroll]
                        for lc in 0..b_const {
                            let lcu = lc as usize;
                            let av = values[v_base + lcu];
                            let kr = x_base + lcu;
                            $(
                                if $valid {
                                    $acc += av * b_mat[kr + ($idx as usize) * ldb];
                                }
                            )+
                        }
                    } else {
                        let mut lc = 0usize;
                        while lc < bs {
                            let av = values[v_base + lc];
                            let kr = x_base + lc;
                            $(
                                if $valid {
                                    $acc += av * b_mat[kr + ($idx as usize) * ldb];
                                }
                            )+
                            lc += 1usize;
                        }
                    }
                    blk += 1usize;
                }

                let c_base0 = row + col0 * ldc;
                if comptime!(beta_is_zero) {
                    $(
                        if $valid {
                            c_mat[c_base0 + ($idx as usize) * ldc] = alpha * $acc;
                        }
                    )+
                } else {
                    $(
                        if $valid {
                            let ci = c_base0 + ($idx as usize) * ldc;
                            c_mat[ci] = alpha * $acc + beta * c_mat[ci];
                        }
                    )+
                }
            }
        }
    };
}

define_bsr_spmm_coln_kernel!(
    bsr_spmm_col4_kernel,
    4usize,
    [(0, acc0, v0), (1, acc1, v1), (2, acc2, v2), (3, acc3, v3)]
);

define_bsr_spmm_coln_kernel!(
    bsr_spmm_col8_kernel,
    8usize,
    [
        (0, acc0, v0),
        (1, acc1, v1),
        (2, acc2, v2),
        (3, acc3, v3),
        (4, acc4, v4),
        (5, acc5, v5),
        (6, acc6, v6),
        (7, acc7, v7)
    ]
);

define_bsr_spmm_coln_kernel!(
    bsr_spmm_col16_kernel,
    16usize,
    [
        (0, acc0, v0),
        (1, acc1, v1),
        (2, acc2, v2),
        (3, acc3, v3),
        (4, acc4, v4),
        (5, acc5, v5),
        (6, acc6, v6),
        (7, acc7, v7),
        (8, acc8, v8),
        (9, acc9, v9),
        (10, acc10, v10),
        (11, acc11, v11),
        (12, acc12, v12),
        (13, acc13, v13),
        (14, acc14, v14),
        (15, acc15, v15)
    ]
);

/// 1-column-per-thread BSR SpMM kernel (fallback for narrow `n < 4` or huge `m` grids).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bsr_spmm_col1_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    b_mat: &[F],
    c_mat: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    b_dyn: u32,
    #[comptime] b_const: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let col = CUBE_POS_Y as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    if col >= n {
        terminate!();
    }
    let mut bs = b_dyn as usize;
    if comptime!(b_const > 0u32) {
        bs = comptime!(b_const as usize);
    }
    let b2 = bs * bs;
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;
    let b_col = col * ldb;
    let c_col = col * ldc;

    let mut row = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while row < m {
        let brow = row / bs;
        let lr = row - brow * bs;
        let start = row_ptr[brow] as usize;
        let end = row_ptr[brow + 1] as usize;
        let mut acc = F::new(0.0_f32);
        let mut blk = start;
        while blk < end {
            let x_base = (col_ind[blk] as usize) * bs + b_col;
            let v_base = blk * b2 + lr * bs;
            if comptime!(b_const > 0u32) {
                #[unroll]
                for lc in 0..b_const {
                    let lcu = lc as usize;
                    acc += values[v_base + lcu] * b_mat[x_base + lcu];
                }
            } else {
                let mut lc = 0usize;
                while lc < bs {
                    acc += values[v_base + lc] * b_mat[x_base + lc];
                    lc += 1;
                }
            }
            blk += 1;
        }
        let c_idx = row + c_col;
        if comptime!(beta_is_zero) {
            c_mat[c_idx] = alpha * acc;
        } else {
            c_mat[c_idx] = alpha * acc + beta * c_mat[c_idx];
        }
        row += stride;
    }
}

/// Computes the deterministic GPU BSR × Dense matrix-matrix multiplication:
/// `C ← α op(A) B + β C`.
///
/// Both `B` and `C` are column-major [`DenseMatrix`] operands. Strictly respects BLAS `β == 0`
/// overwrite semantics (never reads uninitialized or NaN entries of `C`).
///
/// Internally dispatches register-tiled column-batched kernels (`col16` for `n >= 16`, `col8`
/// for `n >= 8`, `col4` for `n >= 4`, and `col1` fallback for narrow `n < 4` or oversized
/// grids) with compile-time inner-loop unrolling for common block sizes
/// `b ∈ {1, 2, 3, 4, 6, 8, 9}` and contiguous block-row preloads that vectorize `b = 2, 3, 4`
/// loads. For [`Transpose::Trans`], forms `Aᵀ` via [`bsr_transpose`] before multiplying.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `trans_a`: Transpose selector ([`Transpose::NoTrans`] for `A`, [`Transpose::Trans`] for `Aᵀ`).
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: Sparse [`BsrMatrix`] such that `op(A)` has shape `m × k`.
/// - `b`: Column-major dense input matrix of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to prior entries of `c` (skipped when `0`).
/// - `c`: Column-major dense output matrix of shape `m × n` (updated in place).
///
/// # Returns
/// `Ok(())` after enqueuing the GPU SpMM kernel.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != k`, `c.nrows() != m`, or
///   `c.ncols() != n`.
/// - [`LibreSparseError::DeviceError`] if `trans_a` is [`Transpose::Trans`] and transposing
///   `a` fails.
///
/// # References
/// - N. Bell and M. Garland (2009), *Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors*, SC '09.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
pub fn bsr_spmm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans_a: Transpose,
    alpha: F,
    a: &BsrMatrix<F>,
    b: &DenseMatrix<F>,
    beta: F,
    c: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "bsr_spmm")?;
    let (m, k) = match trans_a {
        Transpose::NoTrans => (a.nrows(), a.ncols()),
        Transpose::Trans => (a.ncols(), a.nrows()),
    };
    let n = b.ncols();

    if b.nrows() != k {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bsr_spmm (B.nrows vs op(A).ncols)",
            expected: k,
            actual: b.nrows(),
        });
    }
    if c.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bsr_spmm (C.nrows vs op(A).nrows)",
            expected: m,
            actual: c.nrows(),
        });
    }
    if c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bsr_spmm (C.ncols vs B.ncols)",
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
            a_owned = bsr_transpose(client, a)?;
            &a_owned
        }
    };

    let bs = a_eff.block_size();
    let b_const = match bs {
        1 | 2 | 3 | 4 | 6 | 8 | 9 => bs as u32,
        _ => 0u32,
    };
    let beta_is_zero = beta == F::new(0.0);
    let gx = m.div_ceil(WORKGROUP_SIZE as usize) as u32;

    if n >= 16 && gx <= MAX_GRID_BLOCKS && n.div_ceil(16) as u32 <= MAX_GRID_BLOCKS {
        let gy = n.div_ceil(16) as u32;
        unsafe {
            bsr_spmm_col16_kernel::launch_unchecked::<F>(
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
                bs as u32,
                b_const,
                beta_is_zero,
            );
        }
    } else if n >= 8 && gx <= MAX_GRID_BLOCKS && n.div_ceil(8) as u32 <= MAX_GRID_BLOCKS {
        let gy = n.div_ceil(8) as u32;
        unsafe {
            bsr_spmm_col8_kernel::launch_unchecked::<F>(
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
                bs as u32,
                b_const,
                beta_is_zero,
            );
        }
    } else if n >= 4 && gx <= MAX_GRID_BLOCKS && n.div_ceil(4) as u32 <= MAX_GRID_BLOCKS {
        let gy = n.div_ceil(4) as u32;
        unsafe {
            bsr_spmm_col4_kernel::launch_unchecked::<F>(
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
                bs as u32,
                b_const,
                beta_is_zero,
            );
        }
    } else {
        let gx_clamped = gx.clamp(1, MAX_GRID_BLOCKS);
        let gy = n as u32;
        unsafe {
            bsr_spmm_col1_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(gx_clamped, gy, 1),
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
                bs as u32,
                b_const,
                beta_is_zero,
            );
        }
    }

    Ok(())
}

// ============================================================================
// Level-Scheduled GPU BSR SpTRSV (BsrTriangularAnalysis + bsr_sptrsv)
// ============================================================================

const BSR_FUSED_LEVEL_MAX_WIDTH: usize = 1024;

#[derive(Debug, Clone, Copy)]
pub(crate) enum BsrWaveGroup {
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

fn build_bsr_wavefront_schedule(
    client: &Client,
    mb: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    uplo: Uplo,
) -> (usize, Handle, Handle, Vec<BsrWaveGroup>) {
    let mut row_level = vec![0usize; mb];
    let mut max_level = 0usize;

    match uplo {
        Uplo::Lower => {
            for brow in 0..mb {
                let start = row_ptr[brow] as usize;
                let end = row_ptr[brow + 1] as usize;
                let mut lvl = 0usize;
                for &c in &col_ind[start..end] {
                    let bcol = c as usize;
                    if bcol < brow {
                        lvl = lvl.max(row_level[bcol] + 1);
                    }
                }
                row_level[brow] = lvl;
                max_level = max_level.max(lvl);
            }
        }
        Uplo::Upper => {
            for brow in (0..mb).rev() {
                let start = row_ptr[brow] as usize;
                let end = row_ptr[brow + 1] as usize;
                let mut lvl = 0usize;
                for &c in &col_ind[start..end] {
                    let bcol = c as usize;
                    if bcol > brow && bcol < mb {
                        lvl = lvl.max(row_level[bcol] + 1);
                    }
                }
                row_level[brow] = lvl;
                max_level = max_level.max(lvl);
            }
        }
    }

    let num_levels = if mb == 0 { 0 } else { max_level + 1 };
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
    let mut rows_packed = vec![0i32; mb];
    for (brow, &lvl) in row_level.iter().enumerate() {
        let pos = cursor[lvl];
        rows_packed[pos] = brow as i32;
        cursor[lvl] += 1;
    }

    let max_wg = max_fused_workgroup_size(client) as usize;
    let mut groups = Vec::new();
    let mut lvl = 0usize;
    while lvl < num_levels {
        let count = level_offsets[lvl + 1] - level_offsets[lvl];
        if count == 0 {
            lvl += 1;
            continue;
        }
        if count <= BSR_FUSED_LEVEL_MAX_WIDTH {
            let run_start = lvl;
            let mut run_max = count;
            while lvl < num_levels
                && (level_offsets[lvl + 1] - level_offsets[lvl]) <= BSR_FUSED_LEVEL_MAX_WIDTH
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
                    .clamp(WORKGROUP_SIZE as usize, max_wg) as u32;
                groups.push(BsrWaveGroup::Fused {
                    lvl_start: run_start,
                    lvl_end: lvl,
                    threads,
                });
            } else {
                groups.push(BsrWaveGroup::Wide {
                    start: level_offsets[run_start],
                    count: level_offsets[run_start + 1] - level_offsets[run_start],
                });
            }
        } else {
            groups.push(BsrWaveGroup::Wide {
                start: level_offsets[lvl],
                count,
            });
            lvl += 1;
        }
    }

    let level_offsets_u32: Vec<u32> = level_offsets.iter().map(|&v| v as u32).collect();
    let level_rows = if mb == 0 {
        client.empty(size_of::<i32>())
    } else {
        client.create_from_slice(i32::as_bytes(&rows_packed))
    };
    let level_offsets_dev = client.create_from_slice(u32::as_bytes(&level_offsets_u32));
    (num_levels, level_rows, level_offsets_dev, groups)
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn bsr_sptrsv_solve_block_row<F: Float>(
    brow: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    rhs: &[F],
    x: &mut [F],
    b: usize,
    #[comptime] b_const: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let start = row_ptr[brow] as usize;
    let end = row_ptr[brow + 1] as usize;
    let brow_i32 = brow as i32;

    if comptime!(b_const == 3u32) {
        let x_row = brow * 3;
        let mut s0 = rhs[x_row];
        let mut s1 = rhs[x_row + 1];
        let mut s2 = rhs[x_row + 2];
        let mut diag_blk = end;

        let mut blk = start;
        while blk < end {
            let bcol = col_ind[blk];
            if bcol == brow_i32 {
                diag_blk = blk;
            } else if (comptime!(is_lower) && bcol < brow_i32)
                || (comptime!(!is_lower) && bcol > brow_i32)
            {
                let xc = (bcol as usize) * 3;
                let x0 = x[xc];
                let x1 = x[xc + 1];
                let x2 = x[xc + 2];
                let v = blk * 9;
                s0 -= values[v] * x0 + values[v + 1] * x1 + values[v + 2] * x2;
                s1 -= values[v + 3] * x0 + values[v + 4] * x1 + values[v + 5] * x2;
                s2 -= values[v + 6] * x0 + values[v + 7] * x1 + values[v + 8] * x2;
            }
            blk += 1;
        }

        if diag_blk < end {
            let d = diag_blk * 9;
            if comptime!(is_lower) {
                if comptime!(!is_unit) {
                    s0 /= values[d];
                }
                s1 -= values[d + 3] * s0;
                if comptime!(!is_unit) {
                    s1 /= values[d + 4];
                }
                s2 -= values[d + 6] * s0 + values[d + 7] * s1;
                if comptime!(!is_unit) {
                    s2 /= values[d + 8];
                }
            } else {
                if comptime!(!is_unit) {
                    s2 /= values[d + 8];
                }
                s1 -= values[d + 5] * s2;
                if comptime!(!is_unit) {
                    s1 /= values[d + 4];
                }
                s0 -= values[d + 1] * s1 + values[d + 2] * s2;
                if comptime!(!is_unit) {
                    s0 /= values[d];
                }
            }
        }
        x[x_row] = s0;
        x[x_row + 1] = s1;
        x[x_row + 2] = s2;
    } else if comptime!(b_const == 4u32) {
        let x_row = brow * 4;
        let mut s0 = rhs[x_row];
        let mut s1 = rhs[x_row + 1];
        let mut s2 = rhs[x_row + 2];
        let mut s3 = rhs[x_row + 3];
        let mut diag_blk = end;

        let mut blk = start;
        while blk < end {
            let bcol = col_ind[blk];
            if bcol == brow_i32 {
                diag_blk = blk;
            } else if (comptime!(is_lower) && bcol < brow_i32)
                || (comptime!(!is_lower) && bcol > brow_i32)
            {
                let xc = (bcol as usize) * 4;
                let x0 = x[xc];
                let x1 = x[xc + 1];
                let x2 = x[xc + 2];
                let x3 = x[xc + 3];
                let v = blk * 16;
                s0 -= values[v] * x0 + values[v + 1] * x1 + values[v + 2] * x2 + values[v + 3] * x3;
                s1 -= values[v + 4] * x0
                    + values[v + 5] * x1
                    + values[v + 6] * x2
                    + values[v + 7] * x3;
                s2 -= values[v + 8] * x0
                    + values[v + 9] * x1
                    + values[v + 10] * x2
                    + values[v + 11] * x3;
                s3 -= values[v + 12] * x0
                    + values[v + 13] * x1
                    + values[v + 14] * x2
                    + values[v + 15] * x3;
            }
            blk += 1;
        }

        if diag_blk < end {
            let d = diag_blk * 16;
            if comptime!(is_lower) {
                if comptime!(!is_unit) {
                    s0 /= values[d];
                }
                s1 -= values[d + 4] * s0;
                if comptime!(!is_unit) {
                    s1 /= values[d + 5];
                }
                s2 -= values[d + 8] * s0 + values[d + 9] * s1;
                if comptime!(!is_unit) {
                    s2 /= values[d + 10];
                }
                s3 -= values[d + 12] * s0 + values[d + 13] * s1 + values[d + 14] * s2;
                if comptime!(!is_unit) {
                    s3 /= values[d + 15];
                }
            } else {
                if comptime!(!is_unit) {
                    s3 /= values[d + 15];
                }
                s2 -= values[d + 11] * s3;
                if comptime!(!is_unit) {
                    s2 /= values[d + 10];
                }
                s1 -= values[d + 6] * s2 + values[d + 7] * s3;
                if comptime!(!is_unit) {
                    s1 /= values[d + 5];
                }
                s0 -= values[d + 1] * s1 + values[d + 2] * s2 + values[d + 3] * s3;
                if comptime!(!is_unit) {
                    s0 /= values[d];
                }
            }
        }
        x[x_row] = s0;
        x[x_row + 1] = s1;
        x[x_row + 2] = s2;
        x[x_row + 3] = s3;
    } else {
        let b2 = b * b;
        let x_row_base = brow * b;

        let mut diag_blk = end;
        let mut lr = 0usize;
        while lr < b {
            x[x_row_base + lr] = rhs[x_row_base + lr];
            lr += 1;
        }

        let mut blk = start;
        while blk < end {
            let bcol = col_ind[blk];
            if bcol == brow_i32 {
                diag_blk = blk;
            } else if (comptime!(is_lower) && bcol < brow_i32)
                || (comptime!(!is_lower) && bcol > brow_i32)
            {
                let x_col_base = (bcol as usize) * b;
                let v_blk = blk * b2;
                let mut r = 0usize;
                while r < b {
                    let mut sum = F::new(0.0_f32);
                    let v_row = v_blk + r * b;
                    let mut c = 0usize;
                    while c < b {
                        sum += values[v_row + c] * x[x_col_base + c];
                        c += 1;
                    }
                    x[x_row_base + r] -= sum;
                    r += 1;
                }
            }
            blk += 1;
        }

        if diag_blk < end {
            let d_base = diag_blk * b2;
            if comptime!(is_lower) {
                let mut r = 0usize;
                while r < b {
                    let mut sum = x[x_row_base + r];
                    let mut c = 0usize;
                    while c < r {
                        sum -= values[d_base + r * b + c] * x[x_row_base + c];
                        c += 1;
                    }
                    if comptime!(is_unit) {
                        x[x_row_base + r] = sum;
                    } else {
                        x[x_row_base + r] = sum / values[d_base + r * b + r];
                    }
                    r += 1;
                }
            } else {
                let mut step = 0usize;
                while step < b {
                    let r = b - 1 - step;
                    let mut sum = x[x_row_base + r];
                    let mut c = r + 1;
                    while c < b {
                        sum -= values[d_base + r * b + c] * x[x_row_base + c];
                        c += 1;
                    }
                    if comptime!(is_unit) {
                        x[x_row_base + r] = sum;
                    } else {
                        x[x_row_base + r] = sum / values[d_base + r * b + r];
                    }
                    step += 1;
                }
            }
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bsr_sptrsv_wide_kernel<F: Float>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    rhs: &[F],
    x: &mut [F],
    level_rows: &[i32],
    b_u32: u32,
    level_start_u32: u32,
    level_count_u32: u32,
    #[comptime] b_const: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let start = level_start_u32 as usize;
    let count = level_count_u32 as usize;
    let b = b_u32 as usize;
    while idx < count {
        let brow = level_rows[start + idx] as usize;
        bsr_sptrsv_solve_block_row::<F>(
            brow, row_ptr, col_ind, values, rhs, x, b, b_const, is_lower, is_unit,
        );
        idx += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bsr_sptrsv_fused_kernel<F: Float>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    rhs: &[F],
    x: &mut [F],
    level_rows: &[i32],
    level_offsets: &[u32],
    b_u32: u32,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] b_const: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let tid = UNIT_POS_X as usize;
    let block_dim = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;
    let b = b_u32 as usize;

    while lvl < lvl_end {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;
        let mut idx = tid;
        while idx < count {
            let brow = level_rows[start + idx] as usize;
            bsr_sptrsv_solve_block_row::<F>(
                brow, row_ptr, col_ind, values, rhs, x, b, b_const, is_lower, is_unit,
            );
            idx += block_dim;
        }
        sync_storage();
        lvl += 1;
    }
}

/// Precomputed block-row DAG wavefront schedule for level-scheduled GPU BSR sparse triangular
/// solve ([`bsr_sptrsv`]).
///
/// Commonly built once from the block sparsity pattern of a triangular factor (`L` or `U`,
/// including packed `LU` factors such as [`BsrIlu0Preconditioner`]) and reused across many
/// Krylov iterations or nonlinear steps after numeric value updates via
/// [`BsrMatrix::update_values`]. Narrow consecutive wavefront levels (`width ≤ 1024`) are
/// fused into single-workgroup launches separated by `sync_storage()` barriers to amortize
/// kernel-launch overhead, while wide levels execute across the full GPU grid.
///
/// # References
/// - M. Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the
///   Preconditioned Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
/// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter (2016), *A Synchronization-Free
///   Algorithm for Parallel Sparse Triangular Solves*, Euro-Par 2016.
pub struct BsrTriangularAnalysis {
    pub(crate) mb: usize,
    pub(crate) block_size: usize,
    pub(crate) uplo: Uplo,
    pub(crate) num_levels: usize,
    pub(crate) level_rows: Handle,
    pub(crate) level_offsets_dev: Handle,
    pub(crate) groups: Vec<BsrWaveGroup>,
    _marker: PhantomData<()>,
}

impl BsrTriangularAnalysis {
    /// Analyzes a square GPU [`BsrMatrix`] and constructs a level-scheduled wavefront plan for
    /// either a lower (`Uplo::Lower`) or upper (`Uplo::Upper`) triangular solve.
    ///
    /// Downloads only the block sparsity pattern `(row_ptr, col_ind)` to compute block-row
    /// DAG levels and upload the compact level schedule back to the device.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Square `m_b × m_b` [`BsrMatrix`] whose active block triangle defines the DAG.
    /// - `uplo`: Active triangle ([`Uplo::Lower`] for forward substitution, [`Uplo::Upper`]
    ///   for backward substitution).
    ///
    /// # Returns
    /// A reusable [`BsrTriangularAnalysis`] ready for [`bsr_sptrsv`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a.num_block_rows() != a.num_block_cols()`.
    /// - [`LibreSparseError::DeviceError`] if reading `a`'s block pattern to the host fails.
    /// - [`LibreSparseError::InvalidConfig`] or [`LibreSparseError::InvalidCsr`] if internal
    ///   pattern validation fails.
    pub fn analyze_bsr<F: Float + CubeElement>(
        client: &Client,
        a: &BsrMatrix<F>,
        uplo: Uplo,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_bsr")?;
        if a.num_block_rows() != a.num_block_cols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BsrTriangularAnalysis::analyze_bsr (matrix must be square)",
                expected: a.num_block_rows(),
                actual: a.num_block_cols(),
            });
        }
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;
        Self::analyze(
            client,
            a.num_block_rows(),
            a.block_size(),
            &row_ptr,
            &col_ind,
            uplo,
        )
    }

    /// Analyzes a square 0-based host BSR block sparsity pattern `(mb, block_size, row_ptr,
    /// col_ind)` and uploads the wavefront schedule to the GPU.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `mb`: Number of block rows (and block columns) of the square BSR matrix.
    /// - `block_size`: Dense micro-block dimension `b >= 1`.
    /// - `row_ptr`: Monotonic block-row pointer slice of length `mb + 1`.
    /// - `col_ind`: Block column index slice of length `row_ptr[mb]`.
    /// - `uplo`: Active triangle ([`Uplo::Lower`] or [`Uplo::Upper`]).
    ///
    /// # Returns
    /// A reusable [`BsrTriangularAnalysis`] ready for [`bsr_sptrsv`].
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `block_size == 0`.
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr.len() != mb + 1`.
    pub fn analyze(
        client: &Client,
        mb: usize,
        block_size: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        uplo: Uplo,
    ) -> Result<Self> {
        if block_size == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "BsrTriangularAnalysis: block_size must be >= 1".to_string(),
            ));
        }
        if row_ptr.len() != mb + 1 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "BsrTriangularAnalysis: row_ptr length {} != mb + 1 ({})",
                row_ptr.len(),
                mb + 1
            )));
        }
        let (num_levels, level_rows, level_offsets_dev, groups) =
            build_bsr_wavefront_schedule(client, mb, row_ptr, col_ind, uplo);
        Ok(Self {
            mb,
            block_size,
            uplo,
            num_levels,
            level_rows,
            level_offsets_dev,
            groups,
            _marker: PhantomData,
        })
    }

    /// Returns the number of block rows `m_b` of the analyzed square BSR matrix.
    #[inline]
    pub fn num_block_rows(&self) -> usize {
        self.mb
    }

    /// Returns the dense square micro-block dimension `b`.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Returns the active triangular part ([`Uplo::Lower`] or [`Uplo::Upper`]).
    #[inline]
    pub fn uplo(&self) -> Uplo {
        self.uplo
    }

    /// Returns the number of sequential block-row wavefront levels in the dependency DAG.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }
}

/// Solves a block-sparse triangular system `L x = b` ([`Uplo::Lower`]) or `U x = b`
/// ([`Uplo::Upper`]) on the GPU using a precomputed [`BsrTriangularAnalysis`].
///
/// Diagonal `b × b` blocks are interpreted as scalar lower-triangular (`Uplo::Lower`) or
/// scalar upper-triangular (`Uplo::Upper`), supporting both [`Diag::NonUnit`] and
/// [`Diag::Unit`] diagonal conventions — matching `cuSPARSE` `bsrsv2` / `bsric02` /
/// `bsrilu02`. Entries outside the active block triangle are ignored so packed `L + U` BSR
/// factors can be solved directly. Includes fully register-unrolled fast paths for `b = 3`
/// and `b = 4` and performs **zero allocations** and **zero host synchronization**.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `analysis`: Precomputed [`BsrTriangularAnalysis`] matching `a`'s block pattern and
///   triangle.
/// - `diag`: Diagonal convention ([`Diag::Unit`] assumes implicit `1.0` on the scalar
///   diagonal of each diagonal block; [`Diag::NonUnit`] divides by stored diagonal pivots).
/// - `a`: Square [`BsrMatrix`] with `num_block_rows() == analysis.num_block_rows()` and
///   `block_size() == analysis.block_size()`.
/// - `rhs`: Right-hand-side device vector of length `a.nrows()`.
/// - `x`: Output solution device vector of length `a.nrows()` (overwritten in place).
///
/// # Returns
/// `Ok(())` after all wavefront kernels have been enqueued into `client`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a`'s block dimensions or block size disagree
///   with `analysis`, or if `rhs.len() != a.nrows()` or `x.len() != a.nrows()`.
///
/// # References
/// - M. Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the
///   Preconditioned Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
/// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter (2016), *A Synchronization-Free
///   Algorithm for Parallel Sparse Triangular Solves*, Euro-Par 2016.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
pub fn bsr_sptrsv<F: Float + CubeElement>(
    client: &Client,
    analysis: &BsrTriangularAnalysis,
    diag: Diag,
    a: &BsrMatrix<F>,
    rhs: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "bsr_sptrsv")?;
    if a.num_block_rows() != analysis.mb
        || a.num_block_cols() != analysis.mb
        || a.block_size() != analysis.block_size
    {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bsr_sptrsv (matrix vs BsrTriangularAnalysis)",
            expected: analysis.mb * analysis.block_size,
            actual: a.nrows(),
        });
    }
    let n = a.nrows();
    if rhs.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bsr_sptrsv (rhs/x vs A.nrows)",
            expected: n,
            actual: x.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }

    let is_lower = analysis.uplo == Uplo::Lower;
    let is_unit = diag == Diag::Unit;
    let b_u32 = a.block_size() as u32;
    let b_const = if b_u32 == 3 || b_u32 == 4 { b_u32 } else { 0 };

    for &grp in &analysis.groups {
        match grp {
            BsrWaveGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => unsafe {
                bsr_sptrsv_fused_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(threads),
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    rhs.as_array_arg(),
                    x.as_array_arg(),
                    BufferArg::from_raw_parts(analysis.level_rows.clone(), analysis.mb.max(1)),
                    BufferArg::from_raw_parts(
                        analysis.level_offsets_dev.clone(),
                        analysis.num_levels + 1,
                    ),
                    b_u32,
                    lvl_start as u32,
                    lvl_end as u32,
                    b_const,
                    is_lower,
                    is_unit,
                );
            },
            BsrWaveGroup::Wide { start, count } => {
                let (cc, cd) = launch_config_1d(count);
                unsafe {
                    bsr_sptrsv_wide_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.values_arg(),
                        rhs.as_array_arg(),
                        x.as_array_arg(),
                        BufferArg::from_raw_parts(analysis.level_rows.clone(), analysis.mb.max(1)),
                        b_u32,
                        start as u32,
                        count as u32,
                        b_const,
                        is_lower,
                        is_unit,
                    );
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// GPU Wavefront BSR-IC(0) & BSR-ILU(0) Preconditioners
// ============================================================================

/// Gather `b x b` blocks from source BSR into sorted factor BSR and reset `status[0] = 0`.
#[cube(launch_unchecked)]
fn gather_bsr_factor_blocks_kernel<F: Float>(
    src_vals: &[F],
    block_map: &[i32],
    dst_vals: &mut [F],
    status: &mut [i32],
    dst_nnzb_u32: u32,
    b2_u32: u32,
) {
    if ABSOLUTE_POS == 0 {
        status[0] = 0i32;
    }
    let b2 = b2_u32 as usize;
    let total = (dst_nnzb_u32 as usize) * b2;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let dst_blk = idx / b2;
        let rem = idx - dst_blk * b2;
        let src_blk = block_map[dst_blk] as usize;
        dst_vals[idx] = src_vals[src_blk * b2 + rem];
        idx += stride;
    }
}

#[cube]
fn bsr_ic0_factorize_block_row<F: Float>(
    brow: usize,
    b: usize,
    l_row_ptr: &[i32],
    entry_meta: &[u32],
    dot_pairs: &[u32],
    l_vals: &mut [F],
    status: &mut [i32],
) {
    let b2 = b * b;
    let row_start = l_row_ptr[brow] as usize;
    let row_end = l_row_ptr[brow + 1] as usize;
    let row_diag = row_end - 1;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    // 1. Strictly lower off-diagonal blocks p = (brow, j), j < brow.
    let mut p = row_start;
    while p < row_diag {
        let base = p * 2;
        let j = entry_meta[base] as usize;
        let k_start = entry_meta[base + 1] as usize;
        let k_end = entry_meta[base + 3] as usize;
        let p_off = p * b2;

        // R_p = A_p - sum_{(pi, pj)} L_{pi} * L_{pj}^T
        if k_start < k_end {
            let mut r = 0usize;
            while r < b {
                let mut c = 0usize;
                while c < b {
                    let mut sum = l_vals[p_off + r * b + c];
                    let mut k = k_start;
                    while k < k_end {
                        let pi_off = (dot_pairs[k * 2] as usize) * b2 + r * b;
                        let pj_off = (dot_pairs[k * 2 + 1] as usize) * b2 + c * b;
                        let mut m = 0usize;
                        while m < b {
                            sum -= l_vals[pi_off + m] * l_vals[pj_off + m];
                            m += 1;
                        }
                        k += 1;
                    }
                    l_vals[p_off + r * b + c] = sum;
                    c += 1;
                }
                r += 1;
            }
        }

        // Right triangular solve: L_p * L_{jj}^T = R_p (L_{jj} is lower-triangular at j_diag).
        let j_diag_off = ((l_row_ptr[j + 1] as usize) - 1) * b2;
        let mut r = 0usize;
        while r < b {
            let pr = p_off + r * b;
            let mut c = 0usize;
            while c < b {
                let mut s = l_vals[pr + c];
                let jc = j_diag_off + c * b;
                let mut m = 0usize;
                while m < c {
                    s -= l_vals[pr + m] * l_vals[jc + m];
                    m += 1;
                }
                l_vals[pr + c] = s / l_vals[jc + c];
                c += 1;
            }
            r += 1;
        }
        p += 1;
    }

    // 2. Diagonal block: S = A_{ii} - sum_{p < row_diag} L_p * L_p^T, then Cholesky(S).
    let d_off = row_diag * b2;
    let mut r = 0usize;
    while r < b {
        let mut c = 0usize;
        while c <= r {
            let mut s = l_vals[d_off + r * b + c];
            let mut q = row_start;
            while q < row_diag {
                let qr = q * b2 + r * b;
                let qc = q * b2 + c * b;
                let mut m = 0usize;
                while m < b {
                    s -= l_vals[qr + m] * l_vals[qc + m];
                    m += 1;
                }
                q += 1;
            }
            l_vals[d_off + r * b + c] = s;
            c += 1;
        }
        // Clear strictly upper triangle of diagonal block so L^T via transpose is clean.
        let mut cu = r + 1;
        while cu < b {
            l_vals[d_off + r * b + cu] = zero;
            cu += 1;
        }
        r += 1;
    }

    // In-place b x b lower-triangular Cholesky on l_vals[d_off..d_off + b2].
    let mut c = 0usize;
    while c < b {
        let cc_idx = d_off + c * b + c;
        let mut d = l_vals[cc_idx];
        let mut m = 0usize;
        while m < c {
            let v = l_vals[d_off + c * b + m];
            d -= v * v;
            m += 1;
        }
        let mut inv_d = one;
        if d > zero {
            let diag = F::sqrt(d);
            l_vals[cc_idx] = diag;
            inv_d = one / diag;
        } else {
            status[0] = (brow * b + c + 1) as i32;
            l_vals[cc_idx] = one;
        }
        let mut rr = c + 1;
        while rr < b {
            let mut s = l_vals[d_off + rr * b + c];
            let mut mm = 0usize;
            while mm < c {
                s -= l_vals[d_off + rr * b + mm] * l_vals[d_off + c * b + mm];
                mm += 1;
            }
            l_vals[d_off + rr * b + c] = s * inv_d;
            rr += 1;
        }
        c += 1;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bsr_ic0_wide_kernel<F: Float>(
    l_row_ptr: &[i32],
    entry_meta: &[u32],
    dot_pairs: &[u32],
    l_vals: &mut [F],
    level_rows: &[i32],
    status: &mut [i32],
    b_u32: u32,
    level_start_u32: u32,
    level_count_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let start = level_start_u32 as usize;
    let count = level_count_u32 as usize;
    let b = b_u32 as usize;
    while idx < count {
        let brow = level_rows[start + idx] as usize;
        bsr_ic0_factorize_block_row::<F>(brow, b, l_row_ptr, entry_meta, dot_pairs, l_vals, status);
        idx += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bsr_ic0_fused_kernel<F: Float>(
    l_row_ptr: &[i32],
    entry_meta: &[u32],
    dot_pairs: &[u32],
    l_vals: &mut [F],
    level_rows: &[i32],
    level_offsets: &[u32],
    status: &mut [i32],
    b_u32: u32,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let block_dim = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;
    let b = b_u32 as usize;
    while lvl < lvl_end {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;
        let mut idx = tid;
        while idx < count {
            let brow = level_rows[start + idx] as usize;
            bsr_ic0_factorize_block_row::<F>(
                brow, b, l_row_ptr, entry_meta, dot_pairs, l_vals, status,
            );
            idx += block_dim;
        }
        sync_storage();
        lvl += 1;
    }
}

/// GPU wavefront block Incomplete Cholesky `BSR-IC(0)` preconditioner (`A ≈ L Lᵀ`)
/// for symmetric positive-definite [`BsrMatrix`] systems.
///
/// Commonly used to precondition Conjugate Gradient ([`crate::pcg_solve`],
/// [`crate::PcgSolver`]) on coupled multi-DOF SPD problems such as 3D finite-element
/// elasticity (`b = 3`), structural mechanics (`b = 6`), and block-structured normal
/// equations. Preserving `b × b` dense block coupling inside the incomplete Cholesky factor
/// typically cuts PCG iteration counts substantially compared to scalar `IC(0)` while
/// leveraging block-level wavefront parallelism.
///
/// Matches `cuSPARSE` `bsric02` conventions: strictly lower off-diagonal blocks are full
/// `b × b` dense blocks, and diagonal blocks are lower-triangular Cholesky factors. Symbolic
/// dependency analysis, block dot-pair schedules, and the `Lᵀ` transpose plan are built once
/// in [`Self::from_bsr`] so [`Preconditioner::apply`] and [`Self::refactorize`] perform
/// **zero GPU allocations**.
///
/// # References
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Ch. 10.
/// - M. Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the
///   Preconditioned Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
pub struct BsrIc0Preconditioner<F: Float + CubeElement> {
    mb: usize,
    b: usize,
    src_nnzb: usize,
    l: BsrMatrix<F>,
    l_t: BsrMatrix<F>,
    l_transpose_plan: CsrTransposePlan,
    lower_block_map: Handle,
    entry_meta: Handle,
    entry_meta_len: usize,
    dot_pairs: Handle,
    dot_pairs_len: usize,
    l_analysis: BsrTriangularAnalysis,
    u_analysis: BsrTriangularAnalysis,
    status: Handle,
    scratch: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> BsrIc0Preconditioner<F> {
    /// Analyzes the block sparsity pattern of a symmetric positive-definite [`BsrMatrix`] `a`
    /// and computes its initial GPU wavefront `BSR-IC(0)` factorization `A ≈ L Lᵀ`.
    ///
    /// Extracts the lower-triangular block pattern of `a`, builds a branch-free block
    /// dot-product elimination schedule, precomputes the [`CsrTransposePlan`] for `Lᵀ` and
    /// both [`BsrTriangularAnalysis`] schedules (`L` and `Lᵀ`), and runs [`Self::refactorize`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Square symmetric positive-definite [`BsrMatrix`] with a structural diagonal block
    ///   in every block row.
    ///
    /// # Returns
    /// An initialized [`BsrIc0Preconditioner`] implementing [`Preconditioner`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not block-square.
    /// - [`LibreSparseError::InvalidCsr`] if any block row is missing its diagonal block.
    /// - [`LibreSparseError::NotPositiveDefinite`] if a non-positive pivot is encountered
    ///   during block Cholesky factorization.
    /// - [`LibreSparseError::DeviceError`] if reading the sparsity pattern or status flag from
    ///   the device fails.
    ///
    /// # References
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
    /// - M. Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the
    ///   Preconditioned Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
    pub fn from_bsr(client: &Client, a: &BsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_bsr")?;
        if a.num_block_rows() != a.num_block_cols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BsrIc0Preconditioner::from_bsr (matrix must be square)",
                expected: a.num_block_rows(),
                actual: a.num_block_cols(),
            });
        }
        let mb = a.num_block_rows();
        let b = a.block_size();
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;

        // Build strictly sorted lower-triangular block CSR pattern + source block map.
        let mut l_rp = Vec::with_capacity(mb + 1);
        let mut l_ci = Vec::new();
        let mut lower_map = Vec::new();
        l_rp.push(0i32);

        let mut row_entries: Vec<(i32, i32)> = Vec::new();
        for brow in 0..mb {
            row_entries.clear();
            let start = row_ptr[brow] as usize;
            let end = row_ptr[brow + 1] as usize;
            let mut has_diag = false;
            for (off, &bc) in col_ind[start..end].iter().enumerate() {
                let c = bc as usize;
                if c <= brow {
                    if c == brow {
                        has_diag = true;
                    }
                    row_entries.push((bc, (start + off) as i32));
                }
            }
            if !has_diag {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "BsrIc0Preconditioner: missing diagonal block at block row {brow}"
                )));
            }
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            for &(c, src_blk) in &row_entries {
                l_ci.push(c);
                lower_map.push(src_blk);
            }
            l_rp.push(l_ci.len() as i32);
        }

        let l_nnzb = l_ci.len();

        // Precompute zero-branch block dot-pair schedule.
        let mut entry_meta = Vec::with_capacity(2 * (l_nnzb + 1));
        let mut dot_pairs: Vec<u32> = Vec::new();
        for brow in 0..mb {
            let rs = l_rp[brow] as usize;
            let re = l_rp[brow + 1] as usize;
            let r_diag = re - 1;
            for p in rs..re {
                let j = l_ci[p] as usize;
                let pair_start = (dot_pairs.len() / 2) as u32;
                entry_meta.push(j as u32);
                entry_meta.push(pair_start);
                if p < r_diag {
                    let js = l_rp[j] as usize;
                    let j_diag = (l_rp[j + 1] as usize) - 1;
                    let mut pi = rs;
                    let mut pj = js;
                    while pi < p && pj < j_diag {
                        let ci = l_ci[pi];
                        let cj = l_ci[pj];
                        if ci == cj {
                            dot_pairs.push(pi as u32);
                            dot_pairs.push(pj as u32);
                            pi += 1;
                            pj += 1;
                        } else if ci < cj {
                            pi += 1;
                        } else {
                            pj += 1;
                        }
                    }
                }
            }
        }
        entry_meta.push(0u32);
        entry_meta.push((dot_pairs.len() / 2) as u32);

        let entry_meta_len = entry_meta.len();
        let dot_pairs_len = dot_pairs.len().max(2);
        let l_rp_h = client.create_from_slice(i32::as_bytes(&l_rp));
        let l_ci_h = if l_nnzb == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&l_ci))
        };
        let l_vals_h = client.empty((l_nnzb * b * b).max(1) * size_of::<F>());
        let l = BsrMatrix::from_raw_parts_unchecked(mb, mb, b, l_nnzb, l_rp_h, l_ci_h, l_vals_h);

        // Precompute transpose plan for L^T so refactorize updates L^T in 1 launch.
        let dummy_vals = client.empty(l_nnzb.max(1) * size_of::<f32>());
        let l_block_csr = CsrMatrix::<f32>::from_raw_parts_unchecked(
            mb,
            mb,
            l_nnzb,
            l.row_ptr_handle().clone(),
            l.col_ind_handle().clone(),
            dummy_vals,
        );
        let l_transpose_plan = CsrTransposePlan::analyze(client, &l_block_csr)?;
        let lt_vals_h = client.empty((l_nnzb * b * b).max(1) * size_of::<F>());
        let l_t = BsrMatrix::from_raw_parts_unchecked(
            mb,
            mb,
            b,
            l_nnzb,
            l_transpose_plan.row_ptr_handle().clone(),
            l_transpose_plan.col_ind_handle().clone(),
            lt_vals_h,
        );

        let l_analysis = BsrTriangularAnalysis::analyze(client, mb, b, &l_rp, &l_ci, Uplo::Lower)?;
        let u_analysis = BsrTriangularAnalysis::analyze_bsr(client, &l_t, Uplo::Upper)?;

        let lower_block_map = if l_nnzb == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&lower_map))
        };
        let entry_meta_h = client.create_from_slice(u32::as_bytes(&entry_meta));
        let dot_pairs_h = if dot_pairs.is_empty() {
            client.create_from_slice(u32::as_bytes(&[0u32, 0u32]))
        } else {
            client.create_from_slice(u32::as_bytes(&dot_pairs))
        };
        let status = client.create_from_slice(i32::as_bytes(&[0i32]));
        let scratch = client.empty((mb * b).max(1) * size_of::<F>());

        let mut prec = Self {
            mb,
            b,
            src_nnzb: a.nnzb(),
            l,
            l_t,
            l_transpose_plan,
            lower_block_map,
            entry_meta: entry_meta_h,
            entry_meta_len,
            dot_pairs: dot_pairs_h,
            dot_pairs_len,
            l_analysis,
            u_analysis,
            status,
            scratch,
        };
        prec.refactorize(client, a)?;
        Ok(prec)
    }

    /// Recomputes the `BSR-IC(0)` factor `L` (and its cached transpose `Lᵀ`) on the GPU
    /// asynchronously with **zero GPU allocations** and **zero host synchronization**.
    ///
    /// Suitable for hot inner loops where the matrix retains the same block sparsity pattern
    /// and the caller either guarantees positive definiteness or accepts clamping non-positive
    /// diagonal pivots to `1.0` without reading back the device status flag. Use
    /// [`Self::refactorize`] when breakdown detection is required.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Updated [`BsrMatrix`] with the exact same block dimensions, block size, and
    ///   block sparsity pattern as the matrix passed to [`Self::from_bsr`].
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the gather, wavefront `BSR-IC(0)` factorization, and `Lᵀ`
    /// transpose kernels.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a`'s block dimensions, block size, or
    ///   `nnzb` disagree with the analyzed matrix.
    pub fn refactorize_unchecked(&mut self, client: &Client, a: &BsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize_unchecked")?;
        if a.num_block_rows() != self.mb
            || a.num_block_cols() != self.mb
            || a.block_size() != self.b
            || a.nnzb() != self.src_nnzb
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BsrIc0Preconditioner::refactorize",
                expected: self.mb * self.b,
                actual: a.nrows(),
            });
        }
        if self.mb == 0 {
            return Ok(());
        }

        let b2 = self.b * self.b;
        let l_nnzb = self.l.nnzb();
        let total = l_nnzb * b2;
        let (cc_g, cd_g) = launch_config_1d(total.max(1));
        unsafe {
            gather_bsr_factor_blocks_kernel::launch_unchecked::<F>(
                client,
                cc_g,
                cd_g,
                a.values_arg(),
                BufferArg::from_raw_parts(self.lower_block_map.clone(), l_nnzb.max(1)),
                self.l.values_arg(),
                BufferArg::from_raw_parts(self.status.clone(), 1),
                l_nnzb as u32,
                b2 as u32,
            );
        }

        for &grp in &self.l_analysis.groups {
            match grp {
                BsrWaveGroup::Fused {
                    lvl_start,
                    lvl_end,
                    threads,
                } => unsafe {
                    bsr_ic0_fused_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        self.l.row_ptr_arg(),
                        BufferArg::from_raw_parts(self.entry_meta.clone(), self.entry_meta_len),
                        BufferArg::from_raw_parts(self.dot_pairs.clone(), self.dot_pairs_len),
                        self.l.values_arg(),
                        BufferArg::from_raw_parts(
                            self.l_analysis.level_rows.clone(),
                            self.mb.max(1),
                        ),
                        BufferArg::from_raw_parts(
                            self.l_analysis.level_offsets_dev.clone(),
                            self.l_analysis.num_levels + 1,
                        ),
                        BufferArg::from_raw_parts(self.status.clone(), 1),
                        self.b as u32,
                        lvl_start as u32,
                        lvl_end as u32,
                    );
                },
                BsrWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        bsr_ic0_wide_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            self.l.row_ptr_arg(),
                            BufferArg::from_raw_parts(self.entry_meta.clone(), self.entry_meta_len),
                            BufferArg::from_raw_parts(self.dot_pairs.clone(), self.dot_pairs_len),
                            self.l.values_arg(),
                            BufferArg::from_raw_parts(
                                self.l_analysis.level_rows.clone(),
                                self.mb.max(1),
                            ),
                            BufferArg::from_raw_parts(self.status.clone(), 1),
                            self.b as u32,
                            start as u32,
                            count as u32,
                        );
                    }
                }
            }
        }

        // Update L^T values in 1 GPU launch using the cached transpose permutation.
        if total > 0 {
            let (cc_t, cd_t) = launch_config_1d(total);
            unsafe {
                bsr_transpose_blocks_kernel::launch_unchecked::<F>(
                    client,
                    cc_t,
                    cd_t,
                    self.l.values_arg(),
                    self.l_transpose_plan.perm_arg(),
                    self.l_t.values_arg(),
                    l_nnzb as u32,
                    self.b as u32,
                );
            }
        }

        Ok(())
    }

    /// Recomputes the `BSR-IC(0)` factor `L` (and `Lᵀ`) on the GPU with zero GPU allocations
    /// and checks that every scalar diagonal Cholesky pivot is strictly positive.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Updated [`BsrMatrix`] matching the analyzed block sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` if all block Cholesky pivots succeeded.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a`'s block dimensions, block size, or
    ///   `nnzb` disagree with the analyzed matrix.
    /// - [`LibreSparseError::DeviceError`] if reading back the 4-byte device status flag fails.
    /// - [`LibreSparseError::NotPositiveDefinite`] if any diagonal block encountered a
    ///   non-positive pivot (reporting its 1-based scalar pivot index).
    pub fn refactorize(&mut self, client: &Client, a: &BsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        self.refactorize_unchecked(client, a)?;
        if self.mb == 0 {
            return Ok(());
        }
        let bytes = client
            .read_one(self.status.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let info = *i32::from_bytes(&bytes).first().unwrap_or(&0);
        if info != 0 {
            return Err(LibreSparseError::NotPositiveDefinite {
                pivot: info as usize,
            });
        }
        Ok(())
    }

    /// Borrows the lower-triangular `BSR-IC(0)` factor `L` (`A ≈ L Lᵀ`).
    #[inline]
    pub fn factor_l(&self) -> &BsrMatrix<F> {
        &self.l
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for BsrIc0Preconditioner<F> {
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        let n = self.mb * self.b;
        if r.len() != n || z.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BsrIc0Preconditioner::apply",
                expected: n,
                actual: z.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let mut y = DeviceVec::<F>::from_handle(self.scratch.clone(), n);
        bsr_sptrsv(client, &self.l_analysis, Diag::NonUnit, &self.l, r, &mut y)?;
        bsr_sptrsv(client, &self.u_analysis, Diag::NonUnit, &self.l_t, &y, z)
    }
}

// ============================================================================
// GPU Wavefront BSR-ILU(0) Preconditioner
// ============================================================================

#[cube]
#[allow(clippy::too_many_arguments)]
fn bsr_ilu0_factorize_block_row<F: Float>(
    brow: usize,
    b: usize,
    lu_row_ptr: &[i32],
    diag_pos: &[i32],
    entry_meta: &[u32],
    elim_pairs: &[u32],
    lu_vals: &mut [F],
    status: &mut [i32],
) {
    let b2 = b * b;
    let row_start = lu_row_ptr[brow] as usize;
    let row_end = lu_row_ptr[brow + 1] as usize;
    let row_diag = diag_pos[brow] as usize;
    let row_diag_off = row_diag * b2;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut p = row_start;
    while p < row_end {
        let base = p * 2;
        let j = entry_meta[base] as usize;
        let k_start = entry_meta[base + 1] as usize;
        let k_end = entry_meta[base + 3] as usize;
        let p_off = p * b2;

        // 1. Subtract sum_{(pi, pj)} L_{pi} * U_{pj}.
        if k_start < k_end {
            let mut r = 0usize;
            while r < b {
                let mut c = 0usize;
                while c < b {
                    let mut sum = lu_vals[p_off + r * b + c];
                    let mut k = k_start;
                    while k < k_end {
                        let pi_off = (elim_pairs[k * 2] as usize) * b2 + r * b;
                        let pj_off = (elim_pairs[k * 2 + 1] as usize) * b2 + c;
                        let mut m = 0usize;
                        while m < b {
                            sum -= lu_vals[pi_off + m] * lu_vals[pj_off + m * b];
                            m += 1;
                        }
                        k += 1;
                    }
                    lu_vals[p_off + r * b + c] = sum;
                    c += 1;
                }
                r += 1;
            }
        }

        // 2. Triangular solve / diagonal LU depending on j vs brow.
        if j < brow {
            // Strictly lower block: solve L_p * U_{jj} = R_p (U_{jj} is upper triangle of j_diag).
            let j_diag_off = (diag_pos[j] as usize) * b2;
            let mut r = 0usize;
            while r < b {
                let pr = p_off + r * b;
                let mut c = 0usize;
                while c < b {
                    let mut s = lu_vals[pr + c];
                    let mut m = 0usize;
                    while m < c {
                        s -= lu_vals[pr + m] * lu_vals[j_diag_off + m * b + c];
                        m += 1;
                    }
                    lu_vals[pr + c] = s / lu_vals[j_diag_off + c * b + c];
                    c += 1;
                }
                r += 1;
            }
        } else if j == brow {
            // Diagonal block: in-place Doolittle LU (unit lower L_{ii}, upper U_{ii}).
            let mut k = 0usize;
            while k < b {
                let piv = lu_vals[p_off + k * b + k];
                let mut inv_piv = one;
                if piv == zero {
                    status[0] = (brow * b + k + 1) as i32;
                    lu_vals[p_off + k * b + k] = one;
                } else {
                    inv_piv = one / piv;
                }
                let mut r = k + 1;
                while r < b {
                    let lik = lu_vals[p_off + r * b + k] * inv_piv;
                    lu_vals[p_off + r * b + k] = lik;
                    let mut c = k + 1;
                    while c < b {
                        let ukc = lu_vals[p_off + k * b + c];
                        lu_vals[p_off + r * b + c] -= lik * ukc;
                        c += 1;
                    }
                    r += 1;
                }
                k += 1;
            }
        } else {
            // Strictly upper block: solve L_{ii} * U_p = R_p (L_{ii} is unit lower of row_diag).
            let mut r = 0usize;
            while r < b {
                let mut c = 0usize;
                while c < b {
                    let mut s = lu_vals[p_off + r * b + c];
                    let mut m = 0usize;
                    while m < r {
                        s -= lu_vals[row_diag_off + r * b + m] * lu_vals[p_off + m * b + c];
                        m += 1;
                    }
                    lu_vals[p_off + r * b + c] = s;
                    c += 1;
                }
                r += 1;
            }
        }
        p += 1;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bsr_ilu0_wide_kernel<F: Float>(
    lu_row_ptr: &[i32],
    diag_pos: &[i32],
    entry_meta: &[u32],
    elim_pairs: &[u32],
    lu_vals: &mut [F],
    level_rows: &[i32],
    status: &mut [i32],
    b_u32: u32,
    level_start_u32: u32,
    level_count_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let start = level_start_u32 as usize;
    let count = level_count_u32 as usize;
    let b = b_u32 as usize;
    while idx < count {
        let brow = level_rows[start + idx] as usize;
        bsr_ilu0_factorize_block_row::<F>(
            brow, b, lu_row_ptr, diag_pos, entry_meta, elim_pairs, lu_vals, status,
        );
        idx += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bsr_ilu0_fused_kernel<F: Float>(
    lu_row_ptr: &[i32],
    diag_pos: &[i32],
    entry_meta: &[u32],
    elim_pairs: &[u32],
    lu_vals: &mut [F],
    level_rows: &[i32],
    level_offsets: &[u32],
    status: &mut [i32],
    b_u32: u32,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let block_dim = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;
    let b = b_u32 as usize;
    while lvl < lvl_end {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;
        let mut idx = tid;
        while idx < count {
            let brow = level_rows[start + idx] as usize;
            bsr_ilu0_factorize_block_row::<F>(
                brow, b, lu_row_ptr, diag_pos, entry_meta, elim_pairs, lu_vals, status,
            );
            idx += block_dim;
        }
        sync_storage();
        lvl += 1;
    }
}

/// GPU wavefront block Incomplete LU `BSR-ILU(0)` preconditioner (`A ≈ L U`) for general
/// non-symmetric [`BsrMatrix`] systems.
///
/// Commonly used to precondition GMRES ([`crate::gmres_solve`], [`crate::GmresSolver`]),
/// FGMRES ([`crate::FgmresSolver`]), and BiCGSTAB ([`crate::bicgstab_solve`]) on coupled
/// non-symmetric multi-DOF problems such as compressible/incompressible CFD, Navier-Stokes
/// (`b = 4` or `5`), and coupled multiphysics Jacobians. Retaining exact `b × b` block
/// pivots and dense block coupling avoids scalar zero-pivot breakdowns on saddle-point or
/// strongly coupled blocks while accelerating convergence relative to scalar `ILU(0)`.
///
/// Matches `cuSPARSE` `bsrilu02` conventions: stores the combined `L + U` factors in a single
/// [`BsrMatrix`] with unit lower-triangular `L_{ii}` and non-unit upper-triangular `U_{ii}`
/// packed in place on diagonal blocks. Symbolic elimination pairs and both
/// [`BsrTriangularAnalysis`] schedules are built once in [`Self::from_bsr`] so
/// [`Preconditioner::apply`] and [`Self::refactorize`] perform **zero GPU allocations**.
///
/// # References
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Ch. 10.
/// - M. Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the
///   Preconditioned Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
pub struct BsrIlu0Preconditioner<F: Float + CubeElement> {
    mb: usize,
    b: usize,
    src_nnzb: usize,
    lu: BsrMatrix<F>,
    src_block_map: Handle,
    diag_pos: Handle,
    entry_meta: Handle,
    entry_meta_len: usize,
    elim_pairs: Handle,
    elim_pairs_len: usize,
    l_analysis: BsrTriangularAnalysis,
    u_analysis: BsrTriangularAnalysis,
    status: Handle,
    scratch: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> BsrIlu0Preconditioner<F> {
    /// Analyzes the block sparsity pattern of a general square [`BsrMatrix`] `a` and computes
    /// its initial GPU wavefront `BSR-ILU(0)` factorization `A ≈ L U`.
    ///
    /// Sorts block columns per row, locates diagonal blocks, constructs the branch-free block
    /// elimination pair schedule and both lower/upper [`BsrTriangularAnalysis`] schedules, and
    /// invokes [`Self::refactorize`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Square [`BsrMatrix`] with a structural diagonal block in every block row.
    ///
    /// # Returns
    /// An initialized [`BsrIlu0Preconditioner`] implementing [`Preconditioner`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not block-square.
    /// - [`LibreSparseError::InvalidCsr`] if any block row is missing its diagonal block.
    /// - [`LibreSparseError::NumericalBreakdown`] if a zero pivot is encountered during
    ///   in-place Doolittle LU on a diagonal block.
    /// - [`LibreSparseError::DeviceError`] if reading the sparsity pattern or status flag from
    ///   the device fails.
    ///
    /// # References
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
    /// - M. Naumov (2011), *Parallel Solution of Sparse Triangular Linear Systems in the
    ///   Preconditioned Iterative Methods on the GPU*, NVIDIA Technical Report NVR-2011-001.
    pub fn from_bsr(client: &Client, a: &BsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_bsr")?;
        if a.num_block_rows() != a.num_block_cols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BsrIlu0Preconditioner::from_bsr (matrix must be square)",
                expected: a.num_block_rows(),
                actual: a.num_block_cols(),
            });
        }
        let mb = a.num_block_rows();
        let b = a.block_size();
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;

        // Sort each block row and record diagonal block positions + source block map.
        let mut lu_rp = Vec::with_capacity(mb + 1);
        let mut lu_ci = Vec::with_capacity(col_ind.len());
        let mut src_map = Vec::with_capacity(col_ind.len());
        let mut diag_pos_host = Vec::with_capacity(mb);
        lu_rp.push(0i32);

        let mut row_entries: Vec<(i32, i32)> = Vec::new();
        for brow in 0..mb {
            row_entries.clear();
            let start = row_ptr[brow] as usize;
            let end = row_ptr[brow + 1] as usize;
            for (off, &bc) in col_ind[start..end].iter().enumerate() {
                row_entries.push((bc, (start + off) as i32));
            }
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            let mut d_pos = None;
            for &(c, src_blk) in &row_entries {
                if c as usize == brow {
                    d_pos = Some(lu_ci.len() as i32);
                }
                lu_ci.push(c);
                src_map.push(src_blk);
            }
            let dp = d_pos.ok_or_else(|| {
                LibreSparseError::InvalidCsr(format!(
                    "BsrIlu0Preconditioner: missing diagonal block at block row {brow}"
                ))
            })?;
            diag_pos_host.push(dp);
            lu_rp.push(lu_ci.len() as i32);
        }

        let nnzb = lu_ci.len();

        // Precompute zero-branch block elimination schedule: for each block p = (brow, j),
        // find all matched pairs (pi, pj) where col[pi] = k < min(brow, j) and row k contains j at pj.
        let mut entry_meta = Vec::with_capacity(2 * (nnzb + 1));
        let mut elim_pairs: Vec<u32> = Vec::new();
        for brow in 0..mb {
            let rs = lu_rp[brow] as usize;
            let re = lu_rp[brow + 1] as usize;
            let r_diag = diag_pos_host[brow] as usize;
            for p in rs..re {
                let j = lu_ci[p] as usize;
                let pair_start = (elim_pairs.len() / 2) as u32;
                entry_meta.push(j as u32);
                entry_meta.push(pair_start);
                let k_limit = brow.min(j);
                let mut pi = rs;
                while pi < r_diag {
                    let k = lu_ci[pi] as usize;
                    if k >= k_limit {
                        break;
                    }
                    let ks = (diag_pos_host[k] as usize) + 1;
                    let ke = lu_rp[k + 1] as usize;
                    if let Ok(rel) = lu_ci[ks..ke].binary_search(&(j as i32)) {
                        let pj = ks + rel;
                        elim_pairs.push(pi as u32);
                        elim_pairs.push(pj as u32);
                    }
                    pi += 1;
                }
            }
        }
        entry_meta.push(0u32);
        entry_meta.push((elim_pairs.len() / 2) as u32);

        let entry_meta_len = entry_meta.len();
        let elim_pairs_len = elim_pairs.len().max(2);

        let lu_rp_h = client.create_from_slice(i32::as_bytes(&lu_rp));
        let lu_ci_h = if nnzb == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&lu_ci))
        };
        let lu_vals_h = client.empty((nnzb * b * b).max(1) * size_of::<F>());
        let lu = BsrMatrix::from_raw_parts_unchecked(mb, mb, b, nnzb, lu_rp_h, lu_ci_h, lu_vals_h);

        let l_analysis =
            BsrTriangularAnalysis::analyze(client, mb, b, &lu_rp, &lu_ci, Uplo::Lower)?;
        let u_analysis =
            BsrTriangularAnalysis::analyze(client, mb, b, &lu_rp, &lu_ci, Uplo::Upper)?;

        let src_block_map = if nnzb == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&src_map))
        };
        let diag_pos = if mb == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&diag_pos_host))
        };
        let entry_meta_h = client.create_from_slice(u32::as_bytes(&entry_meta));
        let elim_pairs_h = if elim_pairs.is_empty() {
            client.create_from_slice(u32::as_bytes(&[0u32, 0u32]))
        } else {
            client.create_from_slice(u32::as_bytes(&elim_pairs))
        };
        let status = client.create_from_slice(i32::as_bytes(&[0i32]));
        let scratch = client.empty((mb * b).max(1) * size_of::<F>());

        let mut prec = Self {
            mb,
            b,
            src_nnzb: a.nnzb(),
            lu,
            src_block_map,
            diag_pos,
            entry_meta: entry_meta_h,
            entry_meta_len,
            elim_pairs: elim_pairs_h,
            elim_pairs_len,
            l_analysis,
            u_analysis,
            status,
            scratch,
        };
        prec.refactorize(client, a)?;
        Ok(prec)
    }

    /// Recomputes the `BSR-ILU(0)` factors `L` and `U` in place on the GPU asynchronously with
    /// **zero GPU allocations** and **zero host synchronization**.
    ///
    /// Suitable for hot inner loops where the matrix retains the same block sparsity pattern
    /// and the caller prefers avoiding host readback of the pivot status flag (any zero pivot
    /// encountered is clamped to `1.0`). Use [`Self::refactorize`] to detect zero-pivot
    /// breakdowns.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Updated [`BsrMatrix`] with the exact same block dimensions, block size, and
    ///   block sparsity pattern as the matrix passed to [`Self::from_bsr`].
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the gather and wavefront `BSR-ILU(0)` factorization kernels.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a`'s block dimensions, block size, or
    ///   `nnzb` disagree with the analyzed matrix.
    pub fn refactorize_unchecked(&mut self, client: &Client, a: &BsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize_unchecked")?;
        if a.num_block_rows() != self.mb
            || a.num_block_cols() != self.mb
            || a.block_size() != self.b
            || a.nnzb() != self.src_nnzb
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BsrIlu0Preconditioner::refactorize",
                expected: self.mb * self.b,
                actual: a.nrows(),
            });
        }
        if self.mb == 0 {
            return Ok(());
        }

        let b2 = self.b * self.b;
        let nnzb = self.lu.nnzb();
        let total = nnzb * b2;
        let (cc_g, cd_g) = launch_config_1d(total.max(1));
        unsafe {
            gather_bsr_factor_blocks_kernel::launch_unchecked::<F>(
                client,
                cc_g,
                cd_g,
                a.values_arg(),
                BufferArg::from_raw_parts(self.src_block_map.clone(), nnzb.max(1)),
                self.lu.values_arg(),
                BufferArg::from_raw_parts(self.status.clone(), 1),
                nnzb as u32,
                b2 as u32,
            );
        }

        for &grp in &self.l_analysis.groups {
            match grp {
                BsrWaveGroup::Fused {
                    lvl_start,
                    lvl_end,
                    threads,
                } => unsafe {
                    bsr_ilu0_fused_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        self.lu.row_ptr_arg(),
                        BufferArg::from_raw_parts(self.diag_pos.clone(), self.mb.max(1)),
                        BufferArg::from_raw_parts(self.entry_meta.clone(), self.entry_meta_len),
                        BufferArg::from_raw_parts(self.elim_pairs.clone(), self.elim_pairs_len),
                        self.lu.values_arg(),
                        BufferArg::from_raw_parts(
                            self.l_analysis.level_rows.clone(),
                            self.mb.max(1),
                        ),
                        BufferArg::from_raw_parts(
                            self.l_analysis.level_offsets_dev.clone(),
                            self.l_analysis.num_levels + 1,
                        ),
                        BufferArg::from_raw_parts(self.status.clone(), 1),
                        self.b as u32,
                        lvl_start as u32,
                        lvl_end as u32,
                    );
                },
                BsrWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        bsr_ilu0_wide_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            self.lu.row_ptr_arg(),
                            BufferArg::from_raw_parts(self.diag_pos.clone(), self.mb.max(1)),
                            BufferArg::from_raw_parts(self.entry_meta.clone(), self.entry_meta_len),
                            BufferArg::from_raw_parts(self.elim_pairs.clone(), self.elim_pairs_len),
                            self.lu.values_arg(),
                            BufferArg::from_raw_parts(
                                self.l_analysis.level_rows.clone(),
                                self.mb.max(1),
                            ),
                            BufferArg::from_raw_parts(self.status.clone(), 1),
                            self.b as u32,
                            start as u32,
                            count as u32,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Recomputes the `BSR-ILU(0)` factors `L` and `U` on the GPU with zero GPU allocations
    /// and verifies that no zero diagonal pivot occurred.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Updated [`BsrMatrix`] matching the analyzed block sparsity pattern.
    ///
    /// # Returns
    /// `Ok(())` if all diagonal-block LU pivots were nonzero.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a`'s block dimensions, block size, or
    ///   `nnzb` disagree with the analyzed matrix.
    /// - [`LibreSparseError::DeviceError`] if reading back the 4-byte device status flag fails.
    /// - [`LibreSparseError::NumericalBreakdown`] if a zero pivot was encountered during
    ///   diagonal-block factorization.
    pub fn refactorize(&mut self, client: &Client, a: &BsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        self.refactorize_unchecked(client, a)?;
        if self.mb == 0 {
            return Ok(());
        }
        let bytes = client
            .read_one(self.status.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let info = *i32::from_bytes(&bytes).first().unwrap_or(&0);
        if info != 0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: format!(
                    "BsrIlu0Preconditioner encountered a zero pivot at row {}",
                    info - 1
                ),
            });
        }
        Ok(())
    }

    /// Borrows the combined packed `L + U` [`BsrMatrix`] factor (`A ≈ L U`).
    #[inline]
    pub fn factor_lu(&self) -> &BsrMatrix<F> {
        &self.lu
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for BsrIlu0Preconditioner<F> {
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        let n = self.mb * self.b;
        if r.len() != n || z.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BsrIlu0Preconditioner::apply",
                expected: n,
                actual: z.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let mut y = DeviceVec::<F>::from_handle(self.scratch.clone(), n);
        bsr_sptrsv(client, &self.l_analysis, Diag::Unit, &self.lu, r, &mut y)?;
        bsr_sptrsv(client, &self.u_analysis, Diag::NonUnit, &self.lu, &y, z)
    }
}

// ============================================================================
// GPU BSR x BSR SpGEMM (BsrSpgemmPlan, bsr_spgemm, bsr_gram)
// ============================================================================

/// Pack `(brow, bcol)` coordinates per output block into `coords[2*blk..2*blk+2]`.
#[cube(launch_unchecked)]
fn pack_block_coords_kernel(c_row_ptr: &[i32], c_col_ind: &[i32], coords: &mut [i32], mb_u32: u32) {
    let mut brow = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mb = mb_u32 as usize;
    while brow < mb {
        let start = c_row_ptr[brow] as usize;
        let end = c_row_ptr[brow + 1] as usize;
        let brow_i32 = brow as i32;
        let mut blk = start;
        while blk < end {
            coords[blk * 2] = brow_i32;
            coords[blk * 2 + 1] = c_col_ind[blk];
            blk += 1;
        }
        brow += stride;
    }
}

/// Check if every block row of `B` has strictly ascending `col_ind`.
#[cube(launch_unchecked)]
fn check_bsr_sorted_kernel(
    row_ptr: &[i32],
    col_ind: &[i32],
    unsorted_flag: &mut [u32],
    mb_u32: u32,
) {
    let mut brow = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mb = mb_u32 as usize;
    while brow < mb {
        let start = row_ptr[brow] as usize;
        let end = row_ptr[brow + 1] as usize;
        if start + 1 < end {
            let mut p = start + 1;
            while p < end {
                if col_ind[p] <= col_ind[p - 1] {
                    unsorted_flag[0] = 1u32;
                }
                p += 1;
            }
        }
        brow += stride;
    }
}

/// Deterministic GPU BSR SpGEMM numeric kernel (8 storage buffers, zero atomics, zero SMEM):
/// 1 thread per output scalar `(c_blk, lr, lc)` computes
/// `C[brow, bcol][lr, lc] = sum_k sum_m A[brow, k][lr, m] * B[k, bcol][m, lc]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bsr_spgemm_numeric_kernel<F: Float + CubeElement>(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    a_vals: &[F],
    b_row_ptr: &[i32],
    b_col_ind: &[i32],
    b_vals: &[F],
    c_coords: &[i32],
    c_vals: &mut [F],
    nnzb_c_u32: u32,
    b_dyn: u32,
    #[comptime] b_const: u32,
    #[comptime] b_is_sorted: bool,
) {
    let bs = b_dyn as usize;
    let b2 = bs * bs;
    let total = (nnzb_c_u32 as usize) * b2;

    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;

    while idx < total {
        let c_blk = idx / b2;
        let rem = idx - c_blk * b2;
        let lr = rem / bs;
        let lc = rem - lr * bs;

        let brow = c_coords[c_blk * 2] as usize;
        let bcol = c_coords[c_blk * 2 + 1];

        let a_start = a_row_ptr[brow] as usize;
        let a_end = a_row_ptr[brow + 1] as usize;

        let mut acc = F::new(0.0_f32);
        let mut pa = a_start;
        while pa < a_end {
            let k = a_col_ind[pa] as usize;
            let b_start = b_row_ptr[k] as usize;
            let b_end = b_row_ptr[k + 1] as usize;

            let mut pb_found = b_end;
            if comptime!(b_is_sorted) {
                let mut lo = b_start;
                let mut hi = b_end;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let mc = b_col_ind[mid];
                    if mc == bcol {
                        pb_found = mid;
                        lo = hi;
                    } else if mc < bcol {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            } else {
                let mut pb = b_start;
                while pb < b_end {
                    if b_col_ind[pb] == bcol {
                        pb_found = pb;
                        pb = b_end;
                    } else {
                        pb += 1;
                    }
                }
            }

            if pb_found < b_end {
                let a_off = pa * b2 + lr * bs;
                let b_off = pb_found * b2 + lc;
                if comptime!(b_const > 0u32) {
                    #[unroll]
                    for m in 0..b_const {
                        let mu = m as usize;
                        acc += a_vals[a_off + mu] * b_vals[b_off + mu * bs];
                    }
                } else {
                    let mut m = 0usize;
                    while m < bs {
                        acc += a_vals[a_off + m] * b_vals[b_off + m * bs];
                        m += 1;
                    }
                }
            }
            pa += 1;
        }

        c_vals[idx] = acc;
        idx += stride;
    }
}

/// Reusable symbolic plan for deterministic GPU BSR × BSR matrix multiplication (`C = A B`).
///
/// Commonly used when multiplying fixed-block-size sparse matrices repeatedly with changing
/// numerical entries but an unchanging block sparsity pattern — for example, forming block
/// Galerkin coarse operators `R A P` in block algebraic multigrid (AMG), block normal
/// equations `G = Aᵀ A` across nonlinear Gauss-Newton / Levenberg-Marquardt steps, or
/// coupled finite-element Schur products.
///
/// [`Self::analyze`] computes the exact sorted block sparsity pattern of `C = A B` on the GPU
/// (via block-level CSR SpGEMM) and packs `(brow, bcol)` coordinates for every output block
/// so [`Self::update_values`] recomputes `C`'s numeric blocks in place with **zero GPU
/// allocations**, **zero float atomics**, and **zero host synchronization**.
///
/// # References
/// - F. G. Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and
///   Permuted Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
/// - S. Dalton, L. Olson, and N. Bell (2015), *Optimizing Sparse Matrix-Matrix Multiplication
///   for the GPU*, ACM Trans. Math. Softw. 41(4), Article 25.
pub struct BsrSpgemmPlan {
    mb: usize,
    kb: usize,
    nb: usize,
    block_size: usize,
    nnzb_c: usize,
    b_is_sorted: bool,
    c_row_ptr: Handle,
    c_col_ind: Handle,
    c_coords: Handle,
    _marker: PhantomData<()>,
}

impl BsrSpgemmPlan {
    /// Analyzes the block sparsity patterns of `a` (`m_b × k_b`, block size `b`) and `b`
    /// (`k_b × n_b`, block size `b`) on the GPU to construct the exact sorted output block
    /// pattern of `C = A B`.
    ///
    /// Also checks whether `b`'s block column indices are strictly ascending per block row so
    /// the numeric kernel can use binary search instead of linear scan during inner block
    /// matching.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Left [`BsrMatrix`] operand of block shape `m_b × k_b` and block size `b`.
    /// - `b`: Right [`BsrMatrix`] operand of block shape `k_b × n_b` and block size `b`.
    ///
    /// # Returns
    /// A reusable [`BsrSpgemmPlan`] holding the output pattern `(c_row_ptr, c_col_ind)` and
    /// packed output block coordinates.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a.block_size() != b.block_size()` or
    ///   `a.num_block_cols() != b.num_block_rows()`.
    /// - [`LibreSparseError::DeviceError`] if reading the sorted-check flag or running the
    ///   symbolic block CSR SpGEMM fails.
    ///
    /// # References
    /// - F. G. Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and
    ///   Permuted Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
    /// - S. Dalton, L. Olson, and N. Bell (2015), *Optimizing Sparse Matrix-Matrix
    ///   Multiplication for the GPU*, ACM Trans. Math. Softw. 41(4), Article 25.
    pub fn analyze<F: Float + CubeElement>(
        client: &Client,
        a: &BsrMatrix<F>,
        b: &BsrMatrix<F>,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        if a.block_size() != b.block_size() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BsrSpgemmPlan::analyze (block_size mismatch)",
                expected: a.block_size(),
                actual: b.block_size(),
            });
        }
        if a.num_block_cols() != b.num_block_rows() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BsrSpgemmPlan::analyze (A.num_block_cols vs B.num_block_rows)",
                expected: a.num_block_cols(),
                actual: b.num_block_rows(),
            });
        }

        let mb = a.num_block_rows();
        let kb = a.num_block_cols();
        let nb = b.num_block_cols();
        let block_size = a.block_size();

        // Check if B's block column indices are strictly sorted per row.
        let unsorted_flag = client.create_from_slice(u32::as_bytes(&[0u32]));
        if kb > 0 && b.nnzb() > 0 {
            let (cc_s, cd_s) = launch_config_1d(kb);
            unsafe {
                check_bsr_sorted_kernel::launch_unchecked(
                    client,
                    cc_s,
                    cd_s,
                    b.row_ptr_arg(),
                    b.col_ind_arg(),
                    BufferArg::from_raw_parts(unsorted_flag.clone(), 1),
                    kb as u32,
                );
            }
        }
        let ubytes = client
            .read_one(unsorted_flag)
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let b_is_sorted = *u32::from_bytes(&ubytes).first().unwrap_or(&0) == 0;

        // Reuse our deterministic GPU CSR SpGEMM on the block sparsity structure so even
        // wide/large rows get fully populated & strictly sorted c_col_ind.
        let dummy_a = client.create_from_slice(f32::as_bytes(&vec![1.0f32; a.nnzb().max(1)]));
        let dummy_b = client.create_from_slice(f32::as_bytes(&vec![1.0f32; b.nnzb().max(1)]));
        let a_blk = CsrMatrix::<f32>::from_raw_parts_unchecked(
            mb,
            kb,
            a.nnzb(),
            a.row_ptr_handle().clone(),
            a.col_ind_handle().clone(),
            dummy_a,
        );
        let b_blk = CsrMatrix::<f32>::from_raw_parts_unchecked(
            kb,
            nb,
            b.nnzb(),
            b.row_ptr_handle().clone(),
            b.col_ind_handle().clone(),
            dummy_b,
        );
        let c_blk = csr_spgemm(client, &a_blk, &b_blk)?;
        let nnzb_c = c_blk.nnz();
        let c_row_ptr = c_blk.row_ptr_handle().clone();
        let c_col_ind = c_blk.col_ind_handle().clone();

        let c_coords = client.empty((2 * nnzb_c).max(2) * size_of::<i32>());
        if mb > 0 && nnzb_c > 0 {
            let (cc_p, cd_p) = launch_config_1d(mb);
            unsafe {
                pack_block_coords_kernel::launch_unchecked(
                    client,
                    cc_p,
                    cd_p,
                    BufferArg::from_raw_parts(c_row_ptr.clone(), mb + 1),
                    BufferArg::from_raw_parts(c_col_ind.clone(), nnzb_c),
                    BufferArg::from_raw_parts(c_coords.clone(), 2 * nnzb_c),
                    mb as u32,
                );
            }
        }

        Ok(Self {
            mb,
            kb,
            nb,
            block_size,
            nnzb_c,
            b_is_sorted,
            c_row_ptr,
            c_col_ind,
            c_coords,
            _marker: PhantomData,
        })
    }

    /// Returns the number of block rows `m_b` of the output matrix `C`.
    #[inline]
    pub fn num_block_rows(&self) -> usize {
        self.mb
    }

    /// Returns the number of block columns `n_b` of the output matrix `C`.
    #[inline]
    pub fn num_block_cols(&self) -> usize {
        self.nb
    }

    /// Returns the dense square block dimension `b` of `A`, `B`, and `C`.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Returns the exact number of nonzero blocks (`nnzb`) in the symbolic product `C = A B`.
    #[inline]
    pub fn nnzb(&self) -> usize {
        self.nnzb_c
    }

    /// Computes `C = A B` using this precomputed symbolic plan, returning a newly allocated
    /// [`BsrMatrix`] with sorted block column indices per block row.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Left [`BsrMatrix`] operand matching the analyzed sparsity pattern.
    /// - `b`: Right [`BsrMatrix`] operand matching the analyzed sparsity pattern.
    ///
    /// # Returns
    /// A newly allocated GPU [`BsrMatrix`] holding `C = A B`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` or `b` disagrees with the plan's block
    ///   dimensions or block size.
    pub fn compute<F: Float + CubeElement>(
        &self,
        client: &Client,
        a: &BsrMatrix<F>,
        b: &BsrMatrix<F>,
    ) -> Result<BsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "compute")?;
        let c_vals =
            client.empty((self.nnzb_c * self.block_size * self.block_size).max(1) * size_of::<F>());
        let mut c = BsrMatrix::from_raw_parts_unchecked(
            self.mb,
            self.nb,
            self.block_size,
            self.nnzb_c,
            self.c_row_ptr.clone(),
            self.c_col_ind.clone(),
            c_vals,
        );
        self.update_values(client, a, b, &mut c)?;
        Ok(c)
    }

    /// Recomputes the numeric block values of `C = A B` in place into a pre-allocated output
    /// [`BsrMatrix`] with **zero GPU allocations**, **zero float atomics**, and **zero host
    /// synchronization**.
    ///
    /// Dispatches one thread per output scalar `(c_blk, lr, lc)` with compile-time inner-loop
    /// unrolling for common block sizes `b ∈ {1, 2, 3, 4, 6, 8, 9}`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Left [`BsrMatrix`] operand matching the analyzed sparsity pattern.
    /// - `b`: Right [`BsrMatrix`] operand matching the analyzed sparsity pattern.
    /// - `c`: Pre-allocated output [`BsrMatrix`] (typically returned by a previous call to
    ///   [`Self::compute`]) whose block values are overwritten in place.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the deterministic numeric BSR SpGEMM kernel.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a`, `b`, or `c` disagrees with the plan's
    ///   block dimensions, block size, or output `nnzb`.
    pub fn update_values<F: Float + CubeElement>(
        &self,
        client: &Client,
        a: &BsrMatrix<F>,
        b: &BsrMatrix<F>,
        c: &mut BsrMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        if a.num_block_rows() != self.mb
            || a.num_block_cols() != self.kb
            || b.num_block_rows() != self.kb
            || b.num_block_cols() != self.nb
            || a.block_size() != self.block_size
            || b.block_size() != self.block_size
            || c.block_size() != self.block_size
            || c.nnzb() != self.nnzb_c
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BsrSpgemmPlan::update_values",
                expected: self.nnzb_c,
                actual: c.nnzb(),
            });
        }
        if self.nnzb_c == 0 {
            return Ok(());
        }

        let bs = self.block_size;
        let b_const = match bs {
            1 | 2 | 3 | 4 | 6 | 8 | 9 => bs as u32,
            _ => 0u32,
        };
        let total = self.nnzb_c * bs * bs;
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            bsr_spgemm_numeric_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                b.row_ptr_arg(),
                b.col_ind_arg(),
                b.values_arg(),
                BufferArg::from_raw_parts(self.c_coords.clone(), 2 * self.nnzb_c),
                c.values_arg(),
                self.nnzb_c as u32,
                bs as u32,
                b_const,
                self.b_is_sorted,
            );
        }
        Ok(())
    }
}

/// Computes the deterministic GPU BSR × BSR matrix product `C = A B` with
/// sorted block column indices per row.
///
/// Convenience wrapper that performs symbolic analysis via
/// [`BsrSpgemmPlan::analyze`] followed by numeric block multiplication via
/// [`BsrSpgemmPlan::compute`]. For repeated products with an unchanged block
/// sparsity pattern (such as nonlinear optimization or time-stepping loops),
/// construct and reuse a [`BsrSpgemmPlan`] directly to amortize the symbolic
/// phase and optionally update `C` in place via
/// [`BsrSpgemmPlan::update_values`].
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client.
/// - `a`: Left BSR operand of scalar dimensions `m × k` with block size `b`.
/// - `b`: Right BSR operand of scalar dimensions `k × n` with the same block
///   size `b`.
///
/// # Returns
///
/// A newly allocated [`BsrMatrix`] of scalar dimensions `m × n` and block size
/// `b` storing `C = A B` with strictly increasing block column indices in each
/// block row.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` and `b` have incompatible
///   block sizes or inner dimensions (`a.num_block_cols() != b.num_block_rows()`).
/// - [`LibreSparseError::DeviceError`] if reading block sparsity metadata from
///   the device fails during symbolic analysis.
///
/// # References
///
/// - F. G. Gustavson, *"Two Fast Algorithms for Sparse Matrices: Multiplication
///   and Permuted Transposition"*, ACM Transactions on Mathematical Software,
///   4(3):250–269, 1978.
/// - S. Dalton, L. Olson, and N. Bell, *"Optimizing Sparse Matrix-Matrix
///   Multiplication for the GPU"*, ACM Transactions on Mathematical Software,
///   41(4), Article 25, 2015.
pub fn bsr_spgemm<F: Float + CubeElement>(
    client: &Client,
    a: &BsrMatrix<F>,
    b: &BsrMatrix<F>,
) -> Result<BsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "bsr_spgemm")?;
    let plan = BsrSpgemmPlan::analyze(client, a, b)?;
    plan.compute(client, a, b)
}

/// Computes the deterministic GPU BSR Gram (block normal-equations) matrix
/// `G = Aᵀ A`.
///
/// Forms the explicit BSR transpose `Aᵀ` via [`bsr_transpose`] (transposing
/// both the block graph and each `b × b` dense block) and then evaluates the
/// sorted BSR product `G = Aᵀ A` via [`bsr_spgemm`]. Commonly used to assemble
/// symmetric positive semi-definite block normal equations `Jᵀ J` in nonlinear
/// least-squares solvers, robotics pose-graph optimization, and finite-element
/// systems.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client.
/// - `a`: Input BSR matrix of scalar dimensions `m × n` and block size `b`.
///
/// # Returns
///
/// A newly allocated symmetric [`BsrMatrix`] of scalar dimensions `n × n` and
/// block size `b` storing `G = Aᵀ A` with sorted block column indices per row.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] if device metadata readback fails during
///   transposition or symbolic SpGEMM analysis.
/// - [`LibreSparseError::DimensionMismatch`] if an internal dimension check
///   fails during multiplication.
///
/// # References
///
/// - F. G. Gustavson, *"Two Fast Algorithms for Sparse Matrices: Multiplication
///   and Permuted Transposition"*, ACM Transactions on Mathematical Software,
///   4(3):250–269, 1978.
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM,
///   2003.
pub fn bsr_gram<F: Float + CubeElement>(client: &Client, a: &BsrMatrix<F>) -> Result<BsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "bsr_gram")?;
    let at = bsr_transpose(client, a)?;
    bsr_spgemm(client, &at, a)
}
