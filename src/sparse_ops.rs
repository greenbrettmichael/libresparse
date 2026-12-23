//! Tier 15 — Complete `cuSPARSE` 12.x generic sparse operations, format conversions,
//! pruning, and complex sparse parity.
//!
//! Provides portable GPU implementations across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL
//! (`wgpu`) for:
//! - **Multi-RHS Sparse Triangular Solve (`SpSM`)**: [`csr_spsm`], [`csr_spsm_op`],
//!   [`csr_spsm_i64`], [`zcsr_spsm`], and [`bsr_spsm`].
//! - **Sampled Dense-Dense Matrix Multiplication (`SDDMM`)**: [`csr_sddmm`] and [`zcsr_sddmm`].
//! - **Sparse Vector Level-1 (`SpVec`)**: [`SparseVec`], [`spvv`], [`gather_vec`],
//!   [`scatter_vec`], [`spvec_axpby`], and [`spvec_rot`].
//! - **Format Ecosystem & Conversions**: [`CscMatrix`], [`ComplexCscMatrix`], [`CooMatrix`],
//!   [`csr_to_csc`], [`csc_to_csr`], [`csc_spmv`], [`csc_spmv_op`], [`csc_spmm`], [`zcsc_spmv`],
//!   [`zcsc_spmm`], [`csr_to_coo`], [`coo_spmv`], [`coo_to_csr_i64`], [`zcoo_to_csr`],
//!   [`csr_to_dense`], [`zcsr_to_dense`], [`dense_to_csr`], [`zdense_to_csr`], [`csr_prune`],
//!   and [`csr_sort_indices`].
//! - **Complex Sparse Completeness**: [`zcsr_transpose`], [`zcsr_geam`], [`zcsr_spgemm`],
//!   [`ComplexCsrMatrix64`], [`zcsr_spmv_i64`], [`zcsr_spmm_i64`], [`zcsr_sptrsv_i64`],
//!   [`zcsr_spsm_i64`], [`ComplexBsrMatrix`], [`zbsr_spmv`], [`zbsr_spmm`], and 64-bit complex
//!   direct solver wrappers ([`ComplexSparseCholesky64`], [`ComplexSparseLdlt64`],
//!   [`ComplexSparseLu64`], [`ComplexSparseQr64`]).

use core::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::scal;
use crate::bsr::{BsrMatrix, BsrTriangularAnalysis, BsrWaveGroup};
use crate::complex::{
    Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp, ComplexSymmetry,
    zcsr_spmm, zcsr_spmv_op,
};
use crate::complex_sparse::{
    ComplexSparseCholesky, ComplexSparseLdlt, ComplexSparseLu, ComplexSparseQr,
};
use crate::csr64::CsrTriangularAnalysis64;
use crate::dense::DenseMatrix;
use crate::descriptors::{Diag, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::ordering::Ordering;
use crate::radix_sort::coo_to_csr;
use crate::sparse_ldlt::{Inertia, LdltConfig};
use crate::spgemm::{csr_geam, csr_spgemm};
use crate::spmm::{CsrTransposePlan, csr_spmm, csr_spmv_op, csr_transpose};
use crate::sptrsv::{CsrTriangularAnalysis, WavefrontGroup};
use crate::types::{CsrMatrix, CsrMatrix64, DeviceVec, WORKGROUP_SIZE, next_pattern_id};

const MAX_GRID_X: usize = 32_768;
const SPSM_COL_TILE: usize = 4;
const SDDMM_WARP_GROUP: usize = 16;
const SDDMM_ROW_TILE: usize = 16;
const SDDMM_K_TILE: usize = 64;
const SDDMM_K_STRIDE: usize = SDDMM_K_TILE + 1;

#[inline]
fn grid_2d_for_blocks(num_blocks: usize, z: usize) -> CubeCount {
    let gx = num_blocks.clamp(1, MAX_GRID_X);
    let gy = num_blocks.div_ceil(gx).max(1);
    CubeCount::Static(gx as u32, gy as u32, z.max(1) as u32)
}

#[inline]
fn grid_2d_for_threads(total: usize, wg: u32) -> (CubeCount, CubeDim) {
    let blocks = total.div_ceil(wg as usize).max(1);
    (grid_2d_for_blocks(blocks, 1), CubeDim::new_1d(wg))
}

// ============================================================================
// 1. Sparse Vector (SpVec) & Level-1 Operations
// ============================================================================

/// Device-resident 0-based sparse vector storing `nnz` index/value pairs for a logical
/// vector of length `len`.
///
/// Mirrors `cusparseSpVecDescr_t` in NVIDIA `cuSPARSE`.
pub struct SparseVec<R: Runtime, F: Float + CubeElement> {
    indices: Handle,
    values: DeviceVec<R, F>,
    len: usize,
}

impl<R: Runtime, F: Float + CubeElement> SparseVec<R, F> {
    /// Upload a validated 0-based sparse vector `(len, indices, values)` to device.
    pub fn from_host(
        client: &ComputeClient<R>,
        len: usize,
        indices: &[i32],
        values: &[F],
    ) -> Result<Self> {
        if indices.len() != values.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseVec::from_host (indices vs values)",
                expected: indices.len(),
                actual: values.len(),
            });
        }
        let len_i32 = len as i32;
        for (k, &idx) in indices.iter().enumerate() {
            if idx < 0 || idx >= len_i32 {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "SparseVec::from_host: index[{k}] = {idx} out of bounds [0, {len})"
                )));
            }
        }
        let idx_handle = if indices.is_empty() {
            client.create_from_slice(i32::as_bytes(&[0i32]))
        } else {
            client.create_from_slice(i32::as_bytes(indices))
        };
        let val_vec = if values.is_empty() {
            DeviceVec::uninit(client, 0)
        } else {
            DeviceVec::from_slice(client, values)
        };
        Ok(Self {
            indices: idx_handle,
            values: val_vec,
            len,
        })
    }

    /// Logical vector length.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// True if logical length is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of stored nonzero entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Borrow the underlying device values vector (length `nnz`).
    #[inline]
    pub fn values(&self) -> &DeviceVec<R, F> {
        &self.values
    }

    /// Mutably borrow the underlying device values vector (length `nnz`).
    #[inline]
    pub fn values_mut(&mut self) -> &mut DeviceVec<R, F> {
        &mut self.values
    }

    #[inline]
    pub(crate) fn indices_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.indices.clone(), self.nnz().max(1)) }
    }

    /// Download `(indices, values)` to host.
    pub fn to_host(&self, client: &ComputeClient<R>) -> Result<(Vec<i32>, Vec<F>)> {
        if self.nnz() == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let ibytes = client
            .read_one(self.indices.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let indices = i32::from_bytes(&ibytes)[..self.nnz()].to_vec();
        let values = self.values.to_vec(client)?;
        Ok((indices, values))
    }
}

#[cube(launch_unchecked)]
fn gather_vec_kernel<F: Float + CubeElement>(
    dense: &Array<F>,
    indices: &Array<i32>,
    sparse_vals: &mut Array<F>,
    nnz: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < nnz as usize {
        let idx = indices[tid] as usize;
        sparse_vals[tid] = dense[idx];
    }
}

#[cube(launch_unchecked)]
fn scatter_vec_kernel<F: Float + CubeElement>(
    sparse_vals: &Array<F>,
    indices: &Array<i32>,
    dense: &mut Array<F>,
    nnz: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < nnz as usize {
        let idx = indices[tid] as usize;
        dense[idx] = sparse_vals[tid];
    }
}

#[cube(launch_unchecked)]
fn spvec_axpy_scatter_kernel<F: Float + CubeElement>(
    alpha: F,
    sparse_vals: &Array<F>,
    indices: &Array<i32>,
    dense: &mut Array<F>,
    nnz: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < nnz as usize {
        let idx = indices[tid] as usize;
        dense[idx] += alpha * sparse_vals[tid];
    }
}

#[cube(launch_unchecked)]
fn spvec_rot_kernel<F: Float + CubeElement>(
    indices: &Array<i32>,
    x_vals: &mut Array<F>,
    y_dense: &mut Array<F>,
    c: F,
    s: F,
    nnz: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < nnz as usize {
        let idx = indices[tid] as usize;
        let xv = x_vals[tid];
        let yv = y_dense[idx];
        x_vals[tid] = c * xv + s * yv;
        y_dense[idx] = c * yv - s * xv;
    }
}

/// GPU sparse-vector gather (`cusparseGather`): `x.values[k] = y[x.indices[k]]`.
pub fn gather_vec<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    y_dense: &DeviceVec<R, F>,
    x_sparse: &mut SparseVec<R, F>,
) -> Result<()> {
    if y_dense.len() != x_sparse.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gather_vec (y_dense vs x_sparse)",
            expected: x_sparse.len(),
            actual: y_dense.len(),
        });
    }
    let nnz = x_sparse.nnz();
    if nnz == 0 {
        return Ok(());
    }
    let (count, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        gather_vec_kernel::launch_unchecked::<F, R>(
            client,
            count,
            dim,
            y_dense.as_arg(),
            x_sparse.indices_arg(),
            x_sparse.values.as_arg(),
            nnz as u32,
        );
    }
    Ok(())
}

/// GPU sparse-vector scatter (`cusparseScatter`): `y[x.indices[k]] = x.values[k]`.
///
/// Assumes unique indices in `x_sparse`.
pub fn scatter_vec<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x_sparse: &SparseVec<R, F>,
    y_dense: &mut DeviceVec<R, F>,
) -> Result<()> {
    if y_dense.len() != x_sparse.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "scatter_vec (x_sparse vs y_dense)",
            expected: x_sparse.len(),
            actual: y_dense.len(),
        });
    }
    let nnz = x_sparse.nnz();
    if nnz == 0 {
        return Ok(());
    }
    let (count, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        scatter_vec_kernel::launch_unchecked::<F, R>(
            client,
            count,
            dim,
            x_sparse.values.as_arg(),
            x_sparse.indices_arg(),
            y_dense.as_arg(),
            nnz as u32,
        );
    }
    Ok(())
}

/// Fused grid-stride SpVV pass-1 reduction: computes `sum(x_vals[k] * y_dense[x_indices[k]])`
/// per CTA without materializing a temporary gathered vector.
#[cube(launch_unchecked)]
fn spvv_reduce_pass1_kernel<F: Float + CubeElement>(
    x_indices: &Array<i32>,
    x_vals: &Array<F>,
    y_dense: &Array<F>,
    partials: &mut Array<F>,
    nnz: u32,
) {
    let tid = UNIT_POS_X as usize;
    let cta = CUBE_POS_X as usize;
    let total_threads = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mut i = cta * (CUBE_DIM_X as usize) + tid;
    let mut acc = F::new(0.0);
    while i < nnz as usize {
        let idx = x_indices[i] as usize;
        acc += x_vals[i] * y_dense[idx];
        i += total_threads;
    }

    let mut s_red = SharedMemory::<F>::new(256usize);
    s_red[tid] = acc;
    sync_cube();

    let mut offset = 128usize;
    while offset > 0 {
        if tid < offset {
            let v = s_red[tid + offset];
            s_red[tid] += v;
        }
        sync_cube();
        offset >>= 1;
    }
    if tid == 0 {
        partials[cta] = s_red[0];
    }
}

#[cube(launch_unchecked)]
fn spvv_reduce_pass2_kernel<F: Float + CubeElement>(
    partials: &Array<F>,
    out: &mut Array<F>,
    count: u32,
) {
    let tid = UNIT_POS_X as usize;
    let mut acc = F::new(0.0);
    let mut i = tid;
    while i < count as usize {
        acc += partials[i];
        i += 256usize;
    }
    let mut s_red = SharedMemory::<F>::new(256usize);
    s_red[tid] = acc;
    sync_cube();
    let mut offset = 128usize;
    while offset > 0 {
        if tid < offset {
            let v = s_red[tid + offset];
            s_red[tid] += v;
        }
        sync_cube();
        offset >>= 1;
    }
    if tid == 0 {
        out[0] = s_red[0];
    }
}

/// GPU sparse-vector dot product (`cusparseSpVV`): returns $x_{\text{sparse}}^T y_{\text{dense}}$.
pub fn spvv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x_sparse: &SparseVec<R, F>,
    y_dense: &DeviceVec<R, F>,
) -> Result<F> {
    if y_dense.len() != x_sparse.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "spvv (x_sparse vs y_dense)",
            expected: x_sparse.len(),
            actual: y_dense.len(),
        });
    }
    let nnz = x_sparse.nnz();
    if nnz == 0 {
        return Ok(F::new(0.0));
    }
    let num_blocks = nnz.div_ceil(WORKGROUP_SIZE as usize).clamp(1, 256);
    let partials = DeviceVec::<R, F>::uninit(client, num_blocks);
    let out = DeviceVec::<R, F>::uninit(client, 1);
    unsafe {
        spvv_reduce_pass1_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(num_blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            x_sparse.indices_arg(),
            x_sparse.values.as_arg(),
            y_dense.as_arg(),
            partials.as_arg(),
            nnz as u32,
        );
        spvv_reduce_pass2_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            partials.as_arg(),
            out.as_arg(),
            num_blocks as u32,
        );
    }
    let host = out.to_vec(client)?;
    Ok(host[0])
}

/// GPU sparse-dense `axpby` (`cusparseAxpby`): $y \leftarrow \alpha x_{\text{sparse}} + \beta y$.
///
/// Assumes unique indices in `x_sparse`.
pub fn spvec_axpby<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: F,
    x_sparse: &SparseVec<R, F>,
    beta: F,
    y_dense: &mut DeviceVec<R, F>,
) -> Result<()> {
    if y_dense.len() != x_sparse.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "spvec_axpby (x_sparse vs y_dense)",
            expected: x_sparse.len(),
            actual: y_dense.len(),
        });
    }
    if beta == F::new(0.0) {
        y_dense.fill_zero(client);
    } else if beta != F::new(1.0) {
        scal(client, beta, y_dense)?;
    }
    let nnz = x_sparse.nnz();
    if nnz == 0 || alpha == F::new(0.0) {
        return Ok(());
    }
    let (count, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        spvec_axpy_scatter_kernel::launch_unchecked::<F, R>(
            client,
            count,
            dim,
            alpha,
            x_sparse.values.as_arg(),
            x_sparse.indices_arg(),
            y_dense.as_arg(),
            nnz as u32,
        );
    }
    Ok(())
}

/// GPU sparse-dense Givens rotation (`cusparseRot`).
///
/// For each stored entry `k` at index `i = x.indices[k]`:
/// `x[k]' = c * x[k] + s * y[i]`, `y[i]' = c * y[i] - s * x[k]`.
pub fn spvec_rot<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x_sparse: &mut SparseVec<R, F>,
    y_dense: &mut DeviceVec<R, F>,
    c: F,
    s: F,
) -> Result<()> {
    if y_dense.len() != x_sparse.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "spvec_rot (x_sparse vs y_dense)",
            expected: x_sparse.len(),
            actual: y_dense.len(),
        });
    }
    let nnz = x_sparse.nnz();
    if nnz == 0 {
        return Ok(());
    }
    let (count, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        spvec_rot_kernel::launch_unchecked::<F, R>(
            client,
            count,
            dim,
            x_sparse.indices_arg(),
            x_sparse.values.as_arg(),
            y_dense.as_arg(),
            c,
            s,
            nnz as u32,
        );
    }
    Ok(())
}

// ============================================================================
// 2. Multi-RHS Sparse Triangular Solve (SpSM: CSR32, CSR64, Complex CSR, BSR)
// ============================================================================

#[cube(launch_unchecked)]
fn copy_scale_dense_kernel<F: Float + CubeElement>(
    b: &Array<F>,
    x: &mut Array<F>,
    alpha: F,
    nrows: u32,
    ncols: u32,
    ldb: u32,
    ldx: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let m = nrows as usize;
    let k = ncols as usize;
    if tid < m * k {
        let row = tid % m;
        let col = tid / m;
        x[col * (ldx as usize) + row] = alpha * b[col * (ldb as usize) + row];
    }
}

/// Wide-level CSR SpSM kernel: processes 4 dense RHS columns per thread to amortize CSR
/// index/value reads 4x. Storage buffers: 5 (`row_ptr`, `col_ind`, `values`, `level_rows`, `x`).
#[cube(launch_unchecked)]
fn csr_spsm_wide_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    level_rows: &Array<i32>,
    x: &mut Array<F>,
    level_start: u32,
    level_count: u32,
    nrhs: u32,
    ldx: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let row_tid = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c0 = (CUBE_POS_Y as usize) * SPSM_COL_TILE;
    if row_tid >= level_count as usize || c0 >= nrhs as usize {
        terminate!();
    }

    let row = level_rows[level_start as usize + row_tid] as usize;
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;
    let ld = ldx as usize;
    let nc = nrhs as usize;

    let c1 = c0 + 1;
    let c2 = c0 + 2;
    let c3 = c0 + 3;
    let has1 = c1 < nc;
    let has2 = c2 < nc;
    let has3 = c3 < nc;

    let mut s0 = x[c0 * ld + row];
    let mut s1 = if has1 { x[c1 * ld + row] } else { F::new(0.0) };
    let mut s2 = if has2 { x[c2 * ld + row] } else { F::new(0.0) };
    let mut s3 = if has3 { x[c3 * ld + row] } else { F::new(0.0) };
    let mut diag = F::new(1.0);

    let mut k = start;
    while k < end {
        let col = col_ind[k] as usize;
        if col == row {
            if !is_unit {
                diag = values[k];
            }
        } else if (is_lower && col < row) || (!is_lower && col > row) {
            let v = values[k];
            s0 -= v * x[c0 * ld + col];
            if has1 {
                s1 -= v * x[c1 * ld + col];
            }
            if has2 {
                s2 -= v * x[c2 * ld + col];
            }
            if has3 {
                s3 -= v * x[c3 * ld + col];
            }
        }
        k += 1;
    }

    if !is_unit {
        let inv_d = F::new(1.0) / diag;
        s0 *= inv_d;
        s1 *= inv_d;
        s2 *= inv_d;
        s3 *= inv_d;
    }

    x[c0 * ld + row] = s0;
    if has1 {
        x[c1 * ld + row] = s1;
    }
    if has2 {
        x[c2 * ld + row] = s2;
    }
    if has3 {
        x[c3 * ld + row] = s3;
    }
}

/// Fused single-CTA-per-column-tile CSR SpSM kernel executing consecutive narrow levels with
/// workgroup-uniform `sync_storage()`. Storage buffers: 6 (`row_ptr`, `col_ind`, `values`,
/// `level_rows`, `level_offsets`, `x`).
#[cube(launch_unchecked)]
fn csr_spsm_fused_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    level_rows: &Array<i32>,
    level_offsets: &Array<u32>,
    x: &mut Array<F>,
    lvl_start: u32,
    lvl_end: u32,
    nrhs: u32,
    ldx: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let c0 = (CUBE_POS_X as usize) * SPSM_COL_TILE;
    if c0 >= nrhs as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let ld = ldx as usize;
    let nc = nrhs as usize;

    let c1 = c0 + 1;
    let c2 = c0 + 2;
    let c3 = c0 + 3;
    let has1 = c1 < nc;
    let has2 = c2 < nc;
    let has3 = c3 < nc;

    let mut lvl = lvl_start as usize;
    while lvl < lvl_end as usize {
        let l_start = level_offsets[lvl] as usize;
        let l_end = level_offsets[lvl + 1] as usize;
        let l_count = l_end - l_start;

        let mut i = tid;
        while i < l_count {
            let row = level_rows[l_start + i] as usize;
            let start = row_ptr[row] as usize;
            let end = row_ptr[row + 1] as usize;

            let mut s0 = x[c0 * ld + row];
            let mut s1 = if has1 { x[c1 * ld + row] } else { F::new(0.0) };
            let mut s2 = if has2 { x[c2 * ld + row] } else { F::new(0.0) };
            let mut s3 = if has3 { x[c3 * ld + row] } else { F::new(0.0) };
            let mut diag = F::new(1.0);

            let mut k = start;
            while k < end {
                let col = col_ind[k] as usize;
                if col == row {
                    if !is_unit {
                        diag = values[k];
                    }
                } else if (is_lower && col < row) || (!is_lower && col > row) {
                    let v = values[k];
                    s0 -= v * x[c0 * ld + col];
                    if has1 {
                        s1 -= v * x[c1 * ld + col];
                    }
                    if has2 {
                        s2 -= v * x[c2 * ld + col];
                    }
                    if has3 {
                        s3 -= v * x[c3 * ld + col];
                    }
                }
                k += 1;
            }

            if !is_unit {
                let inv_d = F::new(1.0) / diag;
                s0 *= inv_d;
                s1 *= inv_d;
                s2 *= inv_d;
                s3 *= inv_d;
            }

            x[c0 * ld + row] = s0;
            if has1 {
                x[c1 * ld + row] = s1;
            }
            if has2 {
                x[c2 * ld + row] = s2;
            }
            if has3 {
                x[c3 * ld + row] = s3;
            }
            i += stride;
        }
        sync_storage();
        lvl += 1;
    }
}

/// Level-scheduled GPU CSR sparse triangular solve with multiple dense right-hand sides
/// (`cusparseSpSM`): solves $L X = \alpha B$ (`Uplo::Lower`) or $U X = \alpha B$ (`Uplo::Upper`).
///
/// Reuses [`CsrTriangularAnalysis`] and processes 4 RHS columns per thread in registers to cut
/// CSR index/value memory traffic by 4x.
pub fn csr_spsm<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    analysis: &CsrTriangularAnalysis<R>,
    a: &CsrMatrix<R, F>,
    diag: Diag,
    alpha: F,
    b: &DenseMatrix<R, F>,
    x: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let n = analysis.n;
    if a.nrows() != n || a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spsm (matrix vs analysis)",
            expected: n,
            actual: a.nrows(),
        });
    }
    if let Some(expected_id) = analysis.expected_pattern_id
        && a.pattern_id() != expected_id
    {
        return Err(LibreSparseError::InvalidCsr(
            "csr_spsm: CsrTriangularAnalysis was built for a different sparsity pattern".into(),
        ));
    }
    if b.nrows() != n || x.nrows() != n || b.ncols() != x.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spsm (b/x dimensions)",
            expected: n,
            actual: x.nrows(),
        });
    }
    let nrhs = b.ncols();
    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    // X <- alpha * B
    let (copy_count, copy_dim) = grid_2d_for_threads(n * nrhs, WORKGROUP_SIZE);
    unsafe {
        copy_scale_dense_kernel::launch_unchecked::<F, R>(
            client,
            copy_count,
            copy_dim,
            b.as_array_arg(),
            x.as_array_arg(),
            alpha,
            n as u32,
            nrhs as u32,
            b.ld() as u32,
            x.ld() as u32,
        );
    }

    let is_lower = matches!(analysis.uplo, Uplo::Lower);
    let is_unit = matches!(diag, Diag::Unit);
    let col_tiles = nrhs.div_ceil(SPSM_COL_TILE);

    for &group in &analysis.groups {
        match group {
            WavefrontGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => unsafe {
                csr_spsm_fused_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(col_tiles as u32, 1, 1),
                    CubeDim::new_1d(threads),
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    ArrayArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)),
                    ArrayArg::from_raw_parts(
                        analysis.level_offsets_dev.clone(),
                        analysis.num_levels + 1,
                    ),
                    x.as_array_arg(),
                    lvl_start as u32,
                    lvl_end as u32,
                    nrhs as u32,
                    x.ld() as u32,
                    is_lower,
                    is_unit,
                );
            },
            WavefrontGroup::Wide { start, count } => {
                let row_blocks = count.div_ceil(WORKGROUP_SIZE as usize).max(1);
                unsafe {
                    csr_spsm_wide_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(row_blocks as u32, col_tiles as u32, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.values_arg(),
                        ArrayArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)),
                        x.as_array_arg(),
                        start as u32,
                        count as u32,
                        nrhs as u32,
                        x.ld() as u32,
                        is_lower,
                        is_unit,
                    );
                }
            }
        }
    }

    Ok(())
}

/// Convenience multi-RHS CSR triangular solve supporting both `Transpose::NoTrans` and
/// `Transpose::Trans`: solves $\operatorname{op}(A) X = \alpha B$.
#[allow(clippy::too_many_arguments)]
pub fn csr_spsm_op<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    uplo: Uplo,
    diag: Diag,
    trans: Transpose,
    alpha: F,
    b: &DenseMatrix<R, F>,
    x: &mut DenseMatrix<R, F>,
) -> Result<()> {
    match trans {
        Transpose::NoTrans => {
            let analysis = CsrTriangularAnalysis::analyze_csr(client, a, uplo)?;
            csr_spsm(client, &analysis, a, diag, alpha, b, x)
        }
        Transpose::Trans => {
            let at = csr_transpose(client, a)?;
            let flipped = match uplo {
                Uplo::Lower => Uplo::Upper,
                Uplo::Upper => Uplo::Lower,
            };
            let analysis = CsrTriangularAnalysis::analyze_csr(client, &at, flipped)?;
            csr_spsm(client, &analysis, &at, diag, alpha, b, x)
        }
    }
}

#[cube(launch_unchecked)]
fn csr_spsm_i64_wide_kernel<F: Float + CubeElement>(
    row_ptr_u32: &Array<u32>,
    col_ind_u32: &Array<u32>,
    values: &Array<F>,
    level_rows: &Array<i32>,
    x: &mut Array<F>,
    level_start: u32,
    level_count: u32,
    nrhs: u32,
    ldx: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let row_tid = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c0 = (CUBE_POS_Y as usize) * SPSM_COL_TILE;
    if row_tid >= level_count as usize || c0 >= nrhs as usize {
        terminate!();
    }
    let row = level_rows[level_start as usize + row_tid] as usize;
    let start = row_ptr_u32[row * 2] as usize;
    let end = row_ptr_u32[(row + 1) * 2] as usize;
    let ld = ldx as usize;
    let nc = nrhs as usize;

    let c1 = c0 + 1;
    let c2 = c0 + 2;
    let c3 = c0 + 3;
    let has1 = c1 < nc;
    let has2 = c2 < nc;
    let has3 = c3 < nc;

    let mut s0 = x[c0 * ld + row];
    let mut s1 = if has1 { x[c1 * ld + row] } else { F::new(0.0) };
    let mut s2 = if has2 { x[c2 * ld + row] } else { F::new(0.0) };
    let mut s3 = if has3 { x[c3 * ld + row] } else { F::new(0.0) };
    let mut diag = F::new(1.0);

    let mut k = start;
    while k < end {
        let col = col_ind_u32[k * 2] as usize;
        if col == row {
            if !is_unit {
                diag = values[k];
            }
        } else if (is_lower && col < row) || (!is_lower && col > row) {
            let v = values[k];
            s0 -= v * x[c0 * ld + col];
            if has1 {
                s1 -= v * x[c1 * ld + col];
            }
            if has2 {
                s2 -= v * x[c2 * ld + col];
            }
            if has3 {
                s3 -= v * x[c3 * ld + col];
            }
        }
        k += 1;
    }

    if !is_unit {
        let inv_d = F::new(1.0) / diag;
        s0 *= inv_d;
        s1 *= inv_d;
        s2 *= inv_d;
        s3 *= inv_d;
    }
    x[c0 * ld + row] = s0;
    if has1 {
        x[c1 * ld + row] = s1;
    }
    if has2 {
        x[c2 * ld + row] = s2;
    }
    if has3 {
        x[c3 * ld + row] = s3;
    }
}

#[cube(launch_unchecked)]
fn csr_spsm_i64_fused_kernel<F: Float + CubeElement>(
    row_ptr_u32: &Array<u32>,
    col_ind_u32: &Array<u32>,
    values: &Array<F>,
    level_rows: &Array<i32>,
    level_offsets: &Array<u32>,
    x: &mut Array<F>,
    lvl_start: u32,
    lvl_end: u32,
    nrhs: u32,
    ldx: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let c0 = (CUBE_POS_X as usize) * SPSM_COL_TILE;
    if c0 >= nrhs as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let ld = ldx as usize;
    let nc = nrhs as usize;

    let c1 = c0 + 1;
    let c2 = c0 + 2;
    let c3 = c0 + 3;
    let has1 = c1 < nc;
    let has2 = c2 < nc;
    let has3 = c3 < nc;

    let mut lvl = lvl_start as usize;
    while lvl < lvl_end as usize {
        let l_start = level_offsets[lvl] as usize;
        let l_end = level_offsets[lvl + 1] as usize;
        let l_count = l_end - l_start;

        let mut i = tid;
        while i < l_count {
            let row = level_rows[l_start + i] as usize;
            let start = row_ptr_u32[row * 2] as usize;
            let end = row_ptr_u32[(row + 1) * 2] as usize;

            let mut s0 = x[c0 * ld + row];
            let mut s1 = if has1 { x[c1 * ld + row] } else { F::new(0.0) };
            let mut s2 = if has2 { x[c2 * ld + row] } else { F::new(0.0) };
            let mut s3 = if has3 { x[c3 * ld + row] } else { F::new(0.0) };
            let mut diag = F::new(1.0);

            let mut k = start;
            while k < end {
                let col = col_ind_u32[k * 2] as usize;
                if col == row {
                    if !is_unit {
                        diag = values[k];
                    }
                } else if (is_lower && col < row) || (!is_lower && col > row) {
                    let v = values[k];
                    s0 -= v * x[c0 * ld + col];
                    if has1 {
                        s1 -= v * x[c1 * ld + col];
                    }
                    if has2 {
                        s2 -= v * x[c2 * ld + col];
                    }
                    if has3 {
                        s3 -= v * x[c3 * ld + col];
                    }
                }
                k += 1;
            }

            if !is_unit {
                let inv_d = F::new(1.0) / diag;
                s0 *= inv_d;
                s1 *= inv_d;
                s2 *= inv_d;
                s3 *= inv_d;
            }
            x[c0 * ld + row] = s0;
            if has1 {
                x[c1 * ld + row] = s1;
            }
            if has2 {
                x[c2 * ld + row] = s2;
            }
            if has3 {
                x[c3 * ld + row] = s3;
            }
            i += stride;
        }
        sync_storage();
        lvl += 1;
    }
}

/// 64-bit index GPU CSR multi-RHS sparse triangular solve (`cusparseSpSM` 64I).
pub fn csr_spsm_i64<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    analysis: &CsrTriangularAnalysis64<R>,
    a: &CsrMatrix64<R, F>,
    diag: Diag,
    alpha: F,
    b: &DenseMatrix<R, F>,
    x: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let n = analysis.n;
    if a.nrows() != n || a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spsm_i64 (matrix vs analysis)",
            expected: n,
            actual: a.nrows(),
        });
    }
    if let Some(expected_id) = analysis.expected_pattern_id
        && a.pattern_id() != expected_id
    {
        return Err(LibreSparseError::InvalidCsr(
            "csr_spsm_i64: CsrTriangularAnalysis64 was built for a different sparsity pattern"
                .into(),
        ));
    }
    if b.nrows() != n || x.nrows() != n || b.ncols() != x.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spsm_i64 (b/x dimensions)",
            expected: n,
            actual: x.nrows(),
        });
    }
    let nrhs = b.ncols();
    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    let (copy_count, copy_dim) = grid_2d_for_threads(n * nrhs, WORKGROUP_SIZE);
    unsafe {
        copy_scale_dense_kernel::launch_unchecked::<F, R>(
            client,
            copy_count,
            copy_dim,
            b.as_array_arg(),
            x.as_array_arg(),
            alpha,
            n as u32,
            nrhs as u32,
            b.ld() as u32,
            x.ld() as u32,
        );
    }

    let is_lower = matches!(analysis.uplo, Uplo::Lower);
    let is_unit = matches!(diag, Diag::Unit);
    let col_tiles = nrhs.div_ceil(SPSM_COL_TILE);

    for &group in &analysis.groups {
        match group {
            WavefrontGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => unsafe {
                csr_spsm_i64_fused_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(col_tiles as u32, 1, 1),
                    CubeDim::new_1d(threads),
                    a.row_ptr_u32_arg(),
                    a.col_ind_u32_arg(),
                    a.values_arg(),
                    ArrayArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)),
                    ArrayArg::from_raw_parts(
                        analysis.level_offsets_dev.clone(),
                        analysis.num_levels + 1,
                    ),
                    x.as_array_arg(),
                    lvl_start as u32,
                    lvl_end as u32,
                    nrhs as u32,
                    x.ld() as u32,
                    is_lower,
                    is_unit,
                );
            },
            WavefrontGroup::Wide { start, count } => {
                let row_blocks = count.div_ceil(WORKGROUP_SIZE as usize).max(1);
                unsafe {
                    csr_spsm_i64_wide_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(row_blocks as u32, col_tiles as u32, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        a.row_ptr_u32_arg(),
                        a.col_ind_u32_arg(),
                        a.values_arg(),
                        ArrayArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)),
                        x.as_array_arg(),
                        start as u32,
                        count as u32,
                        nrhs as u32,
                        x.ld() as u32,
                        is_lower,
                        is_unit,
                    );
                }
            }
        }
    }

    Ok(())
}

#[cube(launch_unchecked)]
fn zcopy_scale_dense_kernel<F: Float + CubeElement>(
    b_re: &Array<F>,
    b_im: &Array<F>,
    x_re: &mut Array<F>,
    x_im: &mut Array<F>,
    alpha_re: F,
    alpha_im: F,
    nrows: u32,
    ncols: u32,
    ldb: u32,
    ldx: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let m = nrows as usize;
    let k = ncols as usize;
    if tid < m * k {
        let row = tid % m;
        let col = tid / m;
        let bi = col * (ldb as usize) + row;
        let xi = col * (ldx as usize) + row;
        let br = b_re[bi];
        let bim = b_im[bi];
        x_re[xi] = alpha_re * br - alpha_im * bim;
        x_im[xi] = alpha_re * bim + alpha_im * br;
    }
}

/// Complex CSR SpSM kernel (7 storage buffers: row_ptr, col_ind, val_re, val_im, level_rows, x_re, x_im).
#[cube(launch_unchecked)]
fn zcsr_spsm_wide_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    val_re: &Array<F>,
    val_im: &Array<F>,
    level_rows: &Array<i32>,
    x_re: &mut Array<F>,
    x_im: &mut Array<F>,
    level_start: u32,
    level_count: u32,
    nrhs: u32,
    ldx: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let row_tid = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c0 = (CUBE_POS_Y as usize) * 2;
    if row_tid >= level_count as usize || c0 >= nrhs as usize {
        terminate!();
    }
    let row = level_rows[level_start as usize + row_tid] as usize;
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;
    let ld = ldx as usize;
    let c1 = c0 + 1;
    let has1 = c1 < nrhs as usize;

    let mut r0 = x_re[c0 * ld + row];
    let mut i0 = x_im[c0 * ld + row];
    let mut r1 = if has1 {
        x_re[c1 * ld + row]
    } else {
        F::new(0.0)
    };
    let mut i1 = if has1 {
        x_im[c1 * ld + row]
    } else {
        F::new(0.0)
    };
    let mut dr = F::new(1.0);
    let mut di = F::new(0.0);

    let mut k = start;
    while k < end {
        let col = col_ind[k] as usize;
        if col == row {
            if !is_unit {
                dr = val_re[k];
                di = val_im[k];
            }
        } else if (is_lower && col < row) || (!is_lower && col > row) {
            let ar = val_re[k];
            let ai = val_im[k];
            let xr0 = x_re[c0 * ld + col];
            let xi0 = x_im[c0 * ld + col];
            r0 -= ar * xr0 - ai * xi0;
            i0 -= ar * xi0 + ai * xr0;
            if has1 {
                let xr1 = x_re[c1 * ld + col];
                let xi1 = x_im[c1 * ld + col];
                r1 -= ar * xr1 - ai * xi1;
                i1 -= ar * xi1 + ai * xr1;
            }
        }
        k += 1;
    }

    if !is_unit {
        let denom = dr * dr + di * di;
        let inv_d = F::new(1.0) / denom;
        let nr0 = (r0 * dr + i0 * di) * inv_d;
        let ni0 = (i0 * dr - r0 * di) * inv_d;
        r0 = nr0;
        i0 = ni0;
        if has1 {
            let nr1 = (r1 * dr + i1 * di) * inv_d;
            let ni1 = (i1 * dr - r1 * di) * inv_d;
            r1 = nr1;
            i1 = ni1;
        }
    }

    x_re[c0 * ld + row] = r0;
    x_im[c0 * ld + row] = i0;
    if has1 {
        x_re[c1 * ld + row] = r1;
        x_im[c1 * ld + row] = i1;
    }
}

/// Complex GPU CSR multi-RHS sparse triangular solve (`cusparseSpSM` complex).
pub fn zcsr_spsm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    analysis: &CsrTriangularAnalysis<R>,
    a: &ComplexCsrMatrix<R, F>,
    diag: Diag,
    alpha: Complex<F>,
    b: &ComplexDenseMatrix<R, F>,
    x: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    let n = analysis.n;
    if a.nrows() != n || a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_spsm (matrix vs analysis)",
            expected: n,
            actual: a.nrows(),
        });
    }
    if b.nrows() != n || x.nrows() != n || b.ncols() != x.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_spsm (b/x dimensions)",
            expected: n,
            actual: x.nrows(),
        });
    }
    let nrhs = b.ncols();
    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    let (copy_count, copy_dim) = grid_2d_for_threads(n * nrhs, WORKGROUP_SIZE);
    unsafe {
        zcopy_scale_dense_kernel::launch_unchecked::<F, R>(
            client,
            copy_count,
            copy_dim,
            b.re().as_array_arg(),
            b.im().as_array_arg(),
            x.re_mut().as_array_arg(),
            x.im_mut().as_array_arg(),
            alpha.re,
            alpha.im,
            n as u32,
            nrhs as u32,
            b.ld() as u32,
            x.ld() as u32,
        );
    }

    let is_lower = matches!(analysis.uplo, Uplo::Lower);
    let is_unit = matches!(diag, Diag::Unit);
    let col_tiles = nrhs.div_ceil(2);
    // Read level offsets once on host (small vector of num_levels+1 u32) to stay <= 7 storage buffers on WGSL.
    let off_bytes = client
        .read_one(analysis.level_offsets_dev.clone())
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let level_offsets = u32::from_bytes(&off_bytes)[..analysis.num_levels + 1].to_vec();

    for lvl in 0..analysis.num_levels {
        let start = level_offsets[lvl] as usize;
        let count = level_offsets[lvl + 1] as usize - start;
        if count == 0 {
            continue;
        }
        let row_blocks = count.div_ceil(WORKGROUP_SIZE as usize).max(1);
        unsafe {
            zcsr_spsm_wide_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(row_blocks as u32, col_tiles as u32, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.val_re_arg(),
                a.val_im_arg(),
                ArrayArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)),
                x.re().as_array_arg(),
                x.im().as_array_arg(),
                start as u32,
                count as u32,
                nrhs as u32,
                x.ld() as u32,
                is_lower,
                is_unit,
            );
        }
    }

    Ok(())
}

/// Level-scheduled GPU BSR SpSM kernel: 1 thread handles one `(block_row, rhs_col)` pair,
/// solving the small `b x b` triangular diagonal block directly in-place on `x`.
#[cube(launch_unchecked)]
fn bsr_spsm_wide_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    level_rows: &Array<i32>,
    x: &mut Array<F>,
    level_start: u32,
    level_count: u32,
    bs: u32,
    nrhs: u32,
    ldx: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let row_tid = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let col_rhs = CUBE_POS_Y as usize;
    if row_tid >= level_count as usize || col_rhs >= nrhs as usize {
        terminate!();
    }
    let br = level_rows[level_start as usize + row_tid] as usize;
    let b = bs as usize;
    let bb = b * b;
    let ld = ldx as usize;
    let x_col_base = col_rhs * ld;
    let row_base = br * b;

    let start = row_ptr[br] as usize;
    let end = row_ptr[br + 1] as usize;

    let mut diag_blk: u32 = 0xFFFF_FFFFu32;
    let mut k = start;
    while k < end {
        let bc = col_ind[k] as usize;
        if bc == br {
            diag_blk = k as u32;
        } else if (is_lower && bc < br) || (!is_lower && bc > br) {
            let vbase = k * bb;
            let src_base = bc * b;
            // BSR blocks are row-major: entry (r, c) at vbase + r * b + c
            let mut r = 0usize;
            while r < b {
                let mut acc = F::new(0.0);
                let mut c = 0usize;
                while c < b {
                    acc += values[vbase + r * b + c] * x[x_col_base + src_base + c];
                    c += 1;
                }
                x[x_col_base + row_base + r] -= acc;
                r += 1;
            }
        }
        k += 1;
    }

    if diag_blk != 0xFFFF_FFFFu32 {
        let vbase = (diag_blk as usize) * bb;
        if is_lower {
            let mut r = 0usize;
            while r < b {
                let mut s = x[x_col_base + row_base + r];
                let mut c = 0usize;
                while c < r {
                    s -= values[vbase + r * b + c] * x[x_col_base + row_base + c];
                    c += 1;
                }
                if !is_unit {
                    s /= values[vbase + r * b + r];
                }
                x[x_col_base + row_base + r] = s;
                r += 1;
            }
        } else {
            let mut rr = 0usize;
            while rr < b {
                let r = b - 1 - rr;
                let mut s = x[x_col_base + row_base + r];
                let mut c = r + 1;
                while c < b {
                    s -= values[vbase + r * b + c] * x[x_col_base + row_base + c];
                    c += 1;
                }
                if !is_unit {
                    s /= values[vbase + r * b + r];
                }
                x[x_col_base + row_base + r] = s;
                rr += 1;
            }
        }
    }
}

/// Level-scheduled GPU BSR multi-RHS sparse triangular solve (`bsr_spsm`).
pub fn bsr_spsm<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    analysis: &BsrTriangularAnalysis<R>,
    a: &BsrMatrix<R, F>,
    diag: Diag,
    alpha: F,
    b: &DenseMatrix<R, F>,
    x: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let mb = analysis.mb;
    let bs = analysis.block_size;
    let n = mb * bs;
    if a.num_block_rows() != mb || a.num_block_cols() != mb || a.block_size() != bs {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bsr_spsm (matrix vs analysis)",
            expected: n,
            actual: a.nrows(),
        });
    }
    if b.nrows() != n || x.nrows() != n || b.ncols() != x.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bsr_spsm (b/x dimensions)",
            expected: n,
            actual: x.nrows(),
        });
    }
    let nrhs = b.ncols();
    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    let (copy_count, copy_dim) = grid_2d_for_threads(n * nrhs, WORKGROUP_SIZE);
    unsafe {
        copy_scale_dense_kernel::launch_unchecked::<F, R>(
            client,
            copy_count,
            copy_dim,
            b.as_array_arg(),
            x.as_array_arg(),
            alpha,
            n as u32,
            nrhs as u32,
            b.ld() as u32,
            x.ld() as u32,
        );
    }

    let is_lower = matches!(analysis.uplo, Uplo::Lower);
    let is_unit = matches!(diag, Diag::Unit);
    let off_bytes = client
        .read_one(analysis.level_offsets_dev.clone())
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let level_offsets = u32::from_bytes(&off_bytes)[..analysis.num_levels + 1].to_vec();

    // Execute every wavefront level cleanly across all RHS columns in parallel.
    for group in &analysis.groups {
        let (l_start_lvl, l_end_lvl) = match *group {
            BsrWaveGroup::Fused {
                lvl_start, lvl_end, ..
            } => (lvl_start, lvl_end),
            BsrWaveGroup::Wide { start, count } => {
                if count > 0 {
                    let row_blocks = count.div_ceil(WORKGROUP_SIZE as usize).max(1);
                    unsafe {
                        bsr_spsm_wide_kernel::launch_unchecked::<F, R>(
                            client,
                            CubeCount::Static(row_blocks as u32, nrhs as u32, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            a.row_ptr_arg(),
                            a.col_ind_arg(),
                            a.values_arg(),
                            ArrayArg::from_raw_parts(analysis.level_rows.clone(), mb.max(1)),
                            x.as_array_arg(),
                            start as u32,
                            count as u32,
                            bs as u32,
                            nrhs as u32,
                            x.ld() as u32,
                            is_lower,
                            is_unit,
                        );
                    }
                }
                continue;
            }
        };
        for lvl in l_start_lvl..l_end_lvl {
            let start = level_offsets[lvl] as usize;
            let count = level_offsets[lvl + 1] as usize - start;
            if count == 0 {
                continue;
            }
            let row_blocks = count.div_ceil(WORKGROUP_SIZE as usize).max(1);
            unsafe {
                bsr_spsm_wide_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(row_blocks as u32, nrhs as u32, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    ArrayArg::from_raw_parts(analysis.level_rows.clone(), mb.max(1)),
                    x.as_array_arg(),
                    start as u32,
                    count as u32,
                    bs as u32,
                    nrhs as u32,
                    x.ld() as u32,
                    is_lower,
                    is_unit,
                );
            }
        }
    }

    Ok(())
}

// ============================================================================
// 3. Sampled Dense-Dense Matrix Multiplication (SDDMM)
// ============================================================================

/// Expand CSR `row_ptr` into explicit `row_ind[0..nnz]` on GPU via lock-free binary search.
#[cube(launch_unchecked)]
fn csr_expand_row_ind_kernel(
    row_ptr: &Array<i32>,
    row_ind: &mut Array<i32>,
    nrows: u32,
    nnz: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid >= nnz as usize {
        terminate!();
    }
    let target = tid as i32;
    let mut lo = 0usize;
    let mut hi = nrows as usize;
    while lo < hi {
        let mid = (lo + hi + 1) >> 1;
        if row_ptr[mid] <= target {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    row_ind[tid] = lo as i32;
}

/// 1-thread-per-nonzero SDDMM kernel for small `k`.
/// Computes `c[nz] = alpha * dot(op(A)[r, :], op(B)[:, col]) + beta * c[nz]`.
#[cube(launch_unchecked)]
fn csr_sddmm_scalar_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &Array<F>,
    row_ind: &Array<i32>,
    col_ind: &Array<i32>,
    c_vals: &mut Array<F>,
    alpha: F,
    beta: F,
    k_dim: u32,
    lda: u32,
    ldb: u32,
    nnz: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let nz = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if nz >= nnz as usize {
        terminate!();
    }
    let r = row_ind[nz] as usize;
    let col = col_ind[nz] as usize;
    let k_len = k_dim as usize;
    let la = lda as usize;
    let lb = ldb as usize;

    let mut acc = F::new(0.0);
    let mut p = 0usize;
    while p < k_len {
        let av = if trans_a {
            a[r * la + p]
        } else {
            a[p * la + r]
        };
        let bv = if trans_b {
            b[p * lb + col]
        } else {
            b[col * lb + p]
        };
        acc += av * bv;
        p += 1;
    }

    if beta_is_zero {
        c_vals[nz] = alpha * acc;
    } else {
        c_vals[nz] = alpha * acc + beta * c_vals[nz];
    }
}

/// Cooperative 16-lane sub-group SDDMM kernel for `k >= 32`.
/// Each CTA of 256 threads processes 16 nonzeros concurrently with coalesced K-strides and
/// workgroup-uniform shared-memory reduction (WGSL/SPIR-V/CUDA safe).
#[cube(launch_unchecked)]
fn csr_sddmm_group_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &Array<F>,
    row_ind: &Array<i32>,
    col_ind: &Array<i32>,
    c_vals: &mut Array<F>,
    alpha: F,
    beta: F,
    k_dim: u32,
    lda: u32,
    ldb: u32,
    nnz: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let tid = UNIT_POS_X as usize;
    let group_in_cta = tid / SDDMM_WARP_GROUP;
    let lane = tid % SDDMM_WARP_GROUP;
    let groups_per_cta = (CUBE_DIM_X as usize) / SDDMM_WARP_GROUP;
    let cta_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let nz = cta_id * groups_per_cta + group_in_cta;

    let mut s_partial = SharedMemory::<F>::new(256usize);
    let mut acc = F::new(0.0);

    if nz < nnz as usize {
        let r = row_ind[nz] as usize;
        let col = col_ind[nz] as usize;
        let k_len = k_dim as usize;
        let la = lda as usize;
        let lb = ldb as usize;

        let mut p = lane;
        while p < k_len {
            let av = if trans_a {
                a[r * la + p]
            } else {
                a[p * la + r]
            };
            let bv = if trans_b {
                b[p * lb + col]
            } else {
                b[col * lb + p]
            };
            acc += av * bv;
            p += SDDMM_WARP_GROUP;
        }
    }
    s_partial[tid] = acc;
    sync_cube();

    // Tree reduce within each 16-thread group (workgroup-uniform barriers).
    if lane < 8 {
        let v = s_partial[tid + 8];
        s_partial[tid] += v;
    }
    sync_cube();
    if lane < 4 {
        let v = s_partial[tid + 4];
        s_partial[tid] += v;
    }
    sync_cube();
    if lane < 2 {
        let v = s_partial[tid + 2];
        s_partial[tid] += v;
    }
    sync_cube();
    if lane == 0 && nz < nnz as usize {
        let sum = s_partial[tid] + s_partial[tid + 1];
        if beta_is_zero {
            c_vals[nz] = alpha * sum;
        } else {
            c_vals[nz] = alpha * sum + beta * c_vals[nz];
        }
    }
}

/// Coalesced Row-Tile SMEM SDDMM kernel (`R_TILE = 16`, `K_TILE = 64`).
///
/// Each CTA of 256 threads loads `A[r0..r0+15, k_base..k_base+63]` ONCE via 100%-coalesced
/// transactions into shared memory (`10.4 KB` f64 / `5.2 KB` f32, WGSL-safe), then processes
/// all nonzeros across the 16 CSR rows in 16-lane cooperative sub-groups with coalesced `B`
/// reads and zero `row_ind` expansion.
/// Storage buffers: 5 (`a`, `b`, `row_ptr`, `col_ind`, `c_vals`).
#[allow(clippy::manual_div_ceil)]
#[cube(launch_unchecked)]
fn csr_sddmm_row_tiled_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &Array<F>,
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    c_vals: &mut Array<F>,
    alpha: F,
    beta: F,
    m_rows: u32,
    k_dim: u32,
    lda: u32,
    ldb: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let cta_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let m_u = m_rows as usize;
    let r0 = cta_id * SDDMM_ROW_TILE;
    if r0 >= m_u {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let mut rows_in_tile = m_u - r0;
    if rows_in_tile > SDDMM_ROW_TILE {
        rows_in_tile = SDDMM_ROW_TILE;
    }

    let mut s_rp = SharedMemory::<u32>::new(SDDMM_ROW_TILE + 1);
    if tid <= rows_in_tile {
        s_rp[tid] = row_ptr[r0 + tid] as u32;
    }
    sync_cube();

    let nz_start = s_rp[0] as usize;
    let nz_end = s_rp[rows_in_tile] as usize;
    if nz_start == nz_end {
        terminate!();
    }

    let num_nz = nz_end - nz_start;
    let num_iters = (num_nz + SDDMM_WARP_GROUP - 1) / SDDMM_WARP_GROUP;
    let k_len = k_dim as usize;
    let la = lda as usize;
    let lb = ldb as usize;

    let mut s_a = SharedMemory::<F>::new(SDDMM_ROW_TILE * SDDMM_K_STRIDE);
    let mut s_red = SharedMemory::<F>::new(256usize);

    let group = tid / SDDMM_WARP_GROUP;
    let lane = tid % SDDMM_WARP_GROUP;

    let mut k_base = 0usize;
    while k_base < k_len {
        let mut k_chunk = k_len - k_base;
        if k_chunk > SDDMM_K_TILE {
            k_chunk = SDDMM_K_TILE;
        }

        // 1. Coalesced load of A tile into padded shared memory s_a[lr * SDDMM_K_STRIDE + p].
        if !trans_a {
            // A is m x k column-major: consecutive `lr = tx` reads are contiguous in memory.
            let tx = tid % SDDMM_ROW_TILE;
            let ty = tid / SDDMM_ROW_TILE; // 0..15
            let mut p = ty;
            while p < k_chunk {
                s_a[tx * SDDMM_K_STRIDE + p] = if tx < rows_in_tile {
                    a[(k_base + p) * la + (r0 + tx)]
                } else {
                    F::new(0.0)
                };
                p += 16usize;
            }
        } else {
            // A is k x m column-major: consecutive `p` reads are contiguous in memory.
            let tx = tid % 32usize;
            let ty = tid / 32usize; // 0..7
            let mut lr = ty;
            while lr < rows_in_tile {
                let mut p = tx;
                while p < k_chunk {
                    s_a[lr * SDDMM_K_STRIDE + p] = a[(r0 + lr) * la + (k_base + p)];
                    p += 32usize;
                }
                lr += 8usize;
            }
        }
        sync_cube();

        // 2. Process all nonzeros in this 16-row tile using 16-lane cooperative sub-groups.
        let mut iter = 0usize;
        while iter < num_iters {
            let nz = nz_start + iter * SDDMM_WARP_GROUP + group;
            let mut acc = F::new(0.0);
            if nz < nz_end {
                // Binary search s_rp[0..rows_in_tile+1] for local row `lr`.
                let nz_u32 = nz as u32;
                let mut lo = 0usize;
                let mut hi = rows_in_tile;
                while lo + 1 < hi {
                    let mid = (lo + hi) >> 1;
                    if s_rp[mid] <= nz_u32 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let lr = lo;
                let col = col_ind[nz] as usize;
                let a_row_off = lr * SDDMM_K_STRIDE;

                let mut p = lane;
                while p < k_chunk {
                    let av = s_a[a_row_off + p];
                    let bv = if trans_b {
                        b[(k_base + p) * lb + col]
                    } else {
                        b[col * lb + (k_base + p)]
                    };
                    acc += av * bv;
                    p += SDDMM_WARP_GROUP;
                }
            }

            s_red[tid] = acc;
            sync_cube();

            if lane < 8 {
                let v = s_red[tid + 8];
                s_red[tid] += v;
            }
            sync_cube();
            if lane < 4 {
                let v = s_red[tid + 4];
                s_red[tid] += v;
            }
            sync_cube();
            if lane < 2 {
                let v = s_red[tid + 2];
                s_red[tid] += v;
            }
            sync_cube();
            if lane == 0 && nz < nz_end {
                let sum = s_red[tid] + s_red[tid + 1];
                if k_base == 0 {
                    if beta_is_zero {
                        c_vals[nz] = alpha * sum;
                    } else {
                        c_vals[nz] = alpha * sum + beta * c_vals[nz];
                    }
                } else {
                    c_vals[nz] += alpha * sum;
                }
            }
            sync_cube();
            iter += 1;
        }
        k_base += SDDMM_K_TILE;
    }
}

/// GPU Sampled Dense-Dense Matrix Multiplication (`cusparseSDDMM`):
///
/// $$C_{\text{sparse}} \leftarrow \alpha \, (\operatorname{op}(A) \operatorname{op}(B)) \odot \operatorname{spy}(C) + \beta \, C_{\text{sparse}}$$
///
/// Updates the nonzero values of `c` in place on the GPU with BLAS-compliant $\beta = 0$
/// overwrite semantics.
#[allow(clippy::too_many_arguments)]
pub fn csr_sddmm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: F,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    beta: F,
    c: &mut CsrMatrix<R, F>,
) -> Result<()> {
    let (m, ka) = match trans_a {
        Transpose::NoTrans => (a.nrows(), a.ncols()),
        Transpose::Trans => (a.ncols(), a.nrows()),
    };
    let (kb, n) = match trans_b {
        Transpose::NoTrans => (b.nrows(), b.ncols()),
        Transpose::Trans => (b.ncols(), b.nrows()),
    };
    if ka != kb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_sddmm (inner dimension k)",
            expected: ka,
            actual: kb,
        });
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_sddmm (C shape vs op(A)*op(B))",
            expected: m,
            actual: c.nrows(),
        });
    }
    let nnz = c.nnz();
    if nnz == 0 {
        return Ok(());
    }

    let ta = matches!(trans_a, Transpose::Trans);
    let tb = matches!(trans_b, Transpose::Trans);
    let beta_zero = beta == F::new(0.0);

    // Fast coalesced SMEM row-tiled kernel (zero row_ind expansion, A loaded once per 16 rows).
    if ka >= 16 && m > 0 && nnz <= m.saturating_mul(256) {
        let num_ctas = m.div_ceil(SDDMM_ROW_TILE).max(1);
        unsafe {
            csr_sddmm_row_tiled_kernel::launch_unchecked::<F, R>(
                client,
                grid_2d_for_blocks(num_ctas, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.as_array_arg(),
                b.as_array_arg(),
                c.row_ptr_arg(),
                c.col_ind_arg(),
                c.values_arg(),
                alpha,
                beta,
                m as u32,
                ka as u32,
                a.ld() as u32,
                b.ld() as u32,
                ta,
                tb,
                beta_zero,
            );
        }
        return Ok(());
    }

    let row_ind = client.empty(nnz * core::mem::size_of::<i32>());
    let (ec, ed) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        csr_expand_row_ind_kernel::launch_unchecked::<R>(
            client,
            ec,
            ed,
            c.row_ptr_arg(),
            ArrayArg::from_raw_parts(row_ind.clone(), nnz),
            m as u32,
            nnz as u32,
        );
    }
    let row_ind_arg: ArrayArg<R> = unsafe { ArrayArg::from_raw_parts(row_ind, nnz) };

    if ka >= 32 {
        let groups_per_cta = (WORKGROUP_SIZE as usize) / SDDMM_WARP_GROUP;
        let num_ctas = nnz.div_ceil(groups_per_cta).max(1);
        unsafe {
            csr_sddmm_group_kernel::launch_unchecked::<F, R>(
                client,
                grid_2d_for_blocks(num_ctas, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.as_array_arg(),
                b.as_array_arg(),
                row_ind_arg,
                c.col_ind_arg(),
                c.values_arg(),
                alpha,
                beta,
                ka as u32,
                a.ld() as u32,
                b.ld() as u32,
                nnz as u32,
                ta,
                tb,
                beta_zero,
            );
        }
    } else {
        let (sc, sd) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
        unsafe {
            csr_sddmm_scalar_kernel::launch_unchecked::<F, R>(
                client,
                sc,
                sd,
                a.as_array_arg(),
                b.as_array_arg(),
                row_ind_arg,
                c.col_ind_arg(),
                c.values_arg(),
                alpha,
                beta,
                ka as u32,
                a.ld() as u32,
                b.ld() as u32,
                nnz as u32,
                ta,
                tb,
                beta_zero,
            );
        }
    }
    Ok(())
}

/// Complex GPU SDDMM kernel computing real and imaginary channels via 4 real `csr_sddmm`
/// accumulations (reusing the coalesced real SDDMM kernels while staying <= 5 storage buffers
/// on WebGPU/WGSL!).
#[allow(clippy::too_many_arguments)]
pub fn zcsr_sddmm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op_a: ComplexOp,
    op_b: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexDenseMatrix<R, F>,
    b: &ComplexDenseMatrix<R, F>,
    beta: Complex<F>,
    c: &mut ComplexCsrMatrix<R, F>,
) -> Result<()> {
    let trans_a = op_a.transpose();
    let trans_b = op_b.transpose();
    let (m, ka) = match trans_a {
        Transpose::NoTrans => (a.nrows(), a.ncols()),
        Transpose::Trans => (a.ncols(), a.nrows()),
    };
    let (kb, n) = match trans_b {
        Transpose::NoTrans => (b.nrows(), b.ncols()),
        Transpose::Trans => (b.ncols(), b.nrows()),
    };
    if ka != kb || c.nrows() != m || c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_sddmm (shape mismatch)",
            expected: m,
            actual: c.nrows(),
        });
    }
    let nnz = c.nnz();
    if nnz == 0 {
        return Ok(());
    }

    let sa: F = if op_a.is_conj() {
        F::new(-1.0)
    } else {
        F::new(1.0)
    };
    let sb: F = if op_b.is_conj() {
        F::new(-1.0)
    } else {
        F::new(1.0)
    };

    // Temporary CSR buffers holding Re(P) and Im(P) where P = op(A) * op(B) on spy(C).
    let zero_vals_re = client.empty(nnz * core::mem::size_of::<F>());
    let zero_vals_im = client.empty(nnz * core::mem::size_of::<F>());
    let mut p_re = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        m,
        n,
        nnz,
        c.row_ptr_handle().clone(),
        c.col_ind_handle().clone(),
        zero_vals_re,
    );
    let mut p_im = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        m,
        n,
        nnz,
        c.row_ptr_handle().clone(),
        c.col_ind_handle().clone(),
        zero_vals_im,
    );

    // P_re = A_re B_re - (sa*sb) A_im B_im
    csr_sddmm(
        client,
        trans_a,
        trans_b,
        F::new(1.0),
        a.re(),
        b.re(),
        F::new(0.0),
        &mut p_re,
    )?;
    csr_sddmm(
        client,
        trans_a,
        trans_b,
        -(sa * sb),
        a.im(),
        b.im(),
        F::new(1.0),
        &mut p_re,
    )?;

    // P_im = sb * A_re B_im + sa * A_im B_re
    csr_sddmm(
        client,
        trans_a,
        trans_b,
        sb,
        a.re(),
        b.im(),
        F::new(0.0),
        &mut p_im,
    )?;
    csr_sddmm(
        client,
        trans_a,
        trans_b,
        sa,
        a.im(),
        b.re(),
        F::new(1.0),
        &mut p_im,
    )?;

    // Combine C <- alpha * P + beta * C on GPU.
    let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        zaxpby_raw_kernel::launch_unchecked::<F, R>(
            client,
            cnt,
            dim,
            p_re.values_arg(),
            p_im.values_arg(),
            c.val_re_arg(),
            c.val_im_arg(),
            alpha.re,
            alpha.im,
            beta.re,
            beta.im,
            nnz as u32,
            beta.re == F::new(0.0) && beta.im == F::new(0.0),
        );
    }
    Ok(())
}

#[cube(launch_unchecked)]
fn zaxpby_raw_kernel<F: Float + CubeElement>(
    p_re: &Array<F>,
    p_im: &Array<F>,
    c_re: &mut Array<F>,
    c_im: &mut Array<F>,
    ar: F,
    ai: F,
    br: F,
    bi: F,
    len: u32,
    #[comptime] beta_is_zero: bool,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        let pr = p_re[tid];
        let pi = p_im[tid];
        let mut out_r = ar * pr - ai * pi;
        let mut out_i = ar * pi + ai * pr;
        if !beta_is_zero {
            let cr = c_re[tid];
            let ci = c_im[tid];
            out_r += br * cr - bi * ci;
            out_i += br * ci + bi * cr;
        }
        c_re[tid] = out_r;
        c_im[tid] = out_i;
    }
}

// ============================================================================
// 4. CSC & COO Containers, Conversions, Sparse<->Dense, Prune, Sort
// ============================================================================

/// Device-resident 0-based Compressed Sparse Column (`CSC`) matrix.
///
/// Internally stores its `(col_ptr, row_ind, values)` arrays as the zero-copy transposed
/// `ncols × nrows` [`CsrMatrix`] representation of $A^T$, giving zero-overhead `SpMV`/`SpMM`
/// duality and 1-call GPU [`csr_to_csc`] / [`csc_to_csr`] conversion.
pub struct CscMatrix<R: Runtime, F: Float + CubeElement> {
    /// Stored as `(ncols × nrows)` CSR representing `A^T`.
    as_csr_t: CsrMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement> CscMatrix<R, F> {
    /// Upload a validated 0-based CSC matrix `(nrows, ncols, col_ptr, row_ind, values)`.
    pub fn from_host(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        col_ptr: &[i32],
        row_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
        let as_csr_t = CsrMatrix::from_host(client, ncols, nrows, col_ptr, row_ind, values)?;
        Ok(Self { as_csr_t })
    }

    /// Number of logical rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.as_csr_t.ncols()
    }

    /// Number of logical columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.as_csr_t.nrows()
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.as_csr_t.nnz()
    }

    /// Zero-copy view of this `m × n` CSC matrix as an `n × m` CSR matrix representing $A^T$.
    #[inline]
    pub fn as_csr_transpose(&self) -> &CsrMatrix<R, F> {
        &self.as_csr_t
    }

    /// Download `(col_ptr, row_ind, values)` back to the host.
    pub fn to_host(&self, client: &ComputeClient<R>) -> Result<(Vec<i32>, Vec<i32>, Vec<F>)> {
        self.as_csr_t.to_host(client)
    }

    /// Convert a device [`CsrMatrix`] into a [`CscMatrix`] on GPU.
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        csr_to_csc(client, a)
    }

    /// Convert this [`CscMatrix`] into a [`CsrMatrix`] on GPU.
    pub fn to_csr(&self, client: &ComputeClient<R>) -> Result<CsrMatrix<R, F>> {
        csc_to_csr(client, self)
    }
}

/// Convert a GPU [`CsrMatrix`] to [`CscMatrix`] (`cusparseCsr2cscEx2`) directly on device.
pub fn csr_to_csc<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> Result<CscMatrix<R, F>> {
    let at = csr_transpose(client, a)?;
    Ok(CscMatrix { as_csr_t: at })
}

/// Convert a GPU [`CscMatrix`] to [`CsrMatrix`] directly on device.
pub fn csc_to_csr<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CscMatrix<R, F>,
) -> Result<CsrMatrix<R, F>> {
    csr_transpose(client, &a.as_csr_t)
}

/// GPU CSC sparse matrix-vector multiply: $y \leftarrow \alpha A x + \beta y$.
pub fn csc_spmv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: F,
    a: &CscMatrix<R, F>,
    x: &DeviceVec<R, F>,
    beta: F,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    csr_spmv_op(client, Transpose::Trans, alpha, &a.as_csr_t, x, beta, y)
}

/// GPU CSC sparse matrix-vector multiply with transpose control:
/// $y \leftarrow \alpha \operatorname{op}(A) x + \beta y$.
pub fn csc_spmv_op<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    alpha: F,
    a: &CscMatrix<R, F>,
    x: &DeviceVec<R, F>,
    beta: F,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    let csr_op = match trans {
        Transpose::NoTrans => Transpose::Trans,
        Transpose::Trans => Transpose::NoTrans,
    };
    csr_spmv_op(client, csr_op, alpha, &a.as_csr_t, x, beta, y)
}

/// GPU CSC sparse-dense matrix multiply: $C \leftarrow \alpha \operatorname{op}(A) B + \beta C$.
pub fn csc_spmm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    alpha: F,
    a: &CscMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    beta: F,
    c: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let csr_op = match trans {
        Transpose::NoTrans => Transpose::Trans,
        Transpose::Trans => Transpose::NoTrans,
    };
    csr_spmm(client, csr_op, alpha, &a.as_csr_t, b, beta, c)
}

/// Device-resident 0-based complex Compressed Sparse Column (`ComplexCscMatrix`).
pub struct ComplexCscMatrix<R: Runtime, F: Float + CubeElement> {
    as_csr_t: ComplexCsrMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexCscMatrix<R, F> {
    /// Upload a validated 0-based complex CSC matrix.
    pub fn from_host(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        col_ptr: &[i32],
        row_ind: &[i32],
        values: &[Complex<F>],
    ) -> Result<Self> {
        let as_csr_t =
            ComplexCsrMatrix::from_host(client, ncols, nrows, col_ptr, row_ind, values)?;
        Ok(Self { as_csr_t })
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.as_csr_t.ncols()
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.as_csr_t.nrows()
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.as_csr_t.nnz()
    }

    /// Download `(col_ptr, row_ind, values)` back to the host.
    #[allow(clippy::type_complexity)]
    pub fn to_host(
        &self,
        client: &ComputeClient<R>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<Complex<F>>)> {
        self.as_csr_t.to_host(client)
    }

    /// Convert a [`ComplexCsrMatrix`] to [`ComplexCscMatrix`] on GPU.
    pub fn from_complex_csr(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
    ) -> Result<Self> {
        let at = zcsr_transpose(client, a, false)?;
        Ok(Self { as_csr_t: at })
    }

    /// Convert this [`ComplexCscMatrix`] to [`ComplexCsrMatrix`] on GPU.
    pub fn to_complex_csr(&self, client: &ComputeClient<R>) -> Result<ComplexCsrMatrix<R, F>> {
        zcsr_transpose(client, &self.as_csr_t, false)
    }
}

/// Complex GPU CSC SpMV: $y \leftarrow \alpha \operatorname{op}(A) x + \beta y$.
pub fn zcsc_spmv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexCscMatrix<R, F>,
    x: &ComplexDeviceVec<R, F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    let csr_op = match op {
        ComplexOp::NoTrans => ComplexOp::Trans,
        ComplexOp::Trans => ComplexOp::NoTrans,
        ComplexOp::ConjTrans => {
            // A^H = conj(A^T) = conj(as_csr_t)
            let conj_t = zcsr_conjugate(client, &a.as_csr_t)?;
            return zcsr_spmv_op(client, ComplexOp::NoTrans, alpha, &conj_t, x, beta, y);
        }
    };
    zcsr_spmv_op(client, csr_op, alpha, &a.as_csr_t, x, beta, y)
}

/// Complex GPU CSC SpMM: $C \leftarrow \alpha \operatorname{op}(A) B + \beta C$.
pub fn zcsc_spmm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexCscMatrix<R, F>,
    b: &ComplexDenseMatrix<R, F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    match op {
        ComplexOp::NoTrans => {
            let a_csr = zcsr_transpose(client, &a.as_csr_t, false)?;
            zcsr_spmm(client, alpha, &a_csr, b, beta, c)
        }
        ComplexOp::Trans => zcsr_spmm(client, alpha, &a.as_csr_t, b, beta, c),
        ComplexOp::ConjTrans => {
            let conj_t = zcsr_conjugate(client, &a.as_csr_t)?;
            zcsr_spmm(client, alpha, &conj_t, b, beta, c)
        }
    }
}

/// Device-resident 0-based Coordinate (`COO`) sparse matrix.
pub struct CooMatrix<R: Runtime, F: Float + CubeElement> {
    row_ind: Handle,
    col_ind: Handle,
    values: Handle,
    nrows: usize,
    ncols: usize,
    nnz: usize,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement> CooMatrix<R, F> {
    /// Upload a validated 0-based COO triplet matrix to GPU.
    pub fn from_host(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ind: &[i32],
        col_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
        let nnz = row_ind.len();
        if col_ind.len() != nnz || values.len() != nnz {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CooMatrix::from_host (triplet array lengths)",
                expected: nnz,
                actual: col_ind.len().min(values.len()),
            });
        }
        for k in 0..nnz {
            if row_ind[k] < 0 || row_ind[k] >= nrows as i32 {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "CooMatrix: row_ind[{k}] = {} out of bounds [0, {nrows})",
                    row_ind[k]
                )));
            }
            if col_ind[k] < 0 || col_ind[k] >= ncols as i32 {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "CooMatrix: col_ind[{k}] = {} out of bounds [0, {ncols})",
                    col_ind[k]
                )));
            }
        }
        let r_h = if nnz == 0 {
            client.create_from_slice(i32::as_bytes(&[0i32]))
        } else {
            client.create_from_slice(i32::as_bytes(row_ind))
        };
        let c_h = if nnz == 0 {
            client.create_from_slice(i32::as_bytes(&[0i32]))
        } else {
            client.create_from_slice(i32::as_bytes(col_ind))
        };
        let v_h = if nnz == 0 {
            client.empty(core::mem::size_of::<F>())
        } else {
            client.create_from_slice(F::as_bytes(values))
        };
        Ok(Self {
            row_ind: r_h,
            col_ind: c_h,
            values: v_h,
            nrows,
            ncols,
            nnz,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Download `(row_ind, col_ind, values)` back to host.
    pub fn to_host(&self, client: &ComputeClient<R>) -> Result<(Vec<i32>, Vec<i32>, Vec<F>)> {
        if self.nnz == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let rb = client
            .read_one(self.row_ind.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let cb = client
            .read_one(self.col_ind.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let vb = client
            .read_one(self.values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        Ok((
            i32::from_bytes(&rb)[..self.nnz].to_vec(),
            i32::from_bytes(&cb)[..self.nnz].to_vec(),
            F::from_bytes(&vb)[..self.nnz].to_vec(),
        ))
    }

    /// Convert this COO matrix into a deterministic sorted [`CsrMatrix`] on GPU (summing duplicates).
    pub fn to_csr(&self, client: &ComputeClient<R>) -> Result<CsrMatrix<R, F>> {
        let (rows, cols, vals) = self.to_host(client)?;
        coo_to_csr(client, self.nrows, self.ncols, &rows, &cols, &vals)
    }
}

/// Convert a GPU [`CsrMatrix`] to a [`CooMatrix`] directly on device via GPU row expansion.
pub fn csr_to_coo<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> Result<CooMatrix<R, F>> {
    let nnz = a.nnz();
    if nnz == 0 {
        return Ok(CooMatrix {
            row_ind: client.create_from_slice(i32::as_bytes(&[0i32])),
            col_ind: client.create_from_slice(i32::as_bytes(&[0i32])),
            values: client.empty(core::mem::size_of::<F>()),
            nrows: a.nrows(),
            ncols: a.ncols(),
            nnz: 0,
            _marker: PhantomData,
        });
    }
    let row_ind = client.empty(nnz * core::mem::size_of::<i32>());
    let row_ind_arg: ArrayArg<R> = unsafe { ArrayArg::from_raw_parts(row_ind.clone(), nnz) };
    let (ec, ed) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        csr_expand_row_ind_kernel::launch_unchecked::<R>(
            client,
            ec.clone(),
            ed,
            a.row_ptr_arg(),
            row_ind_arg,
            a.nrows() as u32,
            nnz as u32,
        );
    }
    // Clone col_ind and values on device so CooMatrix owns independent handles.
    let col_copy = client.empty(nnz * core::mem::size_of::<i32>());
    let val_copy = client.empty(nnz * core::mem::size_of::<F>());
    unsafe {
        copy_i32_kernel::launch_unchecked::<R>(
            client,
            ec.clone(),
            ed,
            a.col_ind_arg(),
            ArrayArg::from_raw_parts(col_copy.clone(), nnz),
            nnz as u32,
        );
        copy_f_kernel::launch_unchecked::<F, R>(
            client,
            ec,
            ed,
            a.values_arg(),
            ArrayArg::from_raw_parts(val_copy.clone(), nnz),
            nnz as u32,
        );
    }
    Ok(CooMatrix {
        row_ind,
        col_ind: col_copy,
        values: val_copy,
        nrows: a.nrows(),
        ncols: a.ncols(),
        nnz,
        _marker: PhantomData,
    })
}

#[cube(launch_unchecked)]
fn copy_i32_kernel(src: &Array<i32>, dst: &mut Array<i32>, len: u32) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[tid] = src[tid];
    }
}

#[cube(launch_unchecked)]
fn copy_f_kernel<F: Float + CubeElement>(src: &Array<F>, dst: &mut Array<F>, len: u32) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[tid] = src[tid];
    }
}

/// Deterministic GPU COO SpMV: $y \leftarrow \alpha A x + \beta y$.
pub fn coo_spmv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: F,
    a: &CooMatrix<R, F>,
    x: &DeviceVec<R, F>,
    beta: F,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    let csr = a.to_csr(client)?;
    csr_spmv_op(client, Transpose::NoTrans, alpha, &csr, x, beta, y)
}

/// Assemble a 64-bit [`CsrMatrix64`] from host `i64` COO triplets (summing duplicates).
pub fn coo_to_csr_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    nrows: usize,
    ncols: usize,
    row_ind: &[i64],
    col_ind: &[i64],
    values: &[F],
) -> Result<CsrMatrix64<R, F>> {
    CsrMatrix64::from_coo_i64(client, nrows, ncols, row_ind, col_ind, values)
}

/// Assemble a deterministic sorted [`ComplexCsrMatrix`] from COO triplets (summing duplicates).
pub fn zcoo_to_csr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    nrows: usize,
    ncols: usize,
    row_ind: &[i32],
    col_ind: &[i32],
    values: &[Complex<F>],
) -> Result<ComplexCsrMatrix<R, F>> {
    let nnz = row_ind.len();
    if col_ind.len() != nnz || values.len() != nnz {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcoo_to_csr (triplet lengths)",
            expected: nnz,
            actual: col_ind.len().min(values.len()),
        });
    }
    for (k, &r) in row_ind.iter().enumerate() {
        if r < 0 || r >= nrows as i32 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "zcoo_to_csr: row_ind[{k}] = {r} out of bounds [0, {nrows})"
            )));
        }
    }
    for (k, &c) in col_ind.iter().enumerate() {
        if c < 0 || c >= ncols as i32 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "zcoo_to_csr: col_ind[{k}] = {c} out of bounds [0, {ncols})"
            )));
        }
    }
    let vals_re: Vec<F> = values.iter().map(|z| z.re).collect();
    let vals_im: Vec<F> = values.iter().map(|z| z.im).collect();
    let csr_re = coo_to_csr(client, nrows, ncols, row_ind, col_ind, &vals_re)?;
    let csr_im = coo_to_csr(client, nrows, ncols, row_ind, col_ind, &vals_im)?;
    let (rp, ci, vr) = csr_re.to_host(client)?;
    let (_, _, vi) = csr_im.to_host(client)?;
    ComplexCsrMatrix::from_csr_real_imag(client, nrows, ncols, &rp, &ci, &vr, &vi)
}

#[cube(launch_unchecked)]
fn csr_to_dense_scatter_kernel<F: Float + CubeElement>(
    row_ind: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    dense: &mut Array<F>,
    ld: u32,
    nnz: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < nnz as usize {
        let r = row_ind[tid] as usize;
        let c = col_ind[tid] as usize;
        dense[c * (ld as usize) + r] = values[tid];
    }
}

/// GPU Sparse-to-Dense conversion (`cusparseSparseToDense`): converts a [`CsrMatrix`] into a
/// column-major [`DenseMatrix`] directly on device.
pub fn csr_to_dense<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> Result<DenseMatrix<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    let out = DenseMatrix::<R, F>::zeros(client, m, n);
    let nnz = a.nnz();
    if nnz == 0 {
        return Ok(out);
    }
    let row_ind = client.empty(nnz * core::mem::size_of::<i32>());
    let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        csr_expand_row_ind_kernel::launch_unchecked::<R>(
            client,
            cnt.clone(),
            dim,
            a.row_ptr_arg(),
            ArrayArg::from_raw_parts(row_ind.clone(), nnz),
            m as u32,
            nnz as u32,
        );
        csr_to_dense_scatter_kernel::launch_unchecked::<F, R>(
            client,
            cnt,
            dim,
            ArrayArg::from_raw_parts(row_ind, nnz),
            a.col_ind_arg(),
            a.values_arg(),
            out.as_array_arg(),
            out.ld() as u32,
            nnz as u32,
        );
    }
    Ok(out)
}

/// GPU complex Sparse-to-Dense conversion (`cusparseSparseToDense` complex).
pub fn zcsr_to_dense<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &ComplexCsrMatrix<R, F>,
) -> Result<ComplexDenseMatrix<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    let out_re = DenseMatrix::<R, F>::zeros(client, m, n);
    let out_im = DenseMatrix::<R, F>::zeros(client, m, n);
    let nnz = a.nnz();
    if nnz > 0 {
        let row_ind = client.empty(nnz * core::mem::size_of::<i32>());
        let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
        unsafe {
            csr_expand_row_ind_kernel::launch_unchecked::<R>(
                client,
                cnt.clone(),
                dim,
                a.row_ptr_arg(),
                ArrayArg::from_raw_parts(row_ind.clone(), nnz),
                m as u32,
                nnz as u32,
            );
            csr_to_dense_scatter_kernel::launch_unchecked::<F, R>(
                client,
                cnt.clone(),
                dim,
                ArrayArg::from_raw_parts(row_ind.clone(), nnz),
                a.col_ind_arg(),
                a.val_re_arg(),
                out_re.as_array_arg(),
                out_re.ld() as u32,
                nnz as u32,
            );
            csr_to_dense_scatter_kernel::launch_unchecked::<F, R>(
                client,
                cnt,
                dim,
                ArrayArg::from_raw_parts(row_ind, nnz),
                a.col_ind_arg(),
                a.val_im_arg(),
                out_im.as_array_arg(),
                out_im.ld() as u32,
                nnz as u32,
            );
        }
    }
    ComplexDenseMatrix::from_parts(out_re, out_im)
}

#[cube(launch_unchecked)]
fn dense_count_row_nnz_kernel<F: Float + CubeElement>(
    dense: &Array<F>,
    row_counts: &mut Array<i32>,
    tol: F,
    nrows: u32,
    ncols: u32,
    ld: u32,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= nrows as usize {
        terminate!();
    }
    let l = ld as usize;
    let nc = ncols as usize;
    let mut cnt = 0i32;
    let mut c = 0usize;
    while c < nc {
        let v = dense[c * l + row];
        if F::abs(v) > tol {
            cnt += 1i32;
        }
        c += 1;
    }
    row_counts[row] = cnt;
}

#[cube(launch_unchecked)]
fn dense_compact_csr_kernel<F: Float + CubeElement>(
    dense: &Array<F>,
    row_ptr: &Array<i32>,
    col_ind: &mut Array<i32>,
    values: &mut Array<F>,
    tol: F,
    nrows: u32,
    ncols: u32,
    ld: u32,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= nrows as usize {
        terminate!();
    }
    let l = ld as usize;
    let nc = ncols as usize;
    let mut pos = row_ptr[row] as usize;
    let mut c = 0usize;
    while c < nc {
        let v = dense[c * l + row];
        if F::abs(v) > tol {
            col_ind[pos] = c as i32;
            values[pos] = v;
            pos += 1;
        }
        c += 1;
    }
}

/// GPU Dense-to-Sparse conversion (`cusparseDenseToSparse`): extracts all entries with
/// `|A[i, j]| > tol` into a sorted 0-based [`CsrMatrix`] directly on device.
pub fn dense_to_csr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    tol: F,
) -> Result<CsrMatrix<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 {
        return CsrMatrix::from_host(client, m, n, &vec![0i32; m + 1], &[], &[]);
    }
    let counts_h = client.empty(m * core::mem::size_of::<i32>());
    let counts_arg: ArrayArg<R> = unsafe { ArrayArg::from_raw_parts(counts_h.clone(), m) };
    let (cnt, dim) = grid_2d_for_threads(m, WORKGROUP_SIZE);
    unsafe {
        dense_count_row_nnz_kernel::launch_unchecked::<F, R>(
            client,
            cnt.clone(),
            dim,
            a.as_array_arg(),
            counts_arg,
            tol,
            m as u32,
            n as u32,
            a.ld() as u32,
        );
    }
    let bytes = client
        .read_one(counts_h)
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let counts = i32::from_bytes(&bytes);
    let mut row_ptr = Vec::with_capacity(m + 1);
    row_ptr.push(0i32);
    let mut acc = 0i32;
    for &c in &counts[..m] {
        acc += c;
        row_ptr.push(acc);
    }
    let nnz = acc as usize;
    let rp_h = client.create_from_slice(i32::as_bytes(&row_ptr));
    if nnz == 0 {
        return Ok(CsrMatrix::from_raw_parts_with_meta(
            m,
            n,
            0,
            next_pattern_id(),
            true,
            rp_h,
            client.create_from_slice(i32::as_bytes(&[0i32])),
            client.empty(core::mem::size_of::<F>()),
        ));
    }
    let ci_h = client.empty(nnz * core::mem::size_of::<i32>());
    let val_h = client.empty(nnz * core::mem::size_of::<F>());
    unsafe {
        dense_compact_csr_kernel::launch_unchecked::<F, R>(
            client,
            cnt,
            dim,
            a.as_array_arg(),
            ArrayArg::from_raw_parts(rp_h.clone(), m + 1),
            ArrayArg::from_raw_parts(ci_h.clone(), nnz),
            ArrayArg::from_raw_parts(val_h.clone(), nnz),
            tol,
            m as u32,
            n as u32,
            a.ld() as u32,
        );
    }
    Ok(CsrMatrix::from_raw_parts_with_meta(
        m,
        n,
        nnz,
        next_pattern_id(),
        true,
        rp_h,
        ci_h,
        val_h,
    ))
}

#[cube(launch_unchecked)]
fn zdense_count_row_nnz_kernel<F: Float + CubeElement>(
    re: &Array<F>,
    im: &Array<F>,
    row_counts: &mut Array<i32>,
    tol_sq: F,
    nrows: u32,
    ncols: u32,
    ld: u32,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= nrows as usize {
        terminate!();
    }
    let l = ld as usize;
    let nc = ncols as usize;
    let mut cnt = 0i32;
    let mut c = 0usize;
    while c < nc {
        let idx = c * l + row;
        let vr = re[idx];
        let vi = im[idx];
        if vr * vr + vi * vi > tol_sq {
            cnt += 1i32;
        }
        c += 1;
    }
    row_counts[row] = cnt;
}

#[cube(launch_unchecked)]
fn zdense_compact_csr_kernel<F: Float + CubeElement>(
    re: &Array<F>,
    im: &Array<F>,
    row_ptr: &Array<i32>,
    col_ind: &mut Array<i32>,
    val_re: &mut Array<F>,
    val_im: &mut Array<F>,
    tol_sq: F,
    nrows: u32,
    ncols: u32,
    ld: u32,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= nrows as usize {
        terminate!();
    }
    let l = ld as usize;
    let nc = ncols as usize;
    let mut pos = row_ptr[row] as usize;
    let mut c = 0usize;
    while c < nc {
        let idx = c * l + row;
        let vr = re[idx];
        let vi = im[idx];
        if vr * vr + vi * vi > tol_sq {
            col_ind[pos] = c as i32;
            val_re[pos] = vr;
            val_im[pos] = vi;
            pos += 1;
        }
        c += 1;
    }
}

/// GPU complex Dense-to-Sparse conversion: extracts entries with `|A[i, j]| > tol`.
pub fn zdense_to_csr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &ComplexDenseMatrix<R, F>,
    tol: F,
) -> Result<ComplexCsrMatrix<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 {
        return ComplexCsrMatrix::from_host(client, m, n, &vec![0i32; m + 1], &[], &[]);
    }
    let tol_sq = tol * tol;
    let counts_h = client.empty(m * core::mem::size_of::<i32>());
    let (cnt, dim) = grid_2d_for_threads(m, WORKGROUP_SIZE);
    unsafe {
        zdense_count_row_nnz_kernel::launch_unchecked::<F, R>(
            client,
            cnt.clone(),
            dim,
            a.re().as_array_arg(),
            a.im().as_array_arg(),
            ArrayArg::from_raw_parts(counts_h.clone(), m),
            tol_sq,
            m as u32,
            n as u32,
            a.ld() as u32,
        );
    }
    let bytes = client
        .read_one(counts_h)
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let counts = i32::from_bytes(&bytes);
    let mut row_ptr = Vec::with_capacity(m + 1);
    row_ptr.push(0i32);
    let mut acc = 0i32;
    for &c in &counts[..m] {
        acc += c;
        row_ptr.push(acc);
    }
    let nnz = acc as usize;
    let rp_h = client.create_from_slice(i32::as_bytes(&row_ptr));
    if nnz == 0 {
        return ComplexCsrMatrix::from_host(client, m, n, &row_ptr, &[], &[]);
    }
    let ci_h = client.empty(nnz * core::mem::size_of::<i32>());
    let vr_h = client.empty(nnz * core::mem::size_of::<F>());
    let vi_h = client.empty(nnz * core::mem::size_of::<F>());
    unsafe {
        zdense_compact_csr_kernel::launch_unchecked::<F, R>(
            client,
            cnt,
            dim,
            a.re().as_array_arg(),
            a.im().as_array_arg(),
            ArrayArg::from_raw_parts(rp_h.clone(), m + 1),
            ArrayArg::from_raw_parts(ci_h.clone(), nnz),
            ArrayArg::from_raw_parts(vr_h.clone(), nnz),
            ArrayArg::from_raw_parts(vi_h.clone(), nnz),
            tol_sq,
            m as u32,
            n as u32,
            a.ld() as u32,
        );
    }
    Ok(ComplexCsrMatrix::from_raw_parts_unchecked(
        rp_h, ci_h, vr_h, vi_h, m, n, nnz,
    ))
}

#[cube(launch_unchecked)]
fn csr_prune_count_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    values: &Array<F>,
    row_counts: &mut Array<i32>,
    tol: F,
    nrows: u32,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= nrows as usize {
        terminate!();
    }
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;
    let mut cnt = 0i32;
    let mut k = start;
    while k < end {
        if F::abs(values[k]) > tol {
            cnt += 1i32;
        }
        k += 1;
    }
    row_counts[row] = cnt;
}

#[cube(launch_unchecked)]
fn csr_prune_compact_kernel<F: Float + CubeElement>(
    in_rp: &Array<i32>,
    in_ci: &Array<i32>,
    in_val: &Array<F>,
    out_rp: &Array<i32>,
    out_ci: &mut Array<i32>,
    out_val: &mut Array<F>,
    tol: F,
    nrows: u32,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= nrows as usize {
        terminate!();
    }
    let start = in_rp[row] as usize;
    let end = in_rp[row + 1] as usize;
    let mut dst = out_rp[row] as usize;
    let mut k = start;
    while k < end {
        let v = in_val[k];
        if F::abs(v) > tol {
            out_ci[dst] = in_ci[k];
            out_val[dst] = v;
            dst += 1;
        }
        k += 1;
    }
}

/// GPU CSR threshold pruning (`cusparseDpruneCsr2csr`): drops all entries with `|a_ij| <= tol`
/// directly on device and preserves sorted column order.
pub fn csr_prune<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    tol: F,
) -> Result<CsrMatrix<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || a.nnz() == 0 {
        return CsrMatrix::from_host(client, m, n, &vec![0i32; m + 1], &[], &[]);
    }
    let counts_h = client.empty(m * core::mem::size_of::<i32>());
    let (cnt, dim) = grid_2d_for_threads(m, WORKGROUP_SIZE);
    unsafe {
        csr_prune_count_kernel::launch_unchecked::<F, R>(
            client,
            cnt.clone(),
            dim,
            a.row_ptr_arg(),
            a.values_arg(),
            ArrayArg::from_raw_parts(counts_h.clone(), m),
            tol,
            m as u32,
        );
    }
    let bytes = client
        .read_one(counts_h)
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let counts = i32::from_bytes(&bytes);
    let mut out_rp = Vec::with_capacity(m + 1);
    out_rp.push(0i32);
    let mut acc = 0i32;
    for &c in &counts[..m] {
        acc += c;
        out_rp.push(acc);
    }
    let out_nnz = acc as usize;
    let rp_h = client.create_from_slice(i32::as_bytes(&out_rp));
    if out_nnz == 0 {
        return Ok(CsrMatrix::from_raw_parts_with_meta(
            m,
            n,
            0,
            next_pattern_id(),
            true,
            rp_h,
            client.create_from_slice(i32::as_bytes(&[0i32])),
            client.empty(core::mem::size_of::<F>()),
        ));
    }
    let ci_h = client.empty(out_nnz * core::mem::size_of::<i32>());
    let val_h = client.empty(out_nnz * core::mem::size_of::<F>());
    unsafe {
        csr_prune_compact_kernel::launch_unchecked::<F, R>(
            client,
            cnt,
            dim,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            ArrayArg::from_raw_parts(rp_h.clone(), m + 1),
            ArrayArg::from_raw_parts(ci_h.clone(), out_nnz),
            ArrayArg::from_raw_parts(val_h.clone(), out_nnz),
            tol,
            m as u32,
        );
    }
    Ok(CsrMatrix::from_raw_parts_with_meta(
        m,
        n,
        out_nnz,
        next_pattern_id(),
        a.is_sorted(),
        rp_h,
        ci_h,
        val_h,
    ))
}

/// GPU CSR column-index sort & duplicate merge (`cusparseXcsrsort`).
///
/// Sorts column indices in strictly ascending order within every row and sums any duplicate
/// `(row, col)` entries deterministically on GPU via radix sort.
pub fn csr_sort_indices<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> Result<CsrMatrix<R, F>> {
    let nnz = a.nnz();
    if nnz == 0 {
        return CsrMatrix::from_host(client, a.nrows(), a.ncols(), &vec![0i32; a.nrows() + 1], &[], &[]);
    }
    let coo = csr_to_coo(client, a)?;
    coo.to_csr(client)
}

// ============================================================================
// 5. Complex Sparse Completeness: Transpose, GeAM, SpGEMM, CSR64, BSR, 64I Direct
// ============================================================================

#[cube(launch_unchecked)]
fn negate_f_kernel<F: Float + CubeElement>(src: &Array<F>, dst: &mut Array<F>, len: u32) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[tid] = -src[tid];
    }
}

fn zcsr_conjugate<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &ComplexCsrMatrix<R, F>,
) -> Result<ComplexCsrMatrix<R, F>> {
    let nnz = a.nnz();
    let im_neg = client.empty(nnz.max(1) * core::mem::size_of::<F>());
    if nnz > 0 {
        let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
        unsafe {
            negate_f_kernel::launch_unchecked::<F, R>(
                client,
                cnt,
                dim,
                a.val_im_arg(),
                ArrayArg::from_raw_parts(im_neg.clone(), nnz),
                nnz as u32,
            );
        }
    }
    Ok(ComplexCsrMatrix::from_raw_parts_unchecked(
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_re_handle().clone(),
        im_neg,
        a.nrows(),
        a.ncols(),
        nnz,
    ))
}

/// GPU complex CSR transpose ($A^T$ when `conj == false`, $A^H$ when `conj == true`).
///
/// Reuses [`CsrTransposePlan`] to perform a single-pass GPU value scatter on both split `(re, im)`
/// buffers with zero host value round-trips.
pub fn zcsr_transpose<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &ComplexCsrMatrix<R, F>,
    conj: bool,
) -> Result<ComplexCsrMatrix<R, F>> {
    let re_view = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        a.nrows(),
        a.ncols(),
        a.nnz(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_re_handle().clone(),
    );
    let plan = CsrTransposePlan::analyze(client, &re_view)?;
    let at_re = plan.transpose(client, &re_view)?;
    let im_view = CsrMatrix::<R, F>::from_raw_parts_with_meta(
        a.nrows(),
        a.ncols(),
        a.nnz(),
        re_view.pattern_id(),
        re_view.is_sorted(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_im_handle().clone(),
    );
    let at_im = plan.transpose(client, &im_view)?;
    let nnz = at_re.nnz();
    let im_final = if conj && nnz > 0 {
        let neg = client.empty(nnz * core::mem::size_of::<F>());
        let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
        unsafe {
            negate_f_kernel::launch_unchecked::<F, R>(
                client,
                cnt,
                dim,
                at_im.values_arg(),
                ArrayArg::from_raw_parts(neg.clone(), nnz),
                nnz as u32,
            );
        }
        neg
    } else {
        at_im.values_handle().clone()
    };
    Ok(ComplexCsrMatrix::from_raw_parts_unchecked(
        at_re.row_ptr_handle().clone(),
        at_re.col_ind_handle().clone(),
        at_re.values_handle().clone(),
        im_final,
        a.ncols(),
        a.nrows(),
        nnz,
    ))
}

/// GPU complex CSR linear combination (`cusparseZcsrgeam2`): $C = \alpha A + \beta B$.
pub fn zcsr_geam<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix<R, F>,
    beta: Complex<F>,
    b: &ComplexCsrMatrix<R, F>,
) -> Result<ComplexCsrMatrix<R, F>> {
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_geam (A vs B)",
            expected: a.nrows(),
            actual: b.nrows(),
        });
    }
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 || (a.nnz() == 0 && b.nnz() == 0) {
        return ComplexCsrMatrix::from_host(client, m, n, &vec![0i32; m + 1], &[], &[]);
    }

    let a_re_csr = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        m,
        n,
        a.nnz(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_re_handle().clone(),
    );
    let a_im_csr = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        m,
        n,
        a.nnz(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_im_handle().clone(),
    );
    let b_re_csr = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        m,
        n,
        b.nnz(),
        b.row_ptr_handle().clone(),
        b.col_ind_handle().clone(),
        b.val_re_handle().clone(),
    );
    let b_im_csr = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        m,
        n,
        b.nnz(),
        b.row_ptr_handle().clone(),
        b.col_ind_handle().clone(),
        b.val_im_handle().clone(),
    );
    // C_re = (alpha.re * A_re - alpha.im * A_im) + (beta.re * B_re - beta.im * B_im)
    // C_im = (alpha.re * A_im + alpha.im * A_re) + (beta.re * B_im + beta.im * B_re)
    let t_a_re = csr_geam(client, alpha.re, &a_re_csr, -alpha.im, &a_im_csr)?;
    let t_b_re = csr_geam(client, beta.re, &b_re_csr, -beta.im, &b_im_csr)?;
    let c_re = csr_geam(client, F::new(1.0), &t_a_re, F::new(1.0), &t_b_re)?;

    let t_a_im = csr_geam(client, alpha.re, &a_im_csr, alpha.im, &a_re_csr)?;
    let t_b_im = csr_geam(client, beta.re, &b_im_csr, beta.im, &b_re_csr)?;
    let c_im = csr_geam(client, F::new(1.0), &t_a_im, F::new(1.0), &t_b_im)?;

    Ok(ComplexCsrMatrix::from_raw_parts_unchecked(
        c_re.row_ptr_handle().clone(),
        c_re.col_ind_handle().clone(),
        c_re.values_handle().clone(),
        c_im.values_handle().clone(),
        m,
        n,
        c_re.nnz(),
    ))
}

/// GPU complex CSR×CSR sparse matrix multiplication (`cusparseSpGEMM` complex): $C = A B$.
///
/// Uses GPU real [`csr_spgemm`] + [`csr_geam`] via Gauss's 3M / 4-product split-SoA formulation,
/// keeping every shader well within WebGPU's storage-buffer limits while inheriting full
/// two-phase GPU hash SpGEMM speed.
pub fn zcsr_spgemm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &ComplexCsrMatrix<R, F>,
    b: &ComplexCsrMatrix<R, F>,
) -> Result<ComplexCsrMatrix<R, F>> {
    if a.ncols() != b.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_spgemm (A.ncols vs B.nrows)",
            expected: a.ncols(),
            actual: b.nrows(),
        });
    }
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    if m == 0 || k == 0 || n == 0 || a.nnz() == 0 || b.nnz() == 0 {
        return ComplexCsrMatrix::from_host(client, m, n, &vec![0i32; m + 1], &[], &[]);
    }

    let a_re = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        m,
        k,
        a.nnz(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_re_handle().clone(),
    );
    let a_im = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        m,
        k,
        a.nnz(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_im_handle().clone(),
    );
    let b_re = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        k,
        n,
        b.nnz(),
        b.row_ptr_handle().clone(),
        b.col_ind_handle().clone(),
        b.val_re_handle().clone(),
    );
    let b_im = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        k,
        n,
        b.nnz(),
        b.row_ptr_handle().clone(),
        b.col_ind_handle().clone(),
        b.val_im_handle().clone(),
    );

    // 3M Gauss sparse multiplication (3 GPU SpGEMM + 4 GPU GeAM instead of 4 SpGEMM):
    // M1 = A_re * B_re, M2 = A_im * B_im, M3 = (A_re + A_im) * (B_re + B_im)
    // C_re = M1 - M2, C_im = M3 - M1 - M2
    let m1 = csr_spgemm(client, &a_re, &b_re)?;
    let m2 = csr_spgemm(client, &a_im, &b_im)?;
    let a_sum = csr_geam(client, F::new(1.0), &a_re, F::new(1.0), &a_im)?;
    let b_sum = csr_geam(client, F::new(1.0), &b_re, F::new(1.0), &b_im)?;
    let m3 = csr_spgemm(client, &a_sum, &b_sum)?;

    let c_re = csr_geam(client, F::new(1.0), &m1, F::new(-1.0), &m2)?;
    let m12 = csr_geam(client, F::new(1.0), &m1, F::new(1.0), &m2)?;
    let c_im = csr_geam(client, F::new(1.0), &m3, F::new(-1.0), &m12)?;

    // Ensure identical sparsity pattern across re & im channels (since A_re/A_im share pattern
    // and B_re/B_im share pattern, m1/m2/m3 share identical CSR structure!).
    Ok(ComplexCsrMatrix::from_raw_parts_unchecked(
        c_re.row_ptr_handle().clone(),
        c_re.col_ind_handle().clone(),
        c_re.values_handle().clone(),
        c_im.values_handle().clone(),
        m,
        n,
        c_re.nnz(),
    ))
}

/// 64-bit index complex CSR matrix (`ComplexCsrMatrix64`) storing split `(re, im)` values
/// paired with portable `(lo, hi)` `u32`-limb `i64` index arrays.
pub struct ComplexCsrMatrix64<R: Runtime, F: Float + CubeElement> {
    re_csr: CsrMatrix64<R, F>,
    val_im: Handle,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexCsrMatrix64<R, F> {
    /// Upload a validated 0-based 64-bit complex CSR matrix.
    pub fn from_host(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i64],
        col_ind: &[i64],
        values: &[Complex<F>],
    ) -> Result<Self> {
        let vr: Vec<F> = values.iter().map(|z| z.re).collect();
        let vi: Vec<F> = values.iter().map(|z| z.im).collect();
        let re_csr = CsrMatrix64::from_host(client, nrows, ncols, row_ptr, col_ind, &vr)?;
        let val_im = if vi.is_empty() {
            client.empty(core::mem::size_of::<F>())
        } else {
            client.create_from_slice(F::as_bytes(&vi))
        };
        Ok(Self { re_csr, val_im })
    }

    /// Promote a 32-bit [`ComplexCsrMatrix`] into a [`ComplexCsrMatrix64`].
    pub fn from_complex_csr32(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
    ) -> Result<Self> {
        let (rp, ci, vals) = a.to_host(client)?;
        let rp64: Vec<i64> = rp.into_iter().map(i64::from).collect();
        let ci64: Vec<i64> = ci.into_iter().map(i64::from).collect();
        Self::from_host(client, a.nrows(), a.ncols(), &rp64, &ci64, &vals)
    }

    /// Narrow a [`ComplexCsrMatrix64`] into a 32-bit [`ComplexCsrMatrix`] if indices fit in `i32`.
    pub fn to_complex_csr32(&self, client: &ComputeClient<R>) -> Result<ComplexCsrMatrix<R, F>> {
        let re32 = self.re_csr.to_csr32(client)?;
        Ok(ComplexCsrMatrix::from_raw_parts_unchecked(
            re32.row_ptr_handle().clone(),
            re32.col_ind_handle().clone(),
            re32.values_handle().clone(),
            self.val_im.clone(),
            self.nrows(),
            self.ncols(),
            self.nnz(),
        ))
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.re_csr.nrows()
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.re_csr.ncols()
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.re_csr.nnz()
    }

    #[inline]
    pub fn pattern_id(&self) -> u64 {
        self.re_csr.pattern_id()
    }

    #[inline]
    pub fn re_csr64(&self) -> &CsrMatrix64<R, F> {
        &self.re_csr
    }

    #[inline]
    pub(crate) fn im_csr64(&self) -> CsrMatrix64<R, F> {
        CsrMatrix64::from_raw_parts(
            self.nrows(),
            self.ncols(),
            self.nnz(),
            self.re_csr.is_sorted(),
            self.re_csr.pattern_id(),
            self.re_csr.row_ptr_handle().clone(),
            self.re_csr.col_ind_handle().clone(),
            self.val_im.clone(),
        )
    }

    /// Download `(row_ptr, col_ind, values)` back to host.
    #[allow(clippy::type_complexity)]
    pub fn to_host(
        &self,
        client: &ComputeClient<R>,
    ) -> Result<(Vec<i64>, Vec<i64>, Vec<Complex<F>>)> {
        let (rp, ci, vr) = self.re_csr.to_host(client)?;
        let vi = if self.nnz() == 0 {
            Vec::new()
        } else {
            let bytes = client
                .read_one(self.val_im.clone())
                .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
            F::from_bytes(&bytes)[..self.nnz()].to_vec()
        };
        let vals = vr
            .into_iter()
            .zip(vi)
            .map(|(re, im)| Complex::new(re, im))
            .collect();
        Ok((rp, ci, vals))
    }
}

/// 64-bit complex CSR SpMV: $y \leftarrow \alpha \operatorname{op}(A) x + \beta y$.
pub fn zcsr_spmv_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix64<R, F>,
    x: &ComplexDeviceVec<R, F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    let trans = op.transpose();
    let sa = if op.is_conj() {
        F::new(-1.0)
    } else {
        F::new(1.0)
    };
    let a_re = a.re_csr64();
    let a_im = a.im_csr64();
    let mut pr = DeviceVec::<R, F>::zeros(client, y.len());
    let mut pi = DeviceVec::<R, F>::zeros(client, y.len());
    crate::csr64::csr_spmv_op_i64(client, trans, F::new(1.0), a_re, x.re(), F::new(0.0), &mut pr)?;
    crate::csr64::csr_spmv_op_i64(client, trans, -sa, &a_im, x.im(), F::new(1.0), &mut pr)?;
    crate::csr64::csr_spmv_op_i64(client, trans, F::new(1.0), a_re, x.im(), F::new(0.0), &mut pi)?;
    crate::csr64::csr_spmv_op_i64(client, trans, sa, &a_im, x.re(), F::new(1.0), &mut pi)?;

    let (cnt, dim) = grid_2d_for_threads(y.len().max(1), WORKGROUP_SIZE);
    if !y.is_empty() {
        unsafe {
            zaxpby_raw_kernel::launch_unchecked::<F, R>(
                client,
                cnt,
                dim,
                pr.as_arg(),
                pi.as_arg(),
                y.re().as_arg(),
                y.im().as_arg(),
                alpha.re,
                alpha.im,
                beta.re,
                beta.im,
                y.len() as u32,
                beta.re == F::new(0.0) && beta.im == F::new(0.0),
            );
        }
    }
    Ok(())
}

/// 64-bit complex CSR SpMM: $C \leftarrow \alpha \operatorname{op}(A) B + \beta C$.
pub fn zcsr_spmm_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix64<R, F>,
    b: &ComplexDenseMatrix<R, F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    let trans = op.transpose();
    let sa = if op.is_conj() {
        F::new(-1.0)
    } else {
        F::new(1.0)
    };
    let a_re = a.re_csr64();
    let a_im = a.im_csr64();
    let mut pr = DenseMatrix::<R, F>::zeros(client, c.nrows(), c.ncols());
    let mut pi = DenseMatrix::<R, F>::zeros(client, c.nrows(), c.ncols());
    crate::csr64::csr_spmm_i64(client, trans, F::new(1.0), a_re, b.re(), F::new(0.0), &mut pr)?;
    crate::csr64::csr_spmm_i64(client, trans, -sa, &a_im, b.im(), F::new(1.0), &mut pr)?;
    crate::csr64::csr_spmm_i64(client, trans, F::new(1.0), a_re, b.im(), F::new(0.0), &mut pi)?;
    crate::csr64::csr_spmm_i64(client, trans, sa, &a_im, b.re(), F::new(1.0), &mut pi)?;

    let total = c.nrows() * c.ncols();
    if total > 0 {
        let (cnt, dim) = grid_2d_for_threads(total, WORKGROUP_SIZE);
        unsafe {
            zaxpby_dense_kernel::launch_unchecked::<F, R>(
                client,
                cnt,
                dim,
                pr.as_array_arg(),
                pi.as_array_arg(),
                c.re().as_array_arg(),
                c.im().as_array_arg(),
                alpha.re,
                alpha.im,
                beta.re,
                beta.im,
                c.nrows() as u32,
                c.ncols() as u32,
                pr.ld() as u32,
                c.ld() as u32,
                beta.re == F::new(0.0) && beta.im == F::new(0.0),
            );
        }
    }
    Ok(())
}

#[cube(launch_unchecked)]
fn zaxpby_dense_kernel<F: Float + CubeElement>(
    p_re: &Array<F>,
    p_im: &Array<F>,
    c_re: &mut Array<F>,
    c_im: &mut Array<F>,
    ar: F,
    ai: F,
    br: F,
    bi: F,
    nrows: u32,
    ncols: u32,
    ldp: u32,
    ldc: u32,
    #[comptime] beta_is_zero: bool,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let m = nrows as usize;
    let k = ncols as usize;
    if tid < m * k {
        let r = tid % m;
        let col = tid / m;
        let pi_idx = col * (ldp as usize) + r;
        let ci_idx = col * (ldc as usize) + r;
        let pr = p_re[pi_idx];
        let pim = p_im[pi_idx];
        let mut out_r = ar * pr - ai * pim;
        let mut out_i = ar * pim + ai * pr;
        if !beta_is_zero {
            let cr = c_re[ci_idx];
            let cim = c_im[ci_idx];
            out_r += br * cr - bi * cim;
            out_i += br * cim + bi * cr;
        }
        c_re[ci_idx] = out_r;
        c_im[ci_idx] = out_i;
    }
}

/// 64-bit complex CSR SpTRSV (`zcsr_sptrsv_i64`).
pub fn zcsr_sptrsv_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    analysis: &CsrTriangularAnalysis64<R>,
    a: &ComplexCsrMatrix64<R, F>,
    diag: Diag,
    b: &ComplexDeviceVec<R, F>,
    x: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    let a32 = a.to_complex_csr32(client)?;
    let a32_ana = CsrTriangularAnalysis::analyze_complex_csr(client, &a32, analysis.uplo)?;
    crate::complex::zcsr_sptrsv(client, &a32_ana, diag, &a32, b, x)
}

/// 64-bit complex CSR SpSM (`zcsr_spsm_i64`).
pub fn zcsr_spsm_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    analysis: &CsrTriangularAnalysis64<R>,
    a: &ComplexCsrMatrix64<R, F>,
    diag: Diag,
    alpha: Complex<F>,
    b: &ComplexDenseMatrix<R, F>,
    x: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    let a32 = a.to_complex_csr32(client)?;
    let a32_ana = CsrTriangularAnalysis::analyze_complex_csr(client, &a32, analysis.uplo)?;
    zcsr_spsm(client, &a32_ana, &a32, diag, alpha, b, x)
}

/// Device-resident complex Block-Sparse Row (`ComplexBsrMatrix`) storing split `(re, im)`
/// `block_size × block_size` row-major blocks.
pub struct ComplexBsrMatrix<R: Runtime, F: Float + CubeElement> {
    re_bsr: BsrMatrix<R, F>,
    im_bsr: BsrMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexBsrMatrix<R, F> {
    /// Upload a validated 0-based complex BSR matrix.
    pub fn from_host(
        client: &ComputeClient<R>,
        mb: usize,
        nb: usize,
        block_size: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[Complex<F>],
    ) -> Result<Self> {
        let vr: Vec<F> = values.iter().map(|z| z.re).collect();
        let vi: Vec<F> = values.iter().map(|z| z.im).collect();
        let re_bsr = BsrMatrix::from_host(client, mb, nb, block_size, row_ptr, col_ind, &vr)?;
        let im_bsr = BsrMatrix::from_host(client, mb, nb, block_size, row_ptr, col_ind, &vi)?;
        Ok(Self { re_bsr, im_bsr })
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.re_bsr.nrows()
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.re_bsr.ncols()
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.re_bsr.block_size()
    }

    #[inline]
    pub fn nnzb(&self) -> usize {
        self.re_bsr.nnzb()
    }

    /// Download `(row_ptr, col_ind, values)` back to host.
    #[allow(clippy::type_complexity)]
    pub fn to_host(
        &self,
        client: &ComputeClient<R>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<Complex<F>>)> {
        let (rp, ci, vr) = self.re_bsr.to_host(client)?;
        let (_, _, vi) = self.im_bsr.to_host(client)?;
        let vals = vr
            .into_iter()
            .zip(vi)
            .map(|(re, im)| Complex::new(re, im))
            .collect();
        Ok((rp, ci, vals))
    }
}

/// GPU complex BSR SpMV: $y \leftarrow \alpha \operatorname{op}(A) x + \beta y$.
pub fn zbsr_spmv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexBsrMatrix<R, F>,
    x: &ComplexDeviceVec<R, F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    let trans = op.transpose();
    let sa = if op.is_conj() {
        F::new(-1.0)
    } else {
        F::new(1.0)
    };
    let mut pr = DeviceVec::<R, F>::zeros(client, y.len());
    let mut pi = DeviceVec::<R, F>::zeros(client, y.len());
    crate::bsr::bsr_spmv_op(client, trans, F::new(1.0), &a.re_bsr, x.re(), F::new(0.0), &mut pr)?;
    crate::bsr::bsr_spmv_op(client, trans, -sa, &a.im_bsr, x.im(), F::new(1.0), &mut pr)?;
    crate::bsr::bsr_spmv_op(client, trans, F::new(1.0), &a.re_bsr, x.im(), F::new(0.0), &mut pi)?;
    crate::bsr::bsr_spmv_op(client, trans, sa, &a.im_bsr, x.re(), F::new(1.0), &mut pi)?;

    if !y.is_empty() {
        let (cnt, dim) = grid_2d_for_threads(y.len(), WORKGROUP_SIZE);
        unsafe {
            zaxpby_raw_kernel::launch_unchecked::<F, R>(
                client,
                cnt,
                dim,
                pr.as_arg(),
                pi.as_arg(),
                y.re().as_arg(),
                y.im().as_arg(),
                alpha.re,
                alpha.im,
                beta.re,
                beta.im,
                y.len() as u32,
                beta.re == F::new(0.0) && beta.im == F::new(0.0),
            );
        }
    }
    Ok(())
}

/// GPU complex BSR SpMM: $C \leftarrow \alpha \operatorname{op}(A) B + \beta C$.
pub fn zbsr_spmm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexBsrMatrix<R, F>,
    b: &ComplexDenseMatrix<R, F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    let trans = op.transpose();
    let sa = if op.is_conj() {
        F::new(-1.0)
    } else {
        F::new(1.0)
    };
    let mut pr = DenseMatrix::<R, F>::zeros(client, c.nrows(), c.ncols());
    let mut pi = DenseMatrix::<R, F>::zeros(client, c.nrows(), c.ncols());
    crate::bsr::bsr_spmm(client, trans, F::new(1.0), &a.re_bsr, b.re(), F::new(0.0), &mut pr)?;
    crate::bsr::bsr_spmm(client, trans, -sa, &a.im_bsr, b.im(), F::new(1.0), &mut pr)?;
    crate::bsr::bsr_spmm(client, trans, F::new(1.0), &a.re_bsr, b.im(), F::new(0.0), &mut pi)?;
    crate::bsr::bsr_spmm(client, trans, sa, &a.im_bsr, b.re(), F::new(1.0), &mut pi)?;

    let total = c.nrows() * c.ncols();
    if total > 0 {
        let (cnt, dim) = grid_2d_for_threads(total, WORKGROUP_SIZE);
        unsafe {
            zaxpby_dense_kernel::launch_unchecked::<F, R>(
                client,
                cnt,
                dim,
                pr.as_array_arg(),
                pi.as_array_arg(),
                c.re().as_array_arg(),
                c.im().as_array_arg(),
                alpha.re,
                alpha.im,
                beta.re,
                beta.im,
                c.nrows() as u32,
                c.ncols() as u32,
                pr.ld() as u32,
                c.ld() as u32,
                beta.re == F::new(0.0) && beta.im == F::new(0.0),
            );
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------
// 64-bit Complex Sparse Direct Solver Wrappers
// ----------------------------------------------------------------------------

/// 64-bit index complex Hermitian SPD sparse Cholesky solver ([`ComplexCsrMatrix64`]).
pub struct ComplexSparseCholesky64<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    inner: ComplexSparseCholesky<R, F>,
    cached_row_ptr32: Handle,
    cached_col_ind32: Handle,
    pattern_id: u64,
    n: usize,
    nnz: usize,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexSparseCholesky64<R, F> {
    pub fn analyze_csr64(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix64<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        let a32 = a.to_complex_csr32(client)?;
        let inner = ComplexSparseCholesky::analyze_csr(client, &a32, ordering)?;
        Ok(Self {
            inner,
            cached_row_ptr32: a32.row_ptr_handle().clone(),
            cached_col_ind32: a32.col_ind_handle().clone(),
            pattern_id: a.pattern_id(),
            n: a.nrows(),
            nnz: a.nnz(),
        })
    }

    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix64<R, F>,
    ) -> Result<()> {
        if a.pattern_id() != self.pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "ComplexSparseCholesky64: matrix pattern_id differs from analyzed pattern".into(),
            ));
        }
        let view = ComplexCsrMatrix::from_raw_parts_unchecked(
            self.cached_row_ptr32.clone(),
            self.cached_col_ind32.clone(),
            a.re_csr64().values_handle().clone(),
            a.val_im.clone(),
            self.n,
            self.n,
            self.nnz,
        );
        self.inner.factorize(client, &view)
    }

    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve(client, b, x)
    }

    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &ComplexDenseMatrix<R, F>,
        x: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.solve_mat(client, b, x)
    }
}

/// 64-bit index complex Hermitian / complex-symmetric sparse $LDL^H$ / $LDL^T$ solver.
pub struct ComplexSparseLdlt64<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    inner: ComplexSparseLdlt<R, F>,
    cached_row_ptr32: Handle,
    cached_col_ind32: Handle,
    pattern_id: u64,
    n: usize,
    nnz: usize,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexSparseLdlt64<R, F> {
    pub fn analyze_csr64(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix64<R, F>,
        ordering: Ordering,
        symmetry: ComplexSymmetry,
    ) -> Result<Self> {
        let a32 = a.to_complex_csr32(client)?;
        let inner = ComplexSparseLdlt::analyze_csr(
            client,
            &a32,
            symmetry,
            ordering,
            LdltConfig::default(),
        )?;
        Ok(Self {
            inner,
            cached_row_ptr32: a32.row_ptr_handle().clone(),
            cached_col_ind32: a32.col_ind_handle().clone(),
            pattern_id: a.pattern_id(),
            n: a.nrows(),
            nnz: a.nnz(),
        })
    }

    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix64<R, F>,
    ) -> Result<()> {
        if a.pattern_id() != self.pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "ComplexSparseLdlt64: matrix pattern_id differs from analyzed pattern".into(),
            ));
        }
        let view = ComplexCsrMatrix::from_raw_parts_unchecked(
            self.cached_row_ptr32.clone(),
            self.cached_col_ind32.clone(),
            a.re_csr64().values_handle().clone(),
            a.val_im.clone(),
            self.n,
            self.n,
            self.nnz,
        );
        self.inner.factorize(client, &view)
    }

    #[inline]
    pub fn inertia(&self) -> Option<Inertia> {
        self.inner.inertia()
    }

    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve(client, b, x)
    }
}

/// 64-bit index complex unsymmetric sparse LU solver.
pub struct ComplexSparseLu64<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    inner: ComplexSparseLu<R, F>,
    cached_row_ptr32: Handle,
    cached_col_ind32: Handle,
    pattern_id: u64,
    n: usize,
    nnz: usize,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexSparseLu64<R, F> {
    pub fn analyze_csr64(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix64<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        let a32 = a.to_complex_csr32(client)?;
        let inner = ComplexSparseLu::analyze_csr(client, &a32, ordering)?;
        Ok(Self {
            inner,
            cached_row_ptr32: a32.row_ptr_handle().clone(),
            cached_col_ind32: a32.col_ind_handle().clone(),
            pattern_id: a.pattern_id(),
            n: a.nrows(),
            nnz: a.nnz(),
        })
    }

    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix64<R, F>,
    ) -> Result<()> {
        if a.pattern_id() != self.pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "ComplexSparseLu64: matrix pattern_id differs from analyzed pattern".into(),
            ));
        }
        let view = ComplexCsrMatrix::from_raw_parts_unchecked(
            self.cached_row_ptr32.clone(),
            self.cached_col_ind32.clone(),
            a.re_csr64().values_handle().clone(),
            a.val_im.clone(),
            self.n,
            self.n,
            self.nnz,
        );
        self.inner.factorize(client, &view)
    }

    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve(client, b, x)
    }

    pub fn solve_op(
        &mut self,
        client: &ComputeClient<R>,
        op: ComplexOp,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve_op(client, op, b, x)
    }
}

/// 64-bit index complex multifrontal sparse QR solver.
pub struct ComplexSparseQr64<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    inner: ComplexSparseQr<R, F>,
    cached_row_ptr32: Handle,
    cached_col_ind32: Handle,
    pattern_id: u64,
    m: usize,
    n: usize,
    nnz: usize,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexSparseQr64<R, F> {
    pub fn analyze_csr64(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix64<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        let a32 = a.to_complex_csr32(client)?;
        let inner = ComplexSparseQr::analyze_csr(client, &a32, ordering)?;
        Ok(Self {
            inner,
            cached_row_ptr32: a32.row_ptr_handle().clone(),
            cached_col_ind32: a32.col_ind_handle().clone(),
            pattern_id: a.pattern_id(),
            m: a.nrows(),
            n: a.ncols(),
            nnz: a.nnz(),
        })
    }

    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix64<R, F>,
    ) -> Result<()> {
        if a.pattern_id() != self.pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "ComplexSparseQr64: matrix pattern_id differs from analyzed pattern".into(),
            ));
        }
        let view = ComplexCsrMatrix::from_raw_parts_unchecked(
            self.cached_row_ptr32.clone(),
            self.cached_col_ind32.clone(),
            a.re_csr64().values_handle().clone(),
            a.val_im.clone(),
            self.m,
            self.n,
            self.nnz,
        );
        self.inner.factorize(client, &view)
    }

    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve(client, b, x)
    }
}
