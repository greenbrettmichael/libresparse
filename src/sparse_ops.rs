//! Extended GPU sparse linear algebra (`cuSPARSE` 12.x parity), sparse container formats,
//! format conversions, pruning/sorting, and complex sparse pipelines.
//!
//! Provides portable GPU implementations across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL
//! (`wgpu`) for five major functional groups:
//!
//! 1. **Sparse Vector Level-1 (`SpVec`)**: [`SparseVec`], [`gather_vec`], [`scatter_vec`],
//!    [`spvv`], [`spvec_axpby`], and [`spvec_rot`] for sparse right-hand sides, sparse gradients,
//!    and Krylov / optimization updates.
//! 2. **Multi-RHS Sparse Triangular Solve (`SpSM`)**: [`csr_spsm`], [`csr_spsm_op`],
//!    [`csr_spsm_i64`], [`zcsr_spsm`], and [`bsr_spsm`] using DAG wavefront level scheduling and
//!    register column tiling across dense right-hand sides.
//! 3. **Sampled Dense-Dense Matrix Multiplication (`SDDMM`)**: [`csr_sddmm`] and [`zcsr_sddmm`]
//!    computing `C ← α (op(A) op(B)) ⊙ S + β C` for Graph Neural Networks (GNNs), sparse
//!    attention, and matrix-factorization models.
//! 4. **Format Ecosystem, Conversions & Maintenance**: [`CscMatrix`], [`ComplexCscMatrix`],
//!    [`CooMatrix`], [`csr_to_csc`], [`csc_to_csr`], [`csc_spmv`], [`csc_spmv_op`], [`csc_spmm`],
//!    [`zcsc_spmv`], [`zcsc_spmm`], [`csr_to_coo`], [`coo_spmv`], [`coo_to_csr_i64`],
//!    [`zcoo_to_csr`], [`csr_to_dense`], [`zcsr_to_dense`], [`dense_to_csr`], [`zdense_to_csr`],
//!    [`csr_prune`], and [`csr_sort_indices`].
//! 5. **Complex Sparse & 64-bit Completeness**: [`zcsr_transpose`], [`zcsr_geam`],
//!    [`zcsr_spgemm`], [`ComplexCsrMatrix64`], [`zcsr_spmv_i64`], [`zcsr_spmm_i64`],
//!    [`zcsr_sptrsv_i64`], [`zcsr_spsm_i64`], [`ComplexBsrMatrix`], [`zbsr_spmv`], [`zbsr_spmm`],
//!    and 64-bit complex direct solver wrappers ([`ComplexSparseCholesky64`],
//!    [`ComplexSparseLdlt64`], [`ComplexSparseLu64`], [`ComplexSparseQr64`]).
//!
//! # References
//!
//! - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
//! - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
//! - I. Nisa, A. Sukumaran-Rajam, S. E. Kurt, C. Hong, and P. Sadayappan, "Sampled Dense Matrix
//!   Multiplication for High-Performance Machine Learning," *HiPC 2018*, pp. 32–41, 2018.
//! - T. Gale, M. Zaharia, C. Young, and E. Elsen, "Sparse GPU Kernels for Deep Learning," *SC20*,
//!   2020.
//! - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter, "A Synchronization-Free Algorithm for
//!   Parallel Sparse Triangular Solves," *Euro-Par 2016*, LNCS 9833, pp. 617–630, 2016.
//! - M. Naumov, "Parallel Solution of Sparse Triangular Linear Systems in the Preconditioned
//!   Iterative Methods on the GPU," NVIDIA Technical Report NVR-2011-001, 2011.

use core::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_sum, plane_reduce_params, scal};
use crate::bsr::{BsrMatrix, BsrTriangularAnalysis, BsrWaveGroup};
use crate::complex::{
    Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp, ComplexSparseHost,
    ComplexSymmetry, zcsr_spmm, zcsr_spmv_op,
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
use crate::types::{
    CsrMatrix, CsrMatrix64, DeviceVec, WORKGROUP_SIZE, next_pattern_id, supports_subplane_xor,
};

const MAX_GRID_X: usize = 32_768;
const SPSM_COL_TILE: usize = 4;
const SDDMM_WARP_GROUP: usize = 16;
const SDDMM_ROW_TILE: usize = 16;
const SDDMM_K_TILE: usize = 64;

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
/// dense vector of length `len`.
///
/// Mirrors `cusparseSpVecDescr_t` in NVIDIA `cuSPARSE`.
///
/// # Common Use Cases
///
/// Commonly used to represent sparse right-hand sides (e.g., localized point sources or boundary
/// loads in PDE/circuit solves), sparse gradients and embedding updates in machine learning,
/// sparse basis vectors in linear programming / simplex updates, and sparse search directions
/// paired with dense state vectors via Level-1 sparse BLAS primitives ([`spvv`], [`spvec_axpby`],
/// [`spvec_rot`], [`gather_vec`], and [`scatter_vec`]).
pub struct SparseVec<F: Float + CubeElement> {
    indices: Handle,
    values: DeviceVec<F>,
    len: usize,
}

impl<F: Float + CubeElement> SparseVec<F> {
    /// Validate and upload a 0-based sparse vector `(len, indices, values)` to GPU device memory.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `len`: Logical length of the ambient vector space.
    /// - `indices`: 0-based index slice of length `nnz`; every index must satisfy
    ///   `0 ≤ indices[k] < len`.
    /// - `values`: Nonzero value slice of length `nnz` aligned one-to-one with `indices`.
    ///
    /// # Returns
    ///
    /// A device-resident [`SparseVec`] containing the uploaded indices and values.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `indices.len() != values.len()`.
    /// - [`LibreSparseError::InvalidCsr`] if any index is negative or `≥ len`.
    pub fn from_host(client: &Client, len: usize, indices: &[i32], values: &[F]) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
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

    /// Return the logical length of the sparse vector.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return `true` if the logical length of the sparse vector is zero (`self.len() == 0`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return the number of stored nonzero entries (`nnz`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Borrow the underlying device values vector of length `self.nnz()`.
    #[inline]
    pub fn values(&self) -> &DeviceVec<F> {
        &self.values
    }

    /// Mutably borrow the underlying device values vector of length `self.nnz()`.
    #[inline]
    pub fn values_mut(&mut self) -> &mut DeviceVec<F> {
        &mut self.values
    }

    #[inline]
    pub(crate) fn indices_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.indices.clone(), self.nnz().max(1)) }
    }

    /// Download the stored `(indices, values)` pair back to host memory.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    ///
    /// A tuple `(indices, values)` of host vectors of length `self.nnz()`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if reading the device index or value buffer fails.
    pub fn to_host(&self, client: &Client) -> Result<(Vec<i32>, Vec<F>)> {
        crate::context::require_float_support::<F>(client, "to_host")?;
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
    dense: &[F],
    indices: &[i32],
    sparse_vals: &mut [F],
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
    sparse_vals: &[F],
    indices: &[i32],
    dense: &mut [F],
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
    alpha: InputScalar,
    sparse_vals: &[F],
    indices: &[i32],
    dense: &mut [F],
    nnz: u32,
) {
    let alpha = alpha.get::<F>();
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < nnz as usize {
        let idx = indices[tid] as usize;
        dense[idx] += alpha * sparse_vals[tid];
    }
}

#[cube(launch_unchecked)]
fn spvec_rot_kernel<F: Float + CubeElement>(
    indices: &[i32],
    x_vals: &mut [F],
    y_dense: &mut [F],
    c: InputScalar,
    s: InputScalar,
    nnz: u32,
) {
    let c = c.get::<F>();
    let s = s.get::<F>();
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < nnz as usize {
        let idx = indices[tid] as usize;
        let xv = x_vals[tid];
        let yv = y_dense[idx];
        x_vals[tid] = c * xv + s * yv;
        y_dense[idx] = c * yv - s * xv;
    }
}

/// Gather elements from a dense vector into a sparse vector on GPU (`cusparseGather`):
/// `x_sparse.values[k] ← y_dense[x_sparse.indices[k]]` for every `k ∈ [0, nnz)`.
///
/// # Algorithm
///
/// Dispatches one GPU thread per stored sparse entry `k`, performing an indirect load from
/// `y_dense` at `x_sparse.indices[k]` and writing the gathered scalar to `x_sparse.values[k]`
/// in `O(nnz)` work.
///
/// # References
///
/// - I. S. Duff, M. A. Heroux, and R. Pozo, "An Overview of the Sparse Basic Linear Algebra
///   Subprograms: The New Standard from the BLAS Technical Forum," *ACM Trans. Math. Softw.*
///   28(2):239–267, 2002.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `y_dense`: Source dense device vector of length `x_sparse.len()`.
/// - `x_sparse`: Destination [`SparseVec`] whose index pattern selects which elements of
///   `y_dense` are copied into `x_sparse.values`.
///
/// # Returns
///
/// `Ok(())` after enqueueing the GPU gather kernel.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `y_dense.len() != x_sparse.len()`.
pub fn gather_vec<F: Float + CubeElement>(
    client: &Client,
    y_dense: &DeviceVec<F>,
    x_sparse: &mut SparseVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "gather_vec")?;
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
        gather_vec_kernel::launch_unchecked::<F>(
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

/// Scatter elements of a sparse vector into a dense vector on GPU (`cusparseScatter`):
/// `y_dense[x_sparse.indices[k]] ← x_sparse.values[k]` for every `k ∈ [0, nnz)`.
///
/// Assumes unique indices in `x_sparse`; duplicate indices produce an unspecified race between
/// threads writing to the same element of `y_dense`. Entries of `y_dense` not referenced by
/// `x_sparse.indices` are left unchanged.
///
/// # Algorithm
///
/// Launches one GPU thread per stored nonzero `k` in `O(nnz)` work, scattering
/// `x_sparse.values[k]` directly into `y_dense[x_sparse.indices[k]]`.
///
/// # References
///
/// - I. S. Duff, M. A. Heroux, and R. Pozo, *ACM Trans. Math. Softw.* 28(2):239–267, 2002.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `x_sparse`: Source [`SparseVec`] with unique 0-based indices.
/// - `y_dense`: Destination dense device vector of length `x_sparse.len()`.
///
/// # Returns
///
/// `Ok(())` after enqueueing the GPU scatter kernel.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `y_dense.len() != x_sparse.len()`.
pub fn scatter_vec<F: Float + CubeElement>(
    client: &Client,
    x_sparse: &SparseVec<F>,
    y_dense: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "scatter_vec")?;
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
        scatter_vec_kernel::launch_unchecked::<F>(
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
    x_indices: &[i32],
    x_vals: &[F],
    y_dense: &[F],
    partials: &mut [F],
    nnz: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let cta = CUBE_POS_X as usize;
    let total_threads = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nnz as usize;
    let mut i = cta * (CUBE_DIM_X as usize) + tid;
    let mut acc0 = F::new(0.0_f32);
    let mut acc1 = F::new(0.0_f32);
    let mut acc2 = F::new(0.0_f32);
    let mut acc3 = F::new(0.0_f32);
    let stride2 = total_threads * 2usize;
    let stride3 = total_threads * 3usize;
    let stride4 = total_threads * 4usize;

    while i + stride3 < limit {
        let i0 = i;
        let i1 = i + total_threads;
        let i2 = i + stride2;
        let i3 = i + stride3;
        let idx0 = x_indices[i0] as usize;
        let idx1 = x_indices[i1] as usize;
        let idx2 = x_indices[i2] as usize;
        let idx3 = x_indices[i3] as usize;
        acc0 = fma(x_vals[i0], y_dense[idx0], acc0);
        acc1 = fma(x_vals[i1], y_dense[idx1], acc1);
        acc2 = fma(x_vals[i2], y_dense[idx2], acc2);
        acc3 = fma(x_vals[i3], y_dense[idx3], acc3);
        i += stride4;
    }

    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    while i < limit {
        let idx = x_indices[i] as usize;
        acc = fma(x_vals[i], y_dense[idx], acc);
        i += total_threads;
    }

    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if tid == 0 {
        partials[cta] = total;
    }
}

/// Compute the GPU sparse-dense vector inner product (`cusparseSpVV`):
/// returns `x_sparseᵀ y_dense = Σ_k x_sparse.values[k] · y_dense[x_sparse.indices[k]]`.
///
/// # Algorithm
///
/// Executes a single-launch fused GPU gather-FMA reduction without materializing an intermediate
/// gathered vector: up to 128 workgroups of 256 threads stream `0..nnz` via a 4×-unrolled
/// grid-stride loop and reduce per workgroup using subgroup/plane shuffles (with a portable
/// shared-memory fallback on WebGPU/WGSL). The `≤ 128` per-workgroup partial sums are read back
/// in a single transfer and summed deterministically on the host, avoiding a second GPU kernel
/// launch.
///
/// # References
///
/// - I. S. Duff, M. A. Heroux, and R. Pozo, "An Overview of the Sparse Basic Linear Algebra
///   Subprograms: The New Standard from the BLAS Technical Forum," *ACM Trans. Math. Softw.*
///   28(2):239–267, 2002.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `x_sparse`: Input [`SparseVec`] of logical length `n`.
/// - `y_dense`: Input dense device vector ([`DeviceVec`]) of length `n`.
///
/// # Returns
///
/// The scalar inner product `x_sparseᵀ y_dense` (`0` when `x_sparse.nnz() == 0`).
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `y_dense.len() != x_sparse.len()`.
/// - [`LibreSparseError::DeviceError`] if reading back the reduced partial sums from device fails.
pub fn spvv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x_sparse: &SparseVec<F>,
    y_dense: &DeviceVec<F>,
) -> Result<F> {
    crate::context::require_float_support::<F>(client, "spvv")?;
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
    let num_blocks = nnz.div_ceil((REDUCE_BLOCK_SIZE as usize) * 4).clamp(1, 128);
    let (use_plane, num_warps) = plane_reduce_params(client);
    let partials = client.empty(num_blocks * core::mem::size_of::<F>());
    unsafe {
        spvv_reduce_pass1_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(num_blocks as u32, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            x_sparse.indices_arg(),
            x_sparse.values.as_arg(),
            y_dense.as_arg(),
            BufferArg::from_raw_parts(partials.clone(), num_blocks),
            nnz as u32,
            REDUCE_BLOCK_SIZE as usize,
            use_plane,
            num_warps,
        );
    }
    let bytes = client
        .read_one(partials)
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let host = F::from_bytes(&bytes);
    let mut sum = F::new(0.0);
    for &v in &host[..num_blocks] {
        sum = sum + v;
    }
    Ok(sum)
}

/// Compute a GPU sparse-dense scaled vector update (`cusparseAxpby`):
/// `y_dense ← α x_sparse + β y_dense`.
///
/// Assumes unique indices in `x_sparse`; duplicate indices produce an unspecified race on
/// `y_dense`.
///
/// # Algorithm
///
/// 1. Scales `y_dense` according to `beta`: zero-fills on device when `beta == 0` (BLAS-compliant
///    `NaN`-safe overwrite), skips scaling when `beta == 1`, and launches BLAS-1 `scal` otherwise.
/// 2. When `nnz > 0` and `alpha != 0`, dispatches one thread per sparse nonzero to accumulate
///    `y_dense[indices[k]] += alpha * values[k]`.
///
/// # References
///
/// - I. S. Duff, M. A. Heroux, and R. Pozo, *ACM Trans. Math. Softw.* 28(2):239–267, 2002.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `alpha`: Scalar multiplier applied to `x_sparse`.
/// - `x_sparse`: Input [`SparseVec`] of logical length `n` with unique indices.
/// - `beta`: Scalar multiplier applied to the existing contents of `y_dense`.
/// - `y_dense`: In-place dense device vector ([`DeviceVec`]) of length `n`.
///
/// # Returns
///
/// `Ok(())` after enqueueing the scaling and sparse scatter-add kernels.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `y_dense.len() != x_sparse.len()`.
pub fn spvec_axpby<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: F,
    x_sparse: &SparseVec<F>,
    beta: F,
    y_dense: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "spvec_axpby")?;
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
        spvec_axpy_scatter_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            InputScalar::new(alpha, F::elem_type_native()),
            x_sparse.values.as_arg(),
            x_sparse.indices_arg(),
            y_dense.as_arg(),
            nnz as u32,
        );
    }
    Ok(())
}

/// Apply an in-place GPU Givens plane rotation to a sparse-dense vector pair (`cusparseRot`).
///
/// For each stored entry `k ∈ [0, nnz)` at index `i = x_sparse.indices[k]`, updates both vectors
/// simultaneously:
/// - `x_sparse.values[k] ← c · x_sparse.values[k] + s · y_dense[i]`
/// - `y_dense[i]         ← c · y_dense[i] - s · x_sparse.values[k]`
///
/// Entries of `y_dense` not indexed by `x_sparse` are untouched. Assumes unique indices in
/// `x_sparse`.
///
/// # Algorithm
///
/// Launches one GPU thread per stored sparse entry `k`, performing the `2 × 2` orthogonal plane
/// rotation in registers and writing back both `x_sparse.values[k]` and `y_dense[i]` in `O(nnz)`
/// work.
///
/// # References
///
/// - G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins University
///   Press, 2013 (Section 5.1, Givens Rotations).
/// - I. S. Duff, M. A. Heroux, and R. Pozo, *ACM Trans. Math. Softw.* 28(2):239–267, 2002.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `x_sparse`: In-place [`SparseVec`] of logical length `n` with unique indices.
/// - `y_dense`: In-place dense device vector ([`DeviceVec`]) of length `n`.
/// - `c`: Cosine parameter of the Givens rotation.
/// - `s`: Sine parameter of the Givens rotation.
///
/// # Returns
///
/// `Ok(())` after enqueueing the GPU Givens rotation kernel.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `y_dense.len() != x_sparse.len()`.
pub fn spvec_rot<F: Float + CubeElement>(
    client: &Client,
    x_sparse: &mut SparseVec<F>,
    y_dense: &mut DeviceVec<F>,
    c: F,
    s: F,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "spvec_rot")?;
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
        spvec_rot_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            x_sparse.indices_arg(),
            x_sparse.values.as_arg(),
            y_dense.as_arg(),
            InputScalar::new(c, F::elem_type_native()),
            InputScalar::new(s, F::elem_type_native()),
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
    b: &[F],
    x: &mut [F],
    alpha: InputScalar,
    nrows: u32,
    ncols: u32,
    ldb: u32,
    ldx: u32,
) {
    let alpha = alpha.get::<F>();
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let m = nrows as usize;
    let k = ncols as usize;
    if tid < m * k {
        let row = tid % m;
        let col = tid / m;
        x[col * (ldx as usize) + row] = alpha * b[col * (ldb as usize) + row];
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn solve_spsm_row<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    b: &[F],
    x: &mut [F],
    alpha: F,
    row: usize,
    c0: usize,
    nc: usize,
    ldb: usize,
    ldx: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] is_sorted: bool,
    #[comptime] col_tile: usize,
) {
    let row_i32 = row as i32;
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;

    if comptime!(col_tile == 1) {
        let off_x0 = c0 * ldx;
        let mut s0 = alpha * b[c0 * ldb + row];
        let mut diag = F::new(1.0_f32);

        if comptime!(is_sorted && !is_lower) {
            let mut k = end;
            while k > start {
                k -= 1;
                let col_i32 = col_ind[k];
                if col_i32 > row_i32 {
                    s0 -= values[k] * x[off_x0 + col_i32 as usize];
                } else {
                    if comptime!(!is_unit) && col_i32 == row_i32 {
                        diag = values[k];
                    }
                    k = start;
                }
            }
        } else {
            let mut k = start;
            while k < end {
                let col_i32 = col_ind[k];
                if comptime!(is_lower) {
                    if col_i32 < row_i32 {
                        s0 -= values[k] * x[off_x0 + col_i32 as usize];
                        k += 1;
                    } else if col_i32 == row_i32 {
                        if comptime!(!is_unit) {
                            diag = values[k];
                        }
                        if comptime!(is_sorted) {
                            k = end;
                        } else {
                            k += 1;
                        }
                    } else if comptime!(is_sorted) {
                        k = end;
                    } else {
                        k += 1;
                    }
                } else {
                    if col_i32 > row_i32 {
                        s0 -= values[k] * x[off_x0 + col_i32 as usize];
                    } else if comptime!(!is_unit) && col_i32 == row_i32 {
                        diag = values[k];
                    }
                    k += 1;
                }
            }
        }

        if comptime!(!is_unit) {
            s0 /= diag;
        }
        x[off_x0 + row] = s0;
    } else if comptime!(col_tile == 2) {
        let c1 = c0 + 1;
        let has1 = c1 < nc;
        let off_x0 = c0 * ldx;
        let off_x1 = c1 * ldx;
        let mut s0 = alpha * b[c0 * ldb + row];
        let mut s1 = if has1 {
            alpha * b[c1 * ldb + row]
        } else {
            F::new(0.0_f32)
        };
        let mut diag = F::new(1.0_f32);

        if comptime!(is_sorted && !is_lower) {
            let mut k = end;
            while k > start {
                k -= 1;
                let col_i32 = col_ind[k];
                if col_i32 > row_i32 {
                    let col = col_i32 as usize;
                    let v = values[k];
                    s0 -= v * x[off_x0 + col];
                    if has1 {
                        s1 -= v * x[off_x1 + col];
                    }
                } else {
                    if comptime!(!is_unit) && col_i32 == row_i32 {
                        diag = values[k];
                    }
                    k = start;
                }
            }
        } else {
            let mut k = start;
            while k < end {
                let col_i32 = col_ind[k];
                if comptime!(is_lower) {
                    if col_i32 < row_i32 {
                        let col = col_i32 as usize;
                        let v = values[k];
                        s0 -= v * x[off_x0 + col];
                        if has1 {
                            s1 -= v * x[off_x1 + col];
                        }
                        k += 1;
                    } else if col_i32 == row_i32 {
                        if comptime!(!is_unit) {
                            diag = values[k];
                        }
                        if comptime!(is_sorted) {
                            k = end;
                        } else {
                            k += 1;
                        }
                    } else if comptime!(is_sorted) {
                        k = end;
                    } else {
                        k += 1;
                    }
                } else {
                    if col_i32 > row_i32 {
                        let col = col_i32 as usize;
                        let v = values[k];
                        s0 -= v * x[off_x0 + col];
                        if has1 {
                            s1 -= v * x[off_x1 + col];
                        }
                    } else if comptime!(!is_unit) && col_i32 == row_i32 {
                        diag = values[k];
                    }
                    k += 1;
                }
            }
        }

        if comptime!(!is_unit) {
            let inv_d = F::new(1.0_f32) / diag;
            s0 *= inv_d;
            s1 *= inv_d;
        }
        x[off_x0 + row] = s0;
        if has1 {
            x[off_x1 + row] = s1;
        }
    } else {
        let c1 = c0 + 1;
        let c2 = c0 + 2;
        let c3 = c0 + 3;
        let has1 = c1 < nc;
        let has2 = c2 < nc;
        let has3 = c3 < nc;
        let off_x0 = c0 * ldx;
        let off_x1 = c1 * ldx;
        let off_x2 = c2 * ldx;
        let off_x3 = c3 * ldx;

        let mut s0 = alpha * b[c0 * ldb + row];
        let mut s1 = if has1 {
            alpha * b[c1 * ldb + row]
        } else {
            F::new(0.0_f32)
        };
        let mut s2 = if has2 {
            alpha * b[c2 * ldb + row]
        } else {
            F::new(0.0_f32)
        };
        let mut s3 = if has3 {
            alpha * b[c3 * ldb + row]
        } else {
            F::new(0.0_f32)
        };
        let mut diag = F::new(1.0_f32);

        if comptime!(is_sorted && !is_lower) {
            let mut k = end;
            while k > start {
                k -= 1;
                let col_i32 = col_ind[k];
                if col_i32 > row_i32 {
                    let col = col_i32 as usize;
                    let v = values[k];
                    s0 -= v * x[off_x0 + col];
                    if has1 {
                        s1 -= v * x[off_x1 + col];
                    }
                    if has2 {
                        s2 -= v * x[off_x2 + col];
                    }
                    if has3 {
                        s3 -= v * x[off_x3 + col];
                    }
                } else {
                    if comptime!(!is_unit) && col_i32 == row_i32 {
                        diag = values[k];
                    }
                    k = start;
                }
            }
        } else {
            let mut k = start;
            while k < end {
                let col_i32 = col_ind[k];
                if comptime!(is_lower) {
                    if col_i32 < row_i32 {
                        let col = col_i32 as usize;
                        let v = values[k];
                        s0 -= v * x[off_x0 + col];
                        if has1 {
                            s1 -= v * x[off_x1 + col];
                        }
                        if has2 {
                            s2 -= v * x[off_x2 + col];
                        }
                        if has3 {
                            s3 -= v * x[off_x3 + col];
                        }
                        k += 1;
                    } else if col_i32 == row_i32 {
                        if comptime!(!is_unit) {
                            diag = values[k];
                        }
                        if comptime!(is_sorted) {
                            k = end;
                        } else {
                            k += 1;
                        }
                    } else if comptime!(is_sorted) {
                        k = end;
                    } else {
                        k += 1;
                    }
                } else {
                    if col_i32 > row_i32 {
                        let col = col_i32 as usize;
                        let v = values[k];
                        s0 -= v * x[off_x0 + col];
                        if has1 {
                            s1 -= v * x[off_x1 + col];
                        }
                        if has2 {
                            s2 -= v * x[off_x2 + col];
                        }
                        if has3 {
                            s3 -= v * x[off_x3 + col];
                        }
                    } else if comptime!(!is_unit) && col_i32 == row_i32 {
                        diag = values[k];
                    }
                    k += 1;
                }
            }
        }

        if comptime!(!is_unit) {
            let inv_d = F::new(1.0_f32) / diag;
            s0 *= inv_d;
            s1 *= inv_d;
            s2 *= inv_d;
            s3 *= inv_d;
        }
        x[off_x0 + row] = s0;
        if has1 {
            x[off_x1 + row] = s1;
        }
        if has2 {
            x[off_x2 + row] = s2;
        }
        if has3 {
            x[off_x3 + row] = s3;
        }
    }
}

/// Wide-level CSR SpSM kernel: processes `col_tile` dense RHS columns per thread.
/// Storage buffers: 6 (`row_ptr`, `col_ind`, `values`, `level_rows`, `b`, `x`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_spsm_wide_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    level_rows: &[i32],
    b: &[F],
    x: &mut [F],
    alpha: InputScalar,
    level_start: u32,
    level_count: u32,
    nrhs: u32,
    ldb: u32,
    ldx: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] is_sorted: bool,
    #[comptime] col_tile: usize,
) {
    let alpha = alpha.get::<F>();
    let row_tid = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c0 = (CUBE_POS_Y as usize) * col_tile;
    if row_tid >= level_count as usize || c0 >= nrhs as usize {
        terminate!();
    }

    let row = level_rows[level_start as usize + row_tid] as usize;
    solve_spsm_row(
        row_ptr,
        col_ind,
        values,
        b,
        x,
        alpha,
        row,
        c0,
        nrhs as usize,
        ldb as usize,
        ldx as usize,
        is_lower,
        is_unit,
        is_sorted,
        col_tile,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn solve_spsm_ring_pos<F: Float>(
    edge_meta_ring: &[Vector<u32, Const<2>>],
    row_meta4: &[Vector<u32, Const<4>>],
    values: &[F],
    b: &[F],
    x: &mut [F],
    ring: &mut Shared<[F]>,
    alpha: F,
    pos: usize,
    off_b0: usize,
    off_b1: usize,
    off_b2: usize,
    off_b3: usize,
    off_x0: usize,
    off_x1: usize,
    off_x2: usize,
    off_x3: usize,
    has1: bool,
    has2: bool,
    has3: bool,
    #[comptime] is_unit: bool,
    #[comptime] col_tile: usize,
    #[comptime] ring_cap: usize,
    #[comptime] mask: usize,
) {
    let rm = row_meta4[pos];
    let row = rm.extract(0usize) as usize;
    let diag_idx = rm.extract(1usize);
    let p_start = rm.extract(2usize) as usize;
    let p_end = rm.extract(3usize) as usize;

    let diag_val = if comptime!(is_unit) {
        F::new(1.0_f32)
    } else if diag_idx != 0xFFFF_FFFFu32 {
        values[diag_idx as usize]
    } else {
        F::new(1.0_f32)
    };

    if comptime!(col_tile == 1) {
        let mut s0 = alpha * b[off_b0 + row];
        let mut p = p_start;
        while p + 1usize < p_end {
            let em0 = edge_meta_ring[p];
            let em1 = edge_meta_ring[p + 1usize];
            let c0 = (em0.extract(0usize) as usize) & mask;
            let vi0 = em0.extract(1usize) as usize;
            let c1 = (em1.extract(0usize) as usize) & mask;
            let vi1 = em1.extract(1usize) as usize;
            let v0 = values[vi0];
            let v1 = values[vi1];
            let r0 = ring[c0];
            let r1 = ring[c1];
            s0 -= v0 * r0;
            s0 -= v1 * r1;
            p += 2usize;
        }
        if p < p_end {
            let em = edge_meta_ring[p];
            let cslot = (em.extract(0usize) as usize) & mask;
            let vi = em.extract(1usize) as usize;
            s0 -= values[vi] * ring[cslot];
        }
        if comptime!(!is_unit) {
            s0 /= diag_val;
        }
        ring[pos & mask] = s0;
        x[off_x0 + row] = s0;
    } else if comptime!(col_tile == 2) {
        let mut s0 = alpha * b[off_b0 + row];
        let mut s1 = if has1 {
            alpha * b[off_b1 + row]
        } else {
            F::new(0.0_f32)
        };
        let mut p = p_start;
        while p + 1usize < p_end {
            let em0 = edge_meta_ring[p];
            let em1 = edge_meta_ring[p + 1usize];
            let c0 = (em0.extract(0usize) as usize) & mask;
            let vi0 = em0.extract(1usize) as usize;
            let c1 = (em1.extract(0usize) as usize) & mask;
            let vi1 = em1.extract(1usize) as usize;
            let v0 = values[vi0];
            let v1 = values[vi1];
            let r00 = ring[c0];
            let r01 = ring[ring_cap + c0];
            let r10 = ring[c1];
            let r11 = ring[ring_cap + c1];
            s0 -= v0 * r00;
            s1 -= v0 * r01;
            s0 -= v1 * r10;
            s1 -= v1 * r11;
            p += 2usize;
        }
        if p < p_end {
            let em = edge_meta_ring[p];
            let cslot = (em.extract(0usize) as usize) & mask;
            let vi = em.extract(1usize) as usize;
            let v = values[vi];
            s0 -= v * ring[cslot];
            s1 -= v * ring[ring_cap + cslot];
        }
        if comptime!(!is_unit) {
            let inv_d = F::new(1.0_f32) / diag_val;
            s0 *= inv_d;
            s1 *= inv_d;
        }
        let slot = pos & mask;
        ring[slot] = s0;
        ring[ring_cap + slot] = s1;
        x[off_x0 + row] = s0;
        if has1 {
            x[off_x1 + row] = s1;
        }
    } else {
        let mut s0 = alpha * b[off_b0 + row];
        let mut s1 = if has1 {
            alpha * b[off_b1 + row]
        } else {
            F::new(0.0_f32)
        };
        let mut s2 = if has2 {
            alpha * b[off_b2 + row]
        } else {
            F::new(0.0_f32)
        };
        let mut s3 = if has3 {
            alpha * b[off_b3 + row]
        } else {
            F::new(0.0_f32)
        };
        let mut p = p_start;
        while p + 1usize < p_end {
            let em0 = edge_meta_ring[p];
            let em1 = edge_meta_ring[p + 1usize];
            let c0 = (em0.extract(0usize) as usize) & mask;
            let vi0 = em0.extract(1usize) as usize;
            let c1 = (em1.extract(0usize) as usize) & mask;
            let vi1 = em1.extract(1usize) as usize;
            let v0 = values[vi0];
            let v1 = values[vi1];
            s0 -= v0 * ring[c0];
            s1 -= v0 * ring[ring_cap + c0];
            s2 -= v0 * ring[comptime!(2 * ring_cap) + c0];
            s3 -= v0 * ring[comptime!(3 * ring_cap) + c0];
            s0 -= v1 * ring[c1];
            s1 -= v1 * ring[ring_cap + c1];
            s2 -= v1 * ring[comptime!(2 * ring_cap) + c1];
            s3 -= v1 * ring[comptime!(3 * ring_cap) + c1];
            p += 2usize;
        }
        if p < p_end {
            let em = edge_meta_ring[p];
            let cslot = (em.extract(0usize) as usize) & mask;
            let vi = em.extract(1usize) as usize;
            let v = values[vi];
            s0 -= v * ring[cslot];
            s1 -= v * ring[ring_cap + cslot];
            s2 -= v * ring[comptime!(2 * ring_cap) + cslot];
            s3 -= v * ring[comptime!(3 * ring_cap) + cslot];
        }
        if comptime!(!is_unit) {
            let inv_d = F::new(1.0_f32) / diag_val;
            s0 *= inv_d;
            s1 *= inv_d;
            s2 *= inv_d;
            s3 *= inv_d;
        }
        let slot = pos & mask;
        ring[slot] = s0;
        ring[ring_cap + slot] = s1;
        ring[comptime!(2 * ring_cap) + slot] = s2;
        ring[comptime!(3 * ring_cap) + slot] = s3;
        x[off_x0 + row] = s0;
        if has1 {
            x[off_x1 + row] = s1;
        }
        if has2 {
            x[off_x2 + row] = s2;
        }
        if has3 {
            x[off_x3 + row] = s3;
        }
    }
}

/// Fused single-CTA-per-column-tile CSR SpSM kernel using a circular shared-memory ring buffer
/// (`sync_cube()` only — zero `sync_storage()` global fences and zero global `x` reads across
/// wavefront levels) with 128-bit `row_meta4` descriptors, SLM `level_offsets` caching,
/// pre-issued diagonal loads, and 2× unrolled edge loads.
/// Storage buffers: 6 (`edge_meta_ring`, `row_meta4`, `level_offsets`, `values`, `b`, `x`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_spsm_fused_ring_kernel<F: Float + CubeElement>(
    edge_meta_ring: &[Vector<u32, Const<2>>],
    row_meta4: &[Vector<u32, Const<4>>],
    level_offsets: &[u32],
    values: &[F],
    b: &[F],
    x: &mut [F],
    alpha: InputScalar,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    nrhs: u32,
    ldb: u32,
    ldx: u32,
    #[comptime] is_unit: bool,
    #[comptime] col_tile: usize,
    #[comptime] ring_cap: usize,
    #[comptime] s_off_cap: usize,
    #[comptime] cache_offsets: bool,
    #[comptime] single_pass: bool,
) {
    let alpha = alpha.get::<F>();
    let c0 = (CUBE_POS_X as usize) * col_tile;
    let nc = nrhs as usize;
    if c0 >= nc {
        terminate!();
    }
    let mut ring = Shared::<[F]>::new_slice(comptime!(ring_cap * col_tile));
    let mut s_off = Shared::<[u32]>::new_slice(s_off_cap);
    let mask = comptime!(ring_cap - 1usize);
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let ldb_u = ldb as usize;
    let ldx_u = ldx as usize;
    let lvl_start = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;
    let n_levels = lvl_end - lvl_start;

    if comptime!(cache_offsets) {
        let mut i = tid;
        while i <= n_levels {
            s_off[i] = level_offsets[lvl_start + i];
            i += stride;
        }
        sync_cube();
    }

    let off_b0 = c0 * ldb_u;
    let off_x0 = c0 * ldx_u;
    let c1 = c0 + 1usize;
    let c2 = c0 + 2usize;
    let c3 = c0 + 3usize;
    let has1 = c1 < nc;
    let has2 = c2 < nc;
    let has3 = c3 < nc;
    let off_b1 = c1 * ldb_u;
    let off_b2 = c2 * ldb_u;
    let off_b3 = c3 * ldb_u;
    let off_x1 = c1 * ldx_u;
    let off_x2 = c2 * ldx_u;
    let off_x3 = c3 * ldx_u;

    let mut l_start = if comptime!(cache_offsets) {
        s_off[0] as usize
    } else {
        level_offsets[lvl_start] as usize
    };
    let mut step = 0usize;
    while step < n_levels {
        let l_end = if comptime!(cache_offsets) {
            s_off[step + 1usize] as usize
        } else {
            level_offsets[lvl_start + step + 1usize] as usize
        };
        let l_count = l_end - l_start;

        if comptime!(single_pass) {
            if tid < l_count {
                solve_spsm_ring_pos(
                    edge_meta_ring,
                    row_meta4,
                    values,
                    b,
                    x,
                    &mut ring,
                    alpha,
                    l_start + tid,
                    off_b0,
                    off_b1,
                    off_b2,
                    off_b3,
                    off_x0,
                    off_x1,
                    off_x2,
                    off_x3,
                    has1,
                    has2,
                    has3,
                    is_unit,
                    col_tile,
                    ring_cap,
                    mask,
                );
            }
        } else {
            let mut i = tid;
            while i < l_count {
                solve_spsm_ring_pos(
                    edge_meta_ring,
                    row_meta4,
                    values,
                    b,
                    x,
                    &mut ring,
                    alpha,
                    l_start + i,
                    off_b0,
                    off_b1,
                    off_b2,
                    off_b3,
                    off_x0,
                    off_x1,
                    off_x2,
                    off_x3,
                    has1,
                    has2,
                    has3,
                    is_unit,
                    col_tile,
                    ring_cap,
                    mask,
                );
                i += stride;
            }
        }
        sync_cube();
        l_start = l_end;
        step += 1usize;
    }
}

/// Fused single-CTA-per-column-tile CSR SpSM kernel backed by global `x` using branch-free
/// level-packed `Vector<u32, Const<2>>` metadata (`sync_cube()` on CUDA/HIP, `sync_storage()`
/// on Vulkan/WGSL).
/// Storage buffers: 7 (`packed_rp`, `edge_meta`, `row_meta`, `level_offsets`, `values`, `b`, `x`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_spsm_fused_packed_kernel<F: Float + CubeElement>(
    packed_rp: &[u32],
    edge_meta: &[Vector<u32, Const<2>>],
    row_meta: &[Vector<u32, Const<2>>],
    level_offsets: &[u32],
    values: &[F],
    b: &[F],
    x: &mut [F],
    alpha: InputScalar,
    lvl_start: u32,
    lvl_end: u32,
    nrhs: u32,
    ldb: u32,
    ldx: u32,
    #[comptime] is_unit: bool,
    #[comptime] need_storage_sync: bool,
    #[comptime] col_tile: usize,
) {
    let alpha = alpha.get::<F>();
    let c0 = (CUBE_POS_X as usize) * col_tile;
    let nc = nrhs as usize;
    if c0 >= nc {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let ldb_u = ldb as usize;
    let ldx_u = ldx as usize;

    let off_b0 = c0 * ldb_u;
    let off_x0 = c0 * ldx_u;
    let c1 = c0 + 1usize;
    let c2 = c0 + 2usize;
    let c3 = c0 + 3usize;
    let has1 = c1 < nc;
    let has2 = c2 < nc;
    let has3 = c3 < nc;
    let off_b1 = c1 * ldb_u;
    let off_b2 = c2 * ldb_u;
    let off_b3 = c3 * ldb_u;
    let off_x1 = c1 * ldx_u;
    let off_x2 = c2 * ldx_u;
    let off_x3 = c3 * ldx_u;

    let mut lvl = lvl_start as usize;
    while lvl < lvl_end as usize {
        let l_start = level_offsets[lvl] as usize;
        let l_end = level_offsets[lvl + 1] as usize;
        let l_count = l_end - l_start;

        let mut i = tid;
        while i < l_count {
            let pos = l_start + i;
            let rm = row_meta[pos];
            let row = rm.extract(0usize) as usize;
            let p_start = packed_rp[pos] as usize;
            let p_end = packed_rp[pos + 1] as usize;

            if comptime!(col_tile == 1) {
                let mut s0 = alpha * b[off_b0 + row];
                let mut p = p_start;
                while p < p_end {
                    let em = edge_meta[p];
                    let col = em.extract(0usize) as usize;
                    let vi = em.extract(1usize) as usize;
                    s0 -= values[vi] * x[off_x0 + col];
                    p += 1;
                }
                if comptime!(!is_unit) {
                    let diag_idx = rm.extract(1usize);
                    if diag_idx != 0xFFFF_FFFFu32 {
                        s0 /= values[diag_idx as usize];
                    }
                }
                x[off_x0 + row] = s0;
            } else if comptime!(col_tile == 2) {
                let mut s0 = alpha * b[off_b0 + row];
                let mut s1 = if has1 {
                    alpha * b[off_b1 + row]
                } else {
                    F::new(0.0_f32)
                };
                let mut p = p_start;
                while p < p_end {
                    let em = edge_meta[p];
                    let col = em.extract(0usize) as usize;
                    let vi = em.extract(1usize) as usize;
                    let v = values[vi];
                    s0 -= v * x[off_x0 + col];
                    if has1 {
                        s1 -= v * x[off_x1 + col];
                    }
                    p += 1;
                }
                if comptime!(!is_unit) {
                    let diag_idx = rm.extract(1usize);
                    if diag_idx != 0xFFFF_FFFFu32 {
                        let inv_d = F::new(1.0_f32) / values[diag_idx as usize];
                        s0 *= inv_d;
                        s1 *= inv_d;
                    }
                }
                x[off_x0 + row] = s0;
                if has1 {
                    x[off_x1 + row] = s1;
                }
            } else {
                let mut s0 = alpha * b[off_b0 + row];
                let mut s1 = if has1 {
                    alpha * b[off_b1 + row]
                } else {
                    F::new(0.0_f32)
                };
                let mut s2 = if has2 {
                    alpha * b[off_b2 + row]
                } else {
                    F::new(0.0_f32)
                };
                let mut s3 = if has3 {
                    alpha * b[off_b3 + row]
                } else {
                    F::new(0.0_f32)
                };
                let mut p = p_start;
                while p < p_end {
                    let em = edge_meta[p];
                    let col = em.extract(0usize) as usize;
                    let vi = em.extract(1usize) as usize;
                    let v = values[vi];
                    s0 -= v * x[off_x0 + col];
                    if has1 {
                        s1 -= v * x[off_x1 + col];
                    }
                    if has2 {
                        s2 -= v * x[off_x2 + col];
                    }
                    if has3 {
                        s3 -= v * x[off_x3 + col];
                    }
                    p += 1;
                }
                if comptime!(!is_unit) {
                    let diag_idx = rm.extract(1usize);
                    if diag_idx != 0xFFFF_FFFFu32 {
                        let inv_d = F::new(1.0_f32) / values[diag_idx as usize];
                        s0 *= inv_d;
                        s1 *= inv_d;
                        s2 *= inv_d;
                        s3 *= inv_d;
                    }
                }
                x[off_x0 + row] = s0;
                if has1 {
                    x[off_x1 + row] = s1;
                }
                if has2 {
                    x[off_x2 + row] = s2;
                }
                if has3 {
                    x[off_x3 + row] = s3;
                }
            }
            i += stride;
        }
        if comptime!(need_storage_sync) {
            sync_storage();
        } else {
            sync_cube();
        }
        lvl += 1;
    }
}

/// Level-scheduled GPU CSR sparse triangular solve with multiple dense right-hand sides
/// (`cusparseSpSM`): solves `L X = α B` ([`Uplo::Lower`]) or `U X = α B` ([`Uplo::Upper`]).
///
/// # Algorithm
///
/// 1. Replays the precomputed DAG wavefront schedule stored in [`CsrTriangularAnalysis`],
///    fusing `α B` scaling directly into the solve kernels so `X` is written only once.
/// 2. Dispatches consecutive narrow levels through a fused single-CTA-per-column-tile kernel
///    using a circular shared-memory ring buffer (`sync_cube()` only, zero global fences and zero
///    global `X` reads when dependencies fit within `8 KB` SMEM) or level-packed global fallback,
///    and dispatches wide levels through a 2D multi-block kernel.
/// 3. Adaptively selects 1-, 2-, or 4-column register tiles per CTA to saturate SMs at moderate
///    `nrhs` while amortizing CSR index/value reads at large `nrhs`. Entries outside the triangle
///    selected by `analysis` are ignored.
///
/// # References
///
/// - M. Naumov, "Parallel Solution of Sparse Triangular Linear Systems in the Preconditioned
///   Iterative Methods on the GPU," NVIDIA Technical Report NVR-2011-001, 2011.
/// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter, "A Synchronization-Free Algorithm for
///   Parallel Sparse Triangular Solves," *Euro-Par 2016*, LNCS 9833, pp. 617–630, 2016.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `analysis`: Precomputed [`CsrTriangularAnalysis`] matching `a`'s sparsity pattern and
///   triangle (`Uplo::Lower` or `Uplo::Upper`).
/// - `a`: Square device-resident 0-based 32-bit CSR matrix of shape `n × n`.
/// - `diag`: Diagonal convention — [`Diag::Unit`] assumes implicit unit diagonal `1`;
///   [`Diag::NonUnit`] divides by the explicit diagonal entry `A[i, i]`.
/// - `alpha`: Scalar multiplier applied to the right-hand-side matrix `B`.
/// - `b`: Column-major dense right-hand-side matrix ([`DenseMatrix`]) of shape `n × nrhs`.
/// - `x`: Column-major dense output solution matrix ([`DenseMatrix`]) of shape `n × nrhs`.
///
/// # Returns
///
/// `Ok(())` after enqueueing the wavefront solve kernels on `client`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not `n × n` or if `b` / `x` dimensions
///   are incompatible with `n` or have differing column counts.
/// - [`LibreSparseError::InvalidCsr`] if `analysis` was built for a different `pattern_id` than
///   `a.pattern_id()`.
pub fn csr_spsm<F: Float + CubeElement>(
    client: &Client,
    analysis: &CsrTriangularAnalysis,
    a: &CsrMatrix<F>,
    diag: Diag,
    alpha: F,
    b: &DenseMatrix<F>,
    x: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_spsm")?;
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

    let is_lower = matches!(analysis.uplo, Uplo::Lower);
    let is_unit = matches!(diag, Diag::Unit);
    let is_sorted = analysis.sorted;
    let is_cuda_hip = crate::context::is_cuda_or_hip(client);
    let need_storage_sync = !is_cuda_hip;
    let sm_count = client
        .properties()
        .hardware
        .num_streaming_multiprocessors
        .unwrap_or(0) as usize;
    let fused_col_tile: usize = if is_cuda_hip && sm_count > 0 {
        if nrhs <= sm_count {
            1
        } else if nrhs <= 2 * sm_count {
            2
        } else {
            SPSM_COL_TILE
        }
    } else if nrhs <= 32 {
        2
    } else {
        SPSM_COL_TILE
    };
    let fused_col_tiles = nrhs.div_ceil(fused_col_tile);
    let wide_col_tiles = nrhs.div_ceil(SPSM_COL_TILE);
    let offsets_len = analysis.num_levels + 1;
    let edge_meta_vec2_len = analysis.nnz_strict.max(1);
    let row_meta_vec2_len = n.max(1);
    let max_ring_cap = (8192usize / (core::mem::size_of::<F>() * fused_col_tile)).min(2048);
    let ring_cap_opt = analysis.select_ring_cap(max_ring_cap);

    for &group in &analysis.groups {
        match group {
            WavefrontGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => {
                if lvl_start == 0
                    && let (Some(ring_cap), Some(ring_h)) = (ring_cap_opt, &analysis.edge_meta_ring)
                {
                    let cache_offsets = (lvl_end - lvl_start) <= 512;
                    let s_off_cap = if cache_offsets { 513usize } else { 1usize };
                    let single_pass = analysis.max_level_width <= threads as usize;
                    unsafe {
                        csr_spsm_fused_ring_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(fused_col_tiles as u32, 1, 1),
                            CubeDim::new_1d(threads),
                            BufferArg::from_raw_parts(ring_h.clone(), edge_meta_vec2_len),
                            BufferArg::from_raw_parts(
                                analysis.row_meta4.clone(),
                                row_meta_vec2_len,
                            ),
                            BufferArg::from_raw_parts(
                                analysis.level_offsets_dev.clone(),
                                offsets_len,
                            ),
                            a.values_arg(),
                            b.as_array_arg(),
                            x.as_array_arg(),
                            InputScalar::new(alpha, F::elem_type_native()),
                            lvl_start as u32,
                            lvl_end as u32,
                            nrhs as u32,
                            b.ld() as u32,
                            x.ld() as u32,
                            is_unit,
                            fused_col_tile,
                            ring_cap,
                            s_off_cap,
                            cache_offsets,
                            single_pass,
                        );
                    }
                } else {
                    unsafe {
                        csr_spsm_fused_packed_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(fused_col_tiles as u32, 1, 1),
                            CubeDim::new_1d(threads),
                            BufferArg::from_raw_parts(analysis.packed_rp.clone(), n + 1),
                            BufferArg::from_raw_parts(
                                analysis.edge_meta.clone(),
                                edge_meta_vec2_len,
                            ),
                            BufferArg::from_raw_parts(analysis.row_meta.clone(), row_meta_vec2_len),
                            BufferArg::from_raw_parts(
                                analysis.level_offsets_dev.clone(),
                                offsets_len,
                            ),
                            a.values_arg(),
                            b.as_array_arg(),
                            x.as_array_arg(),
                            InputScalar::new(alpha, F::elem_type_native()),
                            lvl_start as u32,
                            lvl_end as u32,
                            nrhs as u32,
                            b.ld() as u32,
                            x.ld() as u32,
                            is_unit,
                            need_storage_sync,
                            fused_col_tile,
                        );
                    }
                }
            }
            WavefrontGroup::Wide { start, count } => {
                let row_blocks = count.div_ceil(WORKGROUP_SIZE as usize).max(1);
                unsafe {
                    csr_spsm_wide_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(row_blocks as u32, wide_col_tiles as u32, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.values_arg(),
                        BufferArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)),
                        b.as_array_arg(),
                        x.as_array_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        start as u32,
                        count as u32,
                        nrhs as u32,
                        b.ld() as u32,
                        x.ld() as u32,
                        is_lower,
                        is_unit,
                        is_sorted,
                        SPSM_COL_TILE,
                    );
                }
            }
        }
    }

    Ok(())
}

/// Convenience one-shot multi-RHS GPU CSR sparse triangular solve supporting both
/// [`Transpose::NoTrans`] and [`Transpose::Trans`]: solves `op(A) X = α B`.
///
/// For repeated solves with the same sparsity pattern, precompute [`CsrTriangularAnalysis`] once
/// and call [`csr_spsm`] directly to avoid per-call DAG analysis and transpose overhead.
///
/// # Algorithm
///
/// - For [`Transpose::NoTrans`], builds a [`CsrTriangularAnalysis`] on `a` for `uplo` and calls
///   [`csr_spsm`].
/// - For [`Transpose::Trans`], explicitly transposes `a` on GPU via [`csr_transpose`], flips
///   `uplo` (`Lower ↔ Upper`), builds the wavefront schedule on `Aᵀ`, and calls [`csr_spsm`].
///
/// # References
///
/// - M. Naumov, NVIDIA Technical Report NVR-2011-001, 2011.
/// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter, *Euro-Par 2016*, pp. 617–630, 2016.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Square device-resident 0-based 32-bit CSR matrix of shape `n × n`.
/// - `uplo`: Triangle of `a` to use ([`Uplo::Lower`] or [`Uplo::Upper`]) prior to transposition.
/// - `diag`: Diagonal convention ([`Diag::Unit`] or [`Diag::NonUnit`]).
/// - `trans`: Operation selector ([`Transpose::NoTrans`] or [`Transpose::Trans`]).
/// - `alpha`: Scalar multiplier applied to `B`.
/// - `b`: Column-major dense right-hand-side matrix ([`DenseMatrix`]) of shape `n × nrhs`.
/// - `x`: Column-major dense output matrix ([`DenseMatrix`]) of shape `n × nrhs`.
///
/// # Returns
///
/// `Ok(())` after solving `op(A) X = α B` on device.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b`/`x` shapes are
///   incompatible.
/// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::DeviceError`] if analysis or GPU
///   transposition fails.
#[allow(clippy::too_many_arguments)]
pub fn csr_spsm_op<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
    uplo: Uplo,
    diag: Diag,
    trans: Transpose,
    alpha: F,
    b: &DenseMatrix<F>,
    x: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_spsm_op")?;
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
    row_ptr_u32: &[u32],
    col_ind_u32: &[u32],
    values: &[F],
    level_rows: &[i32],
    x: &mut [F],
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
    let mut s1 = if has1 {
        x[c1 * ld + row]
    } else {
        F::new(0.0_f32)
    };
    let mut s2 = if has2 {
        x[c2 * ld + row]
    } else {
        F::new(0.0_f32)
    };
    let mut s3 = if has3 {
        x[c3 * ld + row]
    } else {
        F::new(0.0_f32)
    };
    let mut diag = F::new(1.0_f32);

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
        let inv_d = F::new(1.0_f32) / diag;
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
    row_ptr_u32: &[u32],
    col_ind_u32: &[u32],
    values: &[F],
    level_rows: &[i32],
    level_offsets: &[u32],
    x: &mut [F],
    lvl_start: u32,
    lvl_end: u32,
    nrhs: u32,
    ldx: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] need_storage_sync: bool,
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
            let mut s1 = if has1 {
                x[c1 * ld + row]
            } else {
                F::new(0.0_f32)
            };
            let mut s2 = if has2 {
                x[c2 * ld + row]
            } else {
                F::new(0.0_f32)
            };
            let mut s3 = if has3 {
                x[c3 * ld + row]
            } else {
                F::new(0.0_f32)
            };
            let mut diag = F::new(1.0_f32);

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
                let inv_d = F::new(1.0_f32) / diag;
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
        if comptime!(need_storage_sync) {
            sync_storage();
        } else {
            sync_cube();
        }
        lvl += 1;
    }
}

/// Level-scheduled 64-bit index GPU CSR multi-RHS sparse triangular solve (`cusparseSpSM` 64I):
/// solves `L X = α B` ([`Uplo::Lower`]) or `U X = α B` ([`Uplo::Upper`]) for a [`CsrMatrix64`].
///
/// # Algorithm
///
/// 1. Scales `X ← α B` on the GPU.
/// 2. Replays the precomputed DAG wavefront schedule in [`CsrTriangularAnalysis64`], executing
///    consecutive narrow levels via a fused single-CTA-per-column-tile kernel synchronized with
///    `sync_cube()` (CUDA/HIP) or `sync_storage()` (Vulkan/WGSL) and wide levels via a 2D multi-block kernel.
/// 3. Processes 4 dense right-hand-side columns per thread in registers while reading raw `i64`
///    `row_ptr`/`col_ind` buffers via split `u32` pairs for portable WebGPU/WGSL, Vulkan, and
///    CUDA execution. Entries outside the selected triangle are ignored.
///
/// # References
///
/// - M. Naumov, "Parallel Solution of Sparse Triangular Linear Systems in the Preconditioned
///   Iterative Methods on the GPU," NVIDIA Technical Report NVR-2011-001, 2011.
/// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter, "A Synchronization-Free Algorithm for
///   Parallel Sparse Triangular Solves," *Euro-Par 2016*, LNCS 9833, pp. 617–630, 2016.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `analysis`: Precomputed [`CsrTriangularAnalysis64`] for `a`'s sparsity pattern and triangle.
/// - `a`: Square device-resident 0-based 64-bit CSR matrix of shape `n × n`.
/// - `diag`: Diagonal convention — [`Diag::Unit`] assumes implicit unit diagonal `1`;
///   [`Diag::NonUnit`] divides by `A[i, i]`.
/// - `alpha`: Scalar multiplier applied to `B`.
/// - `b`: Column-major dense right-hand-side matrix ([`DenseMatrix`]) of shape `n × nrhs`.
/// - `x`: Column-major dense output solution matrix ([`DenseMatrix`]) of shape `n × nrhs`.
///
/// # Returns
///
/// `Ok(())` after enqueueing the 64-bit SpSM wavefront kernels on `client`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not `n × n` or if `b` / `x` dimensions
///   are incompatible with `n` or each other.
/// - [`LibreSparseError::InvalidCsr`] if `analysis` was built for a different `pattern_id` than
///   `a.pattern_id()`.
pub fn csr_spsm_i64<F: Float + CubeElement>(
    client: &Client,
    analysis: &CsrTriangularAnalysis64,
    a: &CsrMatrix64<F>,
    diag: Diag,
    alpha: F,
    b: &DenseMatrix<F>,
    x: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_spsm_i64")?;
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
        copy_scale_dense_kernel::launch_unchecked::<F>(
            client,
            copy_count,
            copy_dim,
            b.as_array_arg(),
            x.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            n as u32,
            nrhs as u32,
            b.ld() as u32,
            x.ld() as u32,
        );
    }

    let is_lower = matches!(analysis.uplo, Uplo::Lower);
    let is_unit = matches!(diag, Diag::Unit);
    let need_storage_sync = !crate::context::is_cuda_or_hip(client);
    let col_tiles = nrhs.div_ceil(SPSM_COL_TILE);

    for &group in &analysis.groups {
        match group {
            WavefrontGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => unsafe {
                csr_spsm_i64_fused_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(col_tiles as u32, 1, 1),
                    CubeDim::new_1d(threads),
                    a.row_ptr_u32_arg(),
                    a.col_ind_u32_arg(),
                    a.values_arg(),
                    BufferArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)),
                    BufferArg::from_raw_parts(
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
                    need_storage_sync,
                );
            },
            WavefrontGroup::Wide { start, count } => {
                let row_blocks = count.div_ceil(WORKGROUP_SIZE as usize).max(1);
                unsafe {
                    csr_spsm_i64_wide_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(row_blocks as u32, col_tiles as u32, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        a.row_ptr_u32_arg(),
                        a.col_ind_u32_arg(),
                        a.values_arg(),
                        BufferArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)),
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
    b_re: &[F],
    b_im: &[F],
    x_re: &mut [F],
    x_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    nrows: u32,
    ncols: u32,
    ldb: u32,
    ldx: u32,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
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
    row_ptr: &[i32],
    col_ind: &[i32],
    val_re: &[F],
    val_im: &[F],
    level_rows: &[i32],
    x_re: &mut [F],
    x_im: &mut [F],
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
        F::new(0.0_f32)
    };
    let mut i1 = if has1 {
        x_im[c1 * ld + row]
    } else {
        F::new(0.0_f32)
    };
    let mut dr = F::new(1.0_f32);
    let mut di = F::new(0.0_f32);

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
        let inv_d = F::new(1.0_f32) / denom;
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

/// Level-scheduled complex GPU CSR multi-RHS sparse triangular solve (`cusparseSpSM` complex):
/// solves `L X = α B` ([`Uplo::Lower`]) or `U X = α B` ([`Uplo::Upper`]) in split `(re, im)`
/// arithmetic.
///
/// # Algorithm
///
/// 1. Scales `X ← α B` in complex arithmetic (`(α_re + i α_im)(B_re + i B_im)`).
/// 2. Reads `level_offsets` once on the host so each wavefront dispatch uses at most 7 storage
///    buffers (`row_ptr`, `col_ind`, `val_re`, `val_im`, `level_rows`, `x_re`, `x_im`), staying
///    within WebGPU/WGSL binding limits.
/// 3. Dispatches each wavefront level with 2-column register tiling across right-hand sides,
///    performing complex off-diagonal subtractions and complex diagonal division
///    `(r + i q) / (d_re + i d_im)` when [`Diag::NonUnit`].
///
/// # References
///
/// - M. Naumov, NVIDIA Technical Report NVR-2011-001, 2011.
/// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter, *Euro-Par 2016*, pp. 617–630, 2016.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `analysis`: Precomputed [`CsrTriangularAnalysis`] built for `a`'s sparsity pattern and
///   triangle (`Uplo::Lower` or `Uplo::Upper`).
/// - `a`: Square device-resident 0-based 32-bit complex CSR matrix ([`ComplexCsrMatrix`]) of shape
///   `n × n`.
/// - `diag`: Diagonal convention ([`Diag::Unit`] or [`Diag::NonUnit`]).
/// - `alpha`: Complex scalar multiplier applied to `B`.
/// - `b`: Column-major complex dense right-hand-side matrix ([`ComplexDenseMatrix`]) of shape
///   `n × nrhs`.
/// - `x`: Column-major complex dense output solution matrix ([`ComplexDenseMatrix`]) of shape
///   `n × nrhs`.
///
/// # Returns
///
/// `Ok(())` after enqueueing all complex wavefront solve kernels on `client`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not `n × n` or if `b` / `x` dimensions
///   are incompatible with `n` or each other.
/// - [`LibreSparseError::DeviceError`] if reading `analysis.level_offsets_dev` fails.
pub fn zcsr_spsm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    analysis: &CsrTriangularAnalysis,
    a: &ComplexCsrMatrix<F>,
    diag: Diag,
    alpha: Complex<F>,
    b: &ComplexDenseMatrix<F>,
    x: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsr_spsm")?;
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
        zcopy_scale_dense_kernel::launch_unchecked::<F>(
            client,
            copy_count,
            copy_dim,
            b.re().as_array_arg(),
            b.im().as_array_arg(),
            x.re_mut().as_array_arg(),
            x.im_mut().as_array_arg(),
            InputScalar::new(alpha.re, F::elem_type_native()),
            InputScalar::new(alpha.im, F::elem_type_native()),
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
            zcsr_spsm_wide_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(row_blocks as u32, col_tiles as u32, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.val_re_arg(),
                a.val_im_arg(),
                BufferArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)),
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
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    level_rows: &[i32],
    x: &mut [F],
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

    let mut diag_blk = 0xFFFF_FFFFu32;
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
                let mut acc = F::new(0.0_f32);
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

/// Level-scheduled GPU Block-Sparse Row (BSR) multi-RHS sparse triangular solve:
/// solves `L X = α B` ([`Uplo::Lower`]) or `U X = α B` ([`Uplo::Upper`]) where `L` or `U` is
/// stored as a square [`BsrMatrix`] with `mb × mb` dense `block_size × block_size` row-major
/// blocks.
///
/// # Algorithm
///
/// 1. Initializes `X ← α B` on the GPU.
/// 2. Iterates through the block-level DAG wavefront schedule in [`BsrTriangularAnalysis`],
///    dispatching one thread per `(block_row, rhs_col)` pair across each wavefront level.
/// 3. For each block row `br`, subtracts all off-diagonal block contributions
///    `A[br, bc] · X[bc, col]` (`bc < br` for lower, `bc > br` for upper) and then solves the
///    dense `block_size × block_size` triangular diagonal block `A[br, br]` in place via
///    forward or backward substitution (dividing by diagonal entries when [`Diag::NonUnit`]).
///
/// # References
///
/// - M. Naumov, "Parallel Solution of Sparse Triangular Linear Systems in the Preconditioned
///   Iterative Methods on the GPU," NVIDIA Technical Report NVR-2011-001, 2011.
/// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter, "A Synchronization-Free Algorithm for
///   Parallel Sparse Triangular Solves," *Euro-Par 2016*, LNCS 9833, pp. 617–630, 2016.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `analysis`: Precomputed [`BsrTriangularAnalysis`] matching `a`'s block-row count, block size,
///   and triangle (`Uplo::Lower` or `Uplo::Upper`).
/// - `a`: Square device-resident 0-based [`BsrMatrix`] of block dimension `mb × mb` and block
///   size `bs` (logical dimension `n = mb · bs`).
/// - `diag`: Diagonal convention within each diagonal block — [`Diag::Unit`] assumes implicit unit
///   diagonal `1`; [`Diag::NonUnit`] divides by each diagonal element of `A[br, br]`.
/// - `alpha`: Scalar multiplier applied to `B`.
/// - `b`: Column-major dense right-hand-side matrix ([`DenseMatrix`]) of shape `n × nrhs`.
/// - `x`: Column-major dense output solution matrix ([`DenseMatrix`]) of shape `n × nrhs`.
///
/// # Returns
///
/// `Ok(())` after enqueueing all block-wavefront solve kernels on `client`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a`'s block dimensions or block size do not match
///   `analysis`, or if `b` / `x` dimensions are incompatible with `n = mb · bs` or each other.
/// - [`LibreSparseError::DeviceError`] if reading `analysis.level_offsets_dev` fails.
pub fn bsr_spsm<F: Float + CubeElement>(
    client: &Client,
    analysis: &BsrTriangularAnalysis,
    a: &BsrMatrix<F>,
    diag: Diag,
    alpha: F,
    b: &DenseMatrix<F>,
    x: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "bsr_spsm")?;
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
        copy_scale_dense_kernel::launch_unchecked::<F>(
            client,
            copy_count,
            copy_dim,
            b.as_array_arg(),
            x.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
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
                        bsr_spsm_wide_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(row_blocks as u32, nrhs as u32, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            a.row_ptr_arg(),
                            a.col_ind_arg(),
                            a.values_arg(),
                            BufferArg::from_raw_parts(analysis.level_rows.clone(), mb.max(1)),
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
                bsr_spsm_wide_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(row_blocks as u32, nrhs as u32, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    BufferArg::from_raw_parts(analysis.level_rows.clone(), mb.max(1)),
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
fn csr_expand_row_ind_kernel(row_ptr: &[i32], row_ind: &mut [i32], nrows: u32, nnz: u32) {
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
    a: &[F],
    b: &[F],
    row_ind: &[i32],
    col_ind: &[i32],
    c_vals: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    k_dim: u32,
    lda: u32,
    ldb: u32,
    nnz: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let nz = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if nz >= nnz as usize {
        terminate!();
    }
    let r = row_ind[nz] as usize;
    let col = col_ind[nz] as usize;
    let k_len = k_dim as usize;
    let la = lda as usize;
    let lb = ldb as usize;

    let mut acc = F::new(0.0_f32);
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
/// subgroup `plane_shuffle_xor` reduction (with workgroup-uniform SMEM fallback for WGSL).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn csr_sddmm_group_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    row_ind: &[i32],
    col_ind: &[i32],
    c_vals: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    k_dim: u32,
    lda: u32,
    ldb: u32,
    nnz: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] use_plane: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tid = UNIT_POS_X as usize;
    let group_in_cta = tid / SDDMM_WARP_GROUP;
    let lane = tid % SDDMM_WARP_GROUP;
    let groups_per_cta = (CUBE_DIM_X as usize) / SDDMM_WARP_GROUP;
    let cta_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let nz = cta_id * groups_per_cta + group_in_cta;

    let mut acc = F::new(0.0_f32);

    if nz < nnz as usize {
        let r = row_ind[nz] as usize;
        let col = col_ind[nz] as usize;
        let k_len = k_dim as usize;
        let la = lda as usize;
        let lb = ldb as usize;

        let mut p = lane;
        while p < k_len {
            let av = if comptime!(trans_a) {
                a[r * la + p]
            } else {
                a[p * la + r]
            };
            let bv = if comptime!(trans_b) {
                b[p * lb + col]
            } else {
                b[col * lb + p]
            };
            acc = fma(av, bv, acc);
            p += SDDMM_WARP_GROUP;
        }
    }

    if comptime!(use_plane) {
        acc += plane_shuffle_xor(acc, 8u32);
        acc += plane_shuffle_xor(acc, 4u32);
        acc += plane_shuffle_xor(acc, 2u32);
        acc += plane_shuffle_xor(acc, 1u32);
        if lane == 0 && nz < nnz as usize {
            if comptime!(beta_is_zero) {
                c_vals[nz] = alpha * acc;
            } else {
                c_vals[nz] = fma(alpha, acc, beta * c_vals[nz]);
            }
        }
    } else {
        let mut s_partial = Shared::<[F]>::new_slice(256usize);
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
            if comptime!(beta_is_zero) {
                c_vals[nz] = alpha * sum;
            } else {
                c_vals[nz] = fma(alpha, sum, beta * c_vals[nz]);
            }
        }
    }
}

/// Coalesced Row-Tile SMEM SDDMM kernel for `trans_b == true` (`op(B) = Bᵀ`, where `B` is
/// `n × k` column-major so `B[col, p]` has stride `ldb = n` along `p`).
///
/// Assigns 1 thread per nonzero (all 256 threads active simultaneously on up to 256 nonzeros per
/// 16-row CTA):
/// - Loads `A[r0..r0+15, k_base..k_base+k_tile]` once via 100%-coalesced transactions into padded
///   SMEM (`2.1–4.2 KB` f32 / `4.2–8.3 KB` f64, WGSL-safe).
/// - Broadcasts `s_a[lr, p]` across threads sharing the same row `lr` with zero bank conflicts.
/// - Zero inter-thread reductions, zero `s_red` SMEM, only 2 `sync_cube()` barriers total for
///   `k <= 64`, and 4×-unrolled FMA accumulation (register-resident across K-slabs when
///   `num_nz <= 256`).
/// - Storage buffers: 5 (`a`, `b`, `row_ptr`, `col_ind`, `c_vals`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn csr_sddmm_row_tiled_tb_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    row_ptr: &[i32],
    col_ind: &[i32],
    c_vals: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_rows: u32,
    k_dim: u32,
    lda: u32,
    ldb: u32,
    #[comptime] trans_a: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] k_tile: usize,
    #[comptime] k_stride: usize,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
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

    let mut s_rp = Shared::<[u32]>::new_slice(SDDMM_ROW_TILE + 1);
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
    let k_len = k_dim as usize;
    let la = lda as usize;
    let lb = ldb as usize;

    let mut s_a = Shared::<[F]>::new_slice(SDDMM_ROW_TILE * k_stride);

    if num_nz <= 256usize {
        // Fast path: each thread owns at most one nonzero; keep `lr`, `col`, and `acc` in
        // registers across all K-slabs so `c_vals[nz]` is written exactly once.
        let nz = nz_start + tid;
        let has_nz = nz < nz_end;
        let mut a_row_off = 0usize;
        let mut col = 0usize;
        if has_nz {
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
            a_row_off = lo * k_stride;
            col = col_ind[nz] as usize;
        }

        let mut acc0 = F::new(0.0_f32);
        let mut acc1 = F::new(0.0_f32);
        let mut k_base = 0usize;
        while k_base < k_len {
            let mut k_chunk = k_len - k_base;
            if k_chunk > k_tile {
                k_chunk = k_tile;
            }

            if comptime!(!trans_a) {
                let tx = tid % SDDMM_ROW_TILE;
                let ty = tid / SDDMM_ROW_TILE;
                let mut p = ty;
                while p < k_chunk {
                    s_a[tx * k_stride + p] = if tx < rows_in_tile {
                        a[(k_base + p) * la + (r0 + tx)]
                    } else {
                        F::new(0.0_f32)
                    };
                    p += 16usize;
                }
            } else {
                let tx = tid % 32usize;
                let ty = tid / 32usize;
                let mut lr = ty;
                while lr < rows_in_tile {
                    let mut p = tx;
                    while p < k_chunk {
                        s_a[lr * k_stride + p] = a[(r0 + lr) * la + (k_base + p)];
                        p += 32usize;
                    }
                    lr += 8usize;
                }
            }
            sync_cube();

            if has_nz {
                let mut p = 0usize;
                let mut b_off = k_base * lb + col;
                let lb2 = lb * 2usize;
                let lb3 = lb * 3usize;
                let lb4 = lb * 4usize;
                while p + 3usize < k_chunk {
                    let a0 = s_a[a_row_off + p];
                    let a1 = s_a[a_row_off + p + 1usize];
                    let a2 = s_a[a_row_off + p + 2usize];
                    let a3 = s_a[a_row_off + p + 3usize];
                    let b0 = b[b_off];
                    let b1 = b[b_off + lb];
                    let b2 = b[b_off + lb2];
                    let b3 = b[b_off + lb3];
                    acc0 = fma(a0, b0, acc0);
                    acc1 = fma(a1, b1, acc1);
                    acc0 = fma(a2, b2, acc0);
                    acc1 = fma(a3, b3, acc1);
                    p += 4usize;
                    b_off += lb4;
                }
                while p < k_chunk {
                    acc0 = fma(s_a[a_row_off + p], b[b_off], acc0);
                    p += 1usize;
                    b_off += lb;
                }
            }

            let next_k = k_base + k_tile;
            if next_k < k_len {
                sync_cube();
            }
            k_base = next_k;
        }

        if has_nz {
            let sum = acc0 + acc1;
            if comptime!(beta_is_zero) {
                c_vals[nz] = alpha * sum;
            } else {
                c_vals[nz] = fma(alpha, sum, beta * c_vals[nz]);
            }
        }
    } else {
        // General path (`num_nz > 256`): stream nonzeros in strides of 256 per K-slab.
        let mut k_base = 0usize;
        while k_base < k_len {
            let mut k_chunk = k_len - k_base;
            if k_chunk > k_tile {
                k_chunk = k_tile;
            }

            if comptime!(!trans_a) {
                let tx = tid % SDDMM_ROW_TILE;
                let ty = tid / SDDMM_ROW_TILE;
                let mut p = ty;
                while p < k_chunk {
                    s_a[tx * k_stride + p] = if tx < rows_in_tile {
                        a[(k_base + p) * la + (r0 + tx)]
                    } else {
                        F::new(0.0_f32)
                    };
                    p += 16usize;
                }
            } else {
                let tx = tid % 32usize;
                let ty = tid / 32usize;
                let mut lr = ty;
                while lr < rows_in_tile {
                    let mut p = tx;
                    while p < k_chunk {
                        s_a[lr * k_stride + p] = a[(r0 + lr) * la + (k_base + p)];
                        p += 32usize;
                    }
                    lr += 8usize;
                }
            }
            sync_cube();

            let mut nz = nz_start + tid;
            while nz < nz_end {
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
                let a_row_off = lo * k_stride;
                let col = col_ind[nz] as usize;

                let mut acc0 = F::new(0.0_f32);
                let mut acc1 = F::new(0.0_f32);
                let mut p = 0usize;
                let mut b_off = k_base * lb + col;
                let lb2 = lb * 2usize;
                let lb3 = lb * 3usize;
                let lb4 = lb * 4usize;
                while p + 3usize < k_chunk {
                    let a0 = s_a[a_row_off + p];
                    let a1 = s_a[a_row_off + p + 1usize];
                    let a2 = s_a[a_row_off + p + 2usize];
                    let a3 = s_a[a_row_off + p + 3usize];
                    let b0 = b[b_off];
                    let b1 = b[b_off + lb];
                    let b2 = b[b_off + lb2];
                    let b3 = b[b_off + lb3];
                    acc0 = fma(a0, b0, acc0);
                    acc1 = fma(a1, b1, acc1);
                    acc0 = fma(a2, b2, acc0);
                    acc1 = fma(a3, b3, acc1);
                    p += 4usize;
                    b_off += lb4;
                }
                while p < k_chunk {
                    acc0 = fma(s_a[a_row_off + p], b[b_off], acc0);
                    p += 1usize;
                    b_off += lb;
                }
                let sum = acc0 + acc1;
                if k_base == 0 {
                    if comptime!(beta_is_zero) {
                        c_vals[nz] = alpha * sum;
                    } else {
                        c_vals[nz] = fma(alpha, sum, beta * c_vals[nz]);
                    }
                } else {
                    c_vals[nz] = fma(alpha, sum, c_vals[nz]);
                }
                nz += 256usize;
            }

            let next_k = k_base + k_tile;
            if next_k < k_len {
                sync_cube();
            }
            k_base = next_k;
        }
    }
}

/// Coalesced `16 × 16` padded-SMEM column-major dense matrix transpose (`src: rows × cols`,
/// leading dimension `lds` → `dst: cols × rows`, leading dimension `ldd = cols`).
///
/// Both global reads and global writes are 100% stride-1 coalesced across `tx = tid % 16`, with
/// `s_tile[16 * 17]` eliminating shared-memory bank conflicts (`≤ 2.2 KB`, WGSL-safe).
/// Storage buffers: 2 (`src`, `dst`).
#[cube(launch_unchecked)]
fn dense_transpose_col_major_kernel<F: Float + CubeElement>(
    src: &[F],
    dst: &mut [F],
    rows: u32,
    cols: u32,
    lds: u32,
    ldd: u32,
    tile_rows: u32,
    tile_cols: u32,
) {
    let tile_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tr_cnt = tile_rows as usize;
    let tc_cnt = tile_cols as usize;
    let tr = tile_id % tr_cnt;
    let tc = tile_id / tr_cnt;
    if tc >= tc_cnt {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;

    let mut s_tile = Shared::<[F]>::new_slice(16usize * 17usize);

    let r_in = tr * 16usize + tx;
    let c_in = tc * 16usize + ty;
    if r_in < rows as usize && c_in < cols as usize {
        s_tile[tx * 17usize + ty] = src[c_in * (lds as usize) + r_in];
    }
    sync_cube();

    let c_out = tc * 16usize + tx;
    let r_out = tr * 16usize + ty;
    if r_out < rows as usize && c_out < cols as usize {
        dst[r_out * (ldd as usize) + c_out] = s_tile[ty * 17usize + tx];
    }
}

/// Coalesced Row-Tile SMEM SDDMM kernel (`R_TILE = 16`, `K_TILE ∈ {32, 64}`) for `trans_b == false`
/// (`B` is `k × n` column-major so 16 cooperative lanes read 16 contiguous elements of `B`).
///
/// Each CTA of 256 threads loads `A[r0..r0+15, k_base..k_base+k_tile]` ONCE via 100%-coalesced
/// transactions into shared memory, then processes all nonzeros across the 16 CSR rows in 16-lane
/// cooperative sub-groups using barrier-free `plane_shuffle_xor` reductions (with portable SMEM
/// fallback on WebGPU/WGSL).
/// Storage buffers: 5 (`a`, `b`, `row_ptr`, `col_ind`, `c_vals`).
#[allow(clippy::manual_div_ceil, clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn csr_sddmm_row_tiled_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    row_ptr: &[i32],
    col_ind: &[i32],
    c_vals: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_rows: u32,
    k_dim: u32,
    lda: u32,
    ldb: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] use_plane: bool,
    #[comptime] k_tile: usize,
    #[comptime] k_stride: usize,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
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

    let mut s_rp = Shared::<[u32]>::new_slice(SDDMM_ROW_TILE + 1);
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

    let mut s_a = Shared::<[F]>::new_slice(SDDMM_ROW_TILE * k_stride);
    let red_len = if comptime!(use_plane) {
        1usize
    } else {
        256usize
    };
    let mut s_red = Shared::<[F]>::new_slice(red_len);

    let group = tid / SDDMM_WARP_GROUP;
    let lane = tid % SDDMM_WARP_GROUP;

    let mut k_base = 0usize;
    while k_base < k_len {
        let mut k_chunk = k_len - k_base;
        if k_chunk > k_tile {
            k_chunk = k_tile;
        }

        // 1. Coalesced load of A tile into padded shared memory s_a[lr * k_stride + p].
        if comptime!(!trans_a) {
            // A is m x k column-major: consecutive `lr = tx` reads are contiguous in memory.
            let tx = tid % SDDMM_ROW_TILE;
            let ty = tid / SDDMM_ROW_TILE; // 0..15
            let mut p = ty;
            while p < k_chunk {
                s_a[tx * k_stride + p] = if tx < rows_in_tile {
                    a[(k_base + p) * la + (r0 + tx)]
                } else {
                    F::new(0.0_f32)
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
                    s_a[lr * k_stride + p] = a[(r0 + lr) * la + (k_base + p)];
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
            let mut acc = F::new(0.0_f32);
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
                let a_row_off = lr * k_stride;

                if comptime!(!trans_b) && k_chunk == k_tile {
                    let b_base = col * lb + k_base + lane;
                    if comptime!(k_tile == 32) {
                        let b0 = b[b_base];
                        let b1 = b[b_base + 16usize];
                        let a0 = s_a[a_row_off + lane];
                        let a1 = s_a[a_row_off + lane + 16usize];
                        acc = fma(a1, b1, a0 * b0);
                    } else if comptime!(k_tile == 64) {
                        let b0 = b[b_base];
                        let b1 = b[b_base + 16usize];
                        let b2 = b[b_base + 32usize];
                        let b3 = b[b_base + 48usize];
                        let a0 = s_a[a_row_off + lane];
                        let a1 = s_a[a_row_off + lane + 16usize];
                        let a2 = s_a[a_row_off + lane + 32usize];
                        let a3 = s_a[a_row_off + lane + 48usize];
                        let acc0 = fma(a2, b2, a0 * b0);
                        let acc1 = fma(a3, b3, a1 * b1);
                        acc = acc0 + acc1;
                    } else {
                        let mut p = lane;
                        while p < k_chunk {
                            acc = fma(s_a[a_row_off + p], b[col * lb + (k_base + p)], acc);
                            p += SDDMM_WARP_GROUP;
                        }
                    }
                } else {
                    let mut p = lane;
                    while p < k_chunk {
                        let av = s_a[a_row_off + p];
                        let bv = if comptime!(trans_b) {
                            b[(k_base + p) * lb + col]
                        } else {
                            b[col * lb + (k_base + p)]
                        };
                        acc = fma(av, bv, acc);
                        p += SDDMM_WARP_GROUP;
                    }
                }
            }

            if comptime!(use_plane) {
                acc += plane_shuffle_xor(acc, 8u32);
                acc += plane_shuffle_xor(acc, 4u32);
                acc += plane_shuffle_xor(acc, 2u32);
                acc += plane_shuffle_xor(acc, 1u32);
                if lane == 0 && nz < nz_end {
                    if k_base == 0 {
                        if comptime!(beta_is_zero) {
                            c_vals[nz] = alpha * acc;
                        } else {
                            c_vals[nz] = fma(alpha, acc, beta * c_vals[nz]);
                        }
                    } else {
                        c_vals[nz] = fma(alpha, acc, c_vals[nz]);
                    }
                }
            } else {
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
                        if comptime!(beta_is_zero) {
                            c_vals[nz] = alpha * sum;
                        } else {
                            c_vals[nz] = fma(alpha, sum, beta * c_vals[nz]);
                        }
                    } else {
                        c_vals[nz] = fma(alpha, sum, c_vals[nz]);
                    }
                }
                sync_cube();
            }
            iter += 1;
        }

        let next_k = k_base + k_tile;
        if comptime!(use_plane) && next_k < k_len {
            sync_cube();
        }
        k_base = next_k;
    }
}

/// 128-bit vectorized (`Vector<F, Const<2>>`) 4-lane row-tiled SMEM SDDMM kernel for `f64`
/// (`R_TILE = 16`, `K_TILE ∈ {32, 64}`, `128` threads = `32` cooperative 4-lane groups per CTA).
///
/// Compared to the 16-lane scalar kernel, 4-lane `vec2<f64>` groups issue 128-bit coalesced
/// loads (`4 × 16 B = 64 B` = 1 exact RDNA3 L1 cache line / 2 NVIDIA 32B sectors), cut global
/// and LDS load instructions by `2×`, cut binary searches by `2.5×`, and halve subgroup
/// butterfly steps (`2` vs `4`), slashing FP64 wave instructions per nonzero by `> 2×` on
/// 1/32-rate FP64 GPUs.
/// Storage buffers: 5 (`a`, `b`, `row_ptr`, `col_ind`, `c_vals`).
#[allow(clippy::manual_div_ceil, clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn csr_sddmm_row_tiled_vec2_kernel<F: Float + CubeElement>(
    a: &[Vector<F, Const<2>>],
    b: &[Vector<F, Const<2>>],
    row_ptr: &[i32],
    col_ind: &[i32],
    c_vals: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_rows: u32,
    k_dim: u32,
    lda_v: u32,
    ldb_v: u32,
    #[comptime] trans_a: bool,
    #[comptime] alpha_is_one: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] use_plane: bool,
    #[comptime] k_tile: usize,
    #[comptime] k_stride_v: usize,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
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

    let mut s_rp = Shared::<[u32]>::new_slice(SDDMM_ROW_TILE + 1);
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
    let num_iters = (num_nz + 31usize) >> 5usize;
    let k_len = k_dim as usize;
    let la_v = lda_v as usize;
    let lb_v = ldb_v as usize;
    let r0_v = r0 >> 1usize;
    let rows_v = rows_in_tile >> 1usize;

    let mut s_a =
        Shared::<[Vector<F, Const<2>>]>::new_slice(comptime!(SDDMM_ROW_TILE * k_stride_v));
    let red_len = if comptime!(use_plane) {
        1usize
    } else {
        128usize
    };
    let mut s_red = Shared::<[F]>::new_slice(red_len);

    let group = tid >> 2usize; // 0..31
    let lane = tid & 3usize; // 0..3

    let mut k_base = 0usize;
    while k_base < k_len {
        let mut k_chunk = k_len - k_base;
        if k_chunk > k_tile {
            k_chunk = k_tile;
        }
        let k_base_v = k_base >> 1usize;
        let k_chunk_v = k_chunk >> 1usize;

        // 1. Coalesced 128-bit load of A tile into bank-conflict-free s_a[lr * k_stride_v + p_v].
        if comptime!(!trans_a) {
            // A is m x k col-major viewed as (m/2) x k of vec2<F>.
            // Transpose 2x2 blocks in registers so s_a is row-major along K in vec2<F>.
            let tx = tid & 7usize; // 0..7 -> rows 2*tx, 2*tx+1
            let ty = tid >> 3usize; // 0..15 -> vec2 col p_v
            if tx < rows_v {
                let mut p_v = ty;
                while p_v < k_chunk_v {
                    let k_even = k_base + (p_v << 1usize);
                    let v_even = a[k_even * la_v + (r0_v + tx)];
                    let v_odd = a[(k_even + 1usize) * la_v + (r0_v + tx)];
                    let mut row0 = Vector::<F, Const<2>>::new(v_even.extract(0usize));
                    row0.insert(1usize, v_odd.extract(0usize));
                    let mut row1 = Vector::<F, Const<2>>::new(v_even.extract(1usize));
                    row1.insert(1usize, v_odd.extract(1usize));
                    let lr0 = tx << 1usize;
                    s_a[lr0 * k_stride_v + p_v] = row0;
                    s_a[(lr0 + 1usize) * k_stride_v + p_v] = row1;
                    p_v += 16usize;
                }
            }
        } else {
            // A is k x m col-major viewed as (k/2) x m of vec2<F>: direct coalesced copy.
            let tx = tid & 15usize;
            let ty = tid >> 4usize; // 0..7
            let mut lr = ty;
            while lr < rows_in_tile {
                let mut p_v = tx;
                while p_v < k_chunk_v {
                    s_a[lr * k_stride_v + p_v] = a[(r0 + lr) * la_v + (k_base_v + p_v)];
                    p_v += 16usize;
                }
                lr += 8usize;
            }
        }
        sync_cube();

        // 2. Process all nonzeros in this 16-row tile using 32 cooperative 4-lane vec2 groups.
        let mut iter = 0usize;
        while iter < num_iters {
            let nz = nz_start + (iter << 5usize) + group;
            let mut acc = F::new(0.0_f32);
            if nz < nz_end {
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
                let a_row_off = lr * k_stride_v;
                let b_col_off = col * lb_v + k_base_v;

                if comptime!(k_tile == 64) && k_chunk_v == 32usize {
                    let a_base = a_row_off + lane;
                    let b_base = b_col_off + lane;
                    let b0 = b[b_base];
                    let b1 = b[b_base + 4usize];
                    let b2 = b[b_base + 8usize];
                    let b3 = b[b_base + 12usize];
                    let a0 = s_a[a_base];
                    let a1 = s_a[a_base + 4usize];
                    let a2 = s_a[a_base + 8usize];
                    let a3 = s_a[a_base + 12usize];
                    let mut acc_v = a0 * b0;
                    acc_v = fma(a1, b1, acc_v);
                    acc_v = fma(a2, b2, acc_v);
                    acc_v = fma(a3, b3, acc_v);

                    let b4 = b[b_base + 16usize];
                    let b5 = b[b_base + 20usize];
                    let b6 = b[b_base + 24usize];
                    let b7 = b[b_base + 28usize];
                    let a4 = s_a[a_base + 16usize];
                    let a5 = s_a[a_base + 20usize];
                    let a6 = s_a[a_base + 24usize];
                    let a7 = s_a[a_base + 28usize];
                    acc_v = fma(a4, b4, acc_v);
                    acc_v = fma(a5, b5, acc_v);
                    acc_v = fma(a6, b6, acc_v);
                    acc_v = fma(a7, b7, acc_v);
                    acc = acc_v.extract(0usize) + acc_v.extract(1usize);
                } else if comptime!(k_tile == 32) && k_chunk_v == 16usize {
                    let a_base = a_row_off + lane;
                    let b_base = b_col_off + lane;
                    let b0 = b[b_base];
                    let b1 = b[b_base + 4usize];
                    let b2 = b[b_base + 8usize];
                    let b3 = b[b_base + 12usize];
                    let a0 = s_a[a_base];
                    let a1 = s_a[a_base + 4usize];
                    let a2 = s_a[a_base + 8usize];
                    let a3 = s_a[a_base + 12usize];
                    let mut acc_v = a0 * b0;
                    acc_v = fma(a1, b1, acc_v);
                    acc_v = fma(a2, b2, acc_v);
                    acc_v = fma(a3, b3, acc_v);
                    acc = acc_v.extract(0usize) + acc_v.extract(1usize);
                } else {
                    let mut acc_v = Vector::<F, Const<2>>::new(F::new(0.0_f32));
                    let mut p_v = lane;
                    while p_v < k_chunk_v {
                        acc_v = fma(s_a[a_row_off + p_v], b[b_col_off + p_v], acc_v);
                        p_v += 4usize;
                    }
                    acc = acc_v.extract(0usize) + acc_v.extract(1usize);
                }
            }

            if comptime!(use_plane) {
                acc += plane_shuffle_xor(acc, 2u32);
                acc += plane_shuffle_xor(acc, 1u32);
                if lane == 0 && nz < nz_end {
                    if k_base == 0 {
                        if comptime!(beta_is_zero) {
                            if comptime!(alpha_is_one) {
                                c_vals[nz] = acc;
                            } else {
                                c_vals[nz] = alpha * acc;
                            }
                        } else {
                            c_vals[nz] = fma(alpha, acc, beta * c_vals[nz]);
                        }
                    } else if comptime!(alpha_is_one) {
                        c_vals[nz] += acc;
                    } else {
                        c_vals[nz] = fma(alpha, acc, c_vals[nz]);
                    }
                }
            } else {
                s_red[tid] = acc;
                sync_cube();
                if lane < 2 {
                    let v = s_red[tid + 2];
                    s_red[tid] += v;
                }
                sync_cube();
                if lane == 0 && nz < nz_end {
                    let sum = s_red[tid] + s_red[tid + 1];
                    if k_base == 0 {
                        if comptime!(beta_is_zero) {
                            if comptime!(alpha_is_one) {
                                c_vals[nz] = sum;
                            } else {
                                c_vals[nz] = alpha * sum;
                            }
                        } else {
                            c_vals[nz] = fma(alpha, sum, beta * c_vals[nz]);
                        }
                    } else if comptime!(alpha_is_one) {
                        c_vals[nz] += sum;
                    } else {
                        c_vals[nz] = fma(alpha, sum, c_vals[nz]);
                    }
                }
                sync_cube();
            }
            iter += 1;
        }

        let next_k = k_base + k_tile;
        if comptime!(use_plane) && next_k < k_len {
            sync_cube();
        }
        k_base = next_k;
    }
}

/// Compute GPU Sampled Dense-Dense Matrix Multiplication (`cusparseSDDMM`):
///
/// `C ← α (op(A) op(B)) ⊙ S + β C`
///
/// where `S = spy(C)` is the binary sparsity mask of `C` and `⊙` denotes the Hadamard
/// (elementwise) product. Only entries present in `C`'s CSR pattern are evaluated and updated in
/// place on the GPU, with BLAS-compliant `β = 0` overwrite semantics (`NaN`-safe without reading
/// prior values of `C`).
///
/// Widely used as the core attention/edge-scoring kernel in Graph Neural Networks (GNNs / GAT),
/// sparse Transformer attention (`Q Kᵀ ⊙ M`), alternating least-squares / topic factor models
/// (NMF, LDA, collaborative filtering), and sparse Jacobian sampling.
///
/// # Algorithm
///
/// Dispatches dynamically across four portable GPU kernels depending on transpose layout, inner
/// dimension `k`, and average row degree:
/// 1. **Coalesced Row-Tiled SMEM Kernels** (`k ≥ 16`, `nnz ≤ 256 · m`): caches a `16 × k_tile`
///    (`k_tile ∈ {32, 64}`) tile of `op(A)` in bank-conflict-free shared memory and evaluates
///    nonzeros concurrently via coalesced `B` reads and barrier-free `plane_shuffle_xor` subgroup
///    reductions (128-bit 4-lane `vec2<f64>` for aligned `f64`, 16-lane scalar otherwise, with
///    portable SMEM fallback on WebGPU/WGSL). When `trans_b == Trans` and `nnz ≥ 2 · n` (each row
///    of `B` is sampled multiple times, scratch `≤ 256 MiB`), `B` is first transposed once via a
///    coalesced `16 × 16` SMEM transpose kernel (`n × k → k × n`), turning strided per-element
///    gathers into contiguous cache-line loads (cutting L2/DRAM sector traffic by `4×` in `f64`
///    and `8×` in `f32`).
/// 2. **Barrier-Free 1-Thread-Per-Nonzero Row-Tiled SMEM Kernel** (`trans_b == Trans`, `k ≥ 16`,
///    `nnz ≤ 256 · m` when `B` is too sparse or large to pre-transpose): assigns 1 thread per
///    nonzero with zero inter-thread reductions and 4×-unrolled FMA accumulation.
/// 3. **Cooperative 16-Lane Sub-Group Kernel** (`k ≥ 32`, dense/skewed rows): expands `row_ptr`
///    into `row_ind` via lock-free GPU binary search, then reduces each nonzero's length-`k` dot
///    product across 16 cooperative threads using `plane_shuffle_xor` (or SMEM fallback).
/// 4. **1-Thread-Per-Nonzero Scalar Kernel** (`k < 32`): expands `row_ptr` into `row_ind` and
///    assigns one thread per nonzero for low-overhead small-`k` inner products.
///
/// # References
///
/// - I. Nisa, A. Sukumaran-Rajam, S. E. Kurt, C. Hong, and P. Sadayappan, "Sampled Dense Matrix
///   Multiplication for High-Performance Machine Learning," *HiPC 2018*, pp. 32–41, 2018.
/// - T. Gale, M. Zaharia, C. Young, and E. Elsen, "Sparse GPU Kernels for Deep Learning," *SC20*,
///   2020.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `trans_a`: Transpose selector for `a` (`NoTrans` gives `m × k`; `Trans` gives `k × m` stored
///   so `op(A)` is `m × k`).
/// - `trans_b`: Transpose selector for `b` (`NoTrans` gives `k × n`; `Trans` gives `n × k` stored
///   so `op(B)` is `k × n`).
/// - `alpha`: Scalar multiplier applied to `(op(A) op(B)) ⊙ S`.
/// - `a`: Column-major dense input matrix ([`DenseMatrix`]).
/// - `b`: Column-major dense input matrix ([`DenseMatrix`]).
/// - `beta`: Scalar multiplier applied to the existing nonzero values of `c` (`beta == 0`
///   overwrites without reading prior values).
/// - `c`: In-place 0-based 32-bit [`CsrMatrix`] of shape `m × n` whose sparsity pattern defines
///   the sampling mask `S = spy(C)` and whose value array receives the result.
///
/// # Returns
///
/// `Ok(())` after enqueueing the SDDMM kernels on `client`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if the inner dimension `k` of `op(A)` and `op(B)`
///   disagrees, or if `c.nrows() != m` or `c.ncols() != n`.
#[allow(clippy::too_many_arguments)]
pub fn csr_sddmm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: F,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
    beta: F,
    c: &mut CsrMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_sddmm")?;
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
    let alpha_one = alpha == F::new(1.0);
    let beta_zero = beta == F::new(0.0);
    let use_plane = supports_subplane_xor(client, SDDMM_WARP_GROUP as u32);
    let use_plane4 = supports_subplane_xor(client, 4);

    // When B is stored n×k column-major (trans_b == Trans) and each row of B is accessed multiple
    // times, pre-transposing B once to k×n column-major converts random strided scalar gathers into
    // contiguous 16-lane cache-line loads (4× less L2 traffic in f64, 8× in f32).
    const MAX_TRANSPOSE_SCRATCH_BYTES: usize = 256 * 1024 * 1024;
    let b_t_len = n.saturating_mul(ka);
    let b_t_bytes = b_t_len.saturating_mul(core::mem::size_of::<F>());
    let pretranspose_b = tb
        && ka >= 16
        && n > 0
        && nnz >= n.saturating_mul(2)
        && b_t_bytes > 0
        && b_t_bytes <= MAX_TRANSPOSE_SCRATCH_BYTES;

    let _b_t_keepalive;
    let (b_arg, b_vec2_arg, ldb_eff, tb_eff) = if pretranspose_b {
        let b_t = client.empty(b_t_bytes);
        let tile_rows = n.div_ceil(16).max(1);
        let tile_cols = ka.div_ceil(16).max(1);
        unsafe {
            dense_transpose_col_major_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(tile_rows * tile_cols, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                b.as_array_arg(),
                BufferArg::from_raw_parts(b_t.clone(), b_t_len),
                n as u32,
                ka as u32,
                b.ld() as u32,
                ka as u32,
                tile_rows as u32,
                tile_cols as u32,
            );
        }
        let arg = unsafe { BufferArg::from_raw_parts(b_t.clone(), b_t_len) };
        let v2_arg = unsafe { BufferArg::from_raw_parts(b_t.clone(), (b_t_len / 2).max(1)) };
        _b_t_keepalive = Some(b_t);
        (arg, v2_arg, ka as u32, false)
    } else {
        _b_t_keepalive = None;
        (
            b.as_array_arg(),
            b.raw_buf().as_vec_arg(2),
            b.ld() as u32,
            tb,
        )
    };

    // Fast coalesced SMEM row-tiled kernels (zero row_ind expansion, A loaded once per 16 rows).
    if ka >= 16 && m > 0 && nnz <= m.saturating_mul(256) {
        let num_ctas = m.div_ceil(SDDMM_ROW_TILE).max(1);
        let k_tile = if ka <= 32 { 32 } else { SDDMM_K_TILE };
        let k_stride = k_tile + 1;
        let can_vec2 = core::mem::size_of::<F>() == 8
            && !tb_eff
            && ka.is_multiple_of(2)
            && (ldb_eff as usize).is_multiple_of(2)
            && a.ld().is_multiple_of(2)
            && (ta || m.is_multiple_of(2));
        if tb_eff {
            unsafe {
                csr_sddmm_row_tiled_tb_kernel::launch_unchecked::<F>(
                    client,
                    grid_2d_for_blocks(num_ctas, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    a.as_array_arg(),
                    b_arg,
                    c.row_ptr_arg(),
                    c.col_ind_arg(),
                    c.values_arg(),
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
                    m as u32,
                    ka as u32,
                    a.ld() as u32,
                    ldb_eff,
                    ta,
                    beta_zero,
                    k_tile,
                    k_stride,
                );
            }
        } else if can_vec2 {
            let k_stride_v = (k_tile >> 1) + 1;
            unsafe {
                csr_sddmm_row_tiled_vec2_kernel::launch_unchecked::<F>(
                    client,
                    grid_2d_for_blocks(num_ctas, 1),
                    CubeDim::new_1d(128),
                    a.raw_buf().as_vec_arg(2),
                    b_vec2_arg,
                    c.row_ptr_arg(),
                    c.col_ind_arg(),
                    c.values_arg(),
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
                    m as u32,
                    ka as u32,
                    (a.ld() >> 1) as u32,
                    ldb_eff >> 1,
                    ta,
                    alpha_one,
                    beta_zero,
                    use_plane4,
                    k_tile,
                    k_stride_v,
                );
            }
        } else {
            unsafe {
                csr_sddmm_row_tiled_kernel::launch_unchecked::<F>(
                    client,
                    grid_2d_for_blocks(num_ctas, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    a.as_array_arg(),
                    b_arg,
                    c.row_ptr_arg(),
                    c.col_ind_arg(),
                    c.values_arg(),
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
                    m as u32,
                    ka as u32,
                    a.ld() as u32,
                    ldb_eff,
                    ta,
                    tb_eff,
                    beta_zero,
                    use_plane,
                    k_tile,
                    k_stride,
                );
            }
        }
        return Ok(());
    }

    let row_ind = client.empty(nnz * core::mem::size_of::<i32>());
    let (ec, ed) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        csr_expand_row_ind_kernel::launch_unchecked(
            client,
            ec,
            ed,
            c.row_ptr_arg(),
            BufferArg::from_raw_parts(row_ind.clone(), nnz),
            m as u32,
            nnz as u32,
        );
    }
    let row_ind_arg: BufferArg = unsafe { BufferArg::from_raw_parts(row_ind, nnz) };

    if ka >= 32 {
        let groups_per_cta = (WORKGROUP_SIZE as usize) / SDDMM_WARP_GROUP;
        let num_ctas = nnz.div_ceil(groups_per_cta).max(1);
        unsafe {
            csr_sddmm_group_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(num_ctas, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.as_array_arg(),
                b_arg,
                row_ind_arg,
                c.col_ind_arg(),
                c.values_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                ka as u32,
                a.ld() as u32,
                ldb_eff,
                nnz as u32,
                ta,
                tb_eff,
                beta_zero,
                use_plane,
            );
        }
    } else {
        let (sc, sd) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
        unsafe {
            csr_sddmm_scalar_kernel::launch_unchecked::<F>(
                client,
                sc,
                sd,
                a.as_array_arg(),
                b_arg,
                row_ind_arg,
                c.col_ind_arg(),
                c.values_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                ka as u32,
                a.ld() as u32,
                ldb_eff,
                nnz as u32,
                ta,
                tb_eff,
                beta_zero,
            );
        }
    }
    Ok(())
}

/// Compute complex GPU Sampled Dense-Dense Matrix Multiplication (`cusparseSDDMM` complex):
///
/// `C ← α (op(A) op(B)) ⊙ S + β C`
///
/// where `S = spy(C)` is the binary sparsity mask of `C`, `op(·)` supports [`ComplexOp::NoTrans`],
/// [`ComplexOp::Trans`], and [`ComplexOp::ConjTrans`], and `C` is updated in place in split
/// `(re, im)` storage with BLAS-compliant `β = 0` overwrite semantics.
///
/// # Algorithm
///
/// Decomposes the complex product `P = (op(A) op(B)) ⊙ S` into four real [`csr_sddmm`]
/// accumulations over split real and imaginary channels (with sign factors `s_a, s_b ∈ {+1, -1}`
/// for conjugation):
/// - `P_re = op(A_re) op(B_re) - (s_a · s_b) op(A_im) op(B_im)`
/// - `P_im = s_b · op(A_re) op(B_im) + s_a · op(A_im) op(B_re)`
///
/// Then combines `C ← α P + β C` on the GPU via a single elementwise complex AXPY pass. This
/// inherits the coalesced shared-memory tiling of [`csr_sddmm`] while staying at `≤ 5` storage
/// buffers per kernel for full WebGPU/WGSL compatibility.
///
/// # References
///
/// - I. Nisa, A. Sukumaran-Rajam, S. E. Kurt, C. Hong, and P. Sadayappan, *HiPC 2018*,
///   pp. 32–41, 2018.
/// - T. Gale, M. Zaharia, C. Young, and E. Elsen, "Sparse GPU Kernels for Deep Learning," *SC20*,
///   2020.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `op_a`: Complex operation applied to `a` ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
///   [`ComplexOp::ConjTrans`]).
/// - `op_b`: Complex operation applied to `b`.
/// - `alpha`: Complex scalar multiplier applied to `(op(A) op(B)) ⊙ S`.
/// - `a`: Column-major complex dense matrix ([`ComplexDenseMatrix`]).
/// - `b`: Column-major complex dense matrix ([`ComplexDenseMatrix`]).
/// - `beta`: Complex scalar multiplier applied to the existing nonzero values of `c`
///   (`beta == 0 + 0i` overwrites without reading prior values).
/// - `c`: In-place 0-based 32-bit [`ComplexCsrMatrix`] of shape `m × n` providing the sampling
///   mask `S = spy(C)` and receiving the updated complex values.
///
/// # Returns
///
/// `Ok(())` after enqueueing all complex SDDMM passes on `client`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if the inner dimension `k` of `op(A)` and `op(B)`
///   disagrees or if `c.nrows() != m` or `c.ncols() != n`.
#[allow(clippy::too_many_arguments)]
pub fn zcsr_sddmm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op_a: ComplexOp,
    op_b: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexDenseMatrix<F>,
    b: &ComplexDenseMatrix<F>,
    beta: Complex<F>,
    c: &mut ComplexCsrMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsr_sddmm")?;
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
    let mut p_re = CsrMatrix::<F>::from_raw_parts_unchecked(
        m,
        n,
        nnz,
        c.row_ptr_handle().clone(),
        c.col_ind_handle().clone(),
        zero_vals_re,
    );
    let mut p_im = CsrMatrix::<F>::from_raw_parts_unchecked(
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
        zaxpby_raw_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            p_re.values_arg(),
            p_im.values_arg(),
            c.val_re_arg(),
            c.val_im_arg(),
            InputScalar::new(alpha.re, F::elem_type_native()),
            InputScalar::new(alpha.im, F::elem_type_native()),
            InputScalar::new(beta.re, F::elem_type_native()),
            InputScalar::new(beta.im, F::elem_type_native()),
            nnz as u32,
            beta.re == F::new(0.0) && beta.im == F::new(0.0),
        );
    }
    Ok(())
}

#[cube(launch_unchecked)]
fn zaxpby_raw_kernel<F: Float + CubeElement>(
    p_re: &[F],
    p_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    ar: InputScalar,
    ai: InputScalar,
    br: InputScalar,
    bi: InputScalar,
    len: u32,
    #[comptime] beta_is_zero: bool,
) {
    let ar = ar.get::<F>();
    let ai = ai.get::<F>();
    let br = br.get::<F>();
    let bi = bi.get::<F>();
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
/// # Common Use Cases
///
/// Commonly used for column-oriented sparse algorithms (column-major direct solvers, column
/// scaling/norm queries, sparse QR / simplex column pivoting) and zero-friction interoperability
/// with `SuiteSparse` (CHOLMOD, UMFPACK, KLU, SPQR), MATLAB `sparse`, Julia `SparseMatrixCSC`,
/// and `SciPy` `scipy.sparse.csc_matrix`.
///
/// # Representation
///
/// Internally stores its `(col_ptr, row_ind, values)` arrays as the zero-copy transposed
/// `ncols × nrows` [`CsrMatrix`] representation of `Aᵀ`. This provides zero-overhead `SpMV` /
/// `SpMM` transpose duality (`Aᵀ` in CSR equals `A` in CSC) and single-call GPU [`csr_to_csc`] /
/// [`csc_to_csr`] conversion.
///
/// # References
///
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2).
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
pub struct CscMatrix<F: Float + CubeElement> {
    /// Stored as `(ncols × nrows)` CSR representing `Aᵀ`.
    as_csr_t: CsrMatrix<F>,
}

impl<F: Float + CubeElement> CscMatrix<F> {
    /// Validate and upload a 0-based CSC matrix `(nrows, ncols, col_ptr, row_ind, values)` to GPU
    /// device memory.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `nrows`: Number of logical rows `m`.
    /// - `ncols`: Number of logical columns `n`.
    /// - `col_ptr`: 0-based column pointer slice of length `ncols + 1` (monotonically
    ///   non-decreasing with `col_ptr[0] == 0` and `col_ptr[ncols] == nnz`).
    /// - `row_ind`: 0-based row index slice of length `nnz`; every index must lie in `[0, nrows)`.
    /// - `values`: Nonzero value slice of length `nnz`.
    ///
    /// # Returns
    ///
    /// A device-resident [`CscMatrix`] of shape `nrows × ncols`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `col_ptr`, `row_ind`, or `values` fail structural
    ///   CSC/CSR validation (length mismatch, non-monotonic pointers, or out-of-range row indices).
    pub fn from_host(
        client: &Client,
        nrows: usize,
        ncols: usize,
        col_ptr: &[i32],
        row_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
        let as_csr_t = CsrMatrix::from_host(client, ncols, nrows, col_ptr, row_ind, values)?;
        Ok(Self { as_csr_t })
    }

    /// Return the number of logical rows `m`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.as_csr_t.ncols()
    }

    /// Return the number of logical columns `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.as_csr_t.nrows()
    }

    /// Return the number of stored nonzeros (`nnz`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.as_csr_t.nnz()
    }

    /// Borrow a zero-copy view of this `m × n` CSC matrix as an `n × m` [`CsrMatrix`]
    /// representing `Aᵀ`.
    #[inline]
    pub fn as_csr_transpose(&self) -> &CsrMatrix<F> {
        &self.as_csr_t
    }

    /// Download `(col_ptr, row_ind, values)` back to host memory.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    ///
    /// A tuple `(col_ptr, row_ind, values)` representing the 0-based CSC matrix on the host.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if reading any GPU buffer fails.
    pub fn to_host(&self, client: &Client) -> Result<(Vec<i32>, Vec<i32>, Vec<F>)> {
        crate::context::require_float_support::<F>(client, "to_host")?;
        self.as_csr_t.to_host(client)
    }

    /// Convert a device-resident [`CsrMatrix`] into a [`CscMatrix`] directly on the GPU.
    ///
    /// Delegates to [`csr_to_csc`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Source 0-based [`CsrMatrix`] of shape `m × n`.
    ///
    /// # Returns
    ///
    /// A new [`CscMatrix`] of shape `m × n` with sorted row indices in every column.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if GPU
    ///   transposition fails.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        csr_to_csc(client, a)
    }

    /// Convert this [`CscMatrix`] into a device-resident [`CsrMatrix`] directly on the GPU.
    ///
    /// Delegates to [`csc_to_csr`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    ///
    /// A new row-sorted [`CsrMatrix`] of shape `m × n`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if GPU
    ///   transposition fails.
    pub fn to_csr(&self, client: &Client) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_csr")?;
        csc_to_csr(client, self)
    }
}

/// Convert a device-resident [`CsrMatrix`] to a [`CscMatrix`] (`cusparseCsr2cscEx2`) directly
/// on the GPU.
///
/// # Algorithm
///
/// Exploits CSR/CSC transpose duality: computes the sorted CSR transpose `Aᵀ` via
/// [`csr_transpose`] and wraps the resulting `(row_ptr, col_ind, values)` buffers zero-copy as
/// the `(col_ptr, row_ind, values)` buffers of [`CscMatrix`].
///
/// # References
///
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2).
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Source device-resident 0-based [`CsrMatrix`] of shape `m × n`.
///
/// # Returns
///
/// A new column-sorted [`CscMatrix`] of shape `m × n`.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if GPU transposition
///   fails.
pub fn csr_to_csc<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
) -> Result<CscMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_to_csc")?;
    let at = csr_transpose(client, a)?;
    Ok(CscMatrix { as_csr_t: at })
}

/// Convert a device-resident [`CscMatrix`] to a [`CsrMatrix`] directly on the GPU.
///
/// # Algorithm
///
/// Applies [`csr_transpose`] to the underlying `Aᵀ` CSR view stored inside `a`, yielding the
/// row-sorted CSR representation of `A`.
///
/// # References
///
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2).
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Source device-resident 0-based [`CscMatrix`] of shape `m × n`.
///
/// # Returns
///
/// A new row-sorted [`CsrMatrix`] of shape `m × n`.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if GPU transposition
///   fails.
pub fn csc_to_csr<F: Float + CubeElement>(
    client: &Client,
    a: &CscMatrix<F>,
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csc_to_csr")?;
    csr_transpose(client, &a.as_csr_t)
}

/// Compute a GPU CSC sparse matrix-vector product: `y ← α A x + β y`.
///
/// # Algorithm
///
/// Exploits CSC/CSR duality by invoking [`csr_spmv_op`] with [`Transpose::Trans`] on the
/// internal `Aᵀ` CSR view (`(Aᵀ)ᵀ x = A x`).
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `alpha`: Scalar multiplier applied to `A x`.
/// - `a`: Device-resident 0-based [`CscMatrix`] of shape `m × n`.
/// - `x`: Input dense device vector of length `n`.
/// - `beta`: Scalar multiplier applied to `y` (`beta == 0` overwrites `y`).
/// - `y`: In-place output dense device vector of length `m`.
///
/// # Returns
///
/// `Ok(())` after enqueueing the GPU SpMV computation.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`.
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if internal transpose
///   execution fails.
pub fn csc_spmv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: F,
    a: &CscMatrix<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csc_spmv")?;
    csr_spmv_op(client, Transpose::Trans, alpha, &a.as_csr_t, x, beta, y)
}

/// Compute a GPU CSC sparse matrix-vector product with transpose control:
/// `y ← α op(A) x + β y`.
///
/// # Algorithm
///
/// Flips the transpose flag (`NoTrans ↔ Trans`) and delegates directly to [`csr_spmv_op`] on the
/// stored `Aᵀ` CSR representation. Notably, `Transpose::Trans` (`Aᵀ x`) executes as a native
/// zero-transpose CSR `NoTrans` SpMV.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `trans`: Operation selector — [`Transpose::NoTrans`] computes `A x`; [`Transpose::Trans`]
///   computes `Aᵀ x`.
/// - `alpha`: Scalar multiplier applied to `op(A) x`.
/// - `a`: Device-resident 0-based [`CscMatrix`] of shape `m × n`.
/// - `x`: Input dense device vector of length `n` (`NoTrans`) or `m` (`Trans`).
/// - `beta`: Scalar multiplier applied to `y` (`beta == 0` overwrites `y`).
/// - `y`: In-place output dense device vector of length `m` (`NoTrans`) or `n` (`Trans`).
///
/// # Returns
///
/// `Ok(())` after enqueueing the GPU SpMV computation.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `x.len()` or `y.len()` does not match `op(A)`.
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if internal transpose
///   execution fails under [`Transpose::NoTrans`].
pub fn csc_spmv_op<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    alpha: F,
    a: &CscMatrix<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csc_spmv_op")?;
    let csr_op = match trans {
        Transpose::NoTrans => Transpose::Trans,
        Transpose::Trans => Transpose::NoTrans,
    };
    csr_spmv_op(client, csr_op, alpha, &a.as_csr_t, x, beta, y)
}

/// Compute a GPU CSC sparse-dense matrix multiplication: `C ← α op(A) B + β C`.
///
/// # Algorithm
///
/// Flips the transpose flag (`NoTrans ↔ Trans`) and delegates to [`csr_spmm`] on the internal
/// `Aᵀ` CSR view, so `Transpose::Trans` (`Aᵀ B`) runs without any explicit transposition.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `trans`: Operation selector ([`Transpose::NoTrans`] or [`Transpose::Trans`]).
/// - `alpha`: Scalar multiplier applied to `op(A) B`.
/// - `a`: Device-resident 0-based [`CscMatrix`] of shape `m × k`.
/// - `b`: Column-major dense input matrix ([`DenseMatrix`]) of shape `k × n` (`NoTrans`) or
///   `m × n` (`Trans`).
/// - `beta`: Scalar multiplier applied to `C` (`beta == 0` overwrites `C`).
/// - `c`: In-place column-major dense output matrix ([`DenseMatrix`]) of shape `m × n`
///   (`NoTrans`) or `k × n` (`Trans`).
///
/// # Returns
///
/// `Ok(())` after enqueueing the GPU SpMM computation.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a`, `b`, and `c` dimensions are incompatible.
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if internal transpose
///   execution fails.
pub fn csc_spmm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    alpha: F,
    a: &CscMatrix<F>,
    b: &DenseMatrix<F>,
    beta: F,
    c: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csc_spmm")?;
    let csr_op = match trans {
        Transpose::NoTrans => Transpose::Trans,
        Transpose::Trans => Transpose::NoTrans,
    };
    csr_spmm(client, csr_op, alpha, &a.as_csr_t, b, beta, c)
}

/// Device-resident 0-based complex Compressed Sparse Column (`CSC`) matrix storing split
/// `(re, im)` nonzero values.
///
/// # Common Use Cases
///
/// Used for frequency-domain electromagnetics (Maxwell/Helmholtz), RF/microwave circuit
/// simulation, acoustic wave propagation, and quantum mechanics where complex matrices originate
/// from or interoperate with `SuiteSparse`, MATLAB, Julia, or `SciPy` `csc_matrix` column-major
/// pipelines.
///
/// # Representation
///
/// Internally stores `(col_ptr, row_ind, val_re, val_im)` as a zero-copy `ncols × nrows`
/// [`ComplexCsrMatrix`] representing `Aᵀ`, giving zero-overhead `Trans` / `ConjTrans` duality
/// and single-pass GPU conversion via [`Self::from_complex_csr`] and [`Self::to_complex_csr`].
///
/// # References
///
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2).
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
pub struct ComplexCscMatrix<F: Float + CubeElement> {
    as_csr_t: ComplexCsrMatrix<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexCscMatrix<F> {
    /// Validate and upload a 0-based complex CSC matrix `(nrows, ncols, col_ptr, row_ind, values)`
    /// to GPU device memory.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `nrows`: Number of logical rows `m`.
    /// - `ncols`: Number of logical columns `n`.
    /// - `col_ptr`: 0-based column pointer slice of length `ncols + 1`.
    /// - `row_ind`: 0-based row index slice of length `nnz`; every index must lie in `[0, nrows)`.
    /// - `values`: Complex nonzero value slice ([`Complex`]) of length `nnz`.
    ///
    /// # Returns
    ///
    /// A device-resident [`ComplexCscMatrix`] of shape `nrows × ncols`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `col_ptr`, `row_ind`, or `values` fail structural
    ///   validation.
    pub fn from_host(
        client: &Client,
        nrows: usize,
        ncols: usize,
        col_ptr: &[i32],
        row_ind: &[i32],
        values: &[Complex<F>],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
        let as_csr_t = ComplexCsrMatrix::from_host(client, ncols, nrows, col_ptr, row_ind, values)?;
        Ok(Self { as_csr_t })
    }

    /// Return the number of logical rows `m`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.as_csr_t.ncols()
    }

    /// Return the number of logical columns `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.as_csr_t.nrows()
    }

    /// Return the number of stored nonzeros (`nnz`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.as_csr_t.nnz()
    }

    /// Download `(col_ptr, row_ind, values)` back to host memory.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    ///
    /// A tuple `(col_ptr, row_ind, values)` representing the 0-based complex CSC matrix.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if reading any GPU buffer fails.
    pub fn to_host(&self, client: &Client) -> Result<ComplexSparseHost<F>> {
        crate::context::require_float_support::<F>(client, "to_host")?;
        self.as_csr_t.to_host(client)
    }

    /// Convert a device-resident [`ComplexCsrMatrix`] into a [`ComplexCscMatrix`] on the GPU.
    ///
    /// # Algorithm
    ///
    /// Computes the unconjugated transpose `Aᵀ` via [`zcsr_transpose`] and wraps it zero-copy as
    /// the column-compressed view of `A`.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Source 0-based [`ComplexCsrMatrix`] of shape `m × n`.
    ///
    /// # Returns
    ///
    /// A new column-sorted [`ComplexCscMatrix`] of shape `m × n`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if GPU
    ///   transposition fails.
    pub fn from_complex_csr(client: &Client, a: &ComplexCsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_complex_csr")?;
        let at = zcsr_transpose(client, a, false)?;
        Ok(Self { as_csr_t: at })
    }

    /// Convert this [`ComplexCscMatrix`] into a device-resident [`ComplexCsrMatrix`] on the GPU.
    ///
    /// # Algorithm
    ///
    /// Transposes the internal `Aᵀ` CSR view via [`zcsr_transpose`] without conjugation.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    ///
    /// A new row-sorted [`ComplexCsrMatrix`] of shape `m × n`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if GPU
    ///   transposition fails.
    pub fn to_complex_csr(&self, client: &Client) -> Result<ComplexCsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_complex_csr")?;
        zcsr_transpose(client, &self.as_csr_t, false)
    }
}

/// Compute a complex GPU CSC sparse matrix-vector product: `y ← α op(A) x + β y`.
///
/// # Algorithm
///
/// Uses CSC/CSR duality on the internal `Aᵀ` [`ComplexCsrMatrix`]:
/// - [`ComplexOp::NoTrans`] (`A x`) delegates to [`zcsr_spmv_op`] with [`ComplexOp::Trans`].
/// - [`ComplexOp::Trans`] (`Aᵀ x`) delegates directly to [`zcsr_spmv_op`] with
///   [`ComplexOp::NoTrans`] (zero transpose).
/// - [`ComplexOp::ConjTrans`] (`Aᴴ x = conj(Aᵀ) x`) negates the imaginary buffer on GPU and
///   invokes [`zcsr_spmv_op`] with [`ComplexOp::NoTrans`].
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `op`: Complex operation selector ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
///   [`ComplexOp::ConjTrans`]).
/// - `alpha`: Complex scalar multiplier applied to `op(A) x`.
/// - `a`: Device-resident 0-based [`ComplexCscMatrix`] of shape `m × n`.
/// - `x`: Input complex dense device vector ([`ComplexDeviceVec`]).
/// - `beta`: Complex scalar multiplier applied to `y`.
/// - `y`: In-place output complex dense device vector ([`ComplexDeviceVec`]).
///
/// # Returns
///
/// `Ok(())` after enqueueing the complex GPU SpMV kernels.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `x` or `y` lengths do not match `op(A)`.
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if internal transpose
///   fails.
pub fn zcsc_spmv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexCscMatrix<F>,
    x: &ComplexDeviceVec<F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsc_spmv")?;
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

/// Compute a complex GPU CSC sparse-dense matrix multiplication: `C ← α op(A) B + β C`.
///
/// # Algorithm
///
/// - For [`ComplexOp::NoTrans`], forms the CSR representation of `A` via [`zcsr_transpose`] and
///   calls [`zcsr_spmm`].
/// - For [`ComplexOp::Trans`], passes the internal `Aᵀ` CSR view directly to [`zcsr_spmm`]
///   without transposing.
/// - For [`ComplexOp::ConjTrans`], negates the imaginary values of `Aᵀ` on GPU to form `Aᴴ` and
///   calls [`zcsr_spmm`].
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `op`: Complex operation selector ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
///   [`ComplexOp::ConjTrans`]).
/// - `alpha`: Complex scalar multiplier applied to `op(A) B`.
/// - `a`: Device-resident 0-based [`ComplexCscMatrix`] of shape `m × k`.
/// - `b`: Column-major complex dense input matrix ([`ComplexDenseMatrix`]).
/// - `beta`: Complex scalar multiplier applied to `C`.
/// - `c`: In-place column-major complex dense output matrix ([`ComplexDenseMatrix`]).
///
/// # Returns
///
/// `Ok(())` after enqueueing the complex GPU SpMM computation.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a`, `b`, and `c` dimensions are incompatible.
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if internal GPU
///   transposition fails.
pub fn zcsc_spmm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexCscMatrix<F>,
    b: &ComplexDenseMatrix<F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsc_spmm")?;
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

/// Device-resident 0-based Coordinate (`COO`) triplet sparse matrix storing `(row_ind, col_ind,
/// values)` arrays of length `nnz`.
///
/// # Common Use Cases
///
/// Ideal for sparse matrix assembly and triplet construction—such as finite-element stiffness
/// matrix stamping (where overlapping element contributions naturally produce duplicate
/// `(row, col)` triplets that are summed upon conversion via [`Self::to_csr`]), graph edge-list
/// ingestion, Matrix Market (`.mtx`) I/O, and `SciPy` `coo_matrix` / PyTorch sparse COO
/// interoperability.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2, triplet form).
pub struct CooMatrix<F: Float + CubeElement> {
    row_ind: Handle,
    col_ind: Handle,
    values: Handle,
    nrows: usize,
    ncols: usize,
    nnz: usize,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement> CooMatrix<F> {
    /// Validate and upload a 0-based COO triplet matrix `(nrows, ncols, row_ind, col_ind, values)`
    /// to GPU device memory.
    ///
    /// Unsorted triplets and duplicate `(row, col)` entries are permitted and are deterministically
    /// sorted and summed when converted to CSR via [`Self::to_csr`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `nrows`: Number of logical rows `m`.
    /// - `ncols`: Number of logical columns `n`.
    /// - `row_ind`: 0-based row index slice of length `nnz`; every index must lie in `[0, nrows)`.
    /// - `col_ind`: 0-based column index slice of length `nnz`; every index must lie in
    ///   `[0, ncols)`.
    /// - `values`: Nonzero value slice of length `nnz` aligned with `row_ind` and `col_ind`.
    ///
    /// # Returns
    ///
    /// A device-resident [`CooMatrix`] owning independent GPU buffers for its triplets.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `row_ind`, `col_ind`, and `values` do not have
    ///   identical lengths.
    /// - [`LibreSparseError::InvalidCsr`] if any row or column index is negative or out of bounds.
    pub fn from_host(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ind: &[i32],
        col_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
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

    /// Return the number of logical rows `m`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Return the number of logical columns `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Return the number of stored triplets (`nnz`, including any unmerged duplicates).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Download the `(row_ind, col_ind, values)` triplet arrays back to host memory.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    ///
    /// A tuple `(row_ind, col_ind, values)` of host vectors of length `self.nnz()`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if reading any device triplet buffer fails.
    pub fn to_host(&self, client: &Client) -> Result<(Vec<i32>, Vec<i32>, Vec<F>)> {
        crate::context::require_float_support::<F>(client, "to_host")?;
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

    /// Convert this COO matrix into a deterministic, row-sorted [`CsrMatrix`] (summing duplicate
    /// `(row, col)` entries).
    ///
    /// # Algorithm
    ///
    /// Reads the triplet arrays and invokes `coo_to_csr` to lexicographically sort `(row, col)`
    /// keys, merge duplicate coordinates by addition, and build the compressed `row_ptr` array.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    ///
    /// A new device-resident, row-sorted [`CsrMatrix`] of shape `nrows × ncols`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if reading the device triplet buffers fails.
    /// - [`LibreSparseError::InvalidCsr`] if CSR assembly fails validation.
    pub fn to_csr(&self, client: &Client) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_csr")?;
        let (rows, cols, vals) = self.to_host(client)?;
        coo_to_csr(client, self.nrows, self.ncols, &rows, &cols, &vals)
    }
}

/// Convert a device-resident [`CsrMatrix`] into a [`CooMatrix`] directly on the GPU via
/// lock-free row expansion.
///
/// # Algorithm
///
/// 1. Launches one GPU thread per nonzero `k ∈ [0, nnz)` performing an upper-bound binary search
///    over `a.row_ptr[0..=nrows]` (`O(log nrows)` per nonzero) to materialize `row_ind[k]`.
/// 2. Copies `col_ind` and `values` on device so the returned [`CooMatrix`] owns independent GPU
///    buffers unaffected by subsequent in-place updates to `a`.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Source device-resident 0-based [`CsrMatrix`] of shape `m × n`.
///
/// # Returns
///
/// A new device-resident [`CooMatrix`] containing the expanded `(row_ind, col_ind, values)`
/// triplets of `a`.
///
/// # Errors
///
/// Currently infallible for a valid [`CsrMatrix`]; returns `Result` for API consistency across
/// format conversions.
pub fn csr_to_coo<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
) -> Result<CooMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_to_coo")?;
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
    let row_ind_arg: BufferArg = unsafe { BufferArg::from_raw_parts(row_ind.clone(), nnz) };
    let (ec, ed) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        csr_expand_row_ind_kernel::launch_unchecked(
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
        copy_i32_kernel::launch_unchecked(
            client,
            ec.clone(),
            ed,
            a.col_ind_arg(),
            BufferArg::from_raw_parts(col_copy.clone(), nnz),
            nnz as u32,
        );
        copy_f_kernel::launch_unchecked::<F>(
            client,
            ec,
            ed,
            a.values_arg(),
            BufferArg::from_raw_parts(val_copy.clone(), nnz),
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
fn copy_i32_kernel(src: &[i32], dst: &mut [i32], len: u32) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[tid] = src[tid];
    }
}

#[cube(launch_unchecked)]
fn copy_f_kernel<F: Float + CubeElement>(src: &[F], dst: &mut [F], len: u32) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[tid] = src[tid];
    }
}

/// Compute a deterministic GPU COO sparse matrix-vector product: `y ← α A x + β y`.
///
/// # Algorithm
///
/// Converts `a` into a canonical row-sorted [`CsrMatrix`] (merging any duplicate triplets via
/// [`CooMatrix::to_csr`]) and executes [`csr_spmv_op`] with [`Transpose::NoTrans`], ensuring
/// deterministic floating-point accumulation without atomic-add nondeterminism. For repeated
/// products with the same matrix, convert to [`CsrMatrix`] once and call `csr_spmv_op` directly.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `alpha`: Scalar multiplier applied to `A x`.
/// - `a`: Device-resident 0-based [`CooMatrix`] of shape `m × n`.
/// - `x`: Input dense device vector of length `n`.
/// - `beta`: Scalar multiplier applied to `y` (`beta == 0` overwrites `y`).
/// - `y`: In-place output dense device vector of length `m`.
///
/// # Returns
///
/// `Ok(())` after enqueueing the deterministic SpMV computation.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`.
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if COO-to-CSR
///   conversion fails.
pub fn coo_spmv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: F,
    a: &CooMatrix<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "coo_spmv")?;
    let csr = a.to_csr(client)?;
    csr_spmv_op(client, Transpose::NoTrans, alpha, &csr, x, beta, y)
}

/// Assemble a sorted 64-bit [`CsrMatrix64`] from host 0-based `i64` COO triplets, summing any
/// duplicate `(row, col)` entries.
///
/// # Algorithm
///
/// Delegates to [`CsrMatrix64::from_coo_i64`], which validates 64-bit coordinate bounds, sorts
/// triplets lexicographically by `(row, col)`, merges duplicate coordinates by summation, and
/// uploads the resulting 64-bit CSR buffers to the GPU.
///
/// # References
///
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2, `cs_compress`).
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `nrows`: Number of logical rows `m`.
/// - `ncols`: Number of logical columns `n`.
/// - `row_ind`: 0-based `i64` row index slice of length `nnz`; every index must lie in
///   `[0, nrows)`.
/// - `col_ind`: 0-based `i64` column index slice of length `nnz`; every index must lie in
///   `[0, ncols)`.
/// - `values`: Nonzero value slice of length `nnz`.
///
/// # Returns
///
/// A new device-resident, row-sorted [`CsrMatrix64`] of shape `nrows × ncols`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `row_ind`, `col_ind`, and `values` lengths differ.
/// - [`LibreSparseError::InvalidCsr`] if any index is negative or out of bounds.
pub fn coo_to_csr_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    nrows: usize,
    ncols: usize,
    row_ind: &[i64],
    col_ind: &[i64],
    values: &[F],
) -> Result<CsrMatrix64<F>> {
    crate::context::require_float_support::<F>(client, "coo_to_csr_i64")?;
    CsrMatrix64::from_coo_i64(client, nrows, ncols, row_ind, col_ind, values)
}

/// Assemble a deterministic, row-sorted [`ComplexCsrMatrix`] from host 0-based COO triplets,
/// summing duplicate `(row, col)` entries in both real and imaginary parts.
///
/// # Algorithm
///
/// Validates coordinate bounds, splits the complex values into separate `(re, im)` arrays, runs
/// deterministic `coo_to_csr` on each channel with identical `(row_ind, col_ind)` keys so both
/// channels share the exact same compressed sparsity pattern, and uploads the resulting split-SoA
/// [`ComplexCsrMatrix`].
///
/// # References
///
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2).
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `nrows`: Number of logical rows `m`.
/// - `ncols`: Number of logical columns `n`.
/// - `row_ind`: 0-based `i32` row index slice of length `nnz`; every index must lie in
///   `[0, nrows)`.
/// - `col_ind`: 0-based `i32` column index slice of length `nnz`; every index must lie in
///   `[0, ncols)`.
/// - `values`: Complex value slice ([`Complex`]) of length `nnz`.
///
/// # Returns
///
/// A new device-resident, row-sorted [`ComplexCsrMatrix`] of shape `nrows × ncols`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `row_ind`, `col_ind`, and `values` lengths differ.
/// - [`LibreSparseError::InvalidCsr`] if any row or column index is negative or out of bounds.
/// - [`LibreSparseError::DeviceError`] if intermediate GPU readback fails.
pub fn zcoo_to_csr<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    nrows: usize,
    ncols: usize,
    row_ind: &[i32],
    col_ind: &[i32],
    values: &[Complex<F>],
) -> Result<ComplexCsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "zcoo_to_csr")?;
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
    row_ind: &[i32],
    col_ind: &[i32],
    values: &[F],
    dense: &mut [F],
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

/// Convert a device-resident [`CsrMatrix`] into a column-major [`DenseMatrix`] directly on the
/// GPU (`cusparseSparseToDense`).
///
/// # Algorithm
///
/// 1. Allocates a zero-initialized `m × n` column-major [`DenseMatrix`] on device.
/// 2. Expands `a.row_ptr` into explicit `row_ind[0..nnz]` via lock-free GPU binary search.
/// 3. Dispatches one GPU thread per nonzero `k` to scatter `values[k]` into `out[r, c]`.
///
/// Assumes unique `(row, col)` entries in `a` (standard canonical CSR).
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Source device-resident 0-based [`CsrMatrix`] of shape `m × n`.
///
/// # Returns
///
/// A new column-major [`DenseMatrix`] of shape `m × n` containing all entries of `a`.
///
/// # Errors
///
/// Currently infallible for a valid [`CsrMatrix`]; returns `Result` for API consistency across
/// format conversions.
pub fn csr_to_dense<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
) -> Result<DenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_to_dense")?;
    let m = a.nrows();
    let n = a.ncols();
    let out = DenseMatrix::<F>::zeros(client, m, n);
    let nnz = a.nnz();
    if nnz == 0 {
        return Ok(out);
    }
    let row_ind = client.empty(nnz * core::mem::size_of::<i32>());
    let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
    unsafe {
        csr_expand_row_ind_kernel::launch_unchecked(
            client,
            cnt.clone(),
            dim,
            a.row_ptr_arg(),
            BufferArg::from_raw_parts(row_ind.clone(), nnz),
            m as u32,
            nnz as u32,
        );
        csr_to_dense_scatter_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            BufferArg::from_raw_parts(row_ind, nnz),
            a.col_ind_arg(),
            a.values_arg(),
            out.as_array_arg(),
            out.ld() as u32,
            nnz as u32,
        );
    }
    Ok(out)
}

/// Convert a device-resident [`ComplexCsrMatrix`] into a column-major [`ComplexDenseMatrix`]
/// directly on the GPU (`cusparseSparseToDense` complex).
///
/// # Algorithm
///
/// Zero-initializes separate real and imaginary `m × n` dense buffers, expands `a.row_ptr` once
/// into `row_ind[0..nnz]` via GPU binary search, and scatters `val_re` and `val_im` into the
/// real and imaginary dense planes before wrapping them via [`ComplexDenseMatrix::from_parts`].
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Source device-resident 0-based [`ComplexCsrMatrix`] of shape `m × n`.
///
/// # Returns
///
/// A new column-major [`ComplexDenseMatrix`] of shape `m × n`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if constructing [`ComplexDenseMatrix`] from the
///   real/imaginary parts fails (unreachable for valid inputs).
pub fn zcsr_to_dense<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexCsrMatrix<F>,
) -> Result<ComplexDenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "zcsr_to_dense")?;
    let m = a.nrows();
    let n = a.ncols();
    let out_re = DenseMatrix::<F>::zeros(client, m, n);
    let out_im = DenseMatrix::<F>::zeros(client, m, n);
    let nnz = a.nnz();
    if nnz > 0 {
        let row_ind = client.empty(nnz * core::mem::size_of::<i32>());
        let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
        unsafe {
            csr_expand_row_ind_kernel::launch_unchecked(
                client,
                cnt.clone(),
                dim,
                a.row_ptr_arg(),
                BufferArg::from_raw_parts(row_ind.clone(), nnz),
                m as u32,
                nnz as u32,
            );
            csr_to_dense_scatter_kernel::launch_unchecked::<F>(
                client,
                cnt.clone(),
                dim,
                BufferArg::from_raw_parts(row_ind.clone(), nnz),
                a.col_ind_arg(),
                a.val_re_arg(),
                out_re.as_array_arg(),
                out_re.ld() as u32,
                nnz as u32,
            );
            csr_to_dense_scatter_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                BufferArg::from_raw_parts(row_ind, nnz),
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
    dense: &[F],
    row_counts: &mut [i32],
    tol: InputScalar,
    nrows: u32,
    ncols: u32,
    ld: u32,
) {
    let tol = tol.get::<F>();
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
    dense: &[F],
    row_ptr: &[i32],
    col_ind: &mut [i32],
    values: &mut [F],
    tol: InputScalar,
    nrows: u32,
    ncols: u32,
    ld: u32,
) {
    let tol = tol.get::<F>();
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

/// Convert a column-major [`DenseMatrix`] into a sorted 0-based [`CsrMatrix`] directly on the
/// GPU (`cusparseDenseToSparse`), retaining all entries with `|A[i, j]| > tol`.
///
/// # Algorithm
///
/// Two-pass count-and-compact GPU conversion:
/// 1. **Count Pass**: one GPU thread per row scans `c = 0..n` and counts entries satisfying
///    `|A[r, c]| > tol`.
/// 2. **Prefix Sum**: reads the length-`m` row counts, builds `row_ptr[0..=m]`, and allocates
///    exact-sized `col_ind` and `values` device buffers of length `nnz`.
/// 3. **Compact Pass**: one GPU thread per row re-scans `c = 0..n` in ascending order, writing
///    surviving `(c, A[r, c])` pairs into `[row_ptr[r], row_ptr[r + 1])`. The resulting CSR
///    matrix is guaranteed to be strictly column-sorted (`is_sorted == true`).
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Column-major dense input matrix ([`DenseMatrix`]) of shape `m × n`.
/// - `tol`: Non-negative drop threshold; entries with `|A[i, j]| ≤ tol` are dropped (pass `0.0`
///   to retain all structurally nonzero entries).
///
/// # Returns
///
/// A new device-resident, row-sorted [`CsrMatrix`] of shape `m × n`.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] if reading back the per-row nonzero counts fails.
/// - [`LibreSparseError::InvalidCsr`] if constructing an empty CSR matrix fails validation.
pub fn dense_to_csr<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    tol: F,
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "dense_to_csr")?;
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 {
        return CsrMatrix::from_host(client, m, n, &vec![0i32; m + 1], &[], &[]);
    }
    let counts_h = client.empty(m * core::mem::size_of::<i32>());
    let counts_arg: BufferArg = unsafe { BufferArg::from_raw_parts(counts_h.clone(), m) };
    let (cnt, dim) = grid_2d_for_threads(m, WORKGROUP_SIZE);
    unsafe {
        dense_count_row_nnz_kernel::launch_unchecked::<F>(
            client,
            cnt.clone(),
            dim,
            a.as_array_arg(),
            counts_arg,
            InputScalar::new(tol, F::elem_type_native()),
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
        dense_compact_csr_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            a.as_array_arg(),
            BufferArg::from_raw_parts(rp_h.clone(), m + 1),
            BufferArg::from_raw_parts(ci_h.clone(), nnz),
            BufferArg::from_raw_parts(val_h.clone(), nnz),
            InputScalar::new(tol, F::elem_type_native()),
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
    re: &[F],
    im: &[F],
    row_counts: &mut [i32],
    tol_sq: InputScalar,
    nrows: u32,
    ncols: u32,
    ld: u32,
) {
    let tol_sq = tol_sq.get::<F>();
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
    re: &[F],
    im: &[F],
    row_ptr: &[i32],
    col_ind: &mut [i32],
    val_re: &mut [F],
    val_im: &mut [F],
    tol_sq: InputScalar,
    nrows: u32,
    ncols: u32,
    ld: u32,
) {
    let tol_sq = tol_sq.get::<F>();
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

/// Convert a column-major [`ComplexDenseMatrix`] into a sorted 0-based [`ComplexCsrMatrix`]
/// directly on the GPU, retaining all entries with complex modulus `|A[i, j]| > tol`.
///
/// # Algorithm
///
/// Uses a two-pass GPU count-and-compact pipeline testing squared modulus
/// `Re(A[r, c])² + Im(A[r, c])² > tol²` (avoiding per-element square roots):
/// 1. Counts surviving entries per row on GPU and computes the `row_ptr` prefix sum.
/// 2. Compacts surviving `(col_ind, val_re, val_im)` triples into strictly ascending column order
///    on GPU.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Column-major complex dense matrix ([`ComplexDenseMatrix`]) of shape `m × n`.
/// - `tol`: Non-negative modulus drop threshold; entries satisfying `|A[i, j]| ≤ tol` are
///   discarded.
///
/// # Returns
///
/// A new device-resident, row-sorted [`ComplexCsrMatrix`] of shape `m × n`.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] if reading back the per-row counts fails.
/// - [`LibreSparseError::InvalidCsr`] if constructing an empty [`ComplexCsrMatrix`] fails.
pub fn zdense_to_csr<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
    tol: F,
) -> Result<ComplexCsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "zdense_to_csr")?;
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 {
        return ComplexCsrMatrix::from_host(client, m, n, &vec![0i32; m + 1], &[], &[]);
    }
    let tol_sq = tol * tol;
    let counts_h = client.empty(m * core::mem::size_of::<i32>());
    let (cnt, dim) = grid_2d_for_threads(m, WORKGROUP_SIZE);
    unsafe {
        zdense_count_row_nnz_kernel::launch_unchecked::<F>(
            client,
            cnt.clone(),
            dim,
            a.re().as_array_arg(),
            a.im().as_array_arg(),
            BufferArg::from_raw_parts(counts_h.clone(), m),
            InputScalar::new(tol_sq, F::elem_type_native()),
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
        zdense_compact_csr_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            a.re().as_array_arg(),
            a.im().as_array_arg(),
            BufferArg::from_raw_parts(rp_h.clone(), m + 1),
            BufferArg::from_raw_parts(ci_h.clone(), nnz),
            BufferArg::from_raw_parts(vr_h.clone(), nnz),
            BufferArg::from_raw_parts(vi_h.clone(), nnz),
            InputScalar::new(tol_sq, F::elem_type_native()),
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
    row_ptr: &[i32],
    values: &[F],
    row_counts: &mut [i32],
    tol: InputScalar,
    nrows: u32,
) {
    let tol = tol.get::<F>();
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
    in_rp: &[i32],
    in_ci: &[i32],
    in_val: &[F],
    out_rp: &[i32],
    out_ci: &mut [i32],
    out_val: &mut [F],
    tol: InputScalar,
    nrows: u32,
) {
    let tol = tol.get::<F>();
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

/// Prune small-magnitude entries from a [`CsrMatrix`] directly on the GPU
/// (`cusparseDpruneCsr2csr`), dropping all entries satisfying `|a_ij| ≤ tol` while preserving
/// existing intra-row column order.
///
/// Useful for dropping numerical cancellation zeros after `csr_geam` / `csr_spgemm`, sparsifying
/// approximate inverse or AMG Galerkin operators, and enforcing drop-tolerance sparsity in
/// iterative preconditioners.
///
/// # Algorithm
///
/// Two-pass count-and-compact GPU filter:
/// 1. **Count Pass**: one GPU thread per row counts entries with `|values[k]| > tol`.
/// 2. **Prefix Sum**: computes the pruned `row_ptr` offsets and allocates exact-sized output
///    `col_ind` and `values` buffers.
/// 3. **Compact Pass**: one GPU thread per row copies surviving `(col_ind, values)` entries in
///    their original relative order, preserving `a.is_sorted()`.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Input device-resident 0-based [`CsrMatrix`] of shape `m × n`.
/// - `tol`: Non-negative pruning threshold; entries with `|a_ij| ≤ tol` are removed (`tol = 0.0`
///   removes exact zeros).
///
/// # Returns
///
/// A new device-resident [`CsrMatrix`] of shape `m × n` containing only entries with
/// `|a_ij| > tol` and a fresh `pattern_id`.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] if reading back the per-row surviving counts fails.
/// - [`LibreSparseError::InvalidCsr`] if constructing an empty [`CsrMatrix`] fails.
pub fn csr_prune<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &CsrMatrix<F>,
    tol: F,
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_prune")?;
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || a.nnz() == 0 {
        return CsrMatrix::from_host(client, m, n, &vec![0i32; m + 1], &[], &[]);
    }
    let counts_h = client.empty(m * core::mem::size_of::<i32>());
    let (cnt, dim) = grid_2d_for_threads(m, WORKGROUP_SIZE);
    unsafe {
        csr_prune_count_kernel::launch_unchecked::<F>(
            client,
            cnt.clone(),
            dim,
            a.row_ptr_arg(),
            a.values_arg(),
            BufferArg::from_raw_parts(counts_h.clone(), m),
            InputScalar::new(tol, F::elem_type_native()),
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
        csr_prune_compact_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            BufferArg::from_raw_parts(rp_h.clone(), m + 1),
            BufferArg::from_raw_parts(ci_h.clone(), out_nnz),
            BufferArg::from_raw_parts(val_h.clone(), out_nnz),
            InputScalar::new(tol, F::elem_type_native()),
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

/// Canonicalize a [`CsrMatrix`] by sorting column indices in strictly ascending order within
/// every row and summing duplicate `(row, col)` entries (`cusparseXcsrsort`).
///
/// # Algorithm
///
/// Expands `a` into a [`CooMatrix`] on GPU via [`csr_to_coo`] and re-assembles it via
/// [`CooMatrix::to_csr`], which performs a deterministic lexicographic radix sort on `(row, col)`
/// keys and merges duplicate coordinates by addition.
///
/// # References
///
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2, `cs_dupl`).
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Input device-resident 0-based [`CsrMatrix`] (possibly unsorted or containing duplicate
///   column indices within rows).
///
/// # Returns
///
/// A canonical, strictly row-sorted [`CsrMatrix`] with no duplicate `(row, col)` entries.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if COO expansion or
///   radix-sorted CSR re-assembly fails.
pub fn csr_sort_indices<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_sort_indices")?;
    let nnz = a.nnz();
    if nnz == 0 {
        return CsrMatrix::from_host(
            client,
            a.nrows(),
            a.ncols(),
            &vec![0i32; a.nrows() + 1],
            &[],
            &[],
        );
    }
    let coo = csr_to_coo(client, a)?;
    coo.to_csr(client)
}

// ============================================================================
// 5. Complex Sparse Completeness: Transpose, GeAM, SpGEMM, CSR64, BSR, 64I Direct
// ============================================================================

#[cube(launch_unchecked)]
fn negate_f_kernel<F: Float + CubeElement>(src: &[F], dst: &mut [F], len: u32) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[tid] = -src[tid];
    }
}

fn zcsr_conjugate<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexCsrMatrix<F>,
) -> Result<ComplexCsrMatrix<F>> {
    let nnz = a.nnz();
    let im_neg = client.empty(nnz.max(1) * core::mem::size_of::<F>());
    if nnz > 0 {
        let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
        unsafe {
            negate_f_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                a.val_im_arg(),
                BufferArg::from_raw_parts(im_neg.clone(), nnz),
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

/// Computes the transpose (`Aᵀ`) or conjugate transpose (`Aᴴ`) of a complex CSR matrix on the GPU.
///
/// Builds a [`CsrTransposePlan`] once for the shared sparsity pattern of `a`, scatters both the
/// real and imaginary value arrays on the device with zero host value round-trips, and—when
/// `conj` is `true`—launches a GPU negation kernel on the transposed imaginary channel to form
/// the Hermitian conjugate transpose `Aᴴ`. The resulting matrix has dimensions `ncols × nrows`
/// with columns sorted in ascending order within every row.
///
/// # References
///
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), §3.4. SIAM.
/// - Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*, Ch. 2. SIAM.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to analyze the transpose plan and launch GPU kernels.
/// - `a`: Input `m × n` device-resident [`ComplexCsrMatrix`].
/// - `conj`: If `false`, computes the unconjugated transpose `Aᵀ`; if `true`, computes the
///   conjugate (Hermitian) transpose `Aᴴ`.
///
/// # Returns
///
/// A new `n × m` [`ComplexCsrMatrix`] holding `Aᵀ` or `Aᴴ` on the device.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidCsr`] if the sparsity pattern of `a` fails transpose-plan analysis.
/// - [`LibreSparseError::DeviceError`] if device memory readback or kernel submission fails.
pub fn zcsr_transpose<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexCsrMatrix<F>,
    conj: bool,
) -> Result<ComplexCsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "zcsr_transpose")?;
    let re_view = CsrMatrix::<F>::from_raw_parts_unchecked(
        a.nrows(),
        a.ncols(),
        a.nnz(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_re_handle().clone(),
    );
    let plan = CsrTransposePlan::analyze(client, &re_view)?;
    let at_re = plan.transpose(client, &re_view)?;
    let im_view = CsrMatrix::<F>::from_raw_parts_with_meta(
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
            negate_f_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                at_im.values_arg(),
                BufferArg::from_raw_parts(neg.clone(), nnz),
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

/// Computes a complex CSR sparse matrix linear combination `C = α A + β B` on the GPU.
///
/// Mirrors cuSPARSE `cusparseZcsrgeam2` for split-SoA [`ComplexCsrMatrix`] operands. Zero-copy
/// real [`CsrMatrix`] views over the real and imaginary value buffers of `a` and `b` are combined
/// via six GPU [`csr_geam`] passes:
///
/// - `C_re = (α_re A_re − α_im A_im) + (β_re B_re − β_im B_im)`
/// - `C_im = (α_re A_im + α_im A_re) + (β_re B_im + β_im B_re)`
///
/// Because `A_re` and `A_im` share an identical sparsity pattern (and likewise `B_re` and `B_im`),
/// both output channels share the exact same union sparsity structure.
///
/// # References
///
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), §3.4. SIAM.
/// - Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*, Ch. 2. SIAM.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to execute GPU merge-addition kernels.
/// - `alpha`: Complex scalar multiplier `α` applied to `a`.
/// - `a`: First `m × n` device-resident [`ComplexCsrMatrix`].
/// - `beta`: Complex scalar multiplier `β` applied to `b`.
/// - `b`: Second `m × n` device-resident [`ComplexCsrMatrix`].
///
/// # Returns
///
/// A new `m × n` [`ComplexCsrMatrix`] containing `α A + β B` with sorted column indices per row.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` and `b` do not have the same row and column
///   dimensions.
/// - [`LibreSparseError::InvalidCsr`] if either input matrix fails CSR validation during merge.
/// - [`LibreSparseError::DeviceError`] if device memory allocation or readback fails.
pub fn zcsr_geam<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix<F>,
    beta: Complex<F>,
    b: &ComplexCsrMatrix<F>,
) -> Result<ComplexCsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "zcsr_geam")?;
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

    let a_re_csr = CsrMatrix::<F>::from_raw_parts_unchecked(
        m,
        n,
        a.nnz(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_re_handle().clone(),
    );
    let a_im_csr = CsrMatrix::<F>::from_raw_parts_unchecked(
        m,
        n,
        a.nnz(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_im_handle().clone(),
    );
    let b_re_csr = CsrMatrix::<F>::from_raw_parts_unchecked(
        m,
        n,
        b.nnz(),
        b.row_ptr_handle().clone(),
        b.col_ind_handle().clone(),
        b.val_re_handle().clone(),
    );
    let b_im_csr = CsrMatrix::<F>::from_raw_parts_unchecked(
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

/// Computes the sparse matrix-matrix product `C = A B` for complex CSR matrices on the GPU.
///
/// Mirrors cuSPARSE complex `cusparseSpGEMM` using Gauss's 3M complex multiplication identity
/// over zero-copy real [`CsrMatrix`] views of the split `(re, im)` buffers:
///
/// 1. `M₁ = A_re B_re`, `M₂ = A_im B_im`, and `M₃ = (A_re + A_im)(B_re + B_im)` via three GPU
///    [`csr_spgemm`] calls (reducing four sparse products to three).
/// 2. `C_re = M₁ − M₂` and `C_im = M₃ − (M₁ + M₂)` via five GPU [`csr_geam`] calls.
///
/// Keeping each kernel on real-valued buffers stays well within WebGPU's per-shader storage-buffer
/// binding limits while inheriting the full two-phase GPU hash SpGEMM throughput. Because the
/// real and imaginary channels of `a` (and `b`) share identical sparsity patterns, `C_re` and
/// `C_im` automatically share the exact same output CSR structure.
///
/// # References
///
/// - Gustavson, F. G. (1978). Two fast algorithms for sparse matrices: multiplication and permuted
///   transposition. *ACM Transactions on Mathematical Software*, 4(3), 250–269.
/// - Nagasaka, Y., Matsuoka, S., Azad, A., & Buluç, A. (2018). High-performance sparse
///   matrix-matrix products on Intel KNL and multicore architectures / GPU hash SpGEMM.
/// - Higham, N. J. (1992). Stability of a method for multiplying complex matrices with three real
///   matrix multiplications. *SIAM Journal on Matrix Analysis and Applications*, 13(3), 681–687.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to run the GPU SpGEMM and GeAM passes.
/// - `a`: Left-hand `m × k` device-resident [`ComplexCsrMatrix`].
/// - `b`: Right-hand `k × n` device-resident [`ComplexCsrMatrix`].
///
/// # Returns
///
/// A new `m × n` [`ComplexCsrMatrix`] storing `A B` on the device with sorted column indices per
/// row.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a.ncols() != b.nrows()`.
/// - [`LibreSparseError::InvalidCsr`] if an intermediate sparse product or addition fails CSR
///   validation.
/// - [`LibreSparseError::DeviceError`] if GPU allocation or buffer readback fails.
pub fn zcsr_spgemm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexCsrMatrix<F>,
    b: &ComplexCsrMatrix<F>,
) -> Result<ComplexCsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "zcsr_spgemm")?;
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

    let a_re = CsrMatrix::<F>::from_raw_parts_unchecked(
        m,
        k,
        a.nnz(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_re_handle().clone(),
    );
    let a_im = CsrMatrix::<F>::from_raw_parts_unchecked(
        m,
        k,
        a.nnz(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        a.val_im_handle().clone(),
    );
    let b_re = CsrMatrix::<F>::from_raw_parts_unchecked(
        k,
        n,
        b.nnz(),
        b.row_ptr_handle().clone(),
        b.col_ind_handle().clone(),
        b.val_re_handle().clone(),
    );
    let b_im = CsrMatrix::<F>::from_raw_parts_unchecked(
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

/// Device-resident 64-bit-index complex Compressed Sparse Row (CSR) matrix.
///
/// Stores the sparsity pattern and real values in a [`CsrMatrix64`] (using portable `(lo, hi)`
/// `u32`-limb `i64` index arrays that work identically on CUDA, ROCm/HIP, Vulkan, Metal, and
/// WebGPU/WGSL) paired with a separate device buffer for the imaginary values (split-SoA layout).
/// Each complex entry `A[i, j] = re + i im` shares the exact same row-pointer and column-index
/// arrays across both channels.
///
/// # Common Use Cases
///
/// - Large-scale frequency-domain electromagnetics (Maxwell / Helmholtz), acoustics, and
///   quantum-mechanical Hamiltonians whose dimensions or non-zero counts exceed 32-bit `i32`
///   indexing (`nnz > 2³¹ − 1`).
/// - Interoperability with `CUSPARSE_INDEX_64I`, PETSc 64-bit complex indices, and SciPy
///   `int64` CSR arrays without premature index narrowing.
/// - Feeding 64-bit complex SpMV ([`zcsr_spmv_i64`]), SpMM ([`zcsr_spmm_i64`]), triangular solves
///   ([`zcsr_sptrsv_i64`], [`zcsr_spsm_i64`]), and 64-bit complex direct solvers
///   ([`ComplexSparseCholesky64`], [`ComplexSparseLdlt64`], [`ComplexSparseLu64`],
///   [`ComplexSparseQr64`]).
///
/// # References
///
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), §3.4. SIAM.
/// - Duff, I. S., Grimes, R. G., & Lewis, J. G. (1989). Sparse matrix test problems. *ACM
///   Transactions on Mathematical Software*, 15(1), 1–14.
/// - Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*, Ch. 2. SIAM.
pub struct ComplexCsrMatrix64<F: Float + CubeElement> {
    re_csr: CsrMatrix64<F>,
    val_im: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexCsrMatrix64<F> {
    /// Validates and uploads a 0-based 64-bit complex CSR matrix from host slices to the GPU.
    ///
    /// Deinterleaves `values` into contiguous real and imaginary arrays, validates the CSR
    /// structure (`row_ptr` length `nrows + 1`, non-decreasing offsets starting at `0`, ending at
    /// `nnz`, and all column indices in `0..ncols`) via [`CsrMatrix64::from_host`], and uploads
    /// both index limbs and split `(re, im)` buffers to device memory.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to allocate and populate device buffers.
    /// - `nrows`: Number of rows `m`.
    /// - `ncols`: Number of columns `n`.
    /// - `row_ptr`: Row-pointer slice of length `nrows + 1` with 64-bit offsets (`row_ptr[0] == 0`,
    ///   `row_ptr[nrows] == nnz`).
    /// - `col_ind`: Column-index slice of length `nnz` with 0-based `i64` column indices in
    ///   `0..ncols`.
    /// - `values`: Complex non-zero values of length `nnz` aligned with `col_ind`.
    ///
    /// # Returns
    ///
    /// A newly uploaded device-resident [`ComplexCsrMatrix64`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr`, `col_ind`, or `values` have inconsistent
    ///   lengths, non-monotonic row pointers, or out-of-range column indices.
    pub fn from_host(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i64],
        col_ind: &[i64],
        values: &[Complex<F>],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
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

    /// Promotes a 32-bit [`ComplexCsrMatrix`] into a 64-bit [`ComplexCsrMatrix64`].
    ///
    /// Reads the 32-bit CSR structure and complex values from the device, widens `row_ptr` and
    /// `col_ind` from `i32` to `i64`, and uploads the resulting 64-bit complex CSR matrix.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used for device transfer.
    /// - `a`: Source 32-bit device-resident [`ComplexCsrMatrix`].
    ///
    /// # Returns
    ///
    /// A [`ComplexCsrMatrix64`] representing the exact same matrix with 64-bit indices.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if validation of the promoted CSR arrays fails.
    /// - [`LibreSparseError::DeviceError`] if reading back `a` from the device fails.
    pub fn from_complex_csr32(client: &Client, a: &ComplexCsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_complex_csr32")?;
        let (rp, ci, vals) = a.to_host(client)?;
        let rp64: Vec<i64> = rp.into_iter().map(i64::from).collect();
        let ci64: Vec<i64> = ci.into_iter().map(i64::from).collect();
        Self::from_host(client, a.nrows(), a.ncols(), &rp64, &ci64, &vals)
    }

    /// Narrows this [`ComplexCsrMatrix64`] into a 32-bit [`ComplexCsrMatrix`] when all indices
    /// fit in `i32`.
    ///
    /// Narrows the `row_ptr` and `col_ind` buffers via [`CsrMatrix64::to_csr32`] and shares the
    /// existing device-resident imaginary value handle zero-copy.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to narrow the index buffers.
    ///
    /// # Returns
    ///
    /// A 32-bit [`ComplexCsrMatrix`] with identical dimensions, pattern, and complex entries.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `nrows`, `ncols`, `nnz`, or any stored row pointer
    ///   or column index exceeds `i32::MAX`.
    /// - [`LibreSparseError::DeviceError`] if device readback during index narrowing fails.
    pub fn to_complex_csr32(&self, client: &Client) -> Result<ComplexCsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_complex_csr32")?;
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

    /// Returns the number of rows `m` in the matrix.
    ///
    /// # Returns
    ///
    /// Row count `nrows`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.re_csr.nrows()
    }

    /// Returns the number of columns `n` in the matrix.
    ///
    /// # Returns
    ///
    /// Column count `ncols`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.re_csr.ncols()
    }

    /// Returns the number of stored non-zero entries `nnz`.
    ///
    /// # Returns
    ///
    /// Total stored non-zero count `nnz`.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.re_csr.nnz()
    }

    /// Returns the unique sparsity-pattern identifier associated with this matrix.
    ///
    /// Used by 64-bit complex direct solvers ([`ComplexSparseCholesky64`],
    /// [`ComplexSparseLdlt64`], [`ComplexSparseLu64`], [`ComplexSparseQr64`]) to verify that
    /// repeated numerical factorizations share the analyzed sparsity pattern without re-narrowing
    /// index buffers.
    ///
    /// # Returns
    ///
    /// The `u64` pattern identifier inherited from the underlying [`CsrMatrix64`].
    #[inline]
    pub fn pattern_id(&self) -> u64 {
        self.re_csr.pattern_id()
    }

    /// Returns a borrow of the underlying real-channel [`CsrMatrix64`].
    ///
    /// Provides zero-copy access to the 64-bit CSR structure and real-part values, for instance
    /// when calling real 64-bit analysis or inspection utilities.
    ///
    /// # Returns
    ///
    /// A shared reference `&CsrMatrix64<R, F>` to the real channel.
    #[inline]
    pub fn re_csr64(&self) -> &CsrMatrix64<F> {
        &self.re_csr
    }

    #[inline]
    pub(crate) fn im_csr64(&self) -> CsrMatrix64<F> {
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

    /// Downloads `(row_ptr, col_ind, values)` from device memory back to the host.
    ///
    /// Reads the 64-bit row pointers, column indices, and real values from the underlying
    /// [`CsrMatrix64`], reads the imaginary value buffer, and re-interleaves them into a
    /// `Vec<Complex<F>>`.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to read back the device buffers.
    ///
    /// # Returns
    ///
    /// A tuple `(row_ptr, col_ind, values)` of host vectors with lengths `nrows + 1`, `nnz`, and
    /// `nnz` respectively.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if reading back the real or imaginary buffers from the
    ///   device fails.
    pub fn to_host(&self, client: &Client) -> Result<ComplexSparseHost<F, i64>> {
        crate::context::require_float_support::<F>(client, "to_host")?;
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

/// Computes 64-bit-index complex CSR sparse matrix-vector multiplication on the GPU:
/// `y ← α op(A) x + β y`.
///
/// Evaluates the complex product via four 64-bit real [`crate::csr64::csr_spmv_op_i64`] passes
/// over the split `(re, im)` channels of `a` and `x` (applying complex conjugation to `A_im` when
/// `op` is [`ComplexOp::ConjTrans`]), followed by a single fused GPU
/// complex `zaxpby` combine pass into `y`. When `β == 0`, existing contents of `y` (including
/// `NaN` / `Inf`) are overwritten without being read.
///
/// # References
///
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), §3.4. SIAM.
/// - Bell, N., & Garland, M. (2009). Implementing sparse matrix-vector multiplication on
///   throughput-oriented processors. *SC '09*. ACM.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch the 64-bit SpMV and combine kernels.
/// - `op`: Complex operator modifier ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
///   [`ComplexOp::ConjTrans`]).
/// - `alpha`: Complex scalar multiplier `α`.
/// - `a`: Device-resident 64-bit [`ComplexCsrMatrix64`].
/// - `x`: Input complex device vector of length `a.ncols()` (non-transposed) or `a.nrows()`
///   (transposed / conjugate-transposed).
/// - `beta`: Complex scalar multiplier `β` applied to the prior contents of `y`.
/// - `y`: In/out complex device vector of length `a.nrows()` (non-transposed) or `a.ncols()`
///   (transposed / conjugate-transposed).
///
/// # Returns
///
/// `Ok(())` on successful GPU execution; the result is written in-place into `y`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `x` or `y` does not match the dimensions of
///   `op(A)`.
/// - [`LibreSparseError::DeviceError`] if a 64-bit SpMV pass fails on the device.
pub fn zcsr_spmv_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix64<F>,
    x: &ComplexDeviceVec<F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsr_spmv_i64")?;
    let trans = op.transpose();
    let sa = if op.is_conj() {
        F::new(-1.0)
    } else {
        F::new(1.0)
    };
    let a_re = a.re_csr64();
    let a_im = a.im_csr64();
    let mut pr = DeviceVec::<F>::zeros(client, y.len());
    let mut pi = DeviceVec::<F>::zeros(client, y.len());
    crate::csr64::csr_spmv_op_i64(
        client,
        trans,
        F::new(1.0),
        a_re,
        x.re(),
        F::new(0.0),
        &mut pr,
    )?;
    crate::csr64::csr_spmv_op_i64(client, trans, -sa, &a_im, x.im(), F::new(1.0), &mut pr)?;
    crate::csr64::csr_spmv_op_i64(
        client,
        trans,
        F::new(1.0),
        a_re,
        x.im(),
        F::new(0.0),
        &mut pi,
    )?;
    crate::csr64::csr_spmv_op_i64(client, trans, sa, &a_im, x.re(), F::new(1.0), &mut pi)?;

    let (cnt, dim) = grid_2d_for_threads(y.len().max(1), WORKGROUP_SIZE);
    if !y.is_empty() {
        unsafe {
            zaxpby_raw_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                pr.as_arg(),
                pi.as_arg(),
                y.re().as_arg(),
                y.im().as_arg(),
                InputScalar::new(alpha.re, F::elem_type_native()),
                InputScalar::new(alpha.im, F::elem_type_native()),
                InputScalar::new(beta.re, F::elem_type_native()),
                InputScalar::new(beta.im, F::elem_type_native()),
                y.len() as u32,
                beta.re == F::new(0.0) && beta.im == F::new(0.0),
            );
        }
    }
    Ok(())
}

/// Computes 64-bit-index complex CSR sparse-dense matrix multiplication on the GPU:
/// `C ← α op(A) B + β C`.
///
/// Evaluates the complex product via four 64-bit real [`crate::csr64::csr_spmm_i64`] passes over
/// the split `(re, im)` channels of `a` and column-major dense `b` (conjugating `A_im` when `op`
/// is [`ComplexOp::ConjTrans`]), followed by a fused GPU complex
/// `zaxpby` combine pass into `c`. When `β == 0`, prior entries of `c` are overwritten without
/// being read, avoiding `0 · NaN` contamination.
///
/// # References
///
/// - Gale, T., Zaharia, M., Young, C., & Elsen, E. (2020). Sparse GPU kernels for deep learning.
///   *SC '20*. IEEE.
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), §3.4. SIAM.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch the 64-bit SpMM and combine kernels.
/// - `op`: Complex operator modifier ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
///   [`ComplexOp::ConjTrans`]).
/// - `alpha`: Complex scalar multiplier `α`.
/// - `a`: Device-resident 64-bit [`ComplexCsrMatrix64`].
/// - `b`: Input column-major [`ComplexDenseMatrix`] with row count matching the column count of
///   `op(A)` and `k` right-hand-side columns.
/// - `beta`: Complex scalar multiplier `β` applied to the prior contents of `c`.
/// - `c`: In/out column-major [`ComplexDenseMatrix`] with row count matching the row count of
///   `op(A)` and `k` columns.
///
/// # Returns
///
/// `Ok(())` on successful GPU execution; the result is written in-place into `c`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `b` or `c` has incompatible dimensions with
///   `op(A)` or with each other.
/// - [`LibreSparseError::DeviceError`] if a 64-bit SpMM pass fails on the device.
pub fn zcsr_spmm_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix64<F>,
    b: &ComplexDenseMatrix<F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsr_spmm_i64")?;
    let trans = op.transpose();
    let sa = if op.is_conj() {
        F::new(-1.0)
    } else {
        F::new(1.0)
    };
    let a_re = a.re_csr64();
    let a_im = a.im_csr64();
    let mut pr = DenseMatrix::<F>::zeros(client, c.nrows(), c.ncols());
    let mut pi = DenseMatrix::<F>::zeros(client, c.nrows(), c.ncols());
    crate::csr64::csr_spmm_i64(
        client,
        trans,
        F::new(1.0),
        a_re,
        b.re(),
        F::new(0.0),
        &mut pr,
    )?;
    crate::csr64::csr_spmm_i64(client, trans, -sa, &a_im, b.im(), F::new(1.0), &mut pr)?;
    crate::csr64::csr_spmm_i64(
        client,
        trans,
        F::new(1.0),
        a_re,
        b.im(),
        F::new(0.0),
        &mut pi,
    )?;
    crate::csr64::csr_spmm_i64(client, trans, sa, &a_im, b.re(), F::new(1.0), &mut pi)?;

    let total = c.nrows() * c.ncols();
    if total > 0 {
        let (cnt, dim) = grid_2d_for_threads(total, WORKGROUP_SIZE);
        unsafe {
            zaxpby_dense_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                pr.as_array_arg(),
                pi.as_array_arg(),
                c.re().as_array_arg(),
                c.im().as_array_arg(),
                InputScalar::new(alpha.re, F::elem_type_native()),
                InputScalar::new(alpha.im, F::elem_type_native()),
                InputScalar::new(beta.re, F::elem_type_native()),
                InputScalar::new(beta.im, F::elem_type_native()),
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
    p_re: &[F],
    p_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    ar: InputScalar,
    ai: InputScalar,
    br: InputScalar,
    bi: InputScalar,
    nrows: u32,
    ncols: u32,
    ldp: u32,
    ldc: u32,
    #[comptime] beta_is_zero: bool,
) {
    let ar = ar.get::<F>();
    let ai = ai.get::<F>();
    let br = br.get::<F>();
    let bi = bi.get::<F>();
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

/// Solves a 64-bit-index complex sparse triangular linear system `T x = b` on the GPU.
///
/// Narrows `a` into a 32-bit [`ComplexCsrMatrix`] (sharing its device-resident imaginary value
/// buffer zero-copy), constructs a level-scheduled [`CsrTriangularAnalysis`] with the triangle
/// orientation `analysis.uplo`, and dispatches [`crate::complex::zcsr_sptrsv`].
///
/// # References
///
/// - Naumov, M. (2011). Parallel solution of sparse triangular linear systems in the
///   preconditioned iterative methods on the GPU. NVIDIA Technical Report NVR-2011-001.
/// - Liu, W., Li, A., Hogg, J. D., Duff, I. S., & Vinter, B. (2016). A synchronization-free
///   algorithm for parallel sparse triangular solves. *Euro-Par 2016*, LNCS 9833, 617–630.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used for narrowing, level scheduling, and solving.
/// - `analysis`: Precomputed [`CsrTriangularAnalysis64`] providing the triangle orientation
///   ([`Uplo::Lower`] or [`Uplo::Upper`]).
/// - `a`: Square `n × n` device-resident 64-bit [`ComplexCsrMatrix64`] containing the triangular
///   factor `T`.
/// - `diag`: Diagonal treatment ([`Diag::NonUnit`] uses the stored diagonal; [`Diag::Unit`]
///   treats the diagonal as `1 + 0i`).
/// - `b`: Right-hand-side [`ComplexDeviceVec`] of length `n`.
/// - `x`: Output [`ComplexDeviceVec`] of length `n` receiving the solution `T⁻¹ b`.
///
/// # Returns
///
/// `Ok(())` on success; the solution vector is written into `x`.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidCsr`] if `a` is not square or any index in `a` exceeds `i32::MAX`.
/// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` does not have length `n`.
/// - [`LibreSparseError::SingularMatrix`] if `diag` is [`Diag::NonUnit`] and a zero diagonal
///   entry is encountered.
/// - [`LibreSparseError::DeviceError`] if device readback or kernel submission fails.
pub fn zcsr_sptrsv_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    analysis: &CsrTriangularAnalysis64,
    a: &ComplexCsrMatrix64<F>,
    diag: Diag,
    b: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsr_sptrsv_i64")?;
    let a32 = a.to_complex_csr32(client)?;
    let a32_ana = CsrTriangularAnalysis::analyze_complex_csr(client, &a32, analysis.uplo)?;
    crate::complex::zcsr_sptrsv(client, &a32_ana, diag, &a32, b, x)
}

/// Solves a 64-bit-index complex sparse triangular system with multiple dense right-hand sides
/// on the GPU: `T X = α B`.
///
/// Narrows `a` into a 32-bit [`ComplexCsrMatrix`] (sharing its imaginary value buffer zero-copy),
/// builds the level-scheduled [`CsrTriangularAnalysis`] using `analysis.uplo`, and delegates to
/// [`zcsr_spsm`] to solve all `k` right-hand sides in parallel across each dependency level.
///
/// # References
///
/// - Naumov, M. (2011). Parallel solution of sparse triangular linear systems in the
///   preconditioned iterative methods on the GPU. NVIDIA Technical Report NVR-2011-001.
/// - Liu, W., Li, A., Hogg, J. D., Duff, I. S., & Vinter, B. (2016). A synchronization-free
///   algorithm for parallel sparse triangular solves. *Euro-Par 2016*, LNCS 9833, 617–630.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used for narrowing, level scheduling, and solving.
/// - `analysis`: Precomputed [`CsrTriangularAnalysis64`] providing the triangle orientation
///   ([`Uplo::Lower`] or [`Uplo::Upper`]).
/// - `a`: Square `n × n` device-resident 64-bit [`ComplexCsrMatrix64`] containing the triangular
///   factor `T`.
/// - `diag`: Diagonal treatment ([`Diag::NonUnit`] or [`Diag::Unit`]).
/// - `alpha`: Complex scalar multiplier `α` applied to `b` prior to triangular substitution.
/// - `b`: Input `n × k` column-major [`ComplexDenseMatrix`] of right-hand sides.
/// - `x`: Output `n × k` column-major [`ComplexDenseMatrix`] receiving `α T⁻¹ B`.
///
/// # Returns
///
/// `Ok(())` on success; the solution columns are written into `x`.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidCsr`] if `a` is not square or any index in `a` exceeds `i32::MAX`.
/// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` has dimensions incompatible with `a`
///   or with each other.
/// - [`LibreSparseError::SingularMatrix`] if `diag` is [`Diag::NonUnit`] and a zero diagonal
///   entry is encountered.
/// - [`LibreSparseError::DeviceError`] if device readback or kernel submission fails.
pub fn zcsr_spsm_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    analysis: &CsrTriangularAnalysis64,
    a: &ComplexCsrMatrix64<F>,
    diag: Diag,
    alpha: Complex<F>,
    b: &ComplexDenseMatrix<F>,
    x: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsr_spsm_i64")?;
    let a32 = a.to_complex_csr32(client)?;
    let a32_ana = CsrTriangularAnalysis::analyze_complex_csr(client, &a32, analysis.uplo)?;
    zcsr_spsm(client, &a32_ana, &a32, diag, alpha, b, x)
}

/// Device-resident complex Block-Sparse Row (BSR) matrix with dense `block_size × block_size`
/// row-major blocks.
///
/// Stores the real and imaginary components in paired [`BsrMatrix`] instances (split-SoA layout),
/// where each stored non-zero block `b ∈ 0..nnzb` represents a dense `block_size × block_size`
/// complex submatrix indexed in row-major order. Sharing block-level sparsity reduces index
/// storage by a factor of `block_size²` relative to scalar CSR and improves cache / register
/// reuse in GPU block kernels.
///
/// # Common Use Cases
///
/// - Frequency-domain vector-field finite-element discretizations (time-harmonic Maxwell and
///   elastic-wave Helmholtz equations) with multiple coupled complex degrees of freedom per node.
/// - Multi-orbital quantum tight-binding, Green's-function, and Bethe–Salpeter Hamiltonians.
/// - Multi-port RF / photonic circuit and coupled-waveguide simulations.
///
/// # References
///
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), §3.4. SIAM.
/// - Vuduc, R., Demmel, J. W., & Yelick, K. A. (2005). OSKI: A library of automatically tuned
///   sparse matrix kernels. *Journal of Physics: Conference Series*, 16, 521–530.
pub struct ComplexBsrMatrix<F: Float + CubeElement> {
    re_bsr: BsrMatrix<F>,
    im_bsr: BsrMatrix<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexBsrMatrix<F> {
    /// Validates and uploads a 0-based complex BSR matrix from host slices to the GPU.
    ///
    /// Deinterleaves `values` into separate real and imaginary block arrays and validates the
    /// block-row pointers, block-column indices, and block-value length (`nnzb * block_size²`)
    /// via [`BsrMatrix::from_host`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to allocate and populate device buffers.
    /// - `mb`: Number of block rows (`nrows = mb * block_size`).
    /// - `nb`: Number of block columns (`ncols = nb * block_size`).
    /// - `block_size`: Dimension `d ≥ 1` of each square `d × d` dense block.
    /// - `row_ptr`: Block-row pointer slice of length `mb + 1` (`row_ptr[0] == 0`,
    ///   `row_ptr[mb] == nnzb`).
    /// - `col_ind`: Block-column index slice of length `nnzb` with 0-based indices in `0..nb`.
    /// - `values`: Complex block entries of length `nnzb * block_size * block_size` stored in
    ///   row-major order within each block.
    ///
    /// # Returns
    ///
    /// A newly uploaded device-resident [`ComplexBsrMatrix`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `block_size == 0`, `row_ptr` is non-monotonic or has
    ///   invalid length, any block-column index is out of `0..nb`, or `values.len()` does not
    ///   equal `nnzb * block_size * block_size`.
    pub fn from_host(
        client: &Client,
        mb: usize,
        nb: usize,
        block_size: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[Complex<F>],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
        let vr: Vec<F> = values.iter().map(|z| z.re).collect();
        let vi: Vec<F> = values.iter().map(|z| z.im).collect();
        let re_bsr = BsrMatrix::from_host(client, mb, nb, block_size, row_ptr, col_ind, &vr)?;
        let im_bsr = BsrMatrix::from_host(client, mb, nb, block_size, row_ptr, col_ind, &vi)?;
        Ok(Self { re_bsr, im_bsr })
    }

    /// Returns the total scalar row count `mb * block_size`.
    ///
    /// # Returns
    ///
    /// Number of scalar rows `nrows`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.re_bsr.nrows()
    }

    /// Returns the total scalar column count `nb * block_size`.
    ///
    /// # Returns
    ///
    /// Number of scalar columns `ncols`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.re_bsr.ncols()
    }

    /// Returns the square dense block dimension `block_size`.
    ///
    /// # Returns
    ///
    /// Block size `d` (each stored block has `d × d` complex entries).
    #[inline]
    pub fn block_size(&self) -> usize {
        self.re_bsr.block_size()
    }

    /// Returns the number of stored non-zero blocks `nnzb`.
    ///
    /// # Returns
    ///
    /// Total non-zero block count `nnzb`.
    #[inline]
    pub fn nnzb(&self) -> usize {
        self.re_bsr.nnzb()
    }

    /// Downloads `(row_ptr, col_ind, values)` from device memory back to the host.
    ///
    /// Reads the block-row pointers, block-column indices, and split real/imaginary block arrays
    /// from the device and re-interleaves them into `Vec<Complex<F>>`.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to read back the device buffers.
    ///
    /// # Returns
    ///
    /// A tuple `(row_ptr, col_ind, values)` with lengths `mb + 1`, `nnzb`, and
    /// `nnzb * block_size * block_size` respectively.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if reading back either the real or imaginary BSR
    ///   channel from the device fails.
    pub fn to_host(&self, client: &Client) -> Result<ComplexSparseHost<F>> {
        crate::context::require_float_support::<F>(client, "to_host")?;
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

/// Computes complex Block-Sparse Row (BSR) sparse matrix-vector multiplication on the GPU:
/// `y ← α op(A) x + β y`.
///
/// Evaluates the complex block product via four real [`crate::bsr::bsr_spmv_op`] passes over
/// the split `(re, im)` [`BsrMatrix`] channels (conjugating `A_im` when `op` is
/// [`ComplexOp::ConjTrans`]), followed by a fused GPU complex `zaxpby`
/// combine pass into `y`. When `β == 0`, prior entries of `y` are overwritten without being read.
///
/// # References
///
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), §3.4. SIAM.
/// - Vuduc, R., Demmel, J. W., & Yelick, K. A. (2005). OSKI: A library of automatically tuned
///   sparse matrix kernels. *Journal of Physics: Conference Series*, 16, 521–530.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch the GPU BSR SpMV and combine kernels.
/// - `op`: Complex operator modifier ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
///   [`ComplexOp::ConjTrans`]).
/// - `alpha`: Complex scalar multiplier `α`.
/// - `a`: Device-resident [`ComplexBsrMatrix`].
/// - `x`: Input [`ComplexDeviceVec`] of length `a.ncols()` (non-transposed) or `a.nrows()`
///   (transposed / conjugate-transposed).
/// - `beta`: Complex scalar multiplier `β` applied to the prior contents of `y`.
/// - `y`: In/out [`ComplexDeviceVec`] of length `a.nrows()` (non-transposed) or `a.ncols()`
///   (transposed / conjugate-transposed).
///
/// # Returns
///
/// `Ok(())` on successful GPU execution; the result is written in-place into `y`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `x` or `y` has incompatible length with `op(A)`.
/// - [`LibreSparseError::DeviceError`] if a real BSR SpMV pass fails on the device.
pub fn zbsr_spmv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexBsrMatrix<F>,
    x: &ComplexDeviceVec<F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zbsr_spmv")?;
    let trans = op.transpose();
    let sa = if op.is_conj() {
        F::new(-1.0)
    } else {
        F::new(1.0)
    };
    let mut pr = DeviceVec::<F>::zeros(client, y.len());
    let mut pi = DeviceVec::<F>::zeros(client, y.len());
    crate::bsr::bsr_spmv_op(
        client,
        trans,
        F::new(1.0),
        &a.re_bsr,
        x.re(),
        F::new(0.0),
        &mut pr,
    )?;
    crate::bsr::bsr_spmv_op(client, trans, -sa, &a.im_bsr, x.im(), F::new(1.0), &mut pr)?;
    crate::bsr::bsr_spmv_op(
        client,
        trans,
        F::new(1.0),
        &a.re_bsr,
        x.im(),
        F::new(0.0),
        &mut pi,
    )?;
    crate::bsr::bsr_spmv_op(client, trans, sa, &a.im_bsr, x.re(), F::new(1.0), &mut pi)?;

    if !y.is_empty() {
        let (cnt, dim) = grid_2d_for_threads(y.len(), WORKGROUP_SIZE);
        unsafe {
            zaxpby_raw_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                pr.as_arg(),
                pi.as_arg(),
                y.re().as_arg(),
                y.im().as_arg(),
                InputScalar::new(alpha.re, F::elem_type_native()),
                InputScalar::new(alpha.im, F::elem_type_native()),
                InputScalar::new(beta.re, F::elem_type_native()),
                InputScalar::new(beta.im, F::elem_type_native()),
                y.len() as u32,
                beta.re == F::new(0.0) && beta.im == F::new(0.0),
            );
        }
    }
    Ok(())
}

/// Computes complex Block-Sparse Row (BSR) sparse-dense matrix multiplication on the GPU:
/// `C ← α op(A) B + β C`.
///
/// Evaluates the complex block product via four real [`crate::bsr::bsr_spmm`] passes over the
/// split `(re, im)` [`BsrMatrix`] channels and column-major dense `b` (conjugating `A_im` when
/// `op` is [`ComplexOp::ConjTrans`]), followed by a fused GPU complex
/// `zaxpby` combine pass into `c`. When `β == 0`, prior entries of `c` are overwritten without
/// being read.
///
/// # References
///
/// - Gale, T., Zaharia, M., Young, C., & Elsen, E. (2020). Sparse GPU kernels for deep learning.
///   *SC '20*. IEEE.
/// - Vuduc, R., Demmel, J. W., & Yelick, K. A. (2005). OSKI: A library of automatically tuned
///   sparse matrix kernels. *Journal of Physics: Conference Series*, 16, 521–530.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch the GPU BSR SpMM and combine kernels.
/// - `op`: Complex operator modifier ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
///   [`ComplexOp::ConjTrans`]).
/// - `alpha`: Complex scalar multiplier `α`.
/// - `a`: Device-resident [`ComplexBsrMatrix`].
/// - `b`: Input column-major [`ComplexDenseMatrix`] with row count matching the column count of
///   `op(A)` and `k` right-hand-side columns.
/// - `beta`: Complex scalar multiplier `β` applied to the prior contents of `c`.
/// - `c`: In/out column-major [`ComplexDenseMatrix`] with row count matching the row count of
///   `op(A)` and `k` columns.
///
/// # Returns
///
/// `Ok(())` on successful GPU execution; the result is written in-place into `c`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `b` or `c` has dimensions incompatible with
///   `op(A)` or with each other.
/// - [`LibreSparseError::DeviceError`] if a real BSR SpMM pass fails on the device.
pub fn zbsr_spmm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexBsrMatrix<F>,
    b: &ComplexDenseMatrix<F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zbsr_spmm")?;
    let trans = op.transpose();
    let sa = if op.is_conj() {
        F::new(-1.0)
    } else {
        F::new(1.0)
    };
    let mut pr = DenseMatrix::<F>::zeros(client, c.nrows(), c.ncols());
    let mut pi = DenseMatrix::<F>::zeros(client, c.nrows(), c.ncols());
    crate::bsr::bsr_spmm(
        client,
        trans,
        F::new(1.0),
        &a.re_bsr,
        b.re(),
        F::new(0.0),
        &mut pr,
    )?;
    crate::bsr::bsr_spmm(client, trans, -sa, &a.im_bsr, b.im(), F::new(1.0), &mut pr)?;
    crate::bsr::bsr_spmm(
        client,
        trans,
        F::new(1.0),
        &a.re_bsr,
        b.im(),
        F::new(0.0),
        &mut pi,
    )?;
    crate::bsr::bsr_spmm(client, trans, sa, &a.im_bsr, b.re(), F::new(1.0), &mut pi)?;

    let total = c.nrows() * c.ncols();
    if total > 0 {
        let (cnt, dim) = grid_2d_for_threads(total, WORKGROUP_SIZE);
        unsafe {
            zaxpby_dense_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                pr.as_array_arg(),
                pi.as_array_arg(),
                c.re().as_array_arg(),
                c.im().as_array_arg(),
                InputScalar::new(alpha.re, F::elem_type_native()),
                InputScalar::new(alpha.im, F::elem_type_native()),
                InputScalar::new(beta.re, F::elem_type_native()),
                InputScalar::new(beta.im, F::elem_type_native()),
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

/// 64-bit-index complex Hermitian positive-definite (HPD) sparse Cholesky solver (`P A Pᵀ = L Lᴴ`).
///
/// Wraps [`ComplexSparseCholesky`] for [`ComplexCsrMatrix64`] inputs. During
/// [`analyze_csr64`](Self::analyze_csr64), the 64-bit sparsity pattern is narrowed once to 32-bit
/// CSR indices, cached alongside the matrix's `pattern_id`, and symbolically analyzed (fill-reducing
/// ordering, elimination tree, and supernodal / multifrontal structure). Subsequent calls to
/// [`factorize`](Self::factorize) verify `a.pattern_id()` and share `a`'s real and imaginary
/// device value handles zero-copy on the GPU without re-narrowing index arrays.
///
/// # Common Use Cases
///
/// - Solving large Hermitian positive-definite linear systems arising in frequency-domain
///   electromagnetics, damped wave propagation, regularized complex inverse problems, and
///   shifted Hermitian eigenvalue problems.
/// - Repeated numerical factorizations over a fixed mesh topology (e.g., parameter or frequency
///   sweeps) while amortizing symbolic analysis and index narrowing.
/// - Direct interoperability with 64-bit (`int64`) complex CSR pipelines.
///
/// # References
///
/// - Liu, J. W. H. (1992). The multifrontal method for sparse matrix solution: Theory and
///   practice. *SIAM Review*, 34(1), 82–109.
/// - Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*, Ch. 4–5. SIAM.
pub struct ComplexSparseCholesky64<F: Float + CubeElement + num_traits::Float> {
    inner: ComplexSparseCholesky<F>,
    cached_row_ptr32: Handle,
    cached_col_ind32: Handle,
    pattern_id: u64,
    n: usize,
    nnz: usize,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexSparseCholesky64<F> {
    /// Performs symbolic analysis for a square 64-bit complex Hermitian positive-definite matrix.
    ///
    /// Narrows the 64-bit sparsity pattern of `a` to 32-bit CSR indices once, caches those device
    /// handles together with `a.pattern_id()`, and runs fill-reducing ordering and symbolic
    /// Cholesky analysis via [`ComplexSparseCholesky::analyze_csr`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used for index narrowing and symbolic setup.
    /// - `a`: Square `n × n` Hermitian positive-definite [`ComplexCsrMatrix64`].
    /// - `ordering`: Fill-reducing symmetric permutation strategy ([`Ordering`]).
    ///
    /// # Returns
    ///
    /// A symbolically analyzed [`ComplexSparseCholesky64`] ready for [`factorize`](Self::factorize).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a` is not square or any index exceeds `i32::MAX`.
    /// - [`LibreSparseError::EmptyInput`] if `a` has zero dimension.
    /// - [`LibreSparseError::DeviceError`] if device transfer during narrowing or analysis fails.
    pub fn analyze_csr64(
        client: &Client,
        a: &ComplexCsrMatrix64<F>,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64")?;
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

    /// Numerically factorizes `a` (`P A Pᵀ = L Lᴴ`) reusing the cached symbolic analysis.
    ///
    /// Verifies that `a.pattern_id()` matches the pattern analyzed in
    /// [`analyze_csr64`](Self::analyze_csr64), then attaches `a`'s real and imaginary device value
    /// buffers zero-copy to the cached 32-bit index handles and invokes
    /// [`ComplexSparseCholesky::factorize`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to run the numerical factorization.
    /// - `a`: Square `n × n` Hermitian positive-definite [`ComplexCsrMatrix64`] sharing the
    ///   analyzed sparsity pattern.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the complex Cholesky factor `L` has been computed and stored on the device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a.pattern_id()` differs from the analyzed pattern.
    /// - [`LibreSparseError::NotPositiveDefinite`] if a non-positive pivot is encountered during
    ///   factorization.
    /// - [`LibreSparseError::DeviceError`] if GPU execution or memory transfer fails.
    pub fn factorize(&mut self, client: &Client, a: &ComplexCsrMatrix64<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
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

    /// Solves the factorized Hermitian positive-definite system `A x = b` for a single complex
    /// right-hand side.
    ///
    /// Applies the fill-reducing permutation `P`, forward substitution with `L`, conjugate-transpose
    /// backward substitution with `Lᴴ`, and inverse permutation `Pᵀ` via
    /// [`ComplexSparseCholesky::solve`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to execute the triangular solves.
    /// - `b`: Right-hand-side [`ComplexDeviceVec`] of length `n`.
    /// - `x`: Output [`ComplexDeviceVec`] of length `n` receiving the solution `A⁻¹ b`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success; the solution vector is written into `x`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` does not have length `n`.
    /// - [`LibreSparseError::DeviceError`] if device execution fails.
    pub fn solve(
        &mut self,
        client: &Client,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve(client, b, x)
    }

    /// Solves the factorized Hermitian positive-definite system `A X = B` for multiple dense
    /// complex right-hand sides.
    ///
    /// Delegates to [`ComplexSparseCholesky::solve_mat`] to solve all `k` columns of `b`
    /// simultaneously against the cached `L Lᴴ` factorization.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to execute the batched triangular solves.
    /// - `b`: Input `n × k` column-major [`ComplexDenseMatrix`] of right-hand sides.
    /// - `x`: Output `n × k` column-major [`ComplexDenseMatrix`] receiving `A⁻¹ B`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success; the solution columns are written into `x`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` does not have `n` rows or matching
    ///   column counts.
    /// - [`LibreSparseError::DeviceError`] if device execution fails.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        b: &ComplexDenseMatrix<F>,
        x: &mut ComplexDenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.inner.solve_mat(client, b, x)
    }
}

/// 64-bit-index complex Hermitian (`P A Pᵀ = L D Lᴴ`) and complex-symmetric (`P A Pᵀ = L D Lᵀ`)
/// sparse indefinite LDLT solver.
///
/// Wraps [`ComplexSparseLdlt`] for [`ComplexCsrMatrix64`] inputs using multifrontal Bunch–Kaufman
/// 1×1 / 2×2 diagonal pivoting. During [`analyze_csr64`](Self::analyze_csr64), the 64-bit sparsity
/// pattern is narrowed once to 32-bit CSR indices and cached with `a.pattern_id()`; subsequent
/// calls to [`factorize`](Self::factorize) share `a`'s real and imaginary value buffers zero-copy
/// on the GPU.
///
/// # Common Use Cases
///
/// - Indefinite complex-symmetric (`A = Aᵀ`) Helmholtz, time-harmonic Maxwell, and acoustic FEM
///   systems with absorbing boundary conditions / PMLs.
/// - Indefinite Hermitian (`A = Aᴴ`) saddle-point, shift-invert eigensolver, and complex
///   interior-point KKT systems where Sylvester inertia counting is required.
/// - Repeated factorizations on a fixed 64-bit-indexed mesh across frequency sweeps or nonlinear
///   iterations.
///
/// # References
///
/// - Duff, I. S., & Reid, J. K. (1983). The multifrontal solution of indefinite sparse symmetric
///   linear equations. *ACM Transactions on Mathematical Software*, 9(3), 302–325.
/// - Liu, J. W. H. (1992). The multifrontal method for sparse matrix solution: Theory and
///   practice. *SIAM Review*, 34(1), 82–109.
/// - Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.
pub struct ComplexSparseLdlt64<F: Float + CubeElement + num_traits::Float> {
    inner: ComplexSparseLdlt<F>,
    cached_row_ptr32: Handle,
    cached_col_ind32: Handle,
    pattern_id: u64,
    n: usize,
    nnz: usize,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexSparseLdlt64<F> {
    /// Performs symbolic analysis for a square 64-bit complex Hermitian or complex-symmetric matrix.
    ///
    /// Narrows the 64-bit pattern of `a` to 32-bit CSR indices once, caches the narrowed index
    /// handles alongside `a.pattern_id()`, and invokes [`ComplexSparseLdlt::analyze_csr`] with the
    /// default [`LdltConfig`] (`LdltConfig::default()`).
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used for index narrowing and symbolic analysis.
    /// - `a`: Square `n × n` Hermitian or complex-symmetric [`ComplexCsrMatrix64`].
    /// - `ordering`: Fill-reducing symmetric permutation strategy ([`Ordering`]).
    /// - `symmetry`: Symmetry class ([`ComplexSymmetry::Hermitian`] for `L D Lᴴ` or
    ///   [`ComplexSymmetry::Symmetric`] for `L D Lᵀ`).
    ///
    /// # Returns
    ///
    /// A symbolically analyzed [`ComplexSparseLdlt64`] ready for [`factorize`](Self::factorize).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a` is not square or any index exceeds `i32::MAX`.
    /// - [`LibreSparseError::EmptyInput`] if `a` has zero dimension.
    /// - [`LibreSparseError::DeviceError`] if device transfer during narrowing or analysis fails.
    pub fn analyze_csr64(
        client: &Client,
        a: &ComplexCsrMatrix64<F>,
        ordering: Ordering,
        symmetry: ComplexSymmetry,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64")?;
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

    /// Numerically factorizes `a` into `L D Lᴴ` (Hermitian) or `L D Lᵀ` (complex-symmetric)
    /// reusing the cached symbolic analysis.
    ///
    /// Verifies `a.pattern_id()` matches the analyzed pattern, attaches `a`'s real and imaginary
    /// device value handles zero-copy to the cached 32-bit index handles, and runs
    /// [`ComplexSparseLdlt::factorize`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to run the numerical factorization.
    /// - `a`: Square `n × n` [`ComplexCsrMatrix64`] sharing the analyzed sparsity pattern.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `L` and block-diagonal `D` have been computed.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a.pattern_id()` differs from the analyzed pattern.
    /// - [`LibreSparseError::SingularMatrix`] if a numerically singular pivot is encountered and
    ///   cannot be stably pivoted.
    /// - [`LibreSparseError::DeviceError`] if GPU execution or memory transfer fails.
    pub fn factorize(&mut self, client: &Client, a: &ComplexCsrMatrix64<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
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

    /// Returns the eigenvalue inertia `(n_pos, n_neg, n_zero)` of the most recently factorized
    /// Hermitian matrix, if available.
    ///
    /// For [`ComplexSymmetry::Hermitian`] matrices, Sylvester's law of inertia guarantees that the
    /// eigenvalue signs of `A` match those of the 1×1 / 2×2 block-diagonal factor `D`. Returns
    /// `None` prior to factorization or for non-Hermitian complex-symmetric (`L D Lᵀ`) matrices
    /// whose eigenvalues are in general complex.
    ///
    /// # Returns
    ///
    /// `Some(Inertia)` after a Hermitian factorization, or `None` otherwise.
    #[inline]
    pub fn inertia(&self) -> Option<Inertia> {
        self.inner.inertia()
    }

    /// Solves the factorized complex system `A x = b` for a single right-hand side.
    ///
    /// Applies permutation `P`, forward substitution with `L`, block-diagonal solve with `D`,
    /// backward substitution with `Lᴴ` (Hermitian) or `Lᵀ` (complex-symmetric), and inverse
    /// permutation `Pᵀ` via [`ComplexSparseLdlt::solve`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to execute the solve.
    /// - `b`: Right-hand-side [`ComplexDeviceVec`] of length `n`.
    /// - `x`: Output [`ComplexDeviceVec`] of length `n` receiving `A⁻¹ b`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success; the solution vector is written into `x`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` does not have length `n`.
    /// - [`LibreSparseError::DeviceError`] if device execution fails.
    pub fn solve(
        &mut self,
        client: &Client,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve(client, b, x)
    }
}

/// 64-bit-index complex general unsymmetric sparse LU solver (`P A Q = L U`).
///
/// Wraps [`ComplexSparseLu`] for [`ComplexCsrMatrix64`] inputs using left-looking Gilbert–Peierls
/// / KLU-style sparse LU with partial pivoting and fill-reducing column ordering. During
/// [`analyze_csr64`](Self::analyze_csr64), the 64-bit sparsity pattern is narrowed once to 32-bit
/// CSR indices and cached alongside `a.pattern_id()`; subsequent calls to
/// [`factorize`](Self::factorize) validate `pattern_id` and share `a`'s real and imaginary device
/// value buffers zero-copy on the GPU.
///
/// # Common Use Cases
///
/// - General non-Hermitian, non-symmetric complex systems from AC circuit simulation (SPICE
///   frequency-domain MNA), non-reciprocal microwave/photonic devices, and advection-diffusion or
///   gyrotropic media.
/// - Adjoint sensitivity analysis requiring solves with `A`, `Aᵀ`, and `Aᴴ` from a single
///   factorization via [`solve_op`](Self::solve_op).
/// - Repeated factorizations over fixed 64-bit-indexed circuit or mesh topologies.
///
/// # References
///
/// - Davis, T. A., & Palamadai Natarajan, E. (2010). Algorithm 907: KLU, a direct sparse solver
///   for circuit simulation problems. *ACM Transactions on Mathematical Software*, 37(3), 1–17.
/// - Gilbert, J. R., & Peierls, T. (1988). Sparse partial pivoting in time proportional to
///   arithmetic operations. *SIAM Journal on Scientific and Statistical Computing*, 9(5), 862–874.
/// - Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*, Ch. 6. SIAM.
pub struct ComplexSparseLu64<F: Float + CubeElement + num_traits::Float> {
    inner: ComplexSparseLu<F>,
    cached_row_ptr32: Handle,
    cached_col_ind32: Handle,
    pattern_id: u64,
    n: usize,
    nnz: usize,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexSparseLu64<F> {
    /// Performs symbolic analysis for a square 64-bit complex unsymmetric matrix.
    ///
    /// Narrows the 64-bit sparsity pattern of `a` to 32-bit CSR indices once, caches the narrowed
    /// index handles with `a.pattern_id()`, and computes the fill-reducing column permutation and
    /// symbolic structure via [`ComplexSparseLu::analyze_csr`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used for index narrowing and symbolic setup.
    /// - `a`: Square `n × n` unsymmetric [`ComplexCsrMatrix64`].
    /// - `ordering`: Fill-reducing column permutation strategy ([`Ordering`]).
    ///
    /// # Returns
    ///
    /// A symbolically analyzed [`ComplexSparseLu64`] ready for [`factorize`](Self::factorize).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a` is not square or any index exceeds `i32::MAX`.
    /// - [`LibreSparseError::EmptyInput`] if `a` has zero dimension.
    /// - [`LibreSparseError::DeviceError`] if device transfer during narrowing or analysis fails.
    pub fn analyze_csr64(
        client: &Client,
        a: &ComplexCsrMatrix64<F>,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64")?;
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

    /// Numerically factorizes `a` (`P A Q = L U`) with partial pivoting, reusing the cached
    /// symbolic analysis.
    ///
    /// Verifies `a.pattern_id()` matches the analyzed pattern, attaches `a`'s real and imaginary
    /// device value handles zero-copy to the cached 32-bit index buffers, and invokes
    /// [`ComplexSparseLu::factorize`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to run the numerical factorization.
    /// - `a`: Square `n × n` [`ComplexCsrMatrix64`] sharing the analyzed sparsity pattern.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `L`, `U`, and the row pivot permutation `P` have been computed.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a.pattern_id()` differs from the analyzed pattern.
    /// - [`LibreSparseError::SingularMatrix`] if a zero pivot is encountered during elimination.
    /// - [`LibreSparseError::DeviceError`] if GPU execution or memory transfer fails.
    pub fn factorize(&mut self, client: &Client, a: &ComplexCsrMatrix64<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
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

    /// Solves the factorized complex linear system `A x = b` for a single right-hand side.
    ///
    /// Applies row permutation `P`, forward substitution with unit-lower `L`, backward
    /// substitution with upper `U`, and column permutation `Q` via [`ComplexSparseLu::solve`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to execute the solve.
    /// - `b`: Right-hand-side [`ComplexDeviceVec`] of length `n`.
    /// - `x`: Output [`ComplexDeviceVec`] of length `n` receiving `A⁻¹ b`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success; the solution vector is written into `x`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` does not have length `n`.
    /// - [`LibreSparseError::DeviceError`] if device execution fails.
    pub fn solve(
        &mut self,
        client: &Client,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve(client, b, x)
    }

    /// Solves the factorized complex system `op(A) x = b` for `op(A) ∈ {A, Aᵀ, Aᴴ}`.
    ///
    /// Reuses the existing `P A Q = L U` factorization without refactorizing by applying the
    /// appropriate transposed / conjugated triangular substitutions via
    /// [`ComplexSparseLu::solve_op`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to execute the solve.
    /// - `op`: Operator modifier ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
    ///   [`ComplexOp::ConjTrans`]).
    /// - `b`: Right-hand-side [`ComplexDeviceVec`] of length `n`.
    /// - `x`: Output [`ComplexDeviceVec`] of length `n` receiving `op(A)⁻¹ b`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success; the solution vector is written into `x`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` does not have length `n`.
    /// - [`LibreSparseError::DeviceError`] if device execution fails.
    pub fn solve_op(
        &mut self,
        client: &Client,
        op: ComplexOp,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_op")?;
        self.inner.solve_op(client, op, b, x)
    }
}

/// 64-bit-index complex multifrontal sparse QR solver (`A P = Q R`) for square and rectangular
/// overdetermined (`m ≥ n`) least-squares systems.
///
/// Wraps [`ComplexSparseQr`] for [`ComplexCsrMatrix64`] inputs using Householder multifrontal
/// QR factorization with fill-reducing column ordering on `Aᴴ A`. During
/// [`analyze_csr64`](Self::analyze_csr64), the 64-bit sparsity pattern is narrowed once to 32-bit
/// CSR indices and cached alongside `a.pattern_id()`; subsequent calls to
/// [`factorize`](Self::factorize) validate `pattern_id` and share `a`'s real and imaginary device
/// value buffers zero-copy on the GPU.
///
/// # Common Use Cases
///
/// - Solving large complex linear least-squares problems `min_x ‖A x − b‖₂` arising in array
///   signal processing, radar/SAR imaging, phasor state estimation, and complex system
///   identification.
/// - Numerically stable direct solution of ill-conditioned square complex systems where forming
///   normal equations `Aᴴ A` would square the condition number.
/// - Direct interoperability with 64-bit (`int64`) complex CSR pipelines.
///
/// # References
///
/// - Davis, T. A. (2011). Algorithm 915, SuiteSparseQR: Multifrontal multithreaded rank-revealing
///   sparse QR factorization. *ACM Transactions on Mathematical Software*, 38(1), 1–22.
/// - Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*, Ch. 5. SIAM.
pub struct ComplexSparseQr64<F: Float + CubeElement + num_traits::Float> {
    inner: ComplexSparseQr<F>,
    cached_row_ptr32: Handle,
    cached_col_ind32: Handle,
    pattern_id: u64,
    m: usize,
    n: usize,
    nnz: usize,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexSparseQr64<F> {
    /// Performs symbolic analysis for an `m × n` (`m ≥ n`) 64-bit complex sparse matrix.
    ///
    /// Narrows the 64-bit sparsity pattern of `a` to 32-bit CSR indices once, caches those device
    /// handles together with `a.pattern_id()`, and builds the column-ordering and multifrontal
    /// symbolic QR elimination tree via [`ComplexSparseQr::analyze_csr`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used for index narrowing and symbolic setup.
    /// - `a`: Input `m × n` (`m ≥ n`) device-resident [`ComplexCsrMatrix64`].
    /// - `ordering`: Fill-reducing column permutation strategy ([`Ordering`]).
    ///
    /// # Returns
    ///
    /// A symbolically analyzed [`ComplexSparseQr64`] ready for [`factorize`](Self::factorize).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a.nrows() < a.ncols()` or any index exceeds
    ///   `i32::MAX`.
    /// - [`LibreSparseError::EmptyInput`] if `a` has zero rows or zero columns.
    /// - [`LibreSparseError::DeviceError`] if device transfer during narrowing or analysis fails.
    pub fn analyze_csr64(
        client: &Client,
        a: &ComplexCsrMatrix64<F>,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64")?;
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

    /// Numerically computes the complex Householder QR factorization `A P = Q R` reusing the cached
    /// symbolic analysis.
    ///
    /// Verifies `a.pattern_id()` matches the analyzed pattern, attaches `a`'s real and imaginary
    /// device value buffers zero-copy to the cached 32-bit index handles, and delegates to
    /// [`ComplexSparseQr::factorize`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to run the numerical QR factorization.
    /// - `a`: Input `m × n` [`ComplexCsrMatrix64`] sharing the analyzed sparsity pattern.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the Householder reflectors `Q` and upper-triangular factor `R` have been
    /// computed.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a.pattern_id()` differs from the analyzed pattern.
    /// - [`LibreSparseError::SingularMatrix`] if `a` is numerically rank-deficient (`R` has a zero
    ///   diagonal entry).
    /// - [`LibreSparseError::DeviceError`] if GPU execution or memory transfer fails.
    pub fn factorize(&mut self, client: &Client, a: &ComplexCsrMatrix64<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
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

    /// Solves the complex linear least-squares problem `min_x ‖A x − b‖₂` (or exact `A x = b` when
    /// `m == n`) using the cached QR factorization.
    ///
    /// Applies the implicit unitary reflection product `Qᴴ b`, solves `R y = (Qᴴ b)[0..n]` by
    /// backward substitution, and applies the column permutation `x = P y` via
    /// [`ComplexSparseQr::solve`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to execute the reflection and triangular
    ///   solve steps.
    /// - `b`: Right-hand-side [`ComplexDeviceVec`] of length `m`.
    /// - `x`: Output [`ComplexDeviceVec`] of length `n` receiving the least-squares solution.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success; the solution vector is written into `x`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != m` or `x.len() != n`.
    /// - [`LibreSparseError::SingularMatrix`] if `R` is numerically singular during back-substitution.
    /// - [`LibreSparseError::DeviceError`] if device execution fails.
    pub fn solve(
        &mut self,
        client: &Client,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve(client, b, x)
    }
}
