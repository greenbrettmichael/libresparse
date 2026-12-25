//! Deterministic GPU sparse matrix-matrix addition ([`csr_geam`], [`CsrGeamPlan`]), sparse
//! matrix-matrix multiplication ([`csr_spgemm`], [`CsrSpgemmPlan`]), and sparse Gram product
//! ([`csr_gram`] for `Aᵀ A` / `Jᵀ J`).
//!
//! All kernels are strictly bit-for-bit deterministic, use **zero floating-point atomics**, stay
//! within WebGPU's `≤ 8` storage-buffer and `≤ 16 KB` shared-memory limits, and run portably
//! across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//!
//! # References
//! - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
//!   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
//! - Dalton, Olson & Bell (2015), *Optimizing Sparse Matrix–Matrix Multiplication for the GPU*,
//!   ACM Trans. Math. Softw. 41(4), Article 25.
//! - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::error::{LibreSparseError, Result};
use crate::radix_sort::{exclusive_scan_u32, grid_2d_for_blocks};
use crate::spmm::CsrTransposePlan;
use crate::types::{CsrMatrix, launch_config_1d};

const EMPTY_KEY: u32 = u32::MAX;
const MAX_SMEM_TABLE_F64: usize = 512; // 512*(4+8) + 256*(4+8) = 9 KB < 16 KB WebGPU limit
const MAX_SMEM_TABLE_F32: usize = 1024; // 1024*(4+4) + 512*(4+4) = 12 KB < 16 KB WebGPU limit

// ============================================================================
// CSR GEAM: C = alpha * A + beta * B (sorted 2-pointer GPU merge)
// ============================================================================

#[cube(launch_unchecked)]
fn geam_count_rows_kernel(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    b_row_ptr: &[i32],
    b_col_ind: &[i32],
    row_counts: &mut [u32],
    nrows_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;

    while row < nrows {
        let mut pa = a_row_ptr[row] as usize;
        let ea = a_row_ptr[row + 1] as usize;
        let mut pb = b_row_ptr[row] as usize;
        let eb = b_row_ptr[row + 1] as usize;

        let mut count = 0u32;
        while pa < ea && pb < eb {
            let ca = a_col_ind[pa];
            let cb = b_col_ind[pb];
            if ca < cb {
                pa += 1;
            } else if cb < ca {
                pb += 1;
            } else {
                pa += 1;
                pb += 1;
            }
            count += 1u32;
        }
        count += (ea - pa) as u32;
        count += (eb - pb) as u32;
        row_counts[row] = count;

        row += stride;
    }
    if ABSOLUTE_POS == 0 {
        row_counts[nrows] = 0u32;
    }
}

#[cube(launch_unchecked)]
fn u32_to_i32_kernel(src: &[u32], dst: &mut [i32], len_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    while i < len {
        dst[i] = src[i] as i32;
        i += stride;
    }
}

/// Symbolic GEAM merge (7 buffers): emits sorted `c_col_ind` and `(a_map, b_map)` gather maps.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn geam_symbolic_map_kernel(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    b_row_ptr: &[i32],
    b_col_ind: &[i32],
    c_row_ptr: &[i32],
    c_col_ind: &mut [i32],
    ab_map: &mut [i32], // interleaved [a_idx, b_idx] per C entry (-1 if absent)
    nrows_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;

    while row < nrows {
        let mut pa = a_row_ptr[row] as usize;
        let ea = a_row_ptr[row + 1] as usize;
        let mut pb = b_row_ptr[row] as usize;
        let eb = b_row_ptr[row + 1] as usize;
        let mut pc = c_row_ptr[row] as usize;

        while pa < ea && pb < eb {
            let ca = a_col_ind[pa];
            let cb = b_col_ind[pb];
            if ca < cb {
                c_col_ind[pc] = ca;
                ab_map[pc * 2] = pa as i32;
                ab_map[pc * 2 + 1] = -1i32;
                pa += 1;
            } else if cb < ca {
                c_col_ind[pc] = cb;
                ab_map[pc * 2] = -1i32;
                ab_map[pc * 2 + 1] = pb as i32;
                pb += 1;
            } else {
                c_col_ind[pc] = ca;
                ab_map[pc * 2] = pa as i32;
                ab_map[pc * 2 + 1] = pb as i32;
                pa += 1;
                pb += 1;
            }
            pc += 1;
        }
        while pa < ea {
            c_col_ind[pc] = a_col_ind[pa];
            ab_map[pc * 2] = pa as i32;
            ab_map[pc * 2 + 1] = -1i32;
            pa += 1;
            pc += 1;
        }
        while pb < eb {
            c_col_ind[pc] = b_col_ind[pb];
            ab_map[pc * 2] = -1i32;
            ab_map[pc * 2 + 1] = pb as i32;
            pb += 1;
            pc += 1;
        }

        row += stride;
    }
}

/// Numeric GEAM gather (4 buffers): `c_values[k] = alpha * a[a_idx] + beta * b[b_idx]`.
#[cube(launch_unchecked)]
fn geam_apply_map_kernel<F: Float + CubeElement>(
    a_values: &[F],
    b_values: &[F],
    ab_map: &[i32],
    c_values: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nnz_c_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz_c = nnz_c_u32 as usize;

    while k < nnz_c {
        let ia = ab_map[k * 2];
        let ib = ab_map[k * 2 + 1];
        let mut sum = F::new(0.0_f32);
        if ia >= 0i32 {
            sum += alpha * a_values[ia as usize];
        }
        if ib >= 0i32 {
            sum += beta * b_values[ib as usize];
        }
        c_values[k] = sum;
        k += stride;
    }
}

/// Direct fused GEAM values kernel (8 buffers): computes `c_values` directly without `ab_map`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn geam_direct_values_kernel<F: Float + CubeElement>(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    a_values: &[F],
    b_row_ptr: &[i32],
    b_col_ind: &[i32],
    b_values: &[F],
    c_row_ptr: &[i32],
    c_values: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;

    while row < nrows {
        let mut pa = a_row_ptr[row] as usize;
        let ea = a_row_ptr[row + 1] as usize;
        let mut pb = b_row_ptr[row] as usize;
        let eb = b_row_ptr[row + 1] as usize;
        let mut pc = c_row_ptr[row] as usize;

        while pa < ea && pb < eb {
            let ca = a_col_ind[pa];
            let cb = b_col_ind[pb];
            if ca < cb {
                c_values[pc] = alpha * a_values[pa];
                pa += 1;
            } else if cb < ca {
                c_values[pc] = beta * b_values[pb];
                pb += 1;
            } else {
                c_values[pc] = alpha * a_values[pa] + beta * b_values[pb];
                pa += 1;
                pb += 1;
            }
            pc += 1;
        }
        while pa < ea {
            c_values[pc] = alpha * a_values[pa];
            pa += 1;
            pc += 1;
        }
        while pb < eb {
            c_values[pc] = beta * b_values[pb];
            pb += 1;
            pc += 1;
        }

        row += stride;
    }
}

/// Direct symbolic-only GEAM col_ind kernel (6 buffers) paired with `geam_direct_values_kernel`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn geam_direct_cols_kernel(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    b_row_ptr: &[i32],
    b_col_ind: &[i32],
    c_row_ptr: &[i32],
    c_col_ind: &mut [i32],
    nrows_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;

    while row < nrows {
        let mut pa = a_row_ptr[row] as usize;
        let ea = a_row_ptr[row + 1] as usize;
        let mut pb = b_row_ptr[row] as usize;
        let eb = b_row_ptr[row + 1] as usize;
        let mut pc = c_row_ptr[row] as usize;

        while pa < ea && pb < eb {
            let ca = a_col_ind[pa];
            let cb = b_col_ind[pb];
            if ca < cb {
                c_col_ind[pc] = ca;
                pa += 1;
            } else if cb < ca {
                c_col_ind[pc] = cb;
                pb += 1;
            } else {
                c_col_ind[pc] = ca;
                pa += 1;
                pb += 1;
            }
            pc += 1;
        }
        while pa < ea {
            c_col_ind[pc] = a_col_ind[pa];
            pa += 1;
            pc += 1;
        }
        while pb < eb {
            c_col_ind[pc] = b_col_ind[pb];
            pb += 1;
            pc += 1;
        }

        row += stride;
    }
}

/// Reusable symbolic GPU plan for repeated sparse matrix additions `C = α A + β B` with fixed
/// sparsity patterns.
///
/// Precomputes the sorted CSR union pattern (`c_row_ptr`, `c_col_ind`) together with an
/// interleaved index map `ab_map` linking every output nonzero directly to its source indices in
/// `A` and `B` (or `-1` if absent). Subsequent numeric updates via [`CsrGeamPlan::update_values`]
/// execute as a single coalesced 4-buffer gather kernel with zero allocations and zero host
/// synchronization.
///
/// # Common Use Cases
/// - **Implicit time integration / BDF / Newton-Raphson**: repeatedly assembling `M + Δt J` or
///   `α K + β M` on a fixed mesh.
/// - **Shift-and-invert eigensolvers**: evaluating shifted pencils `A - σ M` across multiple
///   shifts `σ` without rebuilding sparsity structures.
/// - **Regularized normal equations**: forming `H + λ D` across Levenberg-Marquardt damping
///   trials.
///
/// # References
/// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
/// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub struct CsrGeamPlan {
    nrows: usize,
    ncols: usize,
    nnz_a: usize,
    nnz_b: usize,
    nnz_c: usize,
    c_row_ptr: Handle,
    c_col_ind: Handle,
    ab_map: Handle,
    _marker: PhantomData<()>,
}

fn read_u32_at(client: &Client, buf: &Handle, index: usize) -> Result<u32> {
    let bytes = client
        .read_one(buf.clone())
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let slice = u32::from_bytes(&bytes);
    slice
        .get(index)
        .copied()
        .ok_or_else(|| LibreSparseError::DeviceError("short u32 readback".to_string()))
}

impl CsrGeamPlan {
    /// Analyze the sorted union sparsity pattern of `a` and `b` on the GPU and build a reusable
    /// GEAM plan.
    ///
    /// # Algorithm
    /// 1. **Row union count**: runs a parallel 2-pointer sorted merge per row over `a` and `b` to
    ///    count the exact union nonzero count per row.
    /// 2. **Prefix scan**: computes `c_row_ptr` via an exclusive `u32` scan and reads back the
    ///    total `nnz_c`.
    /// 3. **Symbolic merge & gather map**: emits strictly ascending `c_col_ind` together with an
    ///    interleaved `[a_idx, b_idx]` gather map (using `-1` when an operand lacks that entry).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: First 0-based `m × n` [`CsrMatrix`] with strictly sorted column indices per row.
    /// - `b`: Second 0-based `m × n` [`CsrMatrix`] with strictly sorted column indices per row.
    ///
    /// # Returns
    /// A [`CsrGeamPlan`] ready for [`Self::compute`] and [`Self::update_values`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` and `b` do not have identical `(nrows, ncols)`.
    /// - [`LibreSparseError::InvalidCsr`] if either `a` or `b` does not have strictly sorted
    ///   column indices within every row.
    /// - [`LibreSparseError::DeviceError`] if device readback of the scanned output nonzero count
    ///   fails.
    ///
    /// # References
    /// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
    pub fn analyze<F: Float + CubeElement>(
        client: &Client,
        a: &CsrMatrix<F>,
        b: &CsrMatrix<F>,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrGeamPlan::analyze",
                expected: a.nrows(),
                actual: b.nrows(),
            });
        }
        if !a.is_sorted() || !b.is_sorted() {
            return Err(LibreSparseError::InvalidCsr(
                "CsrGeamPlan::analyze requires strictly sorted CSR column indices within every row"
                    .to_string(),
            ));
        }
        let m = a.nrows();
        let n = a.ncols();
        if m == 0 {
            let rp = client.create_from_slice(i32::as_bytes(&[0i32]));
            return Ok(Self {
                nrows: 0,
                ncols: n,
                nnz_a: a.nnz(),
                nnz_b: b.nnz(),
                nnz_c: 0,
                c_row_ptr: rp,
                c_col_ind: client.empty(size_of::<i32>()),
                ab_map: client.empty(2 * size_of::<i32>()),
                _marker: PhantomData,
            });
        }

        let row_counts = client.empty((m + 1) * size_of::<u32>());
        let (cc_m, cd_m) = launch_config_1d(m);
        unsafe {
            geam_count_rows_kernel::launch_unchecked(
                client,
                cc_m.clone(),
                cd_m,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                b.row_ptr_arg(),
                b.col_ind_arg(),
                BufferArg::from_raw_parts(row_counts.clone(), m + 1),
                m as u32,
            );
        }

        let scanned = client.empty((m + 1) * size_of::<u32>());
        exclusive_scan_u32(client, &row_counts, &scanned, m + 1);
        let nnz_c = read_u32_at(client, &scanned, m)? as usize;

        let c_row_ptr = client.empty((m + 1) * size_of::<i32>());
        let (cc_m1, cd_m1) = launch_config_1d(m + 1);
        unsafe {
            u32_to_i32_kernel::launch_unchecked(
                client,
                cc_m1,
                cd_m1,
                BufferArg::from_raw_parts(scanned, m + 1),
                BufferArg::from_raw_parts(c_row_ptr.clone(), m + 1),
                (m + 1) as u32,
            );
        }

        let c_col_ind = client.empty(nnz_c.max(1) * size_of::<i32>());
        let ab_map = client.empty((nnz_c.max(1) * 2) * size_of::<i32>());
        if nnz_c > 0 {
            unsafe {
                geam_symbolic_map_kernel::launch_unchecked(
                    client,
                    cc_m,
                    cd_m,
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    b.row_ptr_arg(),
                    b.col_ind_arg(),
                    BufferArg::from_raw_parts(c_row_ptr.clone(), m + 1),
                    BufferArg::from_raw_parts(c_col_ind.clone(), nnz_c),
                    BufferArg::from_raw_parts(ab_map.clone(), nnz_c * 2),
                    m as u32,
                );
            }
        }

        Ok(Self {
            nrows: m,
            ncols: n,
            nnz_a: a.nnz(),
            nnz_b: b.nnz(),
            nnz_c,
            c_row_ptr,
            c_col_ind,
            ab_map,
            _marker: PhantomData,
        })
    }

    /// Number of stored nonzeros in the union output matrix `C`.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz_c
    }

    /// Compute `C = α A + β B` using this precomputed symbolic plan, allocating a new output
    /// values buffer while sharing `c_row_ptr` and `c_col_ind`.
    ///
    /// # Algorithm
    /// Launches a single coalesced 4-buffer gather kernel (`c_values[k] = α A[ia] + β B[ib]`)
    /// using the precomputed `ab_map`, requiring zero sorting, zero atomics, and zero host
    /// synchronization.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `alpha`: Scalar multiplier `α` applied to `A`.
    /// - `a`: First [`CsrMatrix`] matching the sparsity pattern analyzed by [`Self::analyze`].
    /// - `beta`: Scalar multiplier `β` applied to `B`.
    /// - `b`: Second [`CsrMatrix`] matching the sparsity pattern analyzed by [`Self::analyze`].
    ///
    /// # Returns
    /// A newly allocated sorted [`CsrMatrix`] representing `C = α A + β B`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` or `b` does not match this plan's
    ///   dimensions or nonzero counts.
    ///
    /// # References
    /// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
    pub fn compute<F: Float + CubeElement>(
        &self,
        client: &Client,
        alpha: F,
        a: &CsrMatrix<F>,
        beta: F,
        b: &CsrMatrix<F>,
    ) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "compute")?;
        if a.nrows() != self.nrows
            || a.ncols() != self.ncols
            || b.nrows() != self.nrows
            || b.ncols() != self.ncols
            || a.nnz() != self.nnz_a
            || b.nnz() != self.nnz_b
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrGeamPlan::compute",
                expected: self.nnz_a,
                actual: a.nnz(),
            });
        }
        let c_values = client.empty(self.nnz_c.max(1) * size_of::<F>());
        if self.nnz_c > 0 {
            let (cc, cd) = launch_config_1d(self.nnz_c);
            unsafe {
                geam_apply_map_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.values_arg(),
                    b.values_arg(),
                    BufferArg::from_raw_parts(self.ab_map.clone(), self.nnz_c * 2),
                    BufferArg::from_raw_parts(c_values.clone(), self.nnz_c),
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
                    self.nnz_c as u32,
                );
            }
        }
        Ok(CsrMatrix::from_raw_parts_unchecked(
            self.nrows,
            self.ncols,
            self.nnz_c,
            self.c_row_ptr.clone(),
            self.c_col_ind.clone(),
            c_values,
        ))
    }

    /// Recompute `C = α A + β B` in place into an existing matrix `c` created by
    /// [`Self::compute`], with zero GPU allocations and zero host synchronization.
    ///
    /// # Algorithm
    /// Runs the single coalesced 4-buffer gather kernel directly into `c`'s device values buffer
    /// using the precomputed `ab_map`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `alpha`: Scalar multiplier `α` applied to `A`.
    /// - `a`: First [`CsrMatrix`] with updated values and matching sparsity pattern.
    /// - `beta`: Scalar multiplier `β` applied to `B`.
    /// - `b`: Second [`CsrMatrix`] with updated values and matching sparsity pattern.
    /// - `c`: Destination [`CsrMatrix`] created by [`Self::compute`], overwritten in place.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nnz()`, `b.nnz()`, or `c.nnz()` does not
    ///   match this plan.
    ///
    /// # References
    /// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
    pub fn update_values<F: Float + CubeElement>(
        &self,
        client: &Client,
        alpha: F,
        a: &CsrMatrix<F>,
        beta: F,
        b: &CsrMatrix<F>,
        c: &mut CsrMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        if c.nnz() != self.nnz_c || a.nnz() != self.nnz_a || b.nnz() != self.nnz_b {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrGeamPlan::update_values",
                expected: self.nnz_c,
                actual: c.nnz(),
            });
        }
        if self.nnz_c > 0 {
            let (cc, cd) = launch_config_1d(self.nnz_c);
            unsafe {
                geam_apply_map_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.values_arg(),
                    b.values_arg(),
                    BufferArg::from_raw_parts(self.ab_map.clone(), self.nnz_c * 2),
                    c.values_arg(),
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
                    self.nnz_c as u32,
                );
            }
        }
        Ok(())
    }
}

/// Deterministic GPU sparse matrix-matrix addition: `C = α A + β B` (sorted CSR output).
///
/// Computes the linear combination of two conformable 0-based [`CsrMatrix`] operands directly on
/// the GPU without allocating an intermediate `ab_map`. For repeated additions with fixed sparsity
/// patterns, prefer [`CsrGeamPlan`].
///
/// # Algorithm
/// Executes a 3-stage sorted 2-pointer row merge entirely on the GPU (staying within 8 storage
/// buffers for WebGPU/WGSL compatibility):
/// 1. Counts the exact union nonzero count per row.
/// 2. Computes `c_row_ptr` via an exclusive `u32` prefix scan.
/// 3. Emits sorted `c_col_ind` and directly merges `α A + β B` into `c_values` in parallel across
///    rows with zero float atomics.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `alpha`: Scalar multiplier `α` applied to `A`.
/// - `a`: First 0-based `m × n` [`CsrMatrix`] with strictly sorted column indices per row.
/// - `beta`: Scalar multiplier `β` applied to `B`.
/// - `b`: Second 0-based `m × n` [`CsrMatrix`] with strictly sorted column indices per row.
///
/// # Returns
/// A newly allocated `m × n` [`CsrMatrix`] containing `α A + β B` with strictly ascending column
/// indices within every row.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` and `b` have different `(nrows, ncols)`.
/// - [`LibreSparseError::InvalidCsr`] if either `a` or `b` does not have strictly sorted column
///   indices per row.
/// - [`LibreSparseError::DeviceError`] if reading back the scanned output nonzero count fails.
///
/// # References
/// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
/// - Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub fn csr_geam<F: Float + CubeElement>(
    client: &Client,
    alpha: F,
    a: &CsrMatrix<F>,
    beta: F,
    b: &CsrMatrix<F>,
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_geam")?;
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_geam",
            expected: a.nrows(),
            actual: b.nrows(),
        });
    }
    if !a.is_sorted() || !b.is_sorted() {
        return Err(LibreSparseError::InvalidCsr(
            "csr_geam requires strictly sorted CSR column indices within every row".to_string(),
        ));
    }
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 {
        let rp = client.create_from_slice(i32::as_bytes(&[0i32]));
        return Ok(CsrMatrix::from_raw_parts_unchecked(
            0,
            n,
            0,
            rp,
            client.empty(size_of::<i32>()),
            client.empty(size_of::<F>()),
        ));
    }

    let row_counts = client.empty((m + 1) * size_of::<u32>());
    let (cc_m, cd_m) = launch_config_1d(m);
    unsafe {
        geam_count_rows_kernel::launch_unchecked(
            client,
            cc_m.clone(),
            cd_m,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            b.row_ptr_arg(),
            b.col_ind_arg(),
            BufferArg::from_raw_parts(row_counts.clone(), m + 1),
            m as u32,
        );
    }

    let scanned = client.empty((m + 1) * size_of::<u32>());
    exclusive_scan_u32(client, &row_counts, &scanned, m + 1);
    let nnz_c = read_u32_at(client, &scanned, m)? as usize;

    let c_row_ptr = client.empty((m + 1) * size_of::<i32>());
    let (cc_m1, cd_m1) = launch_config_1d(m + 1);
    unsafe {
        u32_to_i32_kernel::launch_unchecked(
            client,
            cc_m1,
            cd_m1,
            BufferArg::from_raw_parts(scanned, m + 1),
            BufferArg::from_raw_parts(c_row_ptr.clone(), m + 1),
            (m + 1) as u32,
        );
    }

    let c_col_ind = client.empty(nnz_c.max(1) * size_of::<i32>());
    let c_values = client.empty(nnz_c.max(1) * size_of::<F>());
    if nnz_c > 0 {
        unsafe {
            geam_direct_cols_kernel::launch_unchecked(
                client,
                cc_m.clone(),
                cd_m,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                b.row_ptr_arg(),
                b.col_ind_arg(),
                BufferArg::from_raw_parts(c_row_ptr.clone(), m + 1),
                BufferArg::from_raw_parts(c_col_ind.clone(), nnz_c),
                m as u32,
            );
            geam_direct_values_kernel::launch_unchecked::<F>(
                client,
                cc_m,
                cd_m,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                b.row_ptr_arg(),
                b.col_ind_arg(),
                b.values_arg(),
                BufferArg::from_raw_parts(c_row_ptr.clone(), m + 1),
                BufferArg::from_raw_parts(c_values.clone(), nnz_c),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                m as u32,
            );
        }
    }

    Ok(CsrMatrix::from_raw_parts_unchecked(
        m, n, nnz_c, c_row_ptr, c_col_ind, c_values,
    ))
}

// ============================================================================
// GPU Hash-Table SpGEMM: C = A * B (Deterministic, Zero Float Atomics)
// ============================================================================

#[cube]
fn hash_col(col: u32, mask: usize) -> usize {
    // Multiplicative hash (Knuth golden ratio) with power-of-2 mask.
    ((col * 2654435761u32) as usize) & mask
}

/// Pass 0: compute exact per-row FLOP upper bound `row_flops[i] = sum_{k in A[i,:]} nnz(B[k,:])`.
#[cube(launch_unchecked)]
fn spgemm_row_flops_kernel(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    b_row_ptr: &[i32],
    row_flops: &mut [u32],
    max_flops_out: &mut [Atomic<u32>],
    nrows_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let mut local_max = 0u32;

    while row < nrows {
        let s = a_row_ptr[row] as usize;
        let e = a_row_ptr[row + 1] as usize;
        let mut flops = 0u32;
        let mut p = s;
        while p < e {
            let k = a_col_ind[p] as usize;
            flops += (b_row_ptr[k + 1] - b_row_ptr[k]) as u32;
            p += 1;
        }
        row_flops[row] = flops;
        if flops > local_max {
            local_max = flops;
        }
        row += stride;
    }
    if local_max > 0u32 {
        max_flops_out[0].fetch_max(local_max);
    }
}

/// Symbolic count kernel (zero shared atomics, zero barriers: `rows_per_cta` independent threads
/// per workgroup, each owning a private `table_cap`-slot SMEM open-addressing hash table).
/// Uses 6 storage buffers and `<= 16 KB` SMEM on all backends (CUDA, Vulkan SPIR-V, WebGPU).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn spgemm_symbolic_count_smem_kernel(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    b_row_ptr: &[i32],
    b_col_ind: &[i32],
    row_nnz: &mut [u32],
    overflow_flag: &mut [Atomic<u32>],
    nrows_u32: u32,
    grid_x_u32: u32,
    #[comptime] table_cap: usize,
    #[comptime] rows_per_cta: usize,
) {
    let cta_id = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let lane = UNIT_POS_X as usize;
    let row = cta_id * rows_per_cta + lane;
    let nrows = nrows_u32 as usize;
    if row >= nrows {
        terminate!();
    }

    let tcap = table_cap;
    let mask = tcap - 1;
    let base = lane * tcap;
    let mut s_keys = Shared::<[u32]>::new_slice(rows_per_cta * table_cap);

    let mut slot = 0usize;
    while slot < tcap {
        s_keys[base + slot] = EMPTY_KEY;
        slot += 1;
    }

    let a_start = a_row_ptr[row] as usize;
    let a_end = a_row_ptr[row + 1] as usize;
    let mut cnt = 0u32;
    let mut overflow = false;

    let mut pa = a_start;
    while pa < a_end && !overflow {
        let k = a_col_ind[pa] as usize;
        let b_start = b_row_ptr[k] as usize;
        let b_end = b_row_ptr[k + 1] as usize;

        let mut pb = b_start;
        while pb < b_end && !overflow {
            let col = b_col_ind[pb] as u32;
            let mut h = hash_col(col, mask);
            let mut probes = 0u32;
            let mut done = false;
            while probes < (table_cap as u32) && !done {
                let cur = s_keys[base + h];
                if cur == EMPTY_KEY {
                    s_keys[base + h] = col;
                    cnt += 1u32;
                    done = true;
                } else if cur == col {
                    done = true;
                } else {
                    h = (h + 1) & mask;
                    probes += 1u32;
                }
            }
            if !done || cnt > (table_cap / 2) as u32 {
                overflow = true;
            }
            pb += 1;
        }
        pa += 1;
    }

    if overflow {
        row_nnz[row] = EMPTY_KEY;
        overflow_flag[0].store(1u32);
    } else {
        row_nnz[row] = cnt;
    }
    if row == 0 {
        row_nnz[nrows] = 0u32;
    }
}

/// Symbolic column-index fill kernel for SMEM-sized rows (6 buffers, zero shared atomics,
/// zero barriers). Compacts occupied hash slots in-place, sorts ascending with Shellsort, and
/// writes `c_col_ind`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn spgemm_symbolic_cols_smem_kernel(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    b_row_ptr: &[i32],
    b_col_ind: &[i32],
    c_row_ptr: &[i32],
    c_col_ind: &mut [i32],
    nrows_u32: u32,
    grid_x_u32: u32,
    #[comptime] table_cap: usize,
    #[comptime] rows_per_cta: usize,
) {
    let cta_id = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let lane = UNIT_POS_X as usize;
    let row = cta_id * rows_per_cta + lane;
    let nrows = nrows_u32 as usize;
    if row >= nrows {
        terminate!();
    }

    let c_start = c_row_ptr[row] as usize;
    let c_end = c_row_ptr[row + 1] as usize;
    let row_nnz = c_end - c_start;
    if row_nnz == 0 || row_nnz > table_cap / 2 {
        terminate!();
    }

    let tcap = table_cap;
    let mask = tcap - 1;
    let base = lane * tcap;
    let mut s_keys = Shared::<[u32]>::new_slice(rows_per_cta * table_cap);

    let mut slot = 0usize;
    while slot < tcap {
        s_keys[base + slot] = EMPTY_KEY;
        slot += 1;
    }

    let a_start = a_row_ptr[row] as usize;
    let a_end = a_row_ptr[row + 1] as usize;
    let mut pa = a_start;
    while pa < a_end {
        let k = a_col_ind[pa] as usize;
        let b_start = b_row_ptr[k] as usize;
        let b_end = b_row_ptr[k + 1] as usize;

        let mut pb = b_start;
        while pb < b_end {
            let col = b_col_ind[pb] as u32;
            let mut h = hash_col(col, mask);
            let mut done = false;
            while !done {
                let cur = s_keys[base + h];
                if cur == EMPTY_KEY {
                    s_keys[base + h] = col;
                    done = true;
                } else if cur == col {
                    done = true;
                } else {
                    h = (h + 1) & mask;
                }
            }
            pb += 1;
        }
        pa += 1;
    }

    // In-place compaction to s_keys[base .. base + row_nnz].
    let mut dst = 0usize;
    let mut s = 0usize;
    while s < tcap {
        let key = s_keys[base + s];
        if key != EMPTY_KEY {
            s_keys[base + dst] = key;
            dst += 1;
        }
        s += 1;
    }

    // In-place Shellsort on s_keys[base .. base + row_nnz].
    let mut gap = row_nnz >> 1;
    while gap > 0 {
        let mut i = gap;
        while i < row_nnz {
            let key = s_keys[base + i];
            let mut j = i;
            let mut shifting = true;
            while j >= gap && shifting {
                let prev = s_keys[base + j - gap];
                if prev > key {
                    s_keys[base + j] = prev;
                    j -= gap;
                } else {
                    shifting = false;
                }
            }
            s_keys[base + j] = key;
            i += 1;
        }
        gap >>= 1;
    }

    let mut out = 0usize;
    while out < row_nnz {
        c_col_ind[c_start + out] = s_keys[base + out] as i32;
        out += 1;
    }
}

/// Deterministic numeric SpGEMM kernel for SMEM-sized rows (EXACTLY 8 storage buffers:
/// `a_rp, a_ci, a_val, b_rp, b_ci, b_val, c_rp, c_val`, zero shared atomics, zero float atomics,
/// zero barriers, and `<= 16 KB` SMEM across all backends).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn spgemm_numeric_values_smem_kernel<F: Float>(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    a_values: &[F],
    b_row_ptr: &[i32],
    b_col_ind: &[i32],
    b_values: &[F],
    c_row_ptr: &[i32],
    c_values: &mut [F],
    nrows_u32: u32,
    grid_x_u32: u32,
    #[comptime] table_cap: usize,
    #[comptime] rows_per_cta: usize,
) {
    let cta_id = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    let lane = UNIT_POS_X as usize;
    let row = cta_id * rows_per_cta + lane;
    let nrows = nrows_u32 as usize;
    if row >= nrows {
        terminate!();
    }

    let c_start = c_row_ptr[row] as usize;
    let c_end = c_row_ptr[row + 1] as usize;
    let row_nnz = c_end - c_start;
    if row_nnz == 0 || row_nnz > table_cap / 2 {
        terminate!();
    }

    let tcap = table_cap;
    let mask = tcap - 1;
    let base = lane * tcap;

    let mut s_keys = Shared::<[u32]>::new_slice(rows_per_cta * table_cap);
    let mut s_vals = Shared::<[F]>::new_slice(rows_per_cta * table_cap);

    let mut slot = 0usize;
    while slot < tcap {
        s_keys[base + slot] = EMPTY_KEY;
        s_vals[base + slot] = F::new(0.0_f32);
        slot += 1;
    }

    let a_start = a_row_ptr[row] as usize;
    let a_end = a_row_ptr[row + 1] as usize;
    let mut pa = a_start;
    while pa < a_end {
        let k = a_col_ind[pa] as usize;
        let av = a_values[pa];
        let b_start = b_row_ptr[k] as usize;
        let b_end = b_row_ptr[k + 1] as usize;

        let mut pb = b_start;
        while pb < b_end {
            let col = b_col_ind[pb] as u32;
            let prod = av * b_values[pb];
            let mut h = hash_col(col, mask);
            let mut done = false;
            while !done {
                let cur = s_keys[base + h];
                if cur == EMPTY_KEY {
                    s_keys[base + h] = col;
                    s_vals[base + h] = prod;
                    done = true;
                } else if cur == col {
                    s_vals[base + h] = s_vals[base + h] + prod;
                    done = true;
                } else {
                    h = (h + 1) & mask;
                }
            }
            pb += 1;
        }
        pa += 1;
    }

    // In-place compaction to [base .. base + row_nnz].
    let mut dst = 0usize;
    let mut s = 0usize;
    while s < tcap {
        let key = s_keys[base + s];
        if key != EMPTY_KEY {
            s_keys[base + dst] = key;
            s_vals[base + dst] = s_vals[base + s];
            dst += 1;
        }
        s += 1;
    }

    // In-place paired Shellsort by ascending column index.
    let mut gap = row_nnz >> 1;
    while gap > 0 {
        let mut i = gap;
        while i < row_nnz {
            let key = s_keys[base + i];
            let val = s_vals[base + i];
            let mut j = i;
            let mut shifting = true;
            while j >= gap && shifting {
                let prev_k = s_keys[base + j - gap];
                if prev_k > key {
                    s_keys[base + j] = prev_k;
                    s_vals[base + j] = s_vals[base + j - gap];
                    j -= gap;
                } else {
                    shifting = false;
                }
            }
            s_keys[base + j] = key;
            s_vals[base + j] = val;
            i += 1;
        }
        gap >>= 1;
    }

    let mut out = 0usize;
    while out < row_nnz {
        c_values[c_start + out] = s_vals[base + out];
        out += 1;
    }
}

/// Global-memory fallback symbolic count for rows exceeding SMEM capacity (7 buffers,
/// zero atomics: 1 thread per large row owning its private global hash table slice).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn spgemm_symbolic_count_global_kernel(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    b_row_ptr: &[i32],
    b_col_ind: &[i32],
    large_rows: &[u32],
    g_keys: &mut [u32],
    row_nnz: &mut [u32],
    num_large_u32: u32,
    table_cap_u32: u32,
) {
    let bid = ABSOLUTE_POS;
    if bid >= num_large_u32 as usize {
        terminate!();
    }
    let row = large_rows[bid] as usize;
    let tcap = table_cap_u32 as usize;
    let mask = tcap - 1;
    let base = bid * tcap;

    let mut slot = 0usize;
    while slot < tcap {
        g_keys[base + slot] = EMPTY_KEY;
        slot += 1;
    }

    let mut my_cnt = 0u32;
    let a_start = a_row_ptr[row] as usize;
    let a_end = a_row_ptr[row + 1] as usize;
    let mut pa = a_start;
    while pa < a_end {
        let k = a_col_ind[pa] as usize;
        let b_start = b_row_ptr[k] as usize;
        let b_end = b_row_ptr[k + 1] as usize;
        let mut pb = b_start;
        while pb < b_end {
            let col = b_col_ind[pb] as u32;
            let mut h = hash_col(col, mask);
            let mut done = false;
            while !done {
                let cur = g_keys[base + h];
                if cur == EMPTY_KEY {
                    g_keys[base + h] = col;
                    my_cnt += 1u32;
                    done = true;
                } else if cur == col {
                    done = true;
                } else {
                    h = (h + 1) & mask;
                }
            }
            pb += 1;
        }
        pa += 1;
    }

    row_nnz[row] = my_cnt;
}

/// Global-memory fallback numeric accumulate for large rows (8 buffers, zero atomics).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn spgemm_numeric_global_accum_kernel<F: Float>(
    a_row_ptr: &[i32],
    a_col_ind: &[i32],
    a_values: &[F],
    b_row_ptr: &[i32],
    b_col_ind: &[i32],
    b_values: &[F],
    g_keys: &mut [u32],
    g_vals: &mut [F],
    row_u32: u32,
    table_cap_u32: u32,
    base_u32: u32,
) {
    if ABSOLUTE_POS != 0 {
        terminate!();
    }
    let row = row_u32 as usize;
    let tcap = table_cap_u32 as usize;
    let mask = tcap - 1;
    let base = base_u32 as usize;

    let mut slot = 0usize;
    while slot < tcap {
        g_keys[base + slot] = EMPTY_KEY;
        g_vals[base + slot] = F::new(0.0_f32);
        slot += 1;
    }

    let a_start = a_row_ptr[row] as usize;
    let a_end = a_row_ptr[row + 1] as usize;
    let mut pa = a_start;
    while pa < a_end {
        let pa_idx = if pa < a_col_ind.len() { pa } else { 0usize };
        let k_raw = a_col_ind[pa_idx] as usize;
        let k = if k_raw + 1 < b_row_ptr.len() {
            k_raw
        } else {
            0usize
        };
        let av = a_values[pa_idx];
        let b_start = b_row_ptr[k] as usize;
        let b_end = b_row_ptr[k + 1] as usize;
        let mut pb = b_start;
        while pb < b_end {
            let pb_idx = if pb < b_col_ind.len() { pb } else { 0usize };
            let col = b_col_ind[pb_idx] as u32;
            let prod = av * b_values[pb_idx];
            let mut h = hash_col(col, mask);
            let mut done = false;
            while !done {
                let cur = g_keys[base + h];
                if cur == EMPTY_KEY {
                    g_keys[base + h] = col;
                    g_vals[base + h] = prod;
                    done = true;
                } else if cur == col {
                    g_vals[base + h] = g_vals[base + h] + prod;
                    done = true;
                } else {
                    h = (h + 1) & mask;
                }
            }
            pb += 1;
        }
        pa += 1;
    }
}

#[cube]
fn sift_down_col_val<F: Float>(
    cols: &mut [i32],
    vals: &mut [F],
    start: usize,
    root_in: usize,
    len: usize,
) {
    let mut root = root_in;
    let mut cont = true;
    while cont {
        let left = root * 2 + 1;
        if left >= len {
            cont = false;
        } else {
            let mut largest = root;
            if cols[start + left] > cols[start + largest] {
                largest = left;
            }
            let right = left + 1;
            if right < len && cols[start + right] > cols[start + largest] {
                largest = right;
            }
            if largest != root {
                let tc = cols[start + root];
                let tv = vals[start + root];
                cols[start + root] = cols[start + largest];
                vals[start + root] = vals[start + largest];
                cols[start + largest] = tc;
                vals[start + largest] = tv;
                root = largest;
            } else {
                cont = false;
            }
        }
    }
}

/// Compact & heapsort one large row from global hash table into `c_col_ind` and `c_values` (5 buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn spgemm_global_compact_sort_kernel<F: Float>(
    g_keys: &[u32],
    g_vals: &[F],
    c_row_ptr: &[i32],
    c_col_ind: &mut [i32],
    c_values: &mut [F],
    row_u32: u32,
    table_cap_u32: u32,
    base_u32: u32,
    #[comptime] write_cols: bool,
) {
    if ABSOLUTE_POS != 0 {
        terminate!();
    }
    let row = row_u32 as usize;
    let c_start = c_row_ptr[row] as usize;
    let c_end = c_row_ptr[row + 1] as usize;
    let len = c_end - c_start;
    let base = base_u32 as usize;
    let tcap = table_cap_u32 as usize;

    let mut dst = c_start;
    let mut s = 0usize;
    while s < tcap {
        let g_idx = if base + s < g_keys.len() {
            base + s
        } else {
            0usize
        };
        let key = g_keys[g_idx];
        if key != EMPTY_KEY && dst < c_col_ind.len() {
            c_col_ind[dst] = key as i32;
            c_values[dst] = g_vals[g_idx];
            dst += 1;
        }
        s += 1;
    }

    if len > 1 {
        let mut k = len / 2;
        while k > 0 {
            k -= 1;
            let k_safe = if k < len { k } else { 0usize };
            sift_down_col_val(c_col_ind, c_values, c_start, k_safe, len);
        }
        let mut heap_end = len - 1;
        while heap_end > 0 {
            let he_idx = if c_start + heap_end < c_col_ind.len() {
                c_start + heap_end
            } else {
                c_start
            };
            let tc = c_col_ind[c_start];
            let tv = c_values[c_start];
            c_col_ind[c_start] = c_col_ind[he_idx];
            c_values[c_start] = c_values[he_idx];
            c_col_ind[he_idx] = tc;
            c_values[he_idx] = tv;
            sift_down_col_val(c_col_ind, c_values, c_start, 0, heap_end);
            heap_end -= 1;
        }
    }
    let _ = write_cols;
}

/// Choose the smallest power-of-two SMEM table capacity for `max_row_flops` (or `MAX_SMEM_TABLE`).
#[inline]
fn choose_smem_table_cap<F: Float>(max_est: usize) -> usize {
    let max_cap = if size_of::<F>() == 8 {
        MAX_SMEM_TABLE_F64
    } else {
        MAX_SMEM_TABLE_F32
    };
    let needed = (max_est.max(1) * 2).next_power_of_two();
    needed.clamp(64, max_cap)
}

#[inline]
fn floor_pow2(x: usize) -> usize {
    let x = x.max(1);
    if x.is_power_of_two() {
        x
    } else {
        x.next_power_of_two() >> 1
    }
}

#[inline]
fn symbolic_rows_per_cta(table_cap: usize) -> usize {
    // 4 bytes per u32 slot, stay <= 16 KB workgroup storage.
    floor_pow2(16384 / (table_cap * 4)).min(64)
}

#[inline]
fn numeric_rows_per_cta<F: Float>(table_cap: usize) -> usize {
    // (4 + sizeof(F)) bytes per slot, stay <= 16 KB workgroup storage.
    let bytes_per_slot = 4 + size_of::<F>();
    floor_pow2(16384 / (table_cap * bytes_per_slot)).min(32)
}

#[allow(clippy::too_many_arguments)]
fn launch_symbolic_count_smem(
    client: &Client,
    a_rp: BufferArg,
    a_ci: BufferArg,
    b_rp: BufferArg,
    b_ci: BufferArg,
    row_nnz: BufferArg,
    overflow_flag: BufferArg,
    m: usize,
    table_cap: usize,
) {
    let rows_per_cta = symbolic_rows_per_cta(table_cap);
    let num_ctas = m.div_ceil(rows_per_cta);
    let (cc, gx) = grid_2d_for_blocks(num_ctas);
    let cd = CubeDim::new_1d(rows_per_cta as u32);
    unsafe {
        spgemm_symbolic_count_smem_kernel::launch_unchecked(
            client,
            cc,
            cd,
            a_rp,
            a_ci,
            b_rp,
            b_ci,
            row_nnz,
            overflow_flag,
            m as u32,
            gx,
            table_cap,
            rows_per_cta,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_symbolic_cols_smem(
    client: &Client,
    a_rp: BufferArg,
    a_ci: BufferArg,
    b_rp: BufferArg,
    b_ci: BufferArg,
    c_rp: BufferArg,
    c_ci: BufferArg,
    m: usize,
    table_cap: usize,
) {
    let rows_per_cta = symbolic_rows_per_cta(table_cap);
    let num_ctas = m.div_ceil(rows_per_cta);
    let (cc, gx) = grid_2d_for_blocks(num_ctas);
    let cd = CubeDim::new_1d(rows_per_cta as u32);
    unsafe {
        spgemm_symbolic_cols_smem_kernel::launch_unchecked(
            client,
            cc,
            cd,
            a_rp,
            a_ci,
            b_rp,
            b_ci,
            c_rp,
            c_ci,
            m as u32,
            gx,
            table_cap,
            rows_per_cta,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_numeric_values_smem<F: Float>(
    client: &Client,
    a_rp: BufferArg,
    a_ci: BufferArg,
    a_val: BufferArg,
    b_rp: BufferArg,
    b_ci: BufferArg,
    b_val: BufferArg,
    c_rp: BufferArg,
    c_val: BufferArg,
    m: usize,
    table_cap: usize,
) {
    let rows_per_cta = numeric_rows_per_cta::<F>(table_cap);
    let num_ctas = m.div_ceil(rows_per_cta);
    let (cc, gx) = grid_2d_for_blocks(num_ctas);
    let cd = CubeDim::new_1d(rows_per_cta as u32);
    unsafe {
        spgemm_numeric_values_smem_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a_rp,
            a_ci,
            a_val,
            b_rp,
            b_ci,
            b_val,
            c_rp,
            c_val,
            m as u32,
            gx,
            table_cap,
            rows_per_cta,
        );
    }
}

/// Reusable symbolic GPU SpGEMM plan for `C = A B` with fixed sparsity patterns.
///
/// Precomputes `c_row_ptr`, sorted `c_col_ind`, the minimal shared-memory hash-table capacity
/// tier, and any large-row fallback schedule so repeated numeric products execute only the numeric
/// hash-accumulation pass with zero host synchronization (and zero GPU allocations whenever no
/// row overflows shared memory).
///
/// # Common Use Cases
/// - **Algebraic multigrid (AMG)**: repeatedly updating Galerkin coarse-grid operators
///   `A_c = Pᵀ A P` when fine-grid coefficients change on a fixed prolongation hierarchy.
/// - **Nonlinear least squares & optimization** (Gauss-Newton / Levenberg-Marquardt): forming
///   normal equations `Jᵀ J` across iterations with an invariant Jacobian sparsity pattern.
/// - **Graph analytics & sparse GNNs**: evaluating sparse adjacency powers (`A²`) or
///   two-hop neighborhood aggregations.
///
/// # References
/// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
/// - Dalton, Olson & Bell (2015), *Optimizing Sparse Matrix–Matrix Multiplication for the GPU*,
///   ACM Trans. Math. Softw. 41(4), Article 25.
pub struct CsrSpgemmPlan {
    nrows: usize,
    ncols: usize,
    inner_dim: usize,
    nnz_c: usize,
    smem_table_cap: usize,
    c_row_ptr: Handle,
    c_col_ind: Handle,
    /// Rows with `row_nnz > MAX_SMEM_ROW_NNZ` paired with their global hash table capacity.
    large_rows: Vec<(usize, usize)>,
    _marker: PhantomData<()>,
}

impl CsrSpgemmPlan {
    /// Analyze the symbolic sparsity structure of `C = A B` on the GPU and build a reusable
    /// SpGEMM plan.
    ///
    /// # Algorithm
    /// Implements a deterministic, zero-atomic row-wise Gustavson hash-table symbolic pipeline
    /// designed to stay within `≤ 16 KB` workgroup shared memory and `≤ 8` storage buffers:
    /// 1. **FLOP upper bound (Pass 0)**: computes `row_flops[i] = Σ_{k ∈ A[i,:]} nnz(B[k,:])` and
    ///    selects the smallest power-of-two SMEM open-addressing hash-table capacity (`64..=512`
    ///    for `f64`, `64..=1024` for `f32`).
    /// 2. **Symbolic row count (Pass 1)**: each thread owns a private SMEM hash table using
    ///    Knuth multiplicative hashing to count distinct output columns per row without shared
    ///    atomics or barriers. Any row exceeding load factor `0.5` sets an overflow sentinel and
    ///    is counted in a private global-memory hash table fallback.
    /// 3. **Prefix scan**: exclusive `u32` scan over `row_nnz` produces `c_row_ptr` and exact
    ///    `nnz_c`.
    /// 4. **Sorted column emission (Pass 2)**: compacts occupied SMEM hash slots and sorts them
    ///    in ascending order with in-place Shellsort to populate `c_col_ind` (large rows emit
    ///    their sorted columns via in-place heapsort during numeric execution).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Left 0-based `m × k` [`CsrMatrix`].
    /// - `b`: Right 0-based `k × n` [`CsrMatrix`].
    ///
    /// # Returns
    /// A [`CsrSpgemmPlan`] holding the output structure of `C = A B`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a.ncols() != b.nrows()`.
    /// - [`LibreSparseError::DeviceError`] if reading back device metadata (max FLOPs, overflow
    ///   flag, large-row counts, or total `nnz_c`) fails.
    ///
    /// # References
    /// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
    ///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
    /// - Dalton, Olson & Bell (2015), *Optimizing Sparse Matrix–Matrix Multiplication for the GPU*,
    ///   ACM Trans. Math. Softw. 41(4), Article 25.
    pub fn analyze<F: Float + CubeElement>(
        client: &Client,
        a: &CsrMatrix<F>,
        b: &CsrMatrix<F>,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        if a.ncols() != b.nrows() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrSpgemmPlan::analyze (A.ncols vs B.nrows)",
                expected: a.ncols(),
                actual: b.nrows(),
            });
        }
        let m = a.nrows();
        let k_dim = a.ncols();
        let n = b.ncols();

        if m == 0 || a.nnz() == 0 || b.nnz() == 0 {
            let zeros = vec![0i32; m + 1];
            return Ok(Self {
                nrows: m,
                ncols: n,
                inner_dim: k_dim,
                nnz_c: 0,
                smem_table_cap: 64,
                c_row_ptr: client.create_from_slice(i32::as_bytes(&zeros)),
                c_col_ind: client.empty(size_of::<i32>()),
                large_rows: Vec::new(),
                _marker: PhantomData,
            });
        }

        // Pass 0: per-row FLOP upper bound to select minimal SMEM hash table size.
        let row_flops = client.empty(m * size_of::<u32>());
        let max_flops_buf = client.create_from_slice(u32::as_bytes(&[0u32]));
        let (cc_m, cd_m) = launch_config_1d(m);
        unsafe {
            spgemm_row_flops_kernel::launch_unchecked(
                client,
                cc_m,
                cd_m,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                b.row_ptr_arg(),
                BufferArg::from_raw_parts(row_flops.clone(), m),
                BufferArg::from_raw_parts(max_flops_buf.clone(), 1),
                m as u32,
            );
        }
        let max_flops = read_u32_at(client, &max_flops_buf, 0)? as usize;
        let smem_table_cap = choose_smem_table_cap::<F>(max_flops.min(n));

        // Pass 1: SMEM symbolic row counts.
        let row_nnz = client.empty((m + 1) * size_of::<u32>());
        let overflow_buf = client.create_from_slice(u32::as_bytes(&[0u32]));
        launch_symbolic_count_smem(
            client,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            b.row_ptr_arg(),
            b.col_ind_arg(),
            unsafe { BufferArg::from_raw_parts(row_nnz.clone(), m + 1) },
            unsafe { BufferArg::from_raw_parts(overflow_buf.clone(), 1) },
            m,
            smem_table_cap,
        );

        let has_overflow = read_u32_at(client, &overflow_buf, 0)? != 0;
        let mut large_rows: Vec<(usize, usize)> = Vec::new();

        if has_overflow {
            // Read row_nnz and row_flops to identify overflow rows and size their global tables.
            let nnz_bytes = client
                .read_one(row_nnz.clone())
                .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
            let nnz_host = u32::from_bytes(&nnz_bytes);
            let flops_bytes = client
                .read_one(row_flops)
                .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
            let flops_host = u32::from_bytes(&flops_bytes);

            let mut large_ids: Vec<u32> = Vec::new();
            let mut max_large_cap = 2048usize;
            for r in 0..m {
                if nnz_host[r] == EMPTY_KEY {
                    let est = (flops_host[r] as usize).min(n).max(smem_table_cap / 2 + 1);
                    let cap = (est * 2).next_power_of_two();
                    max_large_cap = max_large_cap.max(cap);
                    large_ids.push(r as u32);
                    large_rows.push((r, cap));
                }
            }

            if !large_ids.is_empty() {
                let large_buf = client.create_from_slice(u32::as_bytes(&large_ids));
                let g_keys = client.empty(large_ids.len() * max_large_cap * size_of::<u32>());
                let (cc_lg, cd_lg) = launch_config_1d(large_ids.len());
                unsafe {
                    spgemm_symbolic_count_global_kernel::launch_unchecked(
                        client,
                        cc_lg,
                        cd_lg,
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        b.row_ptr_arg(),
                        b.col_ind_arg(),
                        BufferArg::from_raw_parts(large_buf, large_ids.len()),
                        BufferArg::from_raw_parts(g_keys, large_ids.len() * max_large_cap),
                        BufferArg::from_raw_parts(row_nnz.clone(), m + 1),
                        large_ids.len() as u32,
                        max_large_cap as u32,
                    );
                }
            }
        }

        // Exclusive scan on row_nnz -> c_row_ptr & exact nnz_c.
        let scanned = client.empty((m + 1) * size_of::<u32>());
        exclusive_scan_u32(client, &row_nnz, &scanned, m + 1);
        let nnz_c = read_u32_at(client, &scanned, m)? as usize;

        let c_row_ptr = client.empty((m + 1) * size_of::<i32>());
        let (cc_m1, cd_m1) = launch_config_1d(m + 1);
        unsafe {
            u32_to_i32_kernel::launch_unchecked(
                client,
                cc_m1,
                cd_m1,
                BufferArg::from_raw_parts(scanned, m + 1),
                BufferArg::from_raw_parts(c_row_ptr.clone(), m + 1),
                (m + 1) as u32,
            );
        }

        // Pass 2: populate sorted c_col_ind for SMEM rows (large rows are written during numeric).
        let c_col_ind = client.empty(nnz_c.max(1) * size_of::<i32>());
        if nnz_c > 0 {
            launch_symbolic_cols_smem(
                client,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                b.row_ptr_arg(),
                b.col_ind_arg(),
                unsafe { BufferArg::from_raw_parts(c_row_ptr.clone(), m + 1) },
                unsafe { BufferArg::from_raw_parts(c_col_ind.clone(), nnz_c) },
                m,
                smem_table_cap,
            );
        }

        Ok(Self {
            nrows: m,
            ncols: n,
            inner_dim: k_dim,
            nnz_c,
            smem_table_cap,
            c_row_ptr,
            c_col_ind,
            large_rows,
            _marker: PhantomData,
        })
    }

    /// Number of rows `m` of the product matrix `C = A B`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `n` of the product matrix `C = A B`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored structural nonzeros in the product matrix `C = A B`.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz_c
    }

    /// Compute `C = A B` using this precomputed symbolic plan, allocating a new values buffer
    /// while sharing `c_row_ptr` and `c_col_ind`.
    ///
    /// # Algorithm
    /// Allocates `c_values` on the GPU and delegates numeric accumulation to
    /// [`Self::update_values`], executing row-wise SMEM hash-table accumulation (plus global
    /// hash-table heapsort fallback for any ultra-dense rows) with zero floating-point atomics.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Left `m × k` [`CsrMatrix`] matching the sparsity pattern analyzed by
    ///   [`Self::analyze`].
    /// - `b`: Right `k × n` [`CsrMatrix`] matching the sparsity pattern analyzed by
    ///   [`Self::analyze`].
    ///
    /// # Returns
    /// A newly allocated sorted `m × n` [`CsrMatrix`] equal to `C = A B`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` or `b` dimensions do not match this plan.
    ///
    /// # References
    /// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
    ///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
    /// - Dalton, Olson & Bell (2015), *Optimizing Sparse Matrix–Matrix Multiplication for the GPU*,
    ///   ACM Trans. Math. Softw. 41(4), Article 25.
    pub fn compute<F: Float + CubeElement>(
        &self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &CsrMatrix<F>,
    ) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "compute")?;
        if a.nrows() != self.nrows || a.ncols() != self.inner_dim || b.ncols() != self.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrSpgemmPlan::compute",
                expected: self.inner_dim,
                actual: a.ncols(),
            });
        }
        let c_values = client.empty(self.nnz_c.max(1) * size_of::<F>());
        let mut c = CsrMatrix::from_raw_parts_unchecked(
            self.nrows,
            self.ncols,
            self.nnz_c,
            self.c_row_ptr.clone(),
            self.c_col_ind.clone(),
            c_values,
        );
        self.update_values(client, a, b, &mut c)?;
        Ok(c)
    }

    /// Recompute numeric values of `C = A B` in place into an existing `c` created by
    /// [`Self::compute`].
    ///
    /// Executes with **zero host synchronization** and **zero GPU allocations** when all rows fit
    /// in the SMEM hash-table tier (no overflow rows).
    ///
    /// # Algorithm
    /// 1. For every SMEM-resident row (`row_nnz ≤ smem_table_cap / 2`), a single thread
    ///    accumulates `Σ_{k ∈ A[i,:]} A[i, k] · B[k, :]` into its private shared-memory
    ///    open-addressing hash table (`≤ 16 KB` SMEM, 8 storage buffers, zero atomics, zero
    ///    barriers), compacts occupied slots, sorts `(col, val)` ascending via paired Shellsort,
    ///    and writes `c_values`.
    /// 2. For any large overflow rows recorded during [`Self::analyze`], runs a private
    ///    global-memory hash accumulation kernel followed by an in-place paired heapsort compaction
    ///    into `c_col_ind` and `c_values`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Left `m × k` [`CsrMatrix`] with updated values and matching sparsity pattern.
    /// - `b`: Right `k × n` [`CsrMatrix`] with updated values and matching sparsity pattern.
    /// - `c`: Destination `m × n` [`CsrMatrix`] created by [`Self::compute`], updated in place.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a`, `b`, or `c` dimensions or `c.nnz()` do
    ///   not match this plan.
    ///
    /// # References
    /// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
    ///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
    /// - Dalton, Olson & Bell (2015), *Optimizing Sparse Matrix–Matrix Multiplication for the GPU*,
    ///   ACM Trans. Math. Softw. 41(4), Article 25.
    pub fn update_values<F: Float + CubeElement>(
        &self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &CsrMatrix<F>,
        c: &mut CsrMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        if a.nrows() != self.nrows
            || a.ncols() != self.inner_dim
            || b.nrows() != self.inner_dim
            || b.ncols() != self.ncols
            || c.nnz() != self.nnz_c
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrSpgemmPlan::update_values",
                expected: self.nnz_c,
                actual: c.nnz(),
            });
        }
        if self.nnz_c == 0 {
            return Ok(());
        }

        launch_numeric_values_smem::<F>(
            client,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            b.row_ptr_arg(),
            b.col_ind_arg(),
            b.values_arg(),
            c.row_ptr_arg(),
            c.values_arg(),
            self.nrows,
            self.smem_table_cap,
        );

        if !self.large_rows.is_empty() {
            let max_cap = self
                .large_rows
                .iter()
                .map(|&(_, cap)| cap)
                .max()
                .unwrap_or(2048);
            let g_keys = client.empty(max_cap * size_of::<u32>());
            let g_vals = client.empty(max_cap * size_of::<F>());
            for &(row, cap) in &self.large_rows {
                unsafe {
                    spgemm_numeric_global_accum_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(1),
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.values_arg(),
                        b.row_ptr_arg(),
                        b.col_ind_arg(),
                        b.values_arg(),
                        BufferArg::from_raw_parts(g_keys.clone(), max_cap),
                        BufferArg::from_raw_parts(g_vals.clone(), max_cap),
                        row as u32,
                        cap as u32,
                        0u32,
                    );
                    spgemm_global_compact_sort_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(1),
                        BufferArg::from_raw_parts(g_keys.clone(), max_cap),
                        BufferArg::from_raw_parts(g_vals.clone(), max_cap),
                        c.row_ptr_arg(),
                        c.col_ind_arg(),
                        c.values_arg(),
                        row as u32,
                        cap as u32,
                        0u32,
                        true,
                    );
                }
            }
        }
        Ok(())
    }
}

/// Deterministic GPU sparse matrix-matrix multiplication: `C = A B` (sorted CSR output).
///
/// One-shot convenience wrapper that runs [`CsrSpgemmPlan::analyze`] followed by
/// [`CsrSpgemmPlan::compute`]. When multiplying matrices with an invariant sparsity pattern
/// repeatedly (e.g., AMG Galerkin coarsening or Levenberg-Marquardt normal equations), construct
/// a [`CsrSpgemmPlan`] once and call [`CsrSpgemmPlan::update_values`].
///
/// # Algorithm
/// Uses Gustavson's row-wise symbolic + numeric hash-table SpGEMM with private per-thread SMEM
/// hash tables, Shellsort compaction, and global-memory heapsort fallback for wide rows,
/// guaranteeing strictly sorted CSR columns and zero floating-point atomics.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Left 0-based `m × k` [`CsrMatrix`].
/// - `b`: Right 0-based `k × n` [`CsrMatrix`].
///
/// # Returns
/// A newly allocated sorted `m × n` [`CsrMatrix`] equal to `C = A B`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a.ncols() != b.nrows()`.
/// - [`LibreSparseError::DeviceError`] if symbolic metadata readback fails during analysis.
///
/// # References
/// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
/// - Dalton, Olson & Bell (2015), *Optimizing Sparse Matrix–Matrix Multiplication for the GPU*,
///   ACM Trans. Math. Softw. 41(4), Article 25.
pub fn csr_spgemm<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
    b: &CsrMatrix<F>,
) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_spgemm")?;
    let plan = CsrSpgemmPlan::analyze(client, a, b)?;
    plan.compute(client, a, b)
}

/// Deterministic GPU sparse Gram / normal-equations matrix: `G = Aᵀ A` (e.g., `Jᵀ J` for
/// Gauss-Newton / Levenberg-Marquardt).
///
/// # Algorithm
/// Computes the exact deterministic GPU transpose `Aᵀ` via [`CsrTransposePlan`] and multiplies
/// `Aᵀ · A` via [`csr_spgemm`], producing a symmetric, strictly column-sorted `n × n`
/// [`CsrMatrix`] with zero floating-point atomics.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Input 0-based `m × n` [`CsrMatrix`] (such as a sparse Jacobian `J`).
///
/// # Returns
/// A newly allocated sorted `n × n` [`CsrMatrix`] equal to `G = Aᵀ A`.
///
/// # Errors
/// Propagates any [`LibreSparseError`] returned by [`CsrTransposePlan::analyze`],
/// [`CsrTransposePlan::transpose`], or [`csr_spgemm`].
///
/// # References
/// - Gustavson (1978), *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
///   Transposition*, ACM Trans. Math. Softw. 4(3), 250–269.
/// - Dalton, Olson & Bell (2015), *Optimizing Sparse Matrix–Matrix Multiplication for the GPU*,
///   ACM Trans. Math. Softw. 41(4), Article 25.
pub fn csr_gram<F: Float + CubeElement>(client: &Client, a: &CsrMatrix<F>) -> Result<CsrMatrix<F>> {
    crate::context::require_float_support::<F>(client, "csr_gram")?;
    let t_plan = CsrTransposePlan::analyze(client, a)?;
    let at = t_plan.transpose(client, a)?;
    csr_spgemm(client, &at, a)
}
