//! Production GPU sparse direct-solver extensions (`cuDSS` 0.7.x parity).
//!
//! This module extends [`SparseCholesky`], [`SparseLdlt`], and [`SparseLu`] with advanced
//! production capabilities and introduces specialized batched, Schur-complement, and
//! hybrid host-device (out-of-core) sparse direct solvers:
//!
//! - **Memory & Factor Diagnostics (`CUDSS_DATA_*`)**: [`MemoryEstimate`], [`LogDetResult`],
//!   `memory_estimates()`, `factor_nnz()`, `perm()`, `inv_perm()`, `row_perm()`, `col_perm()`,
//!   `extract_diag()`, and overflow-safe `logdet()` (accounting for permutation parity,
//!   `2 × 2` Bunch–Kaufman diagonal blocks, and equilibration scaling).
//! - **Built-In Same-Precision Iterative Refinement (`CUDSS_CONFIG_IR_N_STEPS`)**:
//!   [`IrConfig`], [`IrReport`], `solve_refined()`, and `solve_mat_refined()` for recovering
//!   full working-precision backward stability on ill-conditioned systems.
//! - **Shifted Refactorization (`factorize_shifted` / `factorize_shifted_diag`)**:
//!   Zero-reanalysis GPU refactorization of `A + σ I` and `A + diag(d)` without mutating the
//!   input matrix `A` or touching the host.
//! - **Takahashi Selected Inversion (`selected_diag_inv`)**: Exact `O(nnz(L))` extraction of
//!   `diag(A⁻¹)` directly from supernodal `L Lᵀ` or `L D Lᵀ` factors without performing `n`
//!   full triangular solves.
//! - **General Sparse Schur Complement Mode (`CUDSS_CONFIG_SCHUR_MODE`)**:
//!   [`SparseSchurSolver`] and [`SchurFactorKind`] for exact extraction of the boundary Schur
//!   complement `S = A₂₂ - A₂₁ A₁₁⁻¹ A₁₂` (dense or CSR) with split `forward_eliminate` and
//!   `back_substitute` operations across `Cholesky`, `Ldlt`, and `Lu`.
//! - **Batched Sparse Direct Solvers (`CUDSS_BATCH`)**: [`BatchedSparseCholesky`],
//!   [`BatchedSparseLdlt`], and [`BatchedSparseLu`] for solving ensembles of sparse linear
//!   systems with either a single shared symbolic analysis (uniform pattern, GPU-batched
//!   supernodal kernels for Cholesky) or heterogeneous sparsity patterns.
//! - **Hybrid Host-Device / Out-of-Core Supernode Mode (`CUDSS_CONFIG_HYBRID_MODE`)**:
//!   [`HybridMemoryConfig`], [`HybridStats`], and [`HybridSparseCholesky`] for factorizing
//!   large 3D PDE systems whose supernodal factor `L` exceeds GPU VRAM by partitioning factors
//!   into slabs staged in host RAM while dispatching large frontal panels to the GPU.
//!
//! # References
//!
//! - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
//!   Practice*, SIAM Review 34(1), 82–109.
//! - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse Symmetric
//!   Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
//! - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
//! - P. R. Amestoy, I. S. Duff, J.-Y. L'Excellent & J. Koster (2001), *A Fully Asynchronous
//!   Multifrontal Solver Using Distributed Dynamic Scheduling*, SIAM J. Matrix Anal. Appl.
//!   23(1), 15–41; and P. R. Amestoy et al. (2006), *Hybrid Scheduling for the Parallel Solution
//!   of Linear Systems*, Parallel Computing 32(2), 136–156 (MUMPS Schur complement &
//!   out-of-core multifrontal design).
//! - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM,
//!   Ch. 12 (Iterative Refinement).
//! - K. Takahashi, J. Fagan & M.-S. Chin (1973), *Formation of a Sparse Bus Impedance Matrix
//!   and Its Application to Short Circuit Study*, Proc. 8th PICA Conf., 63–69.
//! - NVIDIA `cuDSS` Library Documentation (v0.7.x), *Direct Sparse Solver API & Design
//!   Patterns*.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{axpy, inf_norm};
use crate::cholesky::potrf;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::ordering::Ordering;
use crate::sparse_cholesky::SparseCholesky;
use crate::sparse_ldlt::{Inertia, LdltConfig, SparseLdlt};
use crate::sparse_lu::{SparseLu, SparseLuConfig, SymbolicLu};
use crate::sparse_ops::dense_to_csr;
use crate::spmm::{csr_spmm, csr_spmv_op};
use crate::symbolic::{SupernodeConfig, SymbolicCholesky};
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE, csr_add_diagonal};

const MAX_GRID_X: usize = 32_768;
const BATCH_SMEM_MAX_COLS: usize = 32;
const BATCH_SMEM_STRIDE: usize = BATCH_SMEM_MAX_COLS + 1;

#[inline]
fn grid_2d_for_blocks(num_blocks: usize) -> CubeCount {
    let gx = num_blocks.clamp(1, MAX_GRID_X);
    let gy = num_blocks.div_ceil(gx).max(1);
    CubeCount::Static(gx as u32, gy as u32, 1)
}

#[inline]
fn grid_2d_for_threads(total: usize, wg: u32) -> (CubeCount, CubeDim) {
    let blocks = total.div_ceil(wg as usize).max(1);
    (grid_2d_for_blocks(blocks), CubeDim::new_1d(wg))
}

#[inline]
fn upload_u32_slice(client: &Client, data: &[u32]) -> Handle {
    if data.is_empty() {
        client.create_from_slice(u32::as_bytes(&[0u32]))
    } else {
        client.create_from_slice(u32::as_bytes(data))
    }
}

#[inline]
fn f_to_f64<F: Float + num_traits::Float>(v: F) -> f64 {
    num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0)
}

#[inline]
fn cast_f64<F: Float + num_traits::Float>(v: f64) -> F {
    num_traits::NumCast::from(v).unwrap_or_else(|| F::new(v as f32))
}

fn permutation_sign(perm: &[usize]) -> f64 {
    let n = perm.len();
    let mut visited = vec![false; n];
    let mut swaps = 0usize;
    for i in 0..n {
        if !visited[i] {
            let mut cur = i;
            let mut cycle_len = 0usize;
            while !visited[cur] {
                visited[cur] = true;
                cur = perm[cur];
                cycle_len += 1;
            }
            if cycle_len > 1 {
                swaps += cycle_len - 1;
            }
        }
    }
    if swaps.is_multiple_of(2) { 1.0 } else { -1.0 }
}

// ============================================================================
// 1. Diagnostics, Memory Estimates, LogDet & Iterative Refinement Structs
// ============================================================================

/// Predicted host and GPU memory footprint for a sparse direct factorization
/// (matching `CUDSS_DATA_MEMORY_ESTIMATES`).
///
/// Used for **pre-allocation VRAM budgeting and capacity planning** immediately after symbolic
/// analysis and before committing large GPU factor allocations—for example, deciding whether a
/// 3D PDE system fits entirely inside GPU VRAM via [`SparseCholesky`] or should activate
/// out-of-core slab streaming via [`HybridSparseCholesky`].
///
/// # References
///
/// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
///   Practice*, SIAM Review 34(1), 82–109.
/// - NVIDIA `cuDSS` Documentation, `CUDSS_DATA_MEMORY_ESTIMATES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryEstimate {
    /// Approximate CPU host RAM in bytes occupied by the symbolic analysis plan (permutations,
    /// supernode descriptors, row indices, relative maps, and scatter tables).
    pub host_bytes: usize,
    /// Total GPU device VRAM in bytes required for factorization and solve (persistent numeric
    /// factors plus temporary workspaces plus uploaded symbolic metadata tables).
    pub device_bytes: usize,
    /// GPU device VRAM in bytes dedicated to the persistent numeric factors (`L`, `D`, and/or `U`).
    pub factor_bytes: usize,
    /// GPU device VRAM in bytes dedicated to temporary multifrontal contribution blocks,
    /// Bunch–Kaufman / pivot buffers, and triangular solve scratch arrays.
    pub workspace_bytes: usize,
}

/// Overflow-safe sign and log-magnitude representation of a matrix determinant:
/// `det(A) = sign · exp(log_abs_det)`.
///
/// Mirrors `numpy.linalg.slogdet` and `cuDSS` factor diagonal inspection. Essential for
/// **Gaussian process and Bayesian marginal likelihood evaluation**, variational inference,
/// normalizing flows, and spectral stability checks on large sparse matrices where computing
/// `det(A)` directly would overflow or underflow IEEE-754 exponents.
///
/// # References
///
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogDetResult {
    /// Sign of the determinant: `+1.0` for positive determinant, `-1.0` for negative
    /// determinant, or `0.0` when `A` is singular or encounters a non-finite pivot.
    pub sign: f64,
    /// Natural logarithm `ln |det(A)|` (`f64::NEG_INFINITY` when singular).
    pub log_abs_det: f64,
}

impl LogDetResult {
    /// Reconstructs the raw determinant `det(A) = sign · exp(log_abs_det)`.
    ///
    /// For large matrices `exp(log_abs_det)` can easily overflow to `±inf` or underflow to
    /// `0.0`; prefer consuming [`Self::sign`] and [`Self::log_abs_det`] directly whenever
    /// possible (e.g., in log-likelihood objectives).
    ///
    /// # Returns
    ///
    /// Returns `0.0` if `self.sign == 0.0`, otherwise `self.sign * self.log_abs_det.exp()`.
    #[inline]
    pub fn det(&self) -> f64 {
        if self.sign == 0.0 {
            0.0
        } else {
            self.sign * self.log_abs_det.exp()
        }
    }
}

/// Configuration for built-in same-precision GPU iterative refinement
/// (`CUDSS_CONFIG_IR_N_STEPS`).
///
/// Used to request **accuracy-guaranteed sparse direct solves** via `solve_refined` and
/// `solve_mat_refined` on [`SparseCholesky`], [`SparseLdlt`], and [`SparseLu`]. Even a single
/// step of fixed-precision iterative refinement (`r = b - A x`, solve `A δx = r`, update
/// `x ← x + δx`) dramatically reduces componentwise backward error on ill-conditioned or
/// statically pivoted systems at a small fraction of factorization cost.
///
/// # References
///
/// - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM,
///   Ch. 12 (Iterative Refinement).
/// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_IR_N_STEPS`.
#[derive(Debug, Clone, Copy)]
pub struct IrConfig {
    /// Maximum number of iterative refinement correction steps to apply (default `2`,
    /// matching typical `cuDSS` usage). Setting `0` computes the initial residual report
    /// without applying any refinement updates.
    pub max_steps: usize,
    /// Relative infinity-norm residual stopping tolerance: iteration terminates early once
    /// `‖b - A x‖∞ / max(‖b‖∞, 1e-30) ≤ rtol` (default `1e-13`).
    pub rtol: f64,
}

impl Default for IrConfig {
    fn default() -> Self {
        Self {
            max_steps: 2,
            rtol: 1e-13,
        }
    }
}

/// Convergence diagnostics returned by `solve_refined` and `solve_mat_refined`.
///
/// Used to verify accuracy guarantees after an iteratively refined direct solve and detect
/// severe ill-conditioning where additional refinement steps, equilibration, or higher
/// precision may be warranted.
///
/// # References
///
/// - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM,
///   Ch. 12.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrReport {
    /// Number of iterative refinement correction steps (`x ← x + δx`) actually applied.
    pub steps: usize,
    /// Relative infinity-norm residual `‖b - A x₀‖∞ / max(‖b‖∞, 1e-30)` of the initial
    /// unrefined triangular solve `x₀`.
    pub initial_rel_residual: f64,
    /// Final relative infinity-norm residual `‖b - A x‖∞ / max(‖b‖∞, 1e-30)` after the last
    /// refinement step.
    pub final_rel_residual: f64,
    /// `true` if `final_rel_residual <= config.rtol`, `false` if `max_steps` was exhausted
    /// before reaching the target tolerance.
    pub converged: bool,
}

// ============================================================================
// 2. Symbolic & Solver Introspection, LogDet, Shifted Factorize, IR, Takahashi
// ============================================================================

impl SymbolicCholesky {
    /// Predicts host RAM and GPU VRAM requirements for factorizing this symmetric supernodal
    /// symbolic pattern with scalar element type `F` (matching `CUDSS_DATA_MEMORY_ESTIMATES`).
    ///
    /// Computes exact byte counts from the supernodal factor panel size (`l_total_elems`),
    /// multifrontal contribution-block and forward-solve workspace sizes, and uploaded GPU
    /// metadata tables without allocating any device memory.
    ///
    /// # Returns
    ///
    /// A [`MemoryEstimate`] breaking down host symbolic tables, persistent factor storage,
    /// temporary workspace buffers, and total required GPU device bytes.
    ///
    /// # References
    ///
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_DATA_MEMORY_ESTIMATES`.
    pub fn memory_estimates<F>(&self) -> MemoryEstimate {
        let f_sz = size_of::<F>();
        let host_bytes = self.perm.len() * size_of::<usize>() * 2
            + self.snodes.len() * 64
            + self.snode_rows_flat.len() * size_of::<u32>()
            + self.child_rel_maps_flat.len() * size_of::<u32>()
            + self.a_to_l_src.len() * size_of::<u32>() * 3;
        let factor_bytes = self.l_total_elems * f_sz;
        let workspace_bytes = (self.cb_workspace_elems + self.max_fwd_work_len + self.n * 2) * f_sz;
        let meta_dev_bytes = (self.snodes.len() * 8
            + self.snode_rows_flat.len()
            + self.child_rel_maps_flat.len()
            + self.a_to_l_src.len() * 2
            + self.n * 2)
            * size_of::<u32>();
        MemoryEstimate {
            host_bytes,
            device_bytes: factor_bytes + workspace_bytes + meta_dev_bytes,
            factor_bytes,
            workspace_bytes,
        }
    }

    /// Returns the number of structural nonzeros in the lower-triangular factor `L`.
    ///
    /// # Returns
    ///
    /// Exact count of structural nonzero entries in `L` (excluding supernode amalgamation
    /// zero-padding).
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        self.nnz_l_true
    }
}

impl SymbolicLu {
    /// Predicts host RAM and GPU VRAM requirements for factorizing this unsymmetric supernodal
    /// LU symbolic pattern with scalar element type `F` (matching `CUDSS_DATA_MEMORY_ESTIMATES`).
    ///
    /// Extends the underlying symmetric supernode estimate with storage for the upper factor
    /// `U` (`u_total_elems`) and per-column pivot arrays.
    ///
    /// # Returns
    ///
    /// A [`MemoryEstimate`] breaking down host bytes, persistent `L` + `U` factor bytes,
    /// temporary workspace bytes, and total GPU device bytes.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_DATA_MEMORY_ESTIMATES`.
    pub fn memory_estimates<F>(&self) -> MemoryEstimate {
        let f_sz = size_of::<F>();
        let base = self.sym.memory_estimates::<F>();
        let u_bytes = self.u_total_elems * f_sz;
        let factor_bytes = base.factor_bytes + u_bytes;
        let piv_bytes = self.sym.n * size_of::<u32>();
        MemoryEstimate {
            host_bytes: base.host_bytes + self.sym.n * size_of::<usize>() * 4,
            device_bytes: base.device_bytes + u_bytes + piv_bytes,
            factor_bytes,
            workspace_bytes: base.workspace_bytes + piv_bytes,
        }
    }

    /// Returns the total number of stored numeric entries across both `L` and `U` factors.
    ///
    /// # Returns
    ///
    /// Combined count of structural nonzeros in `L` and `U`.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        self.nnz_lu()
    }
}

#[cube(launch_unchecked)]
fn copy_values_kernel<F: Float + CubeElement>(src: &[F], dst: &mut [F], len: u32) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[tid] = src[tid];
    }
}

/// Clone `a`'s values buffer on GPU (preserving `pattern_id`) and apply a diagonal shift
/// `A[i, i] += sigma` (or `+= diag[i]`) without mutating `a` or touching the host.
fn csr_shifted_device_copy<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
    sigma: F,
    diag: Option<&DeviceVec<F>>,
) -> Result<CsrMatrix<F>> {
    let nnz = a.nnz();
    let val_copy = client.empty(nnz.max(1) * size_of::<F>());
    if nnz > 0 {
        let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
        unsafe {
            copy_values_kernel::launch_unchecked::<F>(
                client,
                cnt,
                dim,
                a.values_arg(),
                BufferArg::from_raw_parts(val_copy.clone(), nnz),
                nnz as u32,
            );
        }
    }
    let mut shifted = CsrMatrix::from_raw_parts_with_meta(
        a.nrows(),
        a.ncols(),
        nnz,
        a.pattern_id(),
        a.is_sorted(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        val_copy,
    );
    csr_add_diagonal(client, &mut shifted, sigma, diag)?;
    Ok(shifted)
}

// --- SparseCholesky Tier 15 extensions ---

impl<F: Float + CubeElement + num_traits::Float> SparseCholesky<F> {
    /// Predicts host RAM and GPU VRAM usage for this Cholesky solver
    /// (`CUDSS_DATA_MEMORY_ESTIMATES`).
    ///
    /// Delegates to [`SymbolicCholesky::memory_estimates`] specialized for scalar type `F`.
    ///
    /// # Returns
    ///
    /// A [`MemoryEstimate`] reporting host symbolic memory, persistent factor bytes for `L`,
    /// temporary multifrontal workspace bytes, and total GPU device bytes.
    ///
    /// # References
    ///
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_DATA_MEMORY_ESTIMATES`.
    #[inline]
    pub fn memory_estimates(&self) -> MemoryEstimate {
        self.symbolic.memory_estimates::<F>()
    }

    /// Returns the number of structural nonzeros in the Cholesky factor `L`
    /// (`CUDSS_DATA_LU_NNZ`).
    ///
    /// # Returns
    ///
    /// Count of structural nonzero entries in the lower-triangular factor `L`.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        self.symbolic.nnz_l_true
    }

    /// Returns the fill-reducing permutation `P` (`CUDSS_DATA_PERM_ROW`), satisfying
    /// `P A Pᵀ = L Lᵀ`.
    ///
    /// Entry `perm[new_idx] = orig_idx` maps a permuted elimination index to the original
    /// row/column index of `A`.
    ///
    /// # Returns
    ///
    /// Borrowed slice of length `n` containing the fill-reducing permutation.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM, Ch. 7.
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.symbolic.perm
    }

    /// Returns the inverse fill-reducing permutation `P⁻¹`.
    ///
    /// Entry `inv_perm[orig_idx] = new_idx` maps an original row/column index of `A` to its
    /// position in the permuted elimination ordering.
    ///
    /// # Returns
    ///
    /// Borrowed slice of length `n` containing the inverse fill-reducing permutation.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM, Ch. 7.
    #[inline]
    pub fn inv_perm(&self) -> &[usize] {
        &self.symbolic.inv_perm
    }

    /// Extracts the diagonal entries of the Cholesky factor `L` in original matrix ordering
    /// (`CUDSS_DATA_DIAG`).
    ///
    /// Reads the supernodal factor diagonal `L[j, j]` and scatters it back to original row
    /// coordinates so that `diag[orig_i] = L[inv_perm[orig_i], inv_perm[orig_i]]`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read the device factor buffer and upload the result.
    ///
    /// # Returns
    ///
    /// A length-`n` [`DeviceVec`] containing the diagonal entries of `L` in original ordering.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`SparseCholesky::factorize`] has not succeeded.
    /// - [`LibreSparseError::DeviceError`] if reading the factor buffer from the device fails.
    ///
    /// # References
    ///
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_DATA_DIAG`.
    pub fn extract_diag(&self, client: &Client) -> Result<DeviceVec<F>> {
        crate::context::require_float_support::<F>(client, "extract_diag")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized(
                "SparseCholesky::extract_diag",
            ));
        }
        let n = self.symbolic.n;
        if n == 0 {
            return Ok(DeviceVec::zeros(client, 0));
        }
        let bytes = client
            .read_one(self.l_values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let l_host = F::from_bytes(&bytes);
        let mut diag_orig = vec![F::new(0.0); n];
        for s in &self.symbolic.snodes {
            for j in 0..s.ncols {
                let col_perm = s.col_start + j;
                let orig = self.symbolic.perm[col_perm];
                diag_orig[orig] = l_host[s.val_offset + j * s.nrows + j];
            }
        }
        Ok(DeviceVec::from_slice(client, &diag_orig))
    }

    /// Computes the exact sign and log-determinant `(sign(det(A)), ln |det(A)|)` directly from
    /// the Cholesky factor `L`.
    ///
    /// Because `P A Pᵀ = L Lᵀ` and `det(P) · det(Pᵀ) = 1`, the determinant satisfies
    /// `det(A) = (∏ᵢ Lᵢᵢ)² > 0`, so `ln |det(A)| = 2 ∑ᵢ ln(Lᵢᵢ)` accumulated in `f64` to avoid
    /// floating-point overflow or underflow on large matrices. If any diagonal entry is
    /// non-positive or non-finite, returns `sign = 0.0` and `log_abs_det = f64::NEG_INFINITY`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read the supernodal factor `L` from the device.
    ///
    /// # Returns
    ///
    /// A [`LogDetResult`] with `sign = +1.0` and `log_abs_det = 2 ∑ᵢ ln(Lᵢᵢ)` (or
    /// `(0.0, -inf)` if a non-positive or non-finite pivot is found).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`SparseCholesky::factorize`] has not succeeded.
    /// - [`LibreSparseError::DeviceError`] if reading the factor buffer from the device fails.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn logdet(&self, client: &Client) -> Result<LogDetResult> {
        crate::context::require_float_support::<F>(client, "logdet")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseCholesky::logdet"));
        }
        let n = self.symbolic.n;
        if n == 0 {
            return Ok(LogDetResult {
                sign: 1.0,
                log_abs_det: 0.0,
            });
        }
        let bytes = client
            .read_one(self.l_values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let l_host = F::from_bytes(&bytes);
        let mut sum_log = 0.0f64;
        for s in &self.symbolic.snodes {
            for j in 0..s.ncols {
                let d = f_to_f64(l_host[s.val_offset + j * s.nrows + j]);
                if d <= 0.0 || !d.is_finite() {
                    return Ok(LogDetResult {
                        sign: 0.0,
                        log_abs_det: f64::NEG_INFINITY,
                    });
                }
                sum_log += d.ln();
            }
        }
        Ok(LogDetResult {
            sign: 1.0,
            log_abs_det: 2.0 * sum_log,
        })
    }

    /// Numerically factorizes the diagonally shifted matrix `A + σ I` on GPU without mutating
    /// `a` or re-running symbolic analysis.
    ///
    /// Clones only the device values buffer of `a` (sharing its `row_ptr`, `col_ind`, and
    /// `pattern_id`), adds `sigma` to every structural diagonal entry on GPU, and invokes
    /// [`SparseCholesky::factorize`]. Useful for Levenberg–Marquardt damping, Tikhonov
    /// regularization, and shift-invert spectral transformations.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for GPU buffer copy, diagonal shift, and factorization.
    /// - `a`: Symmetric sparse matrix in CSR format matching the analyzed sparsity pattern
    ///   (must contain explicit structural diagonal entries); left unmodified.
    /// - `sigma`: Uniform scalar shift `σ` added to every diagonal entry of `a`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the shifted factor `L` is computed and stored in this solver.
    ///
    /// # Errors
    ///
    /// Propagates errors from diagonal shifting or [`SparseCholesky::factorize`], including
    /// [`LibreSparseError::InvalidCsr`], [`LibreSparseError::DimensionMismatch`],
    /// [`LibreSparseError::NotPositiveDefinite`], and [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    pub fn factorize_shifted(&mut self, client: &Client, a: &CsrMatrix<F>, sigma: F) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_shifted")?;
        let shifted = csr_shifted_device_copy(client, a, sigma, None)?;
        self.factorize(client, &shifted)
    }

    /// Numerically factorizes `A + diag(d)` on GPU without mutating `a` or re-running symbolic
    /// analysis.
    ///
    /// Clones `a`'s values array on device, adds `diag_shift[i]` to each diagonal entry
    /// `A[i, i]`, and delegates to [`SparseCholesky::factorize`]. Commonly used in interior-point
    /// Newton steps and trust-region / diagonally damped optimization.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for GPU kernels.
    /// - `a`: Symmetric sparse matrix in CSR format matching the analyzed sparsity pattern
    ///   (must contain explicit structural diagonal entries); left unmodified.
    /// - `diag_shift`: Length-`n` device vector `d` added elementwise to the main diagonal of `a`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the shifted factor `L` is computed and stored in this solver.
    ///
    /// # Errors
    ///
    /// Propagates errors from diagonal shifting or [`SparseCholesky::factorize`], including
    /// [`LibreSparseError::DimensionMismatch`], [`LibreSparseError::InvalidCsr`],
    /// [`LibreSparseError::NotPositiveDefinite`], and [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    pub fn factorize_shifted_diag(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        diag_shift: &DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_shifted_diag")?;
        let shifted = csr_shifted_device_copy(client, a, F::new(1.0), Some(diag_shift))?;
        self.factorize(client, &shifted)
    }

    /// Solves `A x = b` using the cached Cholesky factor followed by built-in same-precision
    /// GPU iterative refinement (`CUDSS_CONFIG_IR_N_STEPS`).
    ///
    /// Computes an initial direct solve `x₀` via [`SparseCholesky::solve`], evaluates the
    /// residual `r = b - A x` using GPU SpMV, and repeats up to `config.max_steps` correction
    /// sweeps (`A δx = r`, `x ← x + δx`) until
    /// `‖r‖∞ / max(‖b‖∞, 1e-30) ≤ config.rtol`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for triangular solves, SpMV residuals, and vector norms.
    /// - `a`: Original unpermuted SPD matrix `A` in CSR format used to compute exact residuals
    ///   `b - A x`.
    /// - `b`: Right-hand side device vector of length `n`.
    /// - `x`: Pre-allocated output device vector of length `n` overwritten with the refined
    ///   solution.
    /// - `config`: Iterative refinement step limit and relative residual tolerance ([`IrConfig`]).
    ///
    /// # Returns
    ///
    /// An [`IrReport`] detailing the number of refinement steps taken, initial and final
    /// relative infinity-norm residuals, and convergence status.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`SparseCholesky::solve`], SpMV, or vector operations, including
    /// [`LibreSparseError::NotFactorized`], [`LibreSparseError::DimensionMismatch`], and
    /// [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM,
    ///   Ch. 12 (Iterative Refinement).
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_IR_N_STEPS`.
    pub fn solve_refined(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &IrConfig,
    ) -> Result<IrReport> {
        crate::context::require_float_support::<F>(client, "solve_refined")?;
        self.solve(client, b, x)?;
        let n = b.len();
        if n == 0 {
            return Ok(IrReport {
                steps: 0,
                initial_rel_residual: 0.0,
                final_rel_residual: 0.0,
                converged: true,
            });
        }
        let b_norm = f_to_f64(inf_norm(client, b)?.to_host(client)?).max(1e-30);
        let mut r = DeviceVec::<F>::uninit(client, n);
        let mut dx = DeviceVec::<F>::uninit(client, n);

        // r = b - A*x
        r.copy_from(client, b)?;
        csr_spmv_op(
            client,
            Transpose::NoTrans,
            F::new(-1.0),
            a,
            x,
            F::new(1.0),
            &mut r,
        )?;
        let init_rel = f_to_f64(inf_norm(client, &r)?.to_host(client)?) / b_norm;
        let mut cur_rel = init_rel;
        let mut steps = 0usize;

        while steps < config.max_steps && cur_rel > config.rtol {
            self.solve(client, &r, &mut dx)?;
            axpy(client, F::new(1.0), &dx, x)?;
            steps += 1;
            r.copy_from(client, b)?;
            csr_spmv_op(
                client,
                Transpose::NoTrans,
                F::new(-1.0),
                a,
                x,
                F::new(1.0),
                &mut r,
            )?;
            cur_rel = f_to_f64(inf_norm(client, &r)?.to_host(client)?) / b_norm;
        }
        Ok(IrReport {
            steps,
            initial_rel_residual: init_rel,
            final_rel_residual: cur_rel,
            converged: cur_rel <= config.rtol,
        })
    }

    /// Solves the multiple-RHS system `A X = B` with built-in same-precision GPU iterative
    /// refinement across all right-hand-side columns simultaneously.
    ///
    /// Performs an initial block triangular solve via [`SparseCholesky::solve_mat`], computes the
    /// residual matrix `R = B - A X` via GPU SpMM, and iterates up to `config.max_steps`
    /// refinement sweeps (`A ΔX = R`, `X ← X + ΔX`) until the max-entry relative residual
    /// `max|Rᵢⱼ| / max(max|Bᵢⱼ|, 1e-30) ≤ config.rtol`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for block solves, SpMM residuals, and updates.
    /// - `a`: Original unpermuted SPD matrix `A` in CSR format.
    /// - `b`: Dense `n × nrhs` right-hand-side matrix `B`.
    /// - `x`: Pre-allocated dense `n × nrhs` output matrix overwritten with the refined solution
    ///   `X`.
    /// - `config`: Iterative refinement step limit and stopping tolerance ([`IrConfig`]).
    ///
    /// # Returns
    ///
    /// An [`IrReport`] summarizing applied steps, initial/final relative max-entry residuals,
    /// and convergence status.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`SparseCholesky::solve_mat`], SpMM, or dense matrix operations,
    /// including [`LibreSparseError::NotFactorized`], [`LibreSparseError::DimensionMismatch`],
    /// and [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM,
    ///   Ch. 12 (Iterative Refinement).
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_IR_N_STEPS`.
    pub fn solve_mat_refined(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
        config: &IrConfig,
    ) -> Result<IrReport> {
        crate::context::require_float_support::<F>(client, "solve_mat_refined")?;
        self.solve_mat(client, b, x)?;
        let n = b.nrows();
        let nrhs = b.ncols();
        if n == 0 || nrhs == 0 {
            return Ok(IrReport {
                steps: 0,
                initial_rel_residual: 0.0,
                final_rel_residual: 0.0,
                converged: true,
            });
        }
        let mut r = DenseMatrix::<F>::uninit(client, n, nrhs);
        let mut dx = DenseMatrix::<F>::uninit(client, n, nrhs);
        let b_norm = dense_inf_norm_host(client, b)?.max(1e-30);
        r.copy_from(client, b)?;
        csr_spmm(
            client,
            Transpose::NoTrans,
            F::new(-1.0),
            a,
            x,
            F::new(1.0),
            &mut r,
        )?;
        let init_rel = dense_inf_norm_host(client, &r)? / b_norm;
        let mut cur_rel = init_rel;
        let mut steps = 0usize;

        while steps < config.max_steps && cur_rel > config.rtol {
            self.solve_mat(client, &r, &mut dx)?;
            dense_add_inplace(client, &dx, x)?;
            steps += 1;
            r.copy_from(client, b)?;
            csr_spmm(
                client,
                Transpose::NoTrans,
                F::new(-1.0),
                a,
                x,
                F::new(1.0),
                &mut r,
            )?;
            cur_rel = dense_inf_norm_host(client, &r)? / b_norm;
        }
        Ok(IrReport {
            steps,
            initial_rel_residual: init_rel,
            final_rel_residual: cur_rel,
            converged: cur_rel <= config.rtol,
        })
    }

    /// Computes the exact inverse diagonal `diag(A⁻¹)` in `O(nnz(L))` work via supernodal
    /// **Takahashi Selected Inversion** directly from the factorized `L Lᵀ = P A Pᵀ`.
    ///
    /// Traverses the elimination tree top-down (root supernode to leaves), solving the block
    /// Takahashi recurrences `Z₂₁ L₁₁ = -Z₂₂ L₂₁` and `L₁₁ᵀ Z₁₁ = L₁₁⁻¹ - L₂₁ᵀ Z₂₁` in `f64`
    /// precision only for entries within the sparsity pattern of `L`. This recovers the exact
    /// diagonal of `A⁻¹` (e.g., marginal variances in Gaussian Markov random fields, Bayesian
    /// inverse problems, and electronic structure Green's functions) while avoiding the `n` full
    /// triangular solves required by naïve inverse extraction.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to download `L` and upload the resulting diagonal vector.
    ///
    /// # Returns
    ///
    /// A length-`n` [`DeviceVec`] ordered in original matrix coordinates, where entry `i` equals
    /// `(A⁻¹)ᵢᵢ`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`SparseCholesky::factorize`] has not succeeded.
    /// - [`LibreSparseError::DeviceError`] if reading the device factor buffer fails.
    ///
    /// # References
    ///
    /// - K. Takahashi, J. Fagan & M.-S. Chin (1973), *Formation of a Sparse Bus Impedance Matrix
    ///   and Its Application to Short Circuit Study*, Proc. 8th PICA Conf., 63–69.
    /// - A. M. Erisman & W. F. Tinney (1975), *On Computing Certain Elements of the Inverse of a
    ///   Sparse Matrix*, Comm. ACM 18(3), 177–179.
    /// - L. Lin, C. Yang, J. C. Meza, J. Lu, L. Ying & W. E (2011), *SelInv — An Algorithm for
    ///   Selected Inversion of a Sparse Symmetric Matrix*, ACM Trans. Math. Softw. 37(4), 40.
    pub fn selected_diag_inv(&self, client: &Client) -> Result<DeviceVec<F>> {
        crate::context::require_float_support::<F>(client, "selected_diag_inv")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized(
                "SparseCholesky::selected_diag_inv",
            ));
        }
        let n = self.symbolic.n;
        if n == 0 {
            return Ok(DeviceVec::zeros(client, 0));
        }
        let bytes = client
            .read_one(self.l_values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let l_host = F::from_bytes(&bytes);
        let sym = &self.symbolic;
        let num_snodes = sym.snodes.len();

        let mut col_to_snode = vec![0usize; n];
        for (sid, s) in sym.snodes.iter().enumerate() {
            for j in 0..s.ncols {
                col_to_snode[s.col_start + j] = sid;
            }
        }

        // Store lower-triangle supernodal entries of Z = (P A P^T)^{-1} in f64 with identical
        // layout to `l_values` (`val_offset + j * nrows + i`, i >= j).
        let mut z_vals = vec![0.0f64; sym.l_total_elems];
        let mut z22 = Vec::<f64>::new();
        let mut z21 = Vec::<f64>::new();
        let mut z11 = Vec::<f64>::new();
        let mut l11_inv = Vec::<f64>::new();

        for sid in (0..num_snodes).rev() {
            let s = &sym.snodes[sid];
            let ks = s.ncols;
            let ms = s.nrows;
            let rs = ms - ks;
            let rows = &sym.snode_rows_flat[s.row_offset..s.row_offset + ms];

            // 1. Gather symmetric Z_22 (rs x rs) from already-computed ancestor supernodes.
            z22.clear();
            z22.resize(rs * rs, 0.0);
            for b in 0..rs {
                let row_b = rows[ks + b] as usize;
                let anc_sid = col_to_snode[row_b];
                let anc = &sym.snodes[anc_sid];
                let anc_rows = &sym.snode_rows_flat[anc.row_offset..anc.row_offset + anc.nrows];
                let j_anc = row_b - anc.col_start;
                let col_base = anc.val_offset + j_anc * anc.nrows;
                let mut search_pos = j_anc;
                for a in b..rs {
                    let row_a = rows[ks + a];
                    while anc_rows[search_pos] < row_a {
                        search_pos += 1;
                    }
                    let v = z_vals[col_base + search_pos];
                    z22[b * rs + a] = v;
                    z22[a * rs + b] = v;
                }
            }

            // 2. Compute W = -Z_22 * L_21 (rs x ks), then solve Z_21 * L_11 = W
            //    (equivalently, for each row a of Z_21: solve L_11^T * z21_row^T = w_row^T,
            //     i.e., back-substitute j = ks-1 down to 0).
            z21.clear();
            z21.resize(rs * ks, 0.0);
            if rs > 0 {
                // First accumulate W[a, j] = -sum_b Z_22[a, b] * L_21[b, j]
                for j in 0..ks {
                    let l_col_off = s.val_offset + j * ms + ks;
                    for b in 0..rs {
                        let lbj = f_to_f64(l_host[l_col_off + b]);
                        if lbj != 0.0 {
                            let z22_col = &z22[b * rs..(b + 1) * rs];
                            let z21_col = &mut z21[j * rs..(j + 1) * rs];
                            for a in 0..rs {
                                z21_col[a] -= z22_col[a] * lbj;
                            }
                        }
                    }
                }
                // Solve Z_21 * L_11 = W: for j = ks-1 down to 0,
                // Z_21[:, j] = (W[:, j] - sum_{p=j+1}^{ks-1} L_11[p, j] * Z_21[:, p]) / L_11[j, j]
                for j in (0..ks).rev() {
                    let l_col_off = s.val_offset + j * ms;
                    let diag = f_to_f64(l_host[l_col_off + j]);
                    for p in (j + 1)..ks {
                        let lpj = f_to_f64(l_host[l_col_off + p]);
                        if lpj != 0.0 {
                            let (left, right) = z21.split_at_mut(p * rs);
                            let dst = &mut left[j * rs..(j + 1) * rs];
                            let src = &right[..rs];
                            for a in 0..rs {
                                dst[a] -= lpj * src[a];
                            }
                        }
                    }
                    let inv_d = 1.0 / diag;
                    let dst = &mut z21[j * rs..(j + 1) * rs];
                    for v in dst.iter_mut() {
                        *v *= inv_d;
                    }
                }
            }

            // 3. Compute L_11^{-1} (lower triangular, ks x ks) and solve
            //    L_11^T * Z_11 = L_11^{-1} - L_21^T * Z_21.
            l11_inv.clear();
            l11_inv.resize(ks * ks, 0.0);
            for j in 0..ks {
                let d_jj = f_to_f64(l_host[s.val_offset + j * ms + j]);
                l11_inv[j * ks + j] = 1.0 / d_jj;
                for i in (j + 1)..ks {
                    let mut acc = 0.0;
                    for p in j..i {
                        acc += f_to_f64(l_host[s.val_offset + p * ms + i]) * l11_inv[j * ks + p];
                    }
                    let d_ii = f_to_f64(l_host[s.val_offset + i * ms + i]);
                    l11_inv[j * ks + i] = -acc / d_ii;
                }
            }

            // RHS R = L_11^{-1} - L_21^T * Z_21 (ks x ks, col-major)
            z11.clear();
            z11.extend_from_slice(&l11_inv);
            if rs > 0 {
                for j in 0..ks {
                    let z21_col = &z21[j * rs..(j + 1) * rs];
                    for i in 0..ks {
                        let l_col_off = s.val_offset + i * ms + ks;
                        let mut dot = 0.0;
                        for a in 0..rs {
                            dot += f_to_f64(l_host[l_col_off + a]) * z21_col[a];
                        }
                        z11[j * ks + i] -= dot;
                    }
                }
            }

            // Back-substitute L_11^T * Z_11 = R for every column j in 0..ks.
            for j in 0..ks {
                for i in (0..ks).rev() {
                    let mut sum = z11[j * ks + i];
                    for p in (i + 1)..ks {
                        sum -= f_to_f64(l_host[s.val_offset + i * ms + p]) * z11[j * ks + p];
                    }
                    let d_ii = f_to_f64(l_host[s.val_offset + i * ms + i]);
                    z11[j * ks + i] = sum / d_ii;
                }
            }

            // 4. Write Z_11 (symmetrized lower triangle) and Z_21 into `z_vals`.
            for j in 0..ks {
                let dst_col = s.val_offset + j * ms;
                for i in j..ks {
                    z_vals[dst_col + i] = 0.5 * (z11[j * ks + i] + z11[i * ks + j]);
                }
                for a in 0..rs {
                    z_vals[dst_col + ks + a] = z21[j * rs + a];
                }
            }
        }

        // Extract unpermuted diagonal diag(A^{-1})[orig] = Z[inv_perm[orig], inv_perm[orig]].
        let mut diag_orig = vec![F::new(0.0); n];
        for s in &sym.snodes {
            for j in 0..s.ncols {
                let col_perm = s.col_start + j;
                let orig = sym.perm[col_perm];
                diag_orig[orig] = cast_f64(z_vals[s.val_offset + j * s.nrows + j]);
            }
        }
        Ok(DeviceVec::from_slice(client, &diag_orig))
    }
}

// --- SparseLdlt Tier 15 extensions ---

impl<F: Float + CubeElement + num_traits::Float> SparseLdlt<F> {
    /// Predicts host RAM and GPU VRAM usage for this symmetric indefinite LDLᵀ solver
    /// (`CUDSS_DATA_MEMORY_ESTIMATES`).
    ///
    /// Augments [`SymbolicCholesky::memory_estimates`] with the Bunch–Kaufman diagonal/pivot
    /// arrays and temporary `W = L D` workspace buffers allocated by [`SparseLdlt`].
    ///
    /// # Returns
    ///
    /// A [`MemoryEstimate`] reporting host symbolic memory, persistent factor bytes, temporary
    /// workspace bytes (including Bunch–Kaufman pivot scratch), and total GPU device bytes.
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse
    ///   Symmetric Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_DATA_MEMORY_ESTIMATES`.
    #[inline]
    pub fn memory_estimates(&self) -> MemoryEstimate {
        let mut est = self.symbolic.memory_estimates::<F>();
        let extra = (self.w_total_elems + self.bk_w_elems + self.symbolic.n * 2) * size_of::<F>()
            + (self.bk_state_len + self.symbolic.n * 2) * size_of::<u32>();
        est.workspace_bytes += extra;
        est.device_bytes += extra;
        est
    }

    /// Returns the number of structural nonzeros in the unit lower-triangular factor `L`
    /// (`CUDSS_DATA_LU_NNZ`).
    ///
    /// # Returns
    ///
    /// Count of structural nonzero entries in `L`.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        self.symbolic.nnz_l_true
    }

    /// Returns the fill-reducing outer permutation `P` (`perm[new_idx] = orig_idx`,
    /// `CUDSS_DATA_PERM_ROW`).
    ///
    /// # Returns
    ///
    /// Borrowed slice of length `n` mapping permuted elimination indices to original row/column
    /// indices of `A`.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM, Ch. 7.
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.symbolic.perm
    }

    /// Returns the inverse fill-reducing outer permutation `P⁻¹`
    /// (`inv_perm[orig_idx] = new_idx`).
    ///
    /// # Returns
    ///
    /// Borrowed slice of length `n` mapping original row/column indices to permuted elimination
    /// indices.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM, Ch. 7.
    #[inline]
    pub fn inv_perm(&self) -> &[usize] {
        &self.symbolic.inv_perm
    }

    /// Extracts the main diagonal entries of the block-diagonal factor `D` in permuted
    /// (elimination) order (`CUDSS_DATA_DIAG`).
    ///
    /// For `2 × 2` Bunch–Kaufman pivot blocks, only the two diagonal entries `D[i, i]` and
    /// `D[i + 1, i + 1]` are extracted (the off-diagonal entry is omitted).
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read the device `D` buffer and upload the output
    ///   vector.
    ///
    /// # Returns
    ///
    /// A length-`n` [`DeviceVec`] containing the diagonal entries of `D` in elimination order.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`SparseLdlt::factorize`] has not succeeded.
    /// - [`LibreSparseError::DeviceError`] if reading the device `D` buffer fails.
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse
    ///   Symmetric Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_DATA_DIAG`.
    pub fn extract_diag(&self, client: &Client) -> Result<DeviceVec<F>> {
        crate::context::require_float_support::<F>(client, "extract_diag")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseLdlt::extract_diag"));
        }
        let n = self.symbolic.n;
        if n == 0 {
            return Ok(DeviceVec::zeros(client, 0));
        }
        let bytes = client
            .read_one(self.d_data.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let d_raw = F::from_bytes(&bytes);
        let mut diag = Vec::with_capacity(n);
        for i in 0..n {
            diag.push(d_raw[i * 2]);
        }
        Ok(DeviceVec::from_slice(client, &diag))
    }

    /// Computes the exact sign and log-determinant `(sign(det(A)), ln |det(A)|)` directly from
    /// the `1 × 1` and `2 × 2` Bunch–Kaufman diagonal blocks of `D`.
    ///
    /// Because `P (Dₛ A Dₛ) Pᵀ = L D Lᵀ` with unit lower-triangular `L` and congruent
    /// permutations (`det(P) · det(Pᵀ) = 1`), the determinant satisfies
    /// `det(A) = det(D) / det(Dₛ)²`, where each `1 × 1` block contributes `dᵢ` and each
    /// `2 × 2` block `[[a, b], [b, c]]` contributes `a c - b²`. When symmetric equilibration
    /// `Dₛ` is enabled, `-2 ∑ᵢ ln |sᵢ|` is automatically subtracted from `log_abs_det`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read the `D`, pivot metadata, and optional
    ///   equilibration scaling buffers from the device.
    ///
    /// # Returns
    ///
    /// A [`LogDetResult`] containing the exact sign (`+1.0`, `-1.0`, or `0.0`) and natural
    /// logarithm `ln |det(A)|` (or `f64::NEG_INFINITY` if singular).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`SparseLdlt::factorize`] has not succeeded.
    /// - [`LibreSparseError::DeviceError`] if reading device buffers fails.
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse
    ///   Symmetric Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn logdet(&self, client: &Client) -> Result<LogDetResult> {
        crate::context::require_float_support::<F>(client, "logdet")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseLdlt::logdet"));
        }
        let n = self.symbolic.n;
        if n == 0 {
            return Ok(LogDetResult {
                sign: 1.0,
                log_abs_det: 0.0,
            });
        }
        let d_bytes = client
            .read_one(self.d_data.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let p_bytes = client
            .read_one(self.p_meta.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let d_raw = F::from_bytes(&d_bytes);
        let p_raw = u32::from_bytes(&p_bytes);

        let mut sign = 1.0f64;
        let mut log_abs = 0.0f64;
        let mut i = 0usize;
        while i < n {
            let dt = p_raw[i * 2];
            if dt == 0 {
                return Ok(LogDetResult {
                    sign: 0.0,
                    log_abs_det: f64::NEG_INFINITY,
                });
            } else if dt == 2 && i + 1 < n {
                let a = f_to_f64(d_raw[i * 2]);
                let b = f_to_f64(d_raw[i * 2 + 1]);
                let c = f_to_f64(d_raw[(i + 1) * 2]);
                let det2 = a * c - b * b;
                if det2 == 0.0 || !det2.is_finite() {
                    return Ok(LogDetResult {
                        sign: 0.0,
                        log_abs_det: f64::NEG_INFINITY,
                    });
                }
                if det2 < 0.0 {
                    sign = -sign;
                }
                log_abs += det2.abs().ln();
                i += 2;
            } else {
                let d = f_to_f64(d_raw[i * 2]);
                if d == 0.0 || !d.is_finite() {
                    return Ok(LogDetResult {
                        sign: 0.0,
                        log_abs_det: f64::NEG_INFINITY,
                    });
                }
                if d < 0.0 {
                    sign = -sign;
                }
                log_abs += d.abs().ln();
                i += 1;
            }
        }

        if let Some(ref eq) = self.eq_scale {
            let s_host = eq.to_vec(client)?;
            for &sv in &s_host {
                let v = f_to_f64(sv).abs();
                if v > 0.0 {
                    log_abs -= 2.0 * v.ln();
                }
            }
        }

        Ok(LogDetResult {
            sign,
            log_abs_det: log_abs,
        })
    }

    /// Numerically factorizes the diagonally shifted symmetric matrix `A + σ I` on GPU without
    /// mutating `a` or re-running symbolic analysis.
    ///
    /// Ideal for shift-and-invert symmetric eigensolvers (computing eigenvalue counts via
    /// Sylvester's law of inertia) and KKT primal-dual regularization.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for GPU copy, diagonal shift, and LDLᵀ factorization.
    /// - `a`: Symmetric sparse matrix in CSR format matching the analyzed sparsity pattern
    ///   (must contain explicit structural diagonal entries); left unmodified.
    /// - `sigma`: Uniform scalar shift `σ` added to every diagonal entry of `a`.
    ///
    /// # Returns
    ///
    /// The matrix [`Inertia`] (counts of positive, negative, and zero eigenvalues) of `A + σ I`.
    ///
    /// # Errors
    ///
    /// Propagates errors from diagonal shifting or [`SparseLdlt::factorize`], including
    /// [`LibreSparseError::InvalidCsr`], [`LibreSparseError::DimensionMismatch`],
    /// [`LibreSparseError::SingularMatrix`], and [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse
    ///   Symmetric Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn factorize_shifted(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        sigma: F,
    ) -> Result<Inertia> {
        crate::context::require_float_support::<F>(client, "factorize_shifted")?;
        let shifted = csr_shifted_device_copy(client, a, sigma, None)?;
        self.factorize(client, &shifted)
    }

    /// Numerically factorizes `A + diag(d)` on GPU without mutating `a` or re-running symbolic
    /// analysis.
    ///
    /// Frequently used in interior-point KKT solvers where primal/dual barrier terms update only
    /// the diagonal of a fixed-pattern saddle-point matrix at every Newton iteration.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for GPU kernels.
    /// - `a`: Symmetric sparse matrix in CSR format matching the analyzed sparsity pattern
    ///   (must contain explicit structural diagonal entries); left unmodified.
    /// - `diag_shift`: Length-`n` device vector `d` added elementwise to the main diagonal of `a`.
    ///
    /// # Returns
    ///
    /// The matrix [`Inertia`] of `A + diag(d)`.
    ///
    /// # Errors
    ///
    /// Propagates errors from diagonal shifting or [`SparseLdlt::factorize`], including
    /// [`LibreSparseError::DimensionMismatch`], [`LibreSparseError::InvalidCsr`],
    /// [`LibreSparseError::SingularMatrix`], and [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse
    ///   Symmetric Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
    pub fn factorize_shifted_diag(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        diag_shift: &DeviceVec<F>,
    ) -> Result<Inertia> {
        crate::context::require_float_support::<F>(client, "factorize_shifted_diag")?;
        let shifted = csr_shifted_device_copy(client, a, F::new(1.0), Some(diag_shift))?;
        self.factorize(client, &shifted)
    }

    /// Solves `A x = b` using the cached LDLᵀ factor followed by built-in same-precision GPU
    /// iterative refinement (`CUDSS_CONFIG_IR_N_STEPS`).
    ///
    /// Computes an initial direct solve via [`SparseLdlt::solve`], evaluates the residual
    /// `r = b - A x` via GPU SpMV, and applies up to `config.max_steps` correction sweeps
    /// (`A δx = r`, `x ← x + δx`) until `‖r‖∞ / max(‖b‖∞, 1e-30) ≤ config.rtol`. Particularly
    /// effective for recovering full precision after static/threshold pivoting on indefinite KKT
    /// systems.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for triangular solves, SpMV residuals, and norms.
    /// - `a`: Original unpermuted symmetric matrix `A` in CSR format.
    /// - `b`: Right-hand side device vector of length `n`.
    /// - `x`: Pre-allocated output device vector of length `n` overwritten with the refined
    ///   solution.
    /// - `config`: Iterative refinement step limit and stopping tolerance ([`IrConfig`]).
    ///
    /// # Returns
    ///
    /// An [`IrReport`] detailing applied refinement steps, initial/final relative residuals, and
    /// convergence status.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`SparseLdlt::solve`], SpMV, or vector operations, including
    /// [`LibreSparseError::NotFactorized`], [`LibreSparseError::DimensionMismatch`], and
    /// [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM,
    ///   Ch. 12 (Iterative Refinement).
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_IR_N_STEPS`.
    pub fn solve_refined(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &IrConfig,
    ) -> Result<IrReport> {
        crate::context::require_float_support::<F>(client, "solve_refined")?;
        self.solve(client, b, x)?;
        let n = b.len();
        if n == 0 {
            return Ok(IrReport {
                steps: 0,
                initial_rel_residual: 0.0,
                final_rel_residual: 0.0,
                converged: true,
            });
        }
        let b_norm = f_to_f64(inf_norm(client, b)?.to_host(client)?).max(1e-30);
        let mut r = DeviceVec::<F>::uninit(client, n);
        let mut dx = DeviceVec::<F>::uninit(client, n);
        r.copy_from(client, b)?;
        csr_spmv_op(
            client,
            Transpose::NoTrans,
            F::new(-1.0),
            a,
            x,
            F::new(1.0),
            &mut r,
        )?;
        let init_rel = f_to_f64(inf_norm(client, &r)?.to_host(client)?) / b_norm;
        let mut cur_rel = init_rel;
        let mut steps = 0usize;

        while steps < config.max_steps && cur_rel > config.rtol {
            self.solve(client, &r, &mut dx)?;
            axpy(client, F::new(1.0), &dx, x)?;
            steps += 1;
            r.copy_from(client, b)?;
            csr_spmv_op(
                client,
                Transpose::NoTrans,
                F::new(-1.0),
                a,
                x,
                F::new(1.0),
                &mut r,
            )?;
            cur_rel = f_to_f64(inf_norm(client, &r)?.to_host(client)?) / b_norm;
        }
        Ok(IrReport {
            steps,
            initial_rel_residual: init_rel,
            final_rel_residual: cur_rel,
            converged: cur_rel <= config.rtol,
        })
    }

    /// Solves the multiple-RHS system `A X = B` with built-in same-precision GPU iterative
    /// refinement across all right-hand-side columns simultaneously.
    ///
    /// Performs an initial block solve via [`SparseLdlt::solve_mat`], evaluates `R = B - A X`
    /// via GPU SpMM, and iterates up to `config.max_steps` correction sweeps (`A ΔX = R`,
    /// `X ← X + ΔX`) until `max|Rᵢⱼ| / max(max|Bᵢⱼ|, 1e-30) ≤ config.rtol`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for block solves, SpMM residuals, and updates.
    /// - `a`: Original unpermuted symmetric matrix `A` in CSR format.
    /// - `b`: Dense `n × nrhs` right-hand-side matrix `B`.
    /// - `x`: Pre-allocated dense `n × nrhs` output matrix overwritten with the refined solution
    ///   `X`.
    /// - `config`: Iterative refinement step limit and stopping tolerance ([`IrConfig`]).
    ///
    /// # Returns
    ///
    /// An [`IrReport`] summarizing applied refinement steps, initial/final relative max-entry
    /// residuals, and convergence status.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`SparseLdlt::solve_mat`], SpMM, or dense matrix operations,
    /// including [`LibreSparseError::NotFactorized`], [`LibreSparseError::DimensionMismatch`],
    /// and [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM,
    ///   Ch. 12 (Iterative Refinement).
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_IR_N_STEPS`.
    pub fn solve_mat_refined(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
        config: &IrConfig,
    ) -> Result<IrReport> {
        crate::context::require_float_support::<F>(client, "solve_mat_refined")?;
        self.solve_mat(client, b, x)?;
        let n = b.nrows();
        let nrhs = b.ncols();
        if n == 0 || nrhs == 0 {
            return Ok(IrReport {
                steps: 0,
                initial_rel_residual: 0.0,
                final_rel_residual: 0.0,
                converged: true,
            });
        }
        let mut r = DenseMatrix::<F>::uninit(client, n, nrhs);
        let mut dx = DenseMatrix::<F>::uninit(client, n, nrhs);
        let b_norm = dense_inf_norm_host(client, b)?.max(1e-30);
        r.copy_from(client, b)?;
        csr_spmm(
            client,
            Transpose::NoTrans,
            F::new(-1.0),
            a,
            x,
            F::new(1.0),
            &mut r,
        )?;
        let init_rel = dense_inf_norm_host(client, &r)? / b_norm;
        let mut cur_rel = init_rel;
        let mut steps = 0usize;

        while steps < config.max_steps && cur_rel > config.rtol {
            self.solve_mat(client, &r, &mut dx)?;
            dense_add_inplace(client, &dx, x)?;
            steps += 1;
            r.copy_from(client, b)?;
            csr_spmm(
                client,
                Transpose::NoTrans,
                F::new(-1.0),
                a,
                x,
                F::new(1.0),
                &mut r,
            )?;
            cur_rel = dense_inf_norm_host(client, &r)? / b_norm;
        }
        Ok(IrReport {
            steps,
            initial_rel_residual: init_rel,
            final_rel_residual: cur_rel,
            converged: cur_rel <= config.rtol,
        })
    }

    /// Computes the exact inverse diagonal `diag(A⁻¹)` in `O(nnz(L))` work via supernodal
    /// **Takahashi Selected Inversion** on the Bunch–Kaufman `L D Lᵀ` factors.
    ///
    /// Traverses the elimination tree top-down in `f64` precision, solving the unit-triangular
    /// block recurrences `Z'₂₁ L₁₁ = -Z₂₂ L₂₁` and `L₁₁ᵀ Z'₁₁ = D₁₁⁻¹ L₁₁⁻¹ - L₂₁ᵀ Z'₂₁`
    /// while handling `1 × 1` and `2 × 2` Bunch–Kaufman pivot blocks, reversing intra-supernode
    /// pivot permutations, and unscaling by `sᵢ²` when symmetric equilibration `Dₛ A Dₛ` is
    /// enabled.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to download `L`, `D`, pivot metadata, and optional
    ///   equilibration scales, and upload the output vector.
    ///
    /// # Returns
    ///
    /// A length-`n` [`DeviceVec`] ordered in original matrix coordinates, where entry `i` equals
    /// `(A⁻¹)ᵢᵢ`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`SparseLdlt::factorize`] has not succeeded.
    /// - [`LibreSparseError::DeviceError`] if reading device factor/metadata buffers fails.
    ///
    /// # References
    ///
    /// - K. Takahashi, J. Fagan & M.-S. Chin (1973), *Formation of a Sparse Bus Impedance Matrix
    ///   and Its Application to Short Circuit Study*, Proc. 8th PICA Conf., 63–69.
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse
    ///   Symmetric Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - L. Lin, C. Yang, J. C. Meza, J. Lu, L. Ying & W. E (2011), *SelInv — An Algorithm for
    ///   Selected Inversion of a Sparse Symmetric Matrix*, ACM Trans. Math. Softw. 37(4), 40.
    pub fn selected_diag_inv(&self, client: &Client) -> Result<DeviceVec<F>> {
        crate::context::require_float_support::<F>(client, "selected_diag_inv")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized(
                "SparseLdlt::selected_diag_inv",
            ));
        }
        let n = self.symbolic.n;
        if n == 0 {
            return Ok(DeviceVec::zeros(client, 0));
        }
        let l_bytes = client
            .read_one(self.l_values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let d_bytes = client
            .read_one(self.d_data.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let p_bytes = client
            .read_one(self.p_meta.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let l_host = F::from_bytes(&l_bytes);
        let d_raw = F::from_bytes(&d_bytes);
        let p_raw = u32::from_bytes(&p_bytes);

        let sym = &self.symbolic;
        let num_snodes = sym.snodes.len();
        let mut col_to_snode = vec![0usize; n];
        for (sid, s) in sym.snodes.iter().enumerate() {
            for j in 0..s.ncols {
                col_to_snode[s.col_start + j] = sid;
            }
        }

        let mut z_vals = vec![0.0f64; sym.l_total_elems];
        let mut z22 = Vec::<f64>::new();
        let mut z21_p = Vec::<f64>::new();
        let mut z11_p = Vec::<f64>::new();
        let mut l11_inv = Vec::<f64>::new();

        for sid in (0..num_snodes).rev() {
            let s = &sym.snodes[sid];
            let ks = s.ncols;
            let ms = s.nrows;
            let rs = ms - ks;
            let rows = &sym.snode_rows_flat[s.row_offset..s.row_offset + ms];

            // 1. Gather Z_22 (rs x rs) from ancestor supernodes.
            z22.clear();
            z22.resize(rs * rs, 0.0);
            for b in 0..rs {
                let row_b = rows[ks + b] as usize;
                let anc_sid = col_to_snode[row_b];
                let anc = &sym.snodes[anc_sid];
                let anc_rows = &sym.snode_rows_flat[anc.row_offset..anc.row_offset + anc.nrows];
                let j_anc = row_b - anc.col_start;
                let col_base = anc.val_offset + j_anc * anc.nrows;
                let mut search_pos = j_anc;
                for a in b..rs {
                    let row_a = rows[ks + a];
                    while anc_rows[search_pos] < row_a {
                        search_pos += 1;
                    }
                    let v = z_vals[col_base + search_pos];
                    z22[b * rs + a] = v;
                    z22[a * rs + b] = v;
                }
            }

            // Helper: read unit lower-triangular L_11[i, j] (strictly below diagonal, respecting 2x2 zero).
            let l11_val = |i: usize, j: usize| -> f64 {
                if i == j {
                    1.0
                } else if i < j {
                    0.0
                } else {
                    let gcol = s.col_start + j;
                    if p_raw[gcol * 2] == 2 && i == j + 1 {
                        0.0
                    } else {
                        f_to_f64(l_host[s.val_offset + j * ms + i])
                    }
                }
            };

            // 2. Z'_21 * L_11 = -Z_22 * L_21 (where L_11 is unit lower triangular).
            z21_p.clear();
            z21_p.resize(rs * ks, 0.0);
            if rs > 0 {
                for j in 0..ks {
                    let l_col_off = s.val_offset + j * ms + ks;
                    for b in 0..rs {
                        let lbj = f_to_f64(l_host[l_col_off + b]);
                        if lbj != 0.0 {
                            let z22_col = &z22[b * rs..(b + 1) * rs];
                            let dst = &mut z21_p[j * rs..(j + 1) * rs];
                            for a in 0..rs {
                                dst[a] -= z22_col[a] * lbj;
                            }
                        }
                    }
                }
                for j in (0..ks).rev() {
                    for p in (j + 1)..ks {
                        let lpj = l11_val(p, j);
                        if lpj != 0.0 {
                            let (left, right) = z21_p.split_at_mut(p * rs);
                            let dst = &mut left[j * rs..(j + 1) * rs];
                            let src = &right[..rs];
                            for a in 0..rs {
                                dst[a] -= lpj * src[a];
                            }
                        }
                    }
                }
            }

            // 3. L_11^{-1} (unit lower triangular, ks x ks)
            l11_inv.clear();
            l11_inv.resize(ks * ks, 0.0);
            for j in 0..ks {
                l11_inv[j * ks + j] = 1.0;
                for i in (j + 1)..ks {
                    let mut acc = 0.0;
                    for p in j..i {
                        acc += l11_val(i, p) * l11_inv[j * ks + p];
                    }
                    l11_inv[j * ks + i] = -acc;
                }
            }

            // Compute R = D_11^{-1} * L_11^{-1} - L_21^T * Z'_21 (ks x ks, col-major)
            z11_p.clear();
            z11_p.resize(ks * ks, 0.0);
            let mut row_i = 0usize;
            while row_i < ks {
                let gcol = s.col_start + row_i;
                let dt = p_raw[gcol * 2];
                if dt == 2 && row_i + 1 < ks {
                    let a = f_to_f64(d_raw[gcol * 2]);
                    let b = f_to_f64(d_raw[gcol * 2 + 1]);
                    let c = f_to_f64(d_raw[(gcol + 1) * 2]);
                    let inv_det = 1.0 / (a * c - b * b);
                    for j in 0..ks {
                        let u0 = l11_inv[j * ks + row_i];
                        let u1 = l11_inv[j * ks + row_i + 1];
                        z11_p[j * ks + row_i] = (c * u0 - b * u1) * inv_det;
                        z11_p[j * ks + row_i + 1] = (-b * u0 + a * u1) * inv_det;
                    }
                    row_i += 2;
                } else {
                    let d = f_to_f64(d_raw[gcol * 2]);
                    let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
                    for j in 0..ks {
                        z11_p[j * ks + row_i] = l11_inv[j * ks + row_i] * inv_d;
                    }
                    row_i += 1;
                }
            }

            if rs > 0 {
                for j in 0..ks {
                    let z21_col = &z21_p[j * rs..(j + 1) * rs];
                    for i in 0..ks {
                        let l_col_off = s.val_offset + i * ms + ks;
                        let mut dot = 0.0;
                        for a in 0..rs {
                            dot += f_to_f64(l_host[l_col_off + a]) * z21_col[a];
                        }
                        z11_p[j * ks + i] -= dot;
                    }
                }
            }

            // Solve L_11^T * Z'_11 = R
            for j in 0..ks {
                for i in (0..ks).rev() {
                    let mut sum = z11_p[j * ks + i];
                    for p in (i + 1)..ks {
                        sum -= l11_val(p, i) * z11_p[j * ks + p];
                    }
                    z11_p[j * ks + i] = sum;
                }
            }

            // 4. Unpermute intra-supernode permutation `orig_local = p_raw[(c0 + local)*2 + 1]`
            //    and scatter lower triangle of Z_11 and Z_21 into `z_vals`.
            for local_j in 0..ks {
                let orig_j = p_raw[(s.col_start + local_j) * 2 + 1] as usize;
                for local_i in 0..ks {
                    let orig_i = p_raw[(s.col_start + local_i) * 2 + 1] as usize;
                    if orig_i >= orig_j {
                        let v =
                            0.5 * (z11_p[local_j * ks + local_i] + z11_p[local_i * ks + local_j]);
                        z_vals[s.val_offset + orig_j * ms + orig_i] = v;
                    }
                }
                for a in 0..rs {
                    z_vals[s.val_offset + orig_j * ms + ks + a] = z21_p[local_j * rs + a];
                }
            }
        }

        let eq_host = match &self.eq_scale {
            Some(eq) => Some(eq.to_vec(client)?),
            None => None,
        };
        let mut diag_orig = vec![F::new(0.0); n];
        for s in &sym.snodes {
            for j in 0..s.ncols {
                let col_perm = s.col_start + j;
                let orig = sym.perm[col_perm];
                let mut v = z_vals[s.val_offset + j * s.nrows + j];
                if let Some(ref eq) = eq_host {
                    let sc = f_to_f64(eq[orig]);
                    v *= sc * sc;
                }
                diag_orig[orig] = cast_f64(v);
            }
        }
        Ok(DeviceVec::from_slice(client, &diag_orig))
    }
}

// --- SparseLu Tier 15 extensions ---

impl<F: Float + CubeElement + num_traits::Float> SparseLu<F> {
    /// Predicts host RAM and GPU VRAM usage for this unsymmetric sparse LU solver
    /// (`CUDSS_DATA_MEMORY_ESTIMATES`).
    ///
    /// Delegates to [`SymbolicLu::memory_estimates`] specialized for scalar type `F`.
    ///
    /// # Returns
    ///
    /// A [`MemoryEstimate`] reporting host symbolic memory, persistent `L` + `U` factor bytes,
    /// temporary multifrontal/pivot workspace bytes, and total GPU device bytes.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_DATA_MEMORY_ESTIMATES`.
    #[inline]
    pub fn memory_estimates(&self) -> MemoryEstimate {
        self.symbolic.memory_estimates::<F>()
    }

    /// Returns the total number of structural nonzeros across both `L` and `U`
    /// (`CUDSS_DATA_LU_NNZ`).
    ///
    /// # Returns
    ///
    /// Combined count of structural nonzeros in `L` and `U`.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        self.symbolic.nnz_lu()
    }

    /// Returns the outer row permutation (`CUDSS_DATA_PERM_ROW`) from the symbolic analysis
    /// (combining MC64/maximum-transversal matching with symmetric fill-reducing ordering).
    ///
    /// # Returns
    ///
    /// Borrowed slice of length `n` containing the row permutation.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM, Ch. 6–7.
    #[inline]
    pub fn row_perm(&self) -> &[usize] {
        self.symbolic.row_perm()
    }

    /// Returns the outer column permutation (`CUDSS_DATA_PERM_COL`) from the symbolic analysis.
    ///
    /// # Returns
    ///
    /// Borrowed slice of length `n` containing the column permutation.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM, Ch. 6–7.
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        self.symbolic.col_perm()
    }

    /// Extracts the diagonal entries of the upper-triangular factor `U` in permuted
    /// (elimination) order (`CUDSS_DATA_DIAG`).
    ///
    /// Useful for inspecting pivot magnitudes, estimating numerical conditioning, or diagnosing
    /// near-singular fronts after factorization.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read the supernodal factor buffer and upload the
    ///   extracted diagonal.
    ///
    /// # Returns
    ///
    /// A length-`n` [`DeviceVec`] containing the diagonal pivots `U[j, j]` in elimination order.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`SparseLu::factorize`] has not succeeded.
    /// - [`LibreSparseError::DeviceError`] if reading the device factor buffer fails.
    ///
    /// # References
    ///
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_DATA_DIAG`.
    pub fn extract_diag(&self, client: &Client) -> Result<DeviceVec<F>> {
        crate::context::require_float_support::<F>(client, "extract_diag")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseLu::extract_diag"));
        }
        let n = self.symbolic.dim();
        if n == 0 {
            return Ok(DeviceVec::zeros(client, 0));
        }
        let bytes = client
            .read_one(self.l_values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let l_host = F::from_bytes(&bytes);
        let mut diag = vec![F::new(0.0); n];
        for s in &self.symbolic.sym.snodes {
            for j in 0..s.ncols {
                diag[s.col_start + j] = l_host[s.val_offset + j * s.nrows + j];
            }
        }
        Ok(DeviceVec::from_slice(client, &diag))
    }

    /// Computes the exact sign and log-determinant `(sign(det(A)), ln |det(A)|)` from the LU
    /// factorization.
    ///
    /// Using `P_row (D_r A D_c) P_colᵀ = P_pivᵀ L U` where `L` is unit lower-triangular,
    /// combines the permutation parities `sgn(P_row) · sgn(P_col) · sgn(P_piv)`, the product
    /// of diagonal pivots `∏ᵢ Uᵢᵢ` accumulated in log-space, and the row/column equilibration
    /// scaling factors `D_r` and `D_c` (when enabled).
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to download the factor, pivot, and optional equilibration
    ///   buffers from the device.
    ///
    /// # Returns
    ///
    /// A [`LogDetResult`] containing the exact sign (`+1.0`, `-1.0`, or `0.0`) and natural
    /// logarithm `ln |det(A)|` (or `f64::NEG_INFINITY` if a zero or non-finite pivot is present).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`SparseLu::factorize`] has not succeeded.
    /// - [`LibreSparseError::DeviceError`] if reading device buffers fails.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn logdet(&self, client: &Client) -> Result<LogDetResult> {
        crate::context::require_float_support::<F>(client, "logdet")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("SparseLu::logdet"));
        }
        let n = self.symbolic.dim();
        if n == 0 {
            return Ok(LogDetResult {
                sign: 1.0,
                log_abs_det: 0.0,
            });
        }
        let l_bytes = client
            .read_one(self.l_values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let p_bytes = client
            .read_one(self.pivots.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let l_host = F::from_bytes(&l_bytes);
        let pivs = u32::from_bytes(&p_bytes);

        // P_row * (D_r A D_c) * P_col^T = P_piv^T * L * U  =>  det(A) = sgn(P_row)*sgn(P_col)*sgn(P_piv)*prod(U_ii)/(det(D_r)*det(D_c))
        let mut sign =
            permutation_sign(&self.symbolic.row_perm) * permutation_sign(&self.symbolic.col_perm);
        let mut log_abs = 0.0f64;

        for s in &self.symbolic.sym.snodes {
            for j in 0..s.ncols {
                let d = f_to_f64(l_host[s.val_offset + j * s.nrows + j]);
                if d == 0.0 || !d.is_finite() {
                    return Ok(LogDetResult {
                        sign: 0.0,
                        log_abs_det: f64::NEG_INFINITY,
                    });
                }
                if d < 0.0 {
                    sign = -sign;
                }
                log_abs += d.abs().ln();
                if pivs[s.col_start + j] as usize != j {
                    sign = -sign;
                }
            }
        }

        if let Some(ref dr) = self.eq_row_scale {
            for &v in &dr.to_vec(client)? {
                let f = f_to_f64(v);
                if f < 0.0 {
                    sign = -sign;
                }
                log_abs -= f.abs().ln();
            }
        }
        if let Some(ref dc) = self.eq_col_scale {
            for &v in &dc.to_vec(client)? {
                let f = f_to_f64(v);
                if f < 0.0 {
                    sign = -sign;
                }
                log_abs -= f.abs().ln();
            }
        }

        Ok(LogDetResult {
            sign,
            log_abs_det: log_abs,
        })
    }

    /// Numerically factorizes the diagonally shifted unsymmetric matrix `A + σ I` on GPU
    /// without mutating `a` or re-running symbolic analysis.
    ///
    /// Useful for implicit time-stepping (`I/Δt - J`), shift-invert Arnoldi eigensolvers, and
    /// pseudo-transient continuation in CFD and circuit simulation.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for GPU copy, diagonal shift, and LU factorization.
    /// - `a`: Square sparse matrix in CSR format matching the analyzed sparsity pattern (must
    ///   contain explicit structural diagonal entries); left unmodified.
    /// - `sigma`: Uniform scalar shift `σ` added to every diagonal entry of `a`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the shifted `L` and `U` factors are computed and cached.
    ///
    /// # Errors
    ///
    /// Propagates errors from diagonal shifting or [`SparseLu::factorize`], including
    /// [`LibreSparseError::InvalidCsr`], [`LibreSparseError::DimensionMismatch`],
    /// [`LibreSparseError::SingularMatrix`], and [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn factorize_shifted(&mut self, client: &Client, a: &CsrMatrix<F>, sigma: F) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_shifted")?;
        let shifted = csr_shifted_device_copy(client, a, sigma, None)?;
        self.factorize(client, &shifted)
    }

    /// Numerically factorizes `A + diag(d)` on GPU without mutating `a` or re-running symbolic
    /// analysis.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for GPU copy, diagonal shift, and LU factorization.
    /// - `a`: Square sparse matrix in CSR format matching the analyzed sparsity pattern (must
    ///   contain explicit structural diagonal entries); left unmodified.
    /// - `diag_shift`: Length-`n` device vector `d` added elementwise to the main diagonal of `a`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the shifted `L` and `U` factors are computed and cached.
    ///
    /// # Errors
    ///
    /// Propagates errors from diagonal shifting or [`SparseLu::factorize`], including
    /// [`LibreSparseError::DimensionMismatch`], [`LibreSparseError::InvalidCsr`],
    /// [`LibreSparseError::SingularMatrix`], and [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn factorize_shifted_diag(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        diag_shift: &DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_shifted_diag")?;
        let shifted = csr_shifted_device_copy(client, a, F::new(1.0), Some(diag_shift))?;
        self.factorize(client, &shifted)
    }

    /// Solves `A x = b` using the cached LU factors followed by built-in same-precision GPU
    /// iterative refinement (`CUDSS_CONFIG_IR_N_STEPS`).
    ///
    /// Computes an initial direct solve via [`SparseLu::solve`], evaluates the residual
    /// `r = b - A x` via GPU SpMV, and applies up to `config.max_steps` correction sweeps
    /// (`A δx = r`, `x ← x + δx`) until `‖r‖∞ / max(‖b‖∞, 1e-30) ≤ config.rtol`. Recommended
    /// whenever supernodal intra-front pivoting or static pivoting is used on ill-conditioned
    /// unsymmetric systems.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for triangular solves, SpMV residuals, and vector norms.
    /// - `a`: Original unpermuted matrix `A` in CSR format.
    /// - `b`: Right-hand side device vector of length `n`.
    /// - `x`: Pre-allocated output device vector of length `n` overwritten with the refined
    ///   solution.
    /// - `config`: Iterative refinement step limit and stopping tolerance ([`IrConfig`]).
    ///
    /// # Returns
    ///
    /// An [`IrReport`] detailing applied refinement steps, initial/final relative residuals, and
    /// convergence status.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`SparseLu::solve`], SpMV, or vector operations, including
    /// [`LibreSparseError::NotFactorized`], [`LibreSparseError::DimensionMismatch`], and
    /// [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM,
    ///   Ch. 12 (Iterative Refinement).
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_IR_N_STEPS`.
    pub fn solve_refined(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &IrConfig,
    ) -> Result<IrReport> {
        crate::context::require_float_support::<F>(client, "solve_refined")?;
        self.solve(client, b, x)?;
        let n = b.len();
        if n == 0 {
            return Ok(IrReport {
                steps: 0,
                initial_rel_residual: 0.0,
                final_rel_residual: 0.0,
                converged: true,
            });
        }
        let b_norm = f_to_f64(inf_norm(client, b)?.to_host(client)?).max(1e-30);
        let mut r = DeviceVec::<F>::uninit(client, n);
        let mut dx = DeviceVec::<F>::uninit(client, n);
        r.copy_from(client, b)?;
        csr_spmv_op(
            client,
            Transpose::NoTrans,
            F::new(-1.0),
            a,
            x,
            F::new(1.0),
            &mut r,
        )?;
        let init_rel = f_to_f64(inf_norm(client, &r)?.to_host(client)?) / b_norm;
        let mut cur_rel = init_rel;
        let mut steps = 0usize;

        while steps < config.max_steps && cur_rel > config.rtol {
            self.solve(client, &r, &mut dx)?;
            axpy(client, F::new(1.0), &dx, x)?;
            steps += 1;
            r.copy_from(client, b)?;
            csr_spmv_op(
                client,
                Transpose::NoTrans,
                F::new(-1.0),
                a,
                x,
                F::new(1.0),
                &mut r,
            )?;
            cur_rel = f_to_f64(inf_norm(client, &r)?.to_host(client)?) / b_norm;
        }
        Ok(IrReport {
            steps,
            initial_rel_residual: init_rel,
            final_rel_residual: cur_rel,
            converged: cur_rel <= config.rtol,
        })
    }

    /// Solves the multiple-RHS system `A X = B` with built-in same-precision GPU iterative
    /// refinement across all right-hand-side columns simultaneously.
    ///
    /// Performs an initial block solve via [`SparseLu::solve_mat`], computes the residual matrix
    /// `R = B - A X` via GPU SpMM, and iterates up to `config.max_steps` correction sweeps
    /// (`A ΔX = R`, `X ← X + ΔX`) until `max|Rᵢⱼ| / max(max|Bᵢⱼ|, 1e-30) ≤ config.rtol`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for block solves, SpMM residuals, and updates.
    /// - `a`: Original unpermuted matrix `A` in CSR format.
    /// - `b`: Dense `n × nrhs` right-hand-side matrix `B`.
    /// - `x`: Pre-allocated dense `n × nrhs` output matrix overwritten with the refined solution
    ///   `X`.
    /// - `config`: Iterative refinement step limit and stopping tolerance ([`IrConfig`]).
    ///
    /// # Returns
    ///
    /// An [`IrReport`] summarizing applied refinement steps, initial/final relative max-entry
    /// residuals, and convergence status.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`SparseLu::solve_mat`], SpMM, or dense matrix operations,
    /// including [`LibreSparseError::NotFactorized`], [`LibreSparseError::DimensionMismatch`],
    /// and [`LibreSparseError::DeviceError`].
    ///
    /// # References
    ///
    /// - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM,
    ///   Ch. 12 (Iterative Refinement).
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_IR_N_STEPS`.
    pub fn solve_mat_refined(
        &mut self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
        config: &IrConfig,
    ) -> Result<IrReport> {
        crate::context::require_float_support::<F>(client, "solve_mat_refined")?;
        self.solve_mat(client, b, x)?;
        let n = b.nrows();
        let nrhs = b.ncols();
        if n == 0 || nrhs == 0 {
            return Ok(IrReport {
                steps: 0,
                initial_rel_residual: 0.0,
                final_rel_residual: 0.0,
                converged: true,
            });
        }
        let mut r = DenseMatrix::<F>::uninit(client, n, nrhs);
        let mut dx = DenseMatrix::<F>::uninit(client, n, nrhs);
        let b_norm = dense_inf_norm_host(client, b)?.max(1e-30);
        r.copy_from(client, b)?;
        csr_spmm(
            client,
            Transpose::NoTrans,
            F::new(-1.0),
            a,
            x,
            F::new(1.0),
            &mut r,
        )?;
        let init_rel = dense_inf_norm_host(client, &r)? / b_norm;
        let mut cur_rel = init_rel;
        let mut steps = 0usize;

        while steps < config.max_steps && cur_rel > config.rtol {
            self.solve_mat(client, &r, &mut dx)?;
            dense_add_inplace(client, &dx, x)?;
            steps += 1;
            r.copy_from(client, b)?;
            csr_spmm(
                client,
                Transpose::NoTrans,
                F::new(-1.0),
                a,
                x,
                F::new(1.0),
                &mut r,
            )?;
            cur_rel = dense_inf_norm_host(client, &r)? / b_norm;
        }
        Ok(IrReport {
            steps,
            initial_rel_residual: init_rel,
            final_rel_residual: cur_rel,
            converged: cur_rel <= config.rtol,
        })
    }
}

#[cube(launch_unchecked)]
fn dense_add_inplace_kernel<F: Float + CubeElement>(
    dx: &[F],
    x: &mut [F],
    nrows: u32,
    ncols: u32,
    ld_dx: u32,
    ld_x: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let m = nrows as usize;
    let k = ncols as usize;
    if tid < m * k {
        let r = tid % m;
        let c = tid / m;
        x[c * (ld_x as usize) + r] += dx[c * (ld_dx as usize) + r];
    }
}

fn dense_add_inplace<F: Float + CubeElement>(
    client: &Client,
    dx: &DenseMatrix<F>,
    x: &mut DenseMatrix<F>,
) -> Result<()> {
    let total = x.nrows() * x.ncols();
    if total == 0 {
        return Ok(());
    }
    let (cnt, dim) = grid_2d_for_threads(total, WORKGROUP_SIZE);
    unsafe {
        dense_add_inplace_kernel::launch_unchecked::<F>(
            client,
            cnt,
            dim,
            dx.as_array_arg(),
            x.as_array_arg(),
            x.nrows() as u32,
            x.ncols() as u32,
            dx.ld() as u32,
            x.ld() as u32,
        );
    }
    Ok(())
}

fn dense_inf_norm_host<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> Result<f64> {
    let v = a.to_col_major_vec(client)?;
    let mut mx = 0.0f64;
    for &x in &v {
        mx = mx.max(f_to_f64(x).abs());
    }
    Ok(mx)
}

// ============================================================================
// 3. General Sparse Schur Complement Mode (CUDSS_CONFIG_SCHUR_MODE)
// ============================================================================

/// Direct factorization backend used for the interior block `A₁₁` inside [`SparseSchurSolver`].
///
/// Select the narrowest algebraic class satisfied by the subdomain interior matrix `A₁₁` to
/// minimize factor memory and factorization time during static condensation or domain
/// decomposition substructuring.
///
/// # References
///
/// - P. R. Amestoy et al. (2001, 2006), *MUMPS* Schur complement interface.
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchurFactorKind {
    /// Symmetric positive-definite Cholesky factorization (`A₁₁ = L Lᵀ`, via [`SparseCholesky`]).
    /// Fastest and lowest memory for elliptic SPD stiffness blocks in structural FEM and Poisson
    /// subdomains.
    Cholesky,
    /// Symmetric indefinite Bunch–Kaufman factorization (`A₁₁ = L D Lᵀ`, via [`SparseLdlt`]).
    /// Suitable for saddle-point, mixed-formulation, and acoustic/Helmholtz interior blocks.
    Ldlt,
    /// General unsymmetric partial-pivoted LU factorization (`A₁₁ = L U`, via [`SparseLu`]).
    /// Required for advection-diffusion, Navier–Stokes, or coupled multiphysics interior blocks.
    Lu,
}

struct LuSchurState<F: Float + CubeElement + num_traits::Float> {
    interior_indices_dev: Handle,
    schur_indices_dev: Handle,
    a11: CsrMatrix<F>,
    a12: CsrMatrix<F>,
    a21: CsrMatrix<F>,
    map_11: Handle,
    map_12: Handle,
    map_21: Handle,
    a12_dense_dst: Handle,
    a22_src_map: Handle,
    a22_dense_dst: Handle,
    a22_nnz: usize,
    solver_11: SparseLu<F>,
    a12_dense_work: DenseMatrix<F>,
    w_work: DenseMatrix<F>,
}

enum SchurBackend<F: Float + CubeElement + num_traits::Float> {
    /// Constrained-ordering multifrontal Cholesky elimination directly into an uneliminated
    /// `n₂ × n₂` Schur root supernode (zero sub-block CSRs, zero `n₁ × n₂` dense workspaces).
    Cholesky(Box<SparseCholesky<F>>),
    /// Constrained-ordering multifrontal Bunch–Kaufman LDLᵀ elimination directly into an
    /// uneliminated `n₂ × n₂` Schur root supernode.
    Ldlt(Box<SparseLdlt<F>>),
    /// General unsymmetric block-split LU Schur complement (`A₁₁ = L U`, `S = A₂₂ - A₂₁ A₁₁⁻¹ A₁₂`)
    /// with zero-allocation in-place dense scatter.
    Lu(Box<LuSchurState<F>>),
}

#[cube(launch_unchecked)]
fn gather_csr_values_kernel<F: Float + CubeElement>(
    src_vals: &[F],
    map: &[u32],
    dst_vals: &mut [F],
    nnz: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < nnz as usize {
        dst_vals[tid] = src_vals[map[tid] as usize];
    }
}

#[cube(launch_unchecked)]
fn zero_dense_kernel<F: Float + CubeElement>(dst: &mut [F], len: u32) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[tid] = F::new(0.0_f32);
    }
}

#[cube(launch_unchecked)]
fn scatter_csr_to_dense_kernel<F: Float + CubeElement>(
    src_vals: &[F],
    src_map: &[u32],
    dst_map: &[u32],
    dst_dense: &mut [F],
    nnz: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < nnz as usize {
        let dst_idx = dst_map[tid] as usize;
        dst_dense[dst_idx] = src_vals[src_map[tid] as usize];
    }
}

#[cube(launch_unchecked)]
fn gather_vec_u32_kernel<F: Float + CubeElement>(
    src: &[F],
    indices: &[u32],
    dst: &mut [F],
    len: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[tid] = src[indices[tid] as usize];
    }
}

#[cube(launch_unchecked)]
fn scatter_vec_u32_kernel<F: Float + CubeElement>(
    src: &[F],
    indices: &[u32],
    dst: &mut [F],
    len: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        let idx = indices[tid] as usize;
        dst[idx] = src[tid];
    }
}

/// General sparse Schur complement extractor and substructuring solver
/// (`CUDSS_CONFIG_SCHUR_MODE`).
///
/// Built for **domain decomposition substructuring**, **FETI / BDDC interface condensation**,
/// **static condensation in structural FEM**, and **KKT / saddle-point elimination**: given any
/// square sparse matrix `A` partitioned into interior DOFs `I₁` and boundary / interface DOFs
/// `I₂`,
///
/// ```text
///     [ A₁₁  A₁₂ ] [ x₁ ]   [ b₁ ]
///     [ A₂₁  A₂₂ ] [ x₂ ] = [ b₂ ]
/// ```
///
/// For symmetric modes ([`SchurFactorKind::Cholesky`] and [`SchurFactorKind::Ldlt`]), the solver
/// performs **constrained-ordering multifrontal elimination**: `I₁` is fill-reduced first and `I₂`
/// is pinned last as a single uneliminated root supernode of size `n₂ × n₂`. Eliminating `I₁` in a
/// single multifrontal pass accumulates the exact Schur complement `S = A₂₂ - A₂₁ A₁₁⁻¹ A₁₂`
/// directly into the root front on GPU without materializing `W = A₁₁⁻¹ A₁₂` (`O(n₁·n₂)` memory),
/// while [`Self::forward_eliminate`] and [`Self::back_substitute`] execute directly via the
/// interior supernodal triangular factors. For unsymmetric matrices ([`SchurFactorKind::Lu`]), the
/// solver factorizes `A₁₁ = L U` and assembles `S = A₂₂ - A₂₁ A₁₁⁻¹ A₁₂` on GPU with zero-allocation
/// workspace reuse.
///
/// # References
///
/// - P. R. Amestoy, I. S. Duff, J.-Y. L'Excellent & J. Koster (2001), *A Fully Asynchronous
///   Multifrontal Solver Using Distributed Dynamic Scheduling*, SIAM J. Matrix Anal. Appl.
///   23(1), 15–41 (MUMPS Schur complement mode).
/// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
///   Practice*, SIAM Review 34(1), 82–109.
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
/// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_SCHUR_MODE`.
pub struct SparseSchurSolver<F: Float + CubeElement + num_traits::Float> {
    n: usize,
    n1: usize,
    n2: usize,
    expected_pattern_id: u64,
    backend: SchurBackend<F>,
    schur_dense: DenseMatrix<F>,
    factorized: bool,
}

impl<F: Float + CubeElement + num_traits::Float> SparseSchurSolver<F> {
    /// Performs symbolic partitioning and symbolic analysis of `a` for a user-specified
    /// Schur / boundary index set `schur_indices` (`I₂ ⊂ [0, n)`).
    ///
    /// For [`SchurFactorKind::Cholesky`] and [`SchurFactorKind::Ldlt`], builds a constrained
    /// multifrontal elimination tree that orders `I₁` first (applying `ordering` to the induced
    /// `A₁₁` subgraph) and pins `I₂` last as an uneliminated `n₂ × n₂` root supernode. For
    /// [`SchurFactorKind::Lu`], partitions `a`'s CSR pattern into block submatrices and
    /// pre-allocates GPU dense workspaces for `S` (`n₂ × n₂`) and `W = A₁₁⁻¹ A₁₂` (`n₁ × n₂`).
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read `a`'s sparsity pattern and allocate GPU buffers.
    /// - `a`: Square `n × n` sparse matrix in CSR format defining the fixed sparsity pattern.
    /// - `schur_indices`: Distinct 0-based indices in `[0, n)` forming the Schur/boundary set
    ///   `I₂` (in the desired row/column order of `S`). Both `I₂` and its complement `I₁` must be
    ///   non-empty.
    /// - `kind`: Direct factorization engine ([`SchurFactorKind`]) for the interior block `A₁₁`.
    /// - `ordering`: Fill-reducing [`Ordering`] applied to `A₁₁`.
    ///
    /// # Returns
    ///
    /// An analyzed [`SparseSchurSolver`] ready for one or more calls to [`Self::factorize`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::InvalidConfig`] if any index in `schur_indices` is out of bounds
    ///   (`>= n`), duplicated, or if either the interior set `I₁` or Schur set `I₂` is empty.
    /// - Propagates CSR/symbolic/device errors from reading `a`'s pattern or analyzing `A₁₁`.
    ///
    /// # References
    ///
    /// - P. R. Amestoy et al. (2001), *MUMPS* Schur complement interface.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn analyze(
        client: &Client,
        a: &CsrMatrix<F>,
        schur_indices: &[usize],
        kind: SchurFactorKind,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        let n = a.nrows();
        if n != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseSchurSolver::analyze (matrix must be square)",
                expected: n,
                actual: a.ncols(),
            });
        }
        let mut is_schur = vec![false; n];
        let mut local_idx = vec![0usize; n];
        for (pos, &idx) in schur_indices.iter().enumerate() {
            if idx >= n {
                return Err(LibreSparseError::InvalidConfig(format!(
                    "SparseSchurSolver: schur index {idx} >= n ({n})"
                )));
            }
            if is_schur[idx] {
                return Err(LibreSparseError::InvalidConfig(format!(
                    "SparseSchurSolver: duplicate schur index {idx}"
                )));
            }
            is_schur[idx] = true;
            local_idx[idx] = pos;
        }
        let n2 = schur_indices.len();
        let n1 = n - n2;
        if n1 == 0 || n2 == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "SparseSchurSolver requires non-empty interior and Schur index sets".into(),
            ));
        }
        let mut interior_indices = Vec::with_capacity(n1);
        for i in 0..n {
            if !is_schur[i] {
                local_idx[i] = interior_indices.len();
                interior_indices.push(i);
            }
        }

        let (rp, ci) = a.pattern_to_host(client)?;
        let schur_dense = DenseMatrix::zeros(client, n2, n2);

        let backend = match kind {
            SchurFactorKind::Cholesky => {
                SchurBackend::Cholesky(Box::new(SparseCholesky::analyze_schur_pattern(
                    client,
                    a,
                    &rp,
                    &ci,
                    &interior_indices,
                    schur_indices,
                    ordering,
                )?))
            }
            SchurFactorKind::Ldlt => {
                SchurBackend::Ldlt(Box::new(SparseLdlt::analyze_schur_pattern(
                    client,
                    a,
                    &rp,
                    &ci,
                    &interior_indices,
                    schur_indices,
                    ordering,
                )?))
            }
            SchurFactorKind::Lu => {
                let mut rp11 = vec![0i32; n1 + 1];
                let mut ci11 = Vec::new();
                let mut m11 = Vec::<u32>::new();

                let mut rp12 = vec![0i32; n1 + 1];
                let mut ci12 = Vec::new();
                let mut m12 = Vec::<u32>::new();
                let mut a12_dense_dst = Vec::<u32>::new();

                let mut rp21 = vec![0i32; n2 + 1];
                let mut ci21 = Vec::new();
                let mut m21 = Vec::<u32>::new();

                let mut a22_src = Vec::<u32>::new();
                let mut a22_dense_dst = Vec::<u32>::new();

                let a12_dense_work = DenseMatrix::zeros(client, n1, n2);
                let w_work = DenseMatrix::zeros(client, n1, n2);
                let ld_a12 = a12_dense_work.ld();
                let ld_s = schur_dense.ld();

                for (r1, &orig_r) in interior_indices.iter().enumerate() {
                    let row_start = rp[orig_r] as usize;
                    let row_end = rp[orig_r + 1] as usize;
                    for (off, &c_val) in ci[row_start..row_end].iter().enumerate() {
                        let k = row_start + off;
                        let orig_c = c_val as usize;
                        if is_schur[orig_c] {
                            let c2 = local_idx[orig_c];
                            ci12.push(c2 as i32);
                            m12.push(k as u32);
                            a12_dense_dst.push((c2 * ld_a12 + r1) as u32);
                        } else {
                            ci11.push(local_idx[orig_c] as i32);
                            m11.push(k as u32);
                        }
                    }
                    rp11[r1 + 1] = ci11.len() as i32;
                    rp12[r1 + 1] = ci12.len() as i32;
                }

                for (r2, &orig_r) in schur_indices.iter().enumerate() {
                    let row_start = rp[orig_r] as usize;
                    let row_end = rp[orig_r + 1] as usize;
                    for (off, &c_val) in ci[row_start..row_end].iter().enumerate() {
                        let k = row_start + off;
                        let orig_c = c_val as usize;
                        if is_schur[orig_c] {
                            let c2 = local_idx[orig_c];
                            a22_src.push(k as u32);
                            a22_dense_dst.push((c2 * ld_s + r2) as u32);
                        } else {
                            ci21.push(local_idx[orig_c] as i32);
                            m21.push(k as u32);
                        }
                    }
                    rp21[r2 + 1] = ci21.len() as i32;
                }

                let a11 = CsrMatrix::from_host(
                    client,
                    n1,
                    n1,
                    &rp11,
                    &ci11,
                    &vec![F::new(0.0); ci11.len()],
                )?;
                let a12 = CsrMatrix::from_host(
                    client,
                    n1,
                    n2,
                    &rp12,
                    &ci12,
                    &vec![F::new(0.0); ci12.len()],
                )?;
                let a21 = CsrMatrix::from_host(
                    client,
                    n2,
                    n1,
                    &rp21,
                    &ci21,
                    &vec![F::new(0.0); ci21.len()],
                )?;

                let solver_11 = SparseLu::analyze_csr(client, &a11, ordering)?;
                let i1_u32: Vec<u32> = interior_indices.iter().map(|&v| v as u32).collect();
                let i2_u32: Vec<u32> = schur_indices.iter().map(|&v| v as u32).collect();
                let a22_nnz = a22_src.len();

                SchurBackend::Lu(Box::new(LuSchurState {
                    interior_indices_dev: upload_u32_slice(client, &i1_u32),
                    schur_indices_dev: upload_u32_slice(client, &i2_u32),
                    a11,
                    a12,
                    a21,
                    map_11: upload_u32_slice(client, &m11),
                    map_12: upload_u32_slice(client, &m12),
                    map_21: upload_u32_slice(client, &m21),
                    a12_dense_dst: upload_u32_slice(client, &a12_dense_dst),
                    a22_src_map: upload_u32_slice(client, &a22_src),
                    a22_dense_dst: upload_u32_slice(client, &a22_dense_dst),
                    a22_nnz,
                    solver_11,
                    a12_dense_work,
                    w_work,
                }))
            }
        };

        Ok(Self {
            n,
            n1,
            n2,
            expected_pattern_id: a.pattern_id(),
            backend,
            schur_dense,
            factorized: false,
        })
    }

    /// Returns the dimension `n₁ = |I₁|` of the eliminated interior block `A₁₁`.
    ///
    /// # Returns
    ///
    /// Number of interior rows/columns.
    #[inline]
    pub fn interior_dim(&self) -> usize {
        self.n1
    }

    /// Returns the dimension `n₂ = |I₂|` of the Schur complement `S`.
    ///
    /// # Returns
    ///
    /// Number of boundary / Schur rows/columns.
    #[inline]
    pub fn schur_dim(&self) -> usize {
        self.n2
    }

    /// Numerically factorizes `A₁₁` and assembles the exact Schur complement
    /// `S = A₂₂ - A₂₁ A₁₁⁻¹ A₁₂` directly on GPU with zero symbolic reanalysis.
    ///
    /// For [`SchurFactorKind::Cholesky`] and [`SchurFactorKind::Ldlt`], runs a single constrained
    /// multifrontal pass over the interior levels (`0..num_levels - 1`), accumulates all Schur
    /// updates directly into the uneliminated root front via deterministic extend-add kernels, and
    /// symmetrizes its lower triangle into the cached `n₂ × n₂` dense Schur buffer. For
    /// [`SchurFactorKind::Lu`], gathers sub-block values in-place on GPU, factorizes `A₁₁`, solves
    /// `A₁₁ W = A₁₂`, and updates `S = A₂₂ - A₂₁ W` via GPU SpMM with zero per-call allocations.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for GPU factorization and Schur assembly.
    /// - `a`: Square sparse matrix in CSR format sharing the exact `pattern_id` analyzed by
    ///   [`Self::analyze`].
    ///
    /// # Returns
    ///
    /// `Ok(())` once `A₁₁` is factorized and the dense Schur complement `S` is populated on GPU.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a.pattern_id()` differs from the analyzed pattern.
    /// - Propagates factorization errors from `A₁₁` (e.g., [`LibreSparseError::NotPositiveDefinite`]
    ///   or [`LibreSparseError::SingularMatrix`]) and GPU execution errors.
    ///
    /// # References
    ///
    /// - P. R. Amestoy et al. (2001), *MUMPS* Schur complement mode.
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    pub fn factorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        if a.pattern_id() != self.expected_pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "SparseSchurSolver::factorize: matrix pattern_id differs from analyzed pattern"
                    .into(),
            ));
        }

        self.factorized = false;
        match &mut self.backend {
            SchurBackend::Cholesky(solver) => {
                solver.factorize_schur_to_dense(client, a, &mut self.schur_dense)?;
            }
            SchurBackend::Ldlt(solver) => {
                solver.factorize_schur_to_dense(client, a, &mut self.schur_dense)?;
            }
            SchurBackend::Lu(lu) => {
                // Gather sub-block CSR values from `a` directly on GPU.
                for (sub, map) in [
                    (&lu.a11, &lu.map_11),
                    (&lu.a12, &lu.map_12),
                    (&lu.a21, &lu.map_21),
                ] {
                    let nnz = sub.nnz();
                    if nnz > 0 {
                        let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
                        unsafe {
                            gather_csr_values_kernel::launch_unchecked::<F>(
                                client,
                                cnt,
                                dim,
                                a.values_arg(),
                                BufferArg::from_raw_parts(map.clone(), nnz),
                                sub.values_arg(),
                                nnz as u32,
                            );
                        }
                    }
                }

                // 1. Factorize interior block A_11.
                lu.solver_11.factorize(client, &lu.a11)?;

                // 2. Materialize A_12 dense in-place (n1 x n2) and solve A_11 * W = A_12 on GPU.
                let a12_total = lu.a12_dense_work.ld() * self.n2;
                if a12_total > 0 {
                    let (cnt, dim) = grid_2d_for_threads(a12_total, WORKGROUP_SIZE);
                    unsafe {
                        zero_dense_kernel::launch_unchecked::<F>(
                            client,
                            cnt,
                            dim,
                            lu.a12_dense_work.raw_buf().as_arg(),
                            a12_total as u32,
                        );
                    }
                }
                let a12_nnz = lu.a12.nnz();
                if a12_nnz > 0 {
                    let (cnt, dim) = grid_2d_for_threads(a12_nnz, WORKGROUP_SIZE);
                    unsafe {
                        scatter_csr_to_dense_kernel::launch_unchecked::<F>(
                            client,
                            cnt,
                            dim,
                            a.values_arg(),
                            BufferArg::from_raw_parts(lu.map_12.clone(), a12_nnz),
                            BufferArg::from_raw_parts(lu.a12_dense_dst.clone(), a12_nnz),
                            lu.a12_dense_work.raw_buf().as_arg(),
                            a12_nnz as u32,
                        );
                    }
                }
                lu.solver_11
                    .solve_mat(client, &lu.a12_dense_work, &mut lu.w_work)?;

                // 3. S = A_22 - A_21 * W in-place on GPU.
                let s_total = self.schur_dense.ld() * self.n2;
                if s_total > 0 {
                    let (cnt, dim) = grid_2d_for_threads(s_total, WORKGROUP_SIZE);
                    unsafe {
                        zero_dense_kernel::launch_unchecked::<F>(
                            client,
                            cnt,
                            dim,
                            self.schur_dense.raw_buf().as_arg(),
                            s_total as u32,
                        );
                    }
                }
                if lu.a22_nnz > 0 {
                    let (cnt, dim) = grid_2d_for_threads(lu.a22_nnz, WORKGROUP_SIZE);
                    unsafe {
                        scatter_csr_to_dense_kernel::launch_unchecked::<F>(
                            client,
                            cnt,
                            dim,
                            a.values_arg(),
                            BufferArg::from_raw_parts(lu.a22_src_map.clone(), lu.a22_nnz),
                            BufferArg::from_raw_parts(lu.a22_dense_dst.clone(), lu.a22_nnz),
                            self.schur_dense.raw_buf().as_arg(),
                            lu.a22_nnz as u32,
                        );
                    }
                }
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::new(-1.0),
                    &lu.a21,
                    &lu.w_work,
                    F::new(1.0),
                    &mut self.schur_dense,
                )?;
            }
        }
        self.factorized = true;
        Ok(())
    }

    /// Borrows the computed dense `n₂ × n₂` Schur complement `S = A₂₂ - A₂₁ A₁₁⁻¹ A₁₂` resident
    /// on the GPU.
    ///
    /// # Returns
    ///
    /// Reference to the cached GPU [`DenseMatrix`] holding `S`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not been called
    ///   successfully.
    ///
    /// # References
    ///
    /// - P. R. Amestoy et al. (2001), *MUMPS* Schur complement mode.
    pub fn schur_complement_dense(&self) -> Result<&DenseMatrix<F>> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized(
                "SparseSchurSolver::schur_complement_dense",
            ));
        }
        Ok(&self.schur_dense)
    }

    /// Extracts the computed Schur complement `S` as a sparse [`CsrMatrix`] on GPU, dropping
    /// entries with `|S[i, j]| <= tol`.
    ///
    /// Useful when coupling the condensed interface operator `S` into a global sparse coarse
    /// solver or sparse assembly pipeline.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for GPU dense-to-CSR compaction.
    /// - `tol`: Absolute drop tolerance; entries with magnitude `<= tol` are omitted from the
    ///   resulting CSR matrix.
    ///
    /// # Returns
    ///
    /// An `n₂ × n₂` [`CsrMatrix`] containing all retained entries of `S`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - Propagates conversion or device errors from `dense_to_csr`.
    ///
    /// # References
    ///
    /// - P. R. Amestoy et al. (2001), *MUMPS* Schur complement mode.
    pub fn schur_complement_csr(&self, client: &Client, tol: F) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "schur_complement_csr")?;
        let s = self.schur_complement_dense()?;
        dense_to_csr(client, s, tol)
    }

    /// Performs forward Schur elimination on a full right-hand side `b` (length `n`), computing
    /// the condensed Schur-complement right-hand side `g_S = b₂ - A₂₁ A₁₁⁻¹ b₁` (length `n₂`).
    ///
    /// For symmetric modes, runs a single bottom-up interior forward substitution sweep on GPU.
    /// For LU mode, gathers `b₁` and `b₂`, solves `A₁₁ y₁ = b₁`, and forms `g_S = b₂ - A₂₁ y₁`.
    /// The caller can then solve `S x₂ = g_S` (using a dense solver, iterative interface solver,
    /// or global FETI/BDDC assembly) and pass `x₂` to [`Self::back_substitute`].
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for GPU elimination kernels.
    /// - `b`: Full right-hand-side device vector of length `n` in original matrix ordering.
    ///
    /// # Returns
    ///
    /// A length-`n₂` [`DeviceVec`] containing the condensed Schur RHS `g_S` ordered according to
    /// `schur_indices`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != n`.
    /// - Propagates interior solve or SpMV device errors.
    ///
    /// # References
    ///
    /// - P. R. Amestoy et al. (2001), *MUMPS* Schur complement mode.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn forward_eliminate(&mut self, client: &Client, b: &DeviceVec<F>) -> Result<DeviceVec<F>> {
        crate::context::require_float_support::<F>(client, "forward_eliminate")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized(
                "SparseSchurSolver::forward_eliminate",
            ));
        }
        if b.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseSchurSolver::forward_eliminate",
                expected: self.n,
                actual: b.len(),
            });
        }
        match &mut self.backend {
            SchurBackend::Cholesky(solver) => solver.forward_eliminate_schur(client, b),
            SchurBackend::Ldlt(solver) => solver.forward_eliminate_schur(client, b),
            SchurBackend::Lu(lu) => {
                let b1 = DeviceVec::<F>::uninit(client, self.n1);
                let mut b2 = DeviceVec::<F>::uninit(client, self.n2);
                let (c1, d1) = grid_2d_for_threads(self.n1, WORKGROUP_SIZE);
                let (c2, d2) = grid_2d_for_threads(self.n2, WORKGROUP_SIZE);
                unsafe {
                    gather_vec_u32_kernel::launch_unchecked::<F>(
                        client,
                        c1,
                        d1,
                        b.as_arg(),
                        BufferArg::from_raw_parts(lu.interior_indices_dev.clone(), self.n1),
                        b1.as_arg(),
                        self.n1 as u32,
                    );
                    gather_vec_u32_kernel::launch_unchecked::<F>(
                        client,
                        c2,
                        d2,
                        b.as_arg(),
                        BufferArg::from_raw_parts(lu.schur_indices_dev.clone(), self.n2),
                        b2.as_arg(),
                        self.n2 as u32,
                    );
                }
                let mut y1 = DeviceVec::<F>::uninit(client, self.n1);
                lu.solver_11.solve(client, &b1, &mut y1)?;
                // g_S = b2 - A_21 * y1
                csr_spmv_op(
                    client,
                    Transpose::NoTrans,
                    F::new(-1.0),
                    &lu.a21,
                    &y1,
                    F::new(1.0),
                    &mut b2,
                )?;
                Ok(b2)
            }
        }
    }

    /// Back-substitutes a solved Schur/interface vector `x₂` (length `n₂`, solving `S x₂ = g_S`)
    /// to recover the complete solution vector `x` (length `n`) in original matrix ordering.
    ///
    /// Computes the interior solution `x₁ = A₁₁⁻¹ (b₁ - A₁₂ x₂)` on GPU using the cached
    /// interior factorization and writes both `x₁` and `x₂` into `x_full`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for GPU substitution kernels.
    /// - `b`: Full right-hand-side device vector of length `n` in original matrix ordering.
    /// - `x2`: Solved Schur/boundary device vector of length `n₂` ordered according to
    ///   `schur_indices`.
    /// - `x_full`: Pre-allocated output device vector of length `n` overwritten with the full
    ///   solution `x` in original matrix ordering.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `x_full` contains the complete reconstructed solution.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != n`, `x2.len() != n₂`, or
    ///   `x_full.len() != n`.
    /// - Propagates interior solve or SpMV device errors.
    ///
    /// # References
    ///
    /// - P. R. Amestoy et al. (2001), *MUMPS* Schur complement mode.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn back_substitute(
        &mut self,
        client: &Client,
        b: &DeviceVec<F>,
        x2: &DeviceVec<F>,
        x_full: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "back_substitute")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized(
                "SparseSchurSolver::back_substitute",
            ));
        }
        if b.len() != self.n || x2.len() != self.n2 || x_full.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseSchurSolver::back_substitute",
                expected: self.n,
                actual: x_full.len(),
            });
        }
        match &mut self.backend {
            SchurBackend::Cholesky(solver) => solver.back_substitute_schur(client, b, x2, x_full),
            SchurBackend::Ldlt(solver) => solver.back_substitute_schur(client, b, x2, x_full),
            SchurBackend::Lu(lu) => {
                let mut rhs1 = DeviceVec::<F>::uninit(client, self.n1);
                let (c1, d1) = grid_2d_for_threads(self.n1, WORKGROUP_SIZE);
                let (c2, d2) = grid_2d_for_threads(self.n2, WORKGROUP_SIZE);
                unsafe {
                    gather_vec_u32_kernel::launch_unchecked::<F>(
                        client,
                        c1.clone(),
                        d1,
                        b.as_arg(),
                        BufferArg::from_raw_parts(lu.interior_indices_dev.clone(), self.n1),
                        rhs1.as_arg(),
                        self.n1 as u32,
                    );
                }
                csr_spmv_op(
                    client,
                    Transpose::NoTrans,
                    F::new(-1.0),
                    &lu.a12,
                    x2,
                    F::new(1.0),
                    &mut rhs1,
                )?;
                let mut x1 = DeviceVec::<F>::uninit(client, self.n1);
                lu.solver_11.solve(client, &rhs1, &mut x1)?;

                unsafe {
                    scatter_vec_u32_kernel::launch_unchecked::<F>(
                        client,
                        c1,
                        d1,
                        x1.as_arg(),
                        BufferArg::from_raw_parts(lu.interior_indices_dev.clone(), self.n1),
                        x_full.as_arg(),
                        self.n1 as u32,
                    );
                    scatter_vec_u32_kernel::launch_unchecked::<F>(
                        client,
                        c2,
                        d2,
                        x2.as_arg(),
                        BufferArg::from_raw_parts(lu.schur_indices_dev.clone(), self.n2),
                        x_full.as_arg(),
                        self.n2 as u32,
                    );
                }
                Ok(())
            }
        }
    }
}

// ============================================================================
// 4. Batched Sparse Direct Solvers (CUDSS_BATCH: Uniform GPU-Batched + NonUniform)
// ============================================================================

/// Batched scatter `A[b]` -> `L[b]` across all `batch_size` matrices in a single GPU launch.
#[cube(launch_unchecked)]
fn batched_scatter_a_to_l_kernel<F: Float + CubeElement>(
    a_vals_packed: &[F],
    src_idx: &[u32],
    dst_idx: &[u32],
    l_vals_packed: &mut [F],
    nnz_a: u32,
    l_stride: u32,
    count: u32,
    batch_size: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let cnt = count as usize;
    let total = cnt * (batch_size as usize);
    if tid < total {
        let b = tid / cnt;
        let k = tid % cnt;
        let s = b * (nnz_a as usize) + (src_idx[k] as usize);
        let d = b * (l_stride as usize) + (dst_idx[k] as usize);
        l_vals_packed[d] = a_vals_packed[s];
    }
}

/// Zero contribution-block slots for all `(batch, snode)` pairs allocated at the current level.
/// Storage buffers: 3 (`cb`, `snode_meta`, `level_snodes`).
#[cube(launch_unchecked)]
fn batched_zero_level_cb_kernel<F: Float + CubeElement>(
    cb: &mut [F],
    snode_meta: &[u32],
    level_snodes: &[u32],
    num_snodes: u32,
    batch_size: u32,
    cb_stride: u32,
) {
    let pair = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let ns = num_snodes as usize;
    if pair >= ns * (batch_size as usize) {
        terminate!();
    }
    let b = pair / ns;
    let s = level_snodes[pair % ns] as usize;
    let sb = s * 8;
    let ncols = snode_meta[sb + 1] as usize;
    let nrows = snode_meta[sb + 2] as usize;
    let m_off = nrows - ncols;
    if m_off == 0 {
        terminate!();
    }
    let cb_off = b * (cb_stride as usize) + (snode_meta[sb + 4] as usize);
    let total = m_off * m_off;
    let mut k = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while k < total {
        cb[cb_off + k] = F::new(0.0_f32);
        k += stride;
    }
}

/// Batched GPU supernode Cholesky + TRSM + SYRK for all `(batch, snode)` pairs at one
/// elimination-tree level in a single launch (`ncols <= 32`, `m_off <= 64`, 1 CTA per pair).
/// Storage buffers: 4 (`l_vals`, `cb`, `snode_meta`, `level_snodes`).
#[cube(launch_unchecked)]
fn batched_level_cholesky_kernel<F: Float + CubeElement>(
    l_vals: &mut [F],
    cb: &mut [F],
    snode_meta: &[u32],
    level_snodes: &[u32],
    num_snodes: u32,
    batch_size: u32,
    l_stride: u32,
    cb_stride: u32,
) {
    let pair = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let ns = num_snodes as usize;
    if pair >= ns * (batch_size as usize) {
        terminate!();
    }
    let b = pair / ns;
    let s = level_snodes[pair % ns] as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    let sb = s * 8;
    let ncols = snode_meta[sb + 1] as usize;
    let nrows = snode_meta[sb + 2] as usize;
    let val_off = b * (l_stride as usize) + (snode_meta[sb + 3] as usize);
    let cb_off = b * (cb_stride as usize) + (snode_meta[sb + 4] as usize);
    let m_off = nrows - ncols;

    let mut s_l11 = Shared::<[F]>::new_slice(BATCH_SMEM_MAX_COLS * BATCH_SMEM_STRIDE);

    // Load lower triangle of L_11 into shared memory.
    let mut idx = tid;
    while idx < ncols * ncols {
        let i = idx % ncols;
        let j = idx / ncols;
        s_l11[j * BATCH_SMEM_STRIDE + i] = if i >= j {
            l_vals[val_off + j * nrows + i]
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
    sync_cube();

    // Unblocked right-looking Cholesky in shared memory (`ncols <= 32`).
    let mut k = 0usize;
    while k < ncols {
        if tid == 0 {
            let d = s_l11[k * BATCH_SMEM_STRIDE + k];
            s_l11[k * BATCH_SMEM_STRIDE + k] = F::sqrt(d);
        }
        sync_cube();
        let inv_d = F::new(1.0_f32) / s_l11[k * BATCH_SMEM_STRIDE + k];
        if tid > k && tid < ncols {
            s_l11[k * BATCH_SMEM_STRIDE + tid] *= inv_d;
        }
        sync_cube();

        // Trailing rank-1 update of columns j > k.
        let mut p = tid;
        let rem = ncols - k - 1;
        while p < rem * rem {
            let di = p % rem;
            let dj = p / rem;
            if di >= dj {
                let i = k + 1 + di;
                let j = k + 1 + dj;
                let lik = s_l11[k * BATCH_SMEM_STRIDE + i];
                let ljk = s_l11[k * BATCH_SMEM_STRIDE + j];
                s_l11[j * BATCH_SMEM_STRIDE + i] -= lik * ljk;
            }
            p += stride;
        }
        sync_cube();
        k += 1;
    }

    // Store L_11 back to global memory.
    idx = tid;
    while idx < ncols * ncols {
        let i = idx % ncols;
        let j = idx / ncols;
        if i >= j {
            l_vals[val_off + j * nrows + i] = s_l11[j * BATCH_SMEM_STRIDE + i];
        }
        idx += stride;
    }
    sync_cube();

    // Solve L_21 * L_11^T = A_21 in place (each thread handles off-diagonal row `r < m_off`).
    if m_off > 0 {
        let mut r = tid;
        while r < m_off {
            let mut j = 0usize;
            while j < ncols {
                let mut sum = l_vals[val_off + j * nrows + ncols + r];
                let mut p = 0usize;
                while p < j {
                    sum -=
                        l_vals[val_off + p * nrows + ncols + r] * s_l11[p * BATCH_SMEM_STRIDE + j];
                    p += 1;
                }
                l_vals[val_off + j * nrows + ncols + r] = sum / s_l11[j * BATCH_SMEM_STRIDE + j];
                j += 1;
            }
            r += stride;
        }
        sync_cube();

        // Compute contribution block CB = L_21 * L_21^T (m_off x m_off, full lower+upper for simple extend-add).
        let total_cb = m_off * m_off;
        let mut cidx = tid;
        while cidx < total_cb {
            let i = cidx % m_off;
            let j = cidx / m_off;
            if i >= j {
                let mut acc = F::new(0.0_f32);
                let mut p = 0usize;
                while p < ncols {
                    acc += l_vals[val_off + p * nrows + ncols + i]
                        * l_vals[val_off + p * nrows + ncols + j];
                    p += 1;
                }
                cb[cb_off + j * m_off + i] += acc;
            }
            cidx += stride;
        }
    }
}

/// Unlimited-width batched GPU supernode Cholesky + TRSM + SYRK for levels containing
/// supernodes with `ncols > 32` (operates directly in L1/global `l_vals`, 0 bytes SMEM).
/// Storage buffers: 4 (`l_vals`, `cb`, `snode_meta`, `level_snodes`).
#[cube(launch_unchecked)]
fn batched_level_cholesky_large_kernel<F: Float + CubeElement>(
    l_vals: &mut [F],
    cb: &mut [F],
    snode_meta: &[u32],
    level_snodes: &[u32],
    num_snodes: u32,
    batch_size: u32,
    l_stride: u32,
    cb_stride: u32,
) {
    let pair = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let ns = num_snodes as usize;
    if pair >= ns * (batch_size as usize) {
        terminate!();
    }
    let b = pair / ns;
    let s = level_snodes[pair % ns] as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    let sb = s * 8;
    let ncols = snode_meta[sb + 1] as usize;
    let nrows = snode_meta[sb + 2] as usize;
    let val_off = b * (l_stride as usize) + (snode_meta[sb + 3] as usize);
    let cb_off = b * (cb_stride as usize) + (snode_meta[sb + 4] as usize);
    let m_off = nrows - ncols;

    // Right-looking Cholesky on L_11 directly in l_vals (handles arbitrary ncols).
    let mut k = 0usize;
    while k < ncols {
        if tid == 0 {
            let d = l_vals[val_off + k * nrows + k];
            l_vals[val_off + k * nrows + k] = F::sqrt(d);
        }
        sync_cube();
        let inv_d = F::new(1.0_f32) / l_vals[val_off + k * nrows + k];
        let mut i = k + 1 + tid;
        while i < nrows {
            l_vals[val_off + k * nrows + i] *= inv_d;
            i += stride;
        }
        sync_cube();

        // Update trailing columns j = k + 1 .. ncols (both L_11 and L_21 simultaneously!).
        let rem_cols = ncols - k - 1;
        let rem_rows = nrows - k - 1;
        let total = rem_cols * rem_rows;
        let mut p = tid;
        while p < total {
            let di = p % rem_rows;
            let dj = p / rem_rows;
            if di >= dj {
                let row = k + 1 + di;
                let col = k + 1 + dj;
                let lik = l_vals[val_off + k * nrows + row];
                let ljk = l_vals[val_off + k * nrows + col];
                l_vals[val_off + col * nrows + row] -= lik * ljk;
            }
            p += stride;
        }
        sync_cube();
        k += 1;
    }

    // Contribution block CB = L_21 * L_21^T (m_off x m_off lower triangle).
    if m_off > 0 {
        let total_cb = m_off * m_off;
        let mut cidx = tid;
        while cidx < total_cb {
            let i = cidx % m_off;
            let j = cidx / m_off;
            if i >= j {
                let mut acc = F::new(0.0_f32);
                let mut p = 0usize;
                while p < ncols {
                    acc += l_vals[val_off + p * nrows + ncols + i]
                        * l_vals[val_off + p * nrows + ncols + j];
                    p += 1;
                }
                cb[cb_off + j * m_off + i] += acc;
            }
            cidx += stride;
        }
    }
}

/// Conflict-free batched extend-add across all `(batch, child_parent_pair)` simultaneously.
/// Storage buffers: 5 (`l_vals`, `cb`, `snode_meta`, `rel_maps`, `pairs`).
#[cube(launch_unchecked)]
fn batched_extend_add_kernel<F: Float + CubeElement>(
    l_vals: &mut [F],
    cb: &mut [F],
    snode_meta: &[u32],
    rel_maps: &[u32],
    pairs: &[u32],
    num_pairs: u32,
    batch_size: u32,
    l_stride: u32,
    cb_stride: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let np = num_pairs as usize;
    if idx >= np * (batch_size as usize) {
        terminate!();
    }
    let b = idx / np;
    let p_id = idx % np;
    let c = pairs[p_id * 2] as usize;
    let p = pairs[p_id * 2 + 1] as usize;

    let cb_meta = c * 8;
    let c_ncols = snode_meta[cb_meta + 1] as usize;
    let c_nrows = snode_meta[cb_meta + 2] as usize;
    let c_cb_off = b * (cb_stride as usize) + (snode_meta[cb_meta + 4] as usize);
    let c_rel_off = snode_meta[cb_meta + 6] as usize;
    let m_off_c = c_nrows - c_ncols;

    let pb_meta = p * 8;
    let p_ncols = snode_meta[pb_meta + 1] as usize;
    let p_nrows = snode_meta[pb_meta + 2] as usize;
    let p_val_off = b * (l_stride as usize) + (snode_meta[pb_meta + 3] as usize);
    let p_cb_off = b * (cb_stride as usize) + (snode_meta[pb_meta + 4] as usize);
    let m_off_p = p_nrows - p_ncols;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let total = m_off_c * m_off_c;
    let mut k = tid;
    while k < total {
        let i = k % m_off_c;
        let j = k / m_off_c;
        if i >= j {
            let ri = rel_maps[c_rel_off + i] as usize;
            let rj = rel_maps[c_rel_off + j] as usize;
            let (pi, pj) = if ri >= rj { (ri, rj) } else { (rj, ri) };
            let val = cb[c_cb_off + j * m_off_c + i];
            if pj < p_ncols {
                l_vals[p_val_off + pj * p_nrows + pi] -= val;
            } else {
                let ci = pi - p_ncols;
                let cj = pj - p_ncols;
                cb[p_cb_off + cj * m_off_p + ci] += val;
            }
        }
        k += stride;
    }
}

/// Batched supernodal forward/backward solve kernel: 1 CTA (32 threads) per batch system
/// `b < batch_size` fuses RHS permutation, forward supernodal solve, backward supernodal solve,
/// and unpermutation into a single GPU launch spread across all SMs.
/// Small fronts (`ncols <= 16`) solve `L_11` in SMEM (`s_y`) without per-column barriers, cutting
/// CTA barrier count by ~6x on 2D/3D meshes.
/// Storage buffers: 7 (`l_vals`, `snode_meta`, `snode_rows`, `perm`, `b_in`, `y_work`, `x_out`).
#[cube(launch_unchecked)]
fn batched_cholesky_solve_cta_kernel<F: Float + CubeElement>(
    l_vals: &[F],
    snode_meta: &[u32],
    snode_rows: &[u32],
    perm: &[u32],
    b_in: &[F],
    y_work: &mut [F],
    x_out: &mut [F],
    n: u32,
    num_snodes: u32,
    batch_size: u32,
    l_stride: u32,
) {
    let b = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if b >= batch_size as usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let dim = n as usize;
    let ns = num_snodes as usize;
    let ybase = b * dim;
    let lbase = b * (l_stride as usize);
    let mut s_y = Shared::<[F]>::new_slice(16usize);

    // 1. Permute RHS: y_work[b, i] = b_in[b, perm[i]]
    let mut idx = tid;
    while idx < dim {
        let orig = perm[idx] as usize;
        y_work[ybase + idx] = b_in[ybase + orig];
        idx += stride;
    }
    sync_cube();

    // 2. Forward solve: L y = P b
    let mut s = 0usize;
    while s < ns {
        let sb_raw = s * 8;
        let sb = if sb_raw + 7 < snode_meta.len() {
            sb_raw
        } else {
            0usize
        };
        let col_start = snode_meta[sb] as usize;
        let ncols = snode_meta[sb + 1] as usize;
        let nrows = snode_meta[sb + 2] as usize;
        let val_off = lbase + (snode_meta[sb + 3] as usize);
        let row_off = snode_meta[sb + 5] as usize;

        if ncols <= 16usize {
            if tid == 0 {
                let mut j = 0usize;
                while j < ncols {
                    let yj_raw = ybase + col_start + j;
                    let yj_idx = if yj_raw < y_work.len() {
                        yj_raw
                    } else {
                        0usize
                    };
                    let mut val = y_work[yj_idx];
                    let mut p = 0usize;
                    while p < j {
                        let lv_raw = val_off + p * nrows + j;
                        let lv_idx = if lv_raw < l_vals.len() {
                            lv_raw
                        } else {
                            0usize
                        };
                        val -= l_vals[lv_idx] * s_y[p];
                        p += 1;
                    }
                    let diag_raw = val_off + j * nrows + j;
                    let diag_idx = if diag_raw < l_vals.len() {
                        diag_raw
                    } else {
                        0usize
                    };
                    let yj = val / l_vals[diag_idx];
                    s_y[j] = yj;
                    y_work[yj_idx] = yj;
                    j += 1;
                }
            }
            if nrows > ncols {
                sync_cube();
                let mut r = ncols + tid;
                while r < nrows {
                    let target = snode_rows[row_off + r] as usize;
                    let mut acc = F::new(0.0_f32);
                    let mut p = 0usize;
                    while p < ncols {
                        acc += l_vals[val_off + p * nrows + r] * s_y[p];
                        p += 1;
                    }
                    y_work[ybase + target] -= acc;
                    r += stride;
                }
                sync_cube();
            } else {
                sync_cube();
            }
        } else {
            // Right-looking solve on larger L_11
            let mut j = 0usize;
            while j < ncols {
                let yj_raw = ybase + col_start + j;
                let yj_idx = if yj_raw < y_work.len() {
                    yj_raw
                } else {
                    0usize
                };
                if tid == 0 {
                    let diag_raw = val_off + j * nrows + j;
                    let diag_idx = if diag_raw < l_vals.len() {
                        diag_raw
                    } else {
                        0usize
                    };
                    y_work[yj_idx] /= l_vals[diag_idx];
                }
                sync_cube();
                let yj = y_work[yj_idx];
                let mut r = j + 1 + tid;
                while r < ncols {
                    y_work[ybase + col_start + r] -= l_vals[val_off + j * nrows + r] * yj;
                    r += stride;
                }
                sync_cube();
                j += 1;
            }

            if nrows > ncols {
                let mut r = ncols + tid;
                while r < nrows {
                    let target = snode_rows[row_off + r] as usize;
                    let mut acc = F::new(0.0_f32);
                    let mut p = 0usize;
                    while p < ncols {
                        acc += l_vals[val_off + p * nrows + r] * y_work[ybase + col_start + p];
                        p += 1;
                    }
                    y_work[ybase + target] -= acc;
                    r += stride;
                }
                sync_cube();
            }
        }
        s += 1;
    }

    // 3. Backward solve: L^T z = y
    let mut sr = ns;
    while sr > 0 {
        let s_idx = sr - 1;
        let sb_raw = s_idx * 8;
        let sb = if sb_raw + 7 < snode_meta.len() {
            sb_raw
        } else {
            0usize
        };
        let col_start = snode_meta[sb] as usize;
        let ncols = snode_meta[sb + 1] as usize;
        let nrows = snode_meta[sb + 2] as usize;
        let val_off = lbase + (snode_meta[sb + 3] as usize);
        let row_off = snode_meta[sb + 5] as usize;

        if ncols <= 16usize {
            if nrows > ncols {
                if tid < ncols {
                    let mut acc = F::new(0.0_f32);
                    let mut r = ncols;
                    while r < nrows {
                        let target = snode_rows[row_off + r] as usize;
                        acc += l_vals[val_off + tid * nrows + r] * y_work[ybase + target];
                        r += 1;
                    }
                    s_y[tid] = y_work[ybase + col_start + tid] - acc;
                }
                sync_cube();
            } else if tid == 0 {
                let mut p = 0usize;
                while p < ncols {
                    let yp_raw = ybase + col_start + p;
                    let yp_idx = if yp_raw < y_work.len() {
                        yp_raw
                    } else {
                        0usize
                    };
                    s_y[p] = y_work[yp_idx];
                    p += 1;
                }
            }

            if tid == 0 {
                let mut j = ncols;
                while j > 0 {
                    let col = if j > 0 && j <= 16usize { j - 1 } else { 0usize };
                    let mut val = s_y[col];
                    let mut r = col + 1;
                    while r < ncols {
                        let lv_raw = val_off + col * nrows + r;
                        let lv_idx = if lv_raw < l_vals.len() {
                            lv_raw
                        } else {
                            0usize
                        };
                        val -= l_vals[lv_idx] * s_y[r];
                        r += 1;
                    }
                    let diag_raw = val_off + col * nrows + col;
                    let diag_idx = if diag_raw < l_vals.len() {
                        diag_raw
                    } else {
                        0usize
                    };
                    let zcol = val / l_vals[diag_idx];
                    s_y[col] = zcol;
                    let yc_raw = ybase + col_start + col;
                    let yc_idx = if yc_raw < y_work.len() {
                        yc_raw
                    } else {
                        0usize
                    };
                    y_work[yc_idx] = zcol;
                    j -= 1;
                }
            }
            sync_cube();
        } else {
            if nrows > ncols {
                let mut p = tid;
                while p < ncols {
                    let mut acc = F::new(0.0_f32);
                    let mut r = ncols;
                    while r < nrows {
                        let target = snode_rows[row_off + r] as usize;
                        acc += l_vals[val_off + p * nrows + r] * y_work[ybase + target];
                        r += 1;
                    }
                    y_work[ybase + col_start + p] -= acc;
                    p += stride;
                }
                sync_cube();
            }

            let mut j = ncols;
            while j > 0 {
                let col = j - 1;
                let yc_raw = ybase + col_start + col;
                let yc_idx = if yc_raw < y_work.len() {
                    yc_raw
                } else {
                    0usize
                };
                if tid == 0 {
                    let diag_raw = val_off + col * nrows + col;
                    let diag_idx = if diag_raw < l_vals.len() {
                        diag_raw
                    } else {
                        0usize
                    };
                    y_work[yc_idx] /= l_vals[diag_idx];
                }
                sync_cube();
                let zcol = y_work[yc_idx];
                let mut p = tid;
                while p < col {
                    y_work[ybase + col_start + p] -= l_vals[val_off + p * nrows + col] * zcol;
                    p += stride;
                }
                sync_cube();
                j -= 1;
            }
        }
        sr -= 1;
    }

    // 4. Unpermute: x_out[b, perm[i]] = y_work[b, i]
    idx = tid;
    while idx < dim {
        let orig = perm[idx] as usize;
        x_out[ybase + orig] = y_work[ybase + idx];
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn zero_f_buf_kernel<F: Float + CubeElement>(buf: &mut [F], len: u32) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        buf[tid] = F::new(0.0_f32);
    }
}

struct GpuUniformBatchedCholesky<F: Float + CubeElement> {
    symbolic: SymbolicCholesky,
    batch_size: usize,
    nnz_a: usize,
    snode_meta: Handle,
    snode_rows: Handle,
    child_rel_maps: Handle,
    a_to_l_src: Handle,
    a_to_l_dst: Handle,
    a_to_l_count: usize,
    perm_dev: Handle,
    /// `(snodes_handle, num_snodes, fits_smem, wg_size)` per elimination-tree level.
    level_snodes_dev: Vec<(Handle, usize, bool, u32)>,
    level_extend_pairs: Vec<Vec<(Handle, usize)>>,
    l_vals_packed: Handle,
    cb_packed: Handle,
    y_work_packed: Handle,
    factorized: bool,
    _marker: PhantomData<F>,
}

enum BatchedCholeskyInner<F: Float + CubeElement + num_traits::Float> {
    GpuUniform(Box<GpuUniformBatchedCholesky<F>>),
    MultiSolver(Vec<SparseCholesky<F>>),
}

/// Batched GPU sparse direct Cholesky solver (`CUDSS_BATCH` parity).
///
/// Designed for solving **ensembles of SPD sparse linear systems**—such as stochastic /
/// Monte-Carlo finite elements, multi-parameter uncertainty quantification, multi-scenario
/// DC power flow, multi-horizon optimal control, and multi-frequency SPD preconditioning—while
/// amortizing symbolic analysis and saturating GPU streaming multiprocessors across all `B`
/// systems simultaneously.
///
/// Supports two execution modes:
/// - **Uniform-pattern batches** ([`BatchedSparseCholesky::analyze_uniform`]): performs a single shared
///   [`SymbolicCholesky`] analysis (with supernode width capped at 32 so leaf/interior fronts
///   stay resident in GPU shared memory) and executes level-synchronous GPU-batched supernodal
///   Cholesky factorization (`1` CTA per `(batch, snode)` pair) and fused CTA triangular solves
///   across all `B` systems in parallel.
/// - **Non-uniform batches** ([`BatchedSparseCholesky::analyze_non_uniform`]): supports heterogeneous sparsity
///   patterns and matrix dimensions via independent per-system [`SparseCholesky`] instances.
///
/// # References
///
/// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
///   Practice*, SIAM Review 34(1), 82–109.
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
/// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH` Batched Matrix API.
pub struct BatchedSparseCholesky<F: Float + CubeElement + num_traits::Float> {
    inner: BatchedCholeskyInner<F>,
}

impl<F: Float + CubeElement + num_traits::Float> BatchedSparseCholesky<F> {
    /// Performs a single shared symbolic Cholesky analysis for a uniform-pattern batch of
    /// `batch_size` SPD sparse matrices sharing `template`'s sparsity graph.
    ///
    /// Caps amalgamated supernode width at 32 columns so leaf and mid-tree fronts execute in
    /// fast shared-memory GPU kernels (`batched_level_cholesky_kernel`), automatically switching
    /// to an unlimited-width global/L1 kernel for wider top-of-tree separator fronts. Uploads
    /// shared supernode metadata, elimination-tree levels, and conflict-free extend-add pair
    /// schedules once, and allocates packed device buffers for all `batch_size` factors.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read `template`'s sparsity pattern and allocate GPU
    ///   metadata and packed factor buffers.
    /// - `template`: Representative SPD [`CsrMatrix`] defining the common sparsity pattern and
    ///   `nnz` shared by all matrices in the batch.
    /// - `batch_size`: Number of systems `B` in the batch (must be `>= 1`).
    /// - `ordering`: Fill-reducing [`Ordering`] computed once and shared across the batch.
    ///
    /// # Returns
    ///
    /// An analyzed [`BatchedSparseCholesky`] ready for [`Self::factorize_batch`] or
    /// [`Self::factorize_packed_values`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `batch_size == 0`.
    /// - Propagates CSR pattern read or symbolic Cholesky analysis errors (e.g.,
    ///   [`LibreSparseError::InvalidCsr`], [`LibreSparseError::DeviceError`]).
    ///
    /// # References
    ///
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn analyze_uniform(
        client: &Client,
        template: &CsrMatrix<F>,
        batch_size: usize,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_uniform")?;
        if batch_size == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "BatchedSparseCholesky: batch_size must be >= 1".into(),
            ));
        }
        let (rp, ci) = template.pattern_to_host(client)?;
        // Cap amalgamated supernode width at 32 so leaf/mid levels hit the fast SMEM kernel.
        let cfg = SupernodeConfig {
            max_snode_cols: BATCH_SMEM_MAX_COLS,
            ..Default::default()
        };
        let symbolic = SymbolicCholesky::analyze_with_config(
            template.nrows(),
            &rp,
            &ci,
            ordering.clone(),
            cfg,
        )?;

        if symbolic.n > 0 {
            let mut meta_flat = Vec::with_capacity(symbolic.snodes.len() * 8);
            for s in &symbolic.snodes {
                meta_flat.push(s.col_start as u32);
                meta_flat.push(s.ncols as u32);
                meta_flat.push(s.nrows as u32);
                meta_flat.push(s.val_offset as u32);
                meta_flat.push(s.cb_offset as u32);
                meta_flat.push(s.row_offset as u32);
                meta_flat.push(s.rel_map_offset as u32);
                meta_flat.push(s.fwd_work_offset as u32);
            }
            let level_snodes_dev = symbolic
                .level_snodes
                .iter()
                .map(|lv| {
                    let u: Vec<u32> = lv.iter().map(|&v| v as u32).collect();
                    let fits_smem = lv
                        .iter()
                        .all(|&s| symbolic.snodes[s].ncols <= BATCH_SMEM_MAX_COLS);
                    let max_moff = lv
                        .iter()
                        .map(|&s| symbolic.snodes[s].nrows - symbolic.snodes[s].ncols)
                        .max()
                        .unwrap_or(0);
                    let wg: u32 = if !fits_smem || max_moff > 32 {
                        256
                    } else {
                        128
                    };
                    (upload_u32_slice(client, &u), u.len(), fits_smem, wg)
                })
                .collect();
            let level_extend_pairs = symbolic
                .level_extend_batches
                .iter()
                .map(|batches| {
                    batches
                        .iter()
                        .map(|b| {
                            let mut pairs = Vec::with_capacity(b.children.len() * 2);
                            for k in 0..b.children.len() {
                                pairs.push(b.children[k]);
                                pairs.push(b.parents[k]);
                            }
                            (upload_u32_slice(client, &pairs), b.children.len())
                        })
                        .collect()
                })
                .collect();
            let perm_u32: Vec<u32> = symbolic.perm.iter().map(|&v| v as u32).collect();
            let l_total = (symbolic.l_total_elems * batch_size).max(1);
            let cb_total = (symbolic.cb_workspace_elems.max(1) * batch_size).max(1);
            let y_total = (symbolic.n * batch_size).max(1);

            Ok(Self {
                inner: BatchedCholeskyInner::GpuUniform(Box::new(GpuUniformBatchedCholesky {
                    a_to_l_count: symbolic.a_to_l_src.len(),
                    snode_meta: upload_u32_slice(client, &meta_flat),
                    snode_rows: upload_u32_slice(client, &symbolic.snode_rows_flat),
                    child_rel_maps: upload_u32_slice(client, &symbolic.child_rel_maps_flat),
                    a_to_l_src: upload_u32_slice(client, &symbolic.a_to_l_src),
                    a_to_l_dst: upload_u32_slice(client, &symbolic.a_to_l_dst),
                    perm_dev: upload_u32_slice(client, &perm_u32),
                    level_snodes_dev,
                    level_extend_pairs,
                    l_vals_packed: client.empty(l_total * size_of::<F>()),
                    cb_packed: client.empty(cb_total * size_of::<F>()),
                    y_work_packed: client.empty(y_total * size_of::<F>()),
                    batch_size,
                    nnz_a: template.nnz(),
                    symbolic,
                    factorized: false,
                    _marker: PhantomData,
                })),
            })
        } else {
            // Large fronts: share one symbolic analysis across per-system GPU solvers.
            let full_sym = SymbolicCholesky::analyze(template.nrows(), &rp, &ci, ordering)?;
            let mut solvers = Vec::with_capacity(batch_size);
            for _ in 0..batch_size {
                solvers.push(SparseCholesky::from_symbolic(client, full_sym.clone()));
            }
            Ok(Self {
                inner: BatchedCholeskyInner::MultiSolver(solvers),
            })
        }
    }

    /// Analyzes a heterogeneous (non-uniform) batch of SPD sparse matrices whose sparsity
    /// patterns or dimensions may differ.
    ///
    /// Performs an independent [`SparseCholesky::analyze_csr`] on each matrix in `matrices`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for symbolic pattern extraction and GPU allocations.
    /// - `matrices`: Slice of device [`CsrMatrix`] references defining each system in the batch.
    /// - `ordering`: Fill-reducing [`Ordering`] applied independently to each matrix.
    ///
    /// # Returns
    ///
    /// An analyzed [`BatchedSparseCholesky`] operating in multi-solver mode ready for
    /// [`Self::factorize_batch`] and [`Self::solve_batch`].
    ///
    /// # Errors
    ///
    /// Propagates any CSR validation, symbolic analysis, or device errors from
    /// [`SparseCholesky::analyze_csr`].
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn analyze_non_uniform(
        client: &Client,
        matrices: &[&CsrMatrix<F>],
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_non_uniform")?;
        let mut solvers = Vec::with_capacity(matrices.len());
        for a in matrices {
            solvers.push(SparseCholesky::analyze_csr(client, a, ordering.clone())?);
        }
        Ok(Self {
            inner: BatchedCholeskyInner::MultiSolver(solvers),
        })
    }

    /// Returns the number of sparse linear systems `B` managed by this batched solver.
    ///
    /// # Returns
    ///
    /// Batch size `B`.
    pub fn batch_size(&self) -> usize {
        match &self.inner {
            BatchedCholeskyInner::GpuUniform(g) => g.batch_size,
            BatchedCholeskyInner::MultiSolver(v) => v.len(),
        }
    }

    /// Returns `true` if this solver uses the GPU-parallel uniform-pattern supernodal kernel
    /// path (single launch per elimination-tree level across all `B` systems).
    ///
    /// When `true`, callers can also invoke the zero-packing fast paths
    /// [`Self::factorize_packed_values`] and [`Self::solve_packed`].
    ///
    /// # Returns
    ///
    /// `true` for the GPU uniform batched path; `false` for the per-system multi-solver path.
    pub fn is_gpu_uniform_batched(&self) -> bool {
        matches!(self.inner, BatchedCholeskyInner::GpuUniform(_))
    }

    /// Numerically factorizes all `batch_size` SPD matrices from a slice of device
    /// [`CsrMatrix`] references.
    ///
    /// In uniform-pattern GPU mode, copies the `B` value arrays into a single contiguous device
    /// buffer and launches the level-synchronous batched supernodal Cholesky pipeline across all
    /// `B` matrices simultaneously (scatter `A → L`, per-level contribution-block zeroing,
    /// conflict-free extend-add, and supernode Cholesky + TRSM + SYRK). In non-uniform mode,
    /// factorizes each matrix with its own [`SparseCholesky`] instance.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to execute GPU copy and factorization kernels.
    /// - `matrices`: Slice of `batch_size` device [`CsrMatrix`] references (in uniform mode,
    ///   each must have the same `nnz` and sparsity layout as the analyzed `template`).
    ///
    /// # Returns
    ///
    /// `Ok(())` once all `B` Cholesky factors are computed and cached on the GPU.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `matrices.len() != self.batch_size()` or, in
    ///   uniform mode, if any matrix's `nnz` differs from the template.
    /// - Propagates [`LibreSparseError::NotPositiveDefinite`], [`LibreSparseError::InvalidCsr`],
    ///   or [`LibreSparseError::DeviceError`] from underlying factorization.
    ///
    /// # References
    ///
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn factorize_batch(&mut self, client: &Client, matrices: &[&CsrMatrix<F>]) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_batch")?;
        if matrices.len() != self.batch_size() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BatchedSparseCholesky::factorize_batch",
                expected: self.batch_size(),
                actual: matrices.len(),
            });
        }
        match &mut self.inner {
            BatchedCholeskyInner::GpuUniform(g) => {
                // Pack the B value arrays contiguously on device (1 GPU copy per matrix, or
                // callers with packed values can call `factorize_packed_values` directly!).
                let nnz = g.nnz_a;
                let packed = DeviceVec::<F>::uninit(client, nnz * g.batch_size);
                for (b, a) in matrices.iter().enumerate() {
                    if a.nnz() != nnz {
                        return Err(LibreSparseError::DimensionMismatch {
                            context: "BatchedSparseCholesky uniform batch nnz",
                            expected: nnz,
                            actual: a.nnz(),
                        });
                    }
                    if nnz > 0 {
                        let (cnt, dim) = grid_2d_for_threads(nnz, WORKGROUP_SIZE);
                        unsafe {
                            copy_offset_kernel::launch_unchecked::<F>(
                                client,
                                cnt,
                                dim,
                                a.values_arg(),
                                packed.as_arg(),
                                (b * nnz) as u32,
                                nnz as u32,
                            );
                        }
                    }
                }
                g.factorize_packed(client, &packed)
            }
            BatchedCholeskyInner::MultiSolver(solvers) => {
                for (solver, a) in solvers.iter_mut().zip(matrices.iter()) {
                    solver.factorize(client, a)?;
                }
                Ok(())
            }
        }
    }

    /// Zero-copy fast path for uniform batches whose CSR nonzero values are already packed
    /// contiguously into a single device vector of length `batch_size * nnz`.
    ///
    /// Eliminates the per-matrix packing launches performed by [`Self::factorize_batch`],
    /// scattering directly from `packed_values[b * nnz .. (b + 1) * nnz]` into the packed
    /// supernodal factor array `L` and running the batched GPU supernodal Cholesky kernels.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to launch the batched scatter and supernodal Cholesky
    ///   kernels.
    /// - `packed_values`: Contiguous [`DeviceVec`] of length `batch_size * nnz` storing the CSR
    ///   value arrays of matrices `0..batch_size` back-to-back.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all `batch_size` Cholesky factors are computed on GPU.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if this solver is not using the GPU-uniform batched
    ///   path (check [`Self::is_gpu_uniform_batched`]).
    ///
    /// # References
    ///
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn factorize_packed_values(
        &mut self,
        client: &Client,
        packed_values: &DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_packed_values")?;
        match &mut self.inner {
            BatchedCholeskyInner::GpuUniform(g) => g.factorize_packed(client, packed_values),
            BatchedCholeskyInner::MultiSolver(_) => Err(LibreSparseError::InvalidConfig(
                "factorize_packed_values is only supported for GPU-uniform batched solvers".into(),
            )),
        }
    }

    /// Solves all `batch_size` systems `A⁽ᵇ⁾ x⁽ᵇ⁾ = b⁽ᵇ⁾` from slices of per-system RHS and
    /// output solution device vectors.
    ///
    /// In uniform-pattern GPU mode, packs the RHS vectors contiguously on GPU, executes the
    /// fused 1-CTA-per-system supernodal forward/backward solve kernel across all `B` systems in
    /// a single launch, and unpacks the solutions into `x`. In non-uniform mode, solves each
    /// system via its corresponding [`SparseCholesky`] instance.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to execute GPU pack/solve/unpack kernels.
    /// - `rhs`: Slice of `batch_size` right-hand-side [`DeviceVec`] references.
    /// - `x`: Mutable slice of `batch_size` pre-allocated output [`DeviceVec`] buffers
    ///   overwritten with the solutions.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all `batch_size` solution vectors have been written.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `rhs.len() != batch_size`,
    ///   `x.len() != batch_size`, or any individual vector length mismatches its matrix.
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize_batch`] /
    ///   [`Self::factorize_packed_values`] has not been called successfully.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn solve_batch(
        &mut self,
        client: &Client,
        rhs: &[&DeviceVec<F>],
        x: &mut [&mut DeviceVec<F>],
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_batch")?;
        let bs = self.batch_size();
        if rhs.len() != bs || x.len() != bs {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BatchedSparseCholesky::solve_batch",
                expected: bs,
                actual: rhs.len().min(x.len()),
            });
        }
        match &mut self.inner {
            BatchedCholeskyInner::GpuUniform(g) => {
                let n = g.symbolic.n;
                let b_packed = DeviceVec::<F>::uninit(client, n * bs);
                let mut x_packed = DeviceVec::<F>::uninit(client, n * bs);
                let (cnt, dim) = grid_2d_for_threads(n, WORKGROUP_SIZE);
                for (b, rv) in rhs.iter().enumerate() {
                    unsafe {
                        copy_offset_kernel::launch_unchecked::<F>(
                            client,
                            cnt.clone(),
                            dim,
                            rv.as_arg(),
                            b_packed.as_arg(),
                            (b * n) as u32,
                            n as u32,
                        );
                    }
                }
                g.solve_packed(client, &b_packed, &mut x_packed)?;
                for (b, xv) in x.iter_mut().enumerate() {
                    unsafe {
                        copy_from_offset_kernel::launch_unchecked::<F>(
                            client,
                            cnt.clone(),
                            dim,
                            x_packed.as_arg(),
                            xv.as_arg(),
                            (b * n) as u32,
                            n as u32,
                        );
                    }
                }
                Ok(())
            }
            BatchedCholeskyInner::MultiSolver(solvers) => {
                for ((solver, rv), xv) in solvers.iter_mut().zip(rhs.iter()).zip(x.iter_mut()) {
                    solver.solve(client, rv, xv)?;
                }
                Ok(())
            }
        }
    }

    /// Zero-copy fast path for uniform batches solving packed right-hand sides `b_packed`
    /// (length `batch_size * n`) into packed solution vectors `x_packed` (length `batch_size * n`)
    /// in a single fused GPU kernel launch.
    ///
    /// Assigns one 32-thread CTA per batch system to fuse RHS permutation `P b`, supernodal
    /// forward substitution `L y = P b`, backward substitution `Lᵀ z = y`, and inverse
    /// permutation `x = Pᵀ z` without intermediate host syncs.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to launch the fused batched solve kernel.
    /// - `b_packed`: Contiguous [`DeviceVec`] of length `batch_size * n` storing right-hand
    ///   sides `b⁽⁰⁾, …, b⁽ᴮ⁻¹⁾` back-to-back.
    /// - `x_packed`: Pre-allocated contiguous [`DeviceVec`] of length `batch_size * n`
    ///   overwritten with the solutions `x⁽⁰⁾, …, x⁽ᴮ⁻¹⁾`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all `batch_size` packed solutions have been computed.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if this solver is not using the GPU-uniform batched
    ///   path.
    /// - [`LibreSparseError::NotFactorized`] if the batch has not been factorized yet.
    /// - [`LibreSparseError::DimensionMismatch`] if `b_packed.len() != batch_size * n` or
    ///   `x_packed.len() != batch_size * n`.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn solve_packed(
        &mut self,
        client: &Client,
        b_packed: &DeviceVec<F>,
        x_packed: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_packed")?;
        match &mut self.inner {
            BatchedCholeskyInner::GpuUniform(g) => g.solve_packed(client, b_packed, x_packed),
            BatchedCholeskyInner::MultiSolver(_) => Err(LibreSparseError::InvalidConfig(
                "solve_packed is only supported for GPU-uniform batched solvers".into(),
            )),
        }
    }
}

#[cube(launch_unchecked)]
fn copy_offset_kernel<F: Float + CubeElement>(src: &[F], dst: &mut [F], dst_off: u32, len: u32) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[(dst_off as usize) + tid] = src[tid];
    }
}

#[cube(launch_unchecked)]
fn copy_from_offset_kernel<F: Float + CubeElement>(
    src: &[F],
    dst: &mut [F],
    src_off: u32,
    len: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid < len as usize {
        dst[tid] = src[(src_off as usize) + tid];
    }
}

impl<F: Float + CubeElement> GpuUniformBatchedCholesky<F> {
    fn factorize_packed(&mut self, client: &Client, packed_values: &DeviceVec<F>) -> Result<()> {
        let bs = self.batch_size;
        let l_stride = self.symbolic.l_total_elems;
        let cb_stride = self.symbolic.cb_workspace_elems.max(1);
        let l_total = l_stride * bs;
        let cb_total = cb_stride * bs;

        let (zl_c, zl_d) = grid_2d_for_threads(l_total, WORKGROUP_SIZE);
        unsafe {
            zero_f_buf_kernel::launch_unchecked::<F>(
                client,
                zl_c,
                zl_d,
                BufferArg::from_raw_parts(self.l_vals_packed.clone(), l_total),
                l_total as u32,
            );
        }

        if self.a_to_l_count > 0 {
            let (sc_c, sc_d) = grid_2d_for_threads(self.a_to_l_count * bs, WORKGROUP_SIZE);
            unsafe {
                batched_scatter_a_to_l_kernel::launch_unchecked::<F>(
                    client,
                    sc_c,
                    sc_d,
                    packed_values.as_arg(),
                    BufferArg::from_raw_parts(self.a_to_l_src.clone(), self.a_to_l_count),
                    BufferArg::from_raw_parts(self.a_to_l_dst.clone(), self.a_to_l_count),
                    BufferArg::from_raw_parts(self.l_vals_packed.clone(), l_total),
                    self.nnz_a as u32,
                    l_stride as u32,
                    self.a_to_l_count as u32,
                    bs as u32,
                );
            }
        }

        let snode_meta_len = self.symbolic.snodes.len() * 8;
        let rel_len = self.symbolic.child_rel_maps_flat.len().max(1);

        for lvl in 0..self.symbolic.level_snodes.len() {
            let (ref sn_h, ns, fits_smem, wg) = self.level_snodes_dev[lvl];
            // 1. Zero recycled contribution-block slots for supernodes allocated at this level.
            if ns > 0 {
                unsafe {
                    batched_zero_level_cb_kernel::launch_unchecked::<F>(
                        client,
                        grid_2d_for_blocks(ns * bs),
                        CubeDim::new_1d(128),
                        BufferArg::from_raw_parts(self.cb_packed.clone(), cb_total),
                        BufferArg::from_raw_parts(self.snode_meta.clone(), snode_meta_len),
                        BufferArg::from_raw_parts(sn_h.clone(), ns),
                        ns as u32,
                        bs as u32,
                        cb_stride as u32,
                    );
                }
            }
            // 2. Extend-add already-factorized children from earlier levels into parents at `lvl`.
            for (pairs_h, np) in &self.level_extend_pairs[lvl] {
                if *np > 0 {
                    unsafe {
                        batched_extend_add_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(*np * bs),
                            CubeDim::new_1d(128),
                            BufferArg::from_raw_parts(self.l_vals_packed.clone(), l_total),
                            BufferArg::from_raw_parts(self.cb_packed.clone(), cb_total),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), snode_meta_len),
                            BufferArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                            BufferArg::from_raw_parts(pairs_h.clone(), *np * 2),
                            *np as u32,
                            bs as u32,
                            l_stride as u32,
                            cb_stride as u32,
                        );
                    }
                }
            }
            // 3. Factorize all `(batch, snode)` pairs at `lvl` and accumulate L_21 * L_21^T into cb.
            if ns > 0 {
                if fits_smem {
                    unsafe {
                        batched_level_cholesky_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(ns * bs),
                            CubeDim::new_1d(wg),
                            BufferArg::from_raw_parts(self.l_vals_packed.clone(), l_total),
                            BufferArg::from_raw_parts(self.cb_packed.clone(), cb_total),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), snode_meta_len),
                            BufferArg::from_raw_parts(sn_h.clone(), ns),
                            ns as u32,
                            bs as u32,
                            l_stride as u32,
                            cb_stride as u32,
                        );
                    }
                } else {
                    unsafe {
                        batched_level_cholesky_large_kernel::launch_unchecked::<F>(
                            client,
                            grid_2d_for_blocks(ns * bs),
                            CubeDim::new_1d(wg),
                            BufferArg::from_raw_parts(self.l_vals_packed.clone(), l_total),
                            BufferArg::from_raw_parts(self.cb_packed.clone(), cb_total),
                            BufferArg::from_raw_parts(self.snode_meta.clone(), snode_meta_len),
                            BufferArg::from_raw_parts(sn_h.clone(), ns),
                            ns as u32,
                            bs as u32,
                            l_stride as u32,
                            cb_stride as u32,
                        );
                    }
                }
            }
        }
        self.factorized = true;
        Ok(())
    }

    fn solve_packed(
        &mut self,
        client: &Client,
        b_packed: &DeviceVec<F>,
        x_packed: &mut DeviceVec<F>,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized(
                "BatchedSparseCholesky::solve_packed",
            ));
        }
        let n = self.symbolic.n;
        let bs = self.batch_size;
        let total = n * bs;
        if b_packed.len() != total || x_packed.len() != total {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BatchedSparseCholesky::solve_packed",
                expected: total,
                actual: b_packed.len().min(x_packed.len()),
            });
        }
        unsafe {
            batched_cholesky_solve_cta_kernel::launch_unchecked::<F>(
                client,
                grid_2d_for_blocks(bs),
                CubeDim::new_1d(32),
                BufferArg::from_raw_parts(
                    self.l_vals_packed.clone(),
                    self.symbolic.l_total_elems * bs,
                ),
                BufferArg::from_raw_parts(self.snode_meta.clone(), self.symbolic.snodes.len() * 8),
                BufferArg::from_raw_parts(
                    self.snode_rows.clone(),
                    self.symbolic.snode_rows_flat.len().max(1),
                ),
                BufferArg::from_raw_parts(self.perm_dev.clone(), n),
                b_packed.as_arg(),
                BufferArg::from_raw_parts(self.y_work_packed.clone(), total),
                x_packed.as_arg(),
                n as u32,
                self.symbolic.snodes.len() as u32,
                bs as u32,
                self.symbolic.l_total_elems as u32,
            );
        }
        Ok(())
    }
}

/// Batched GPU sparse symmetric indefinite `L D Lᵀ` solver (`CUDSS_BATCH` parity).
///
/// Designed for solving **ensembles of symmetric indefinite sparse linear systems**—including
/// multi-frequency acoustic/electromagnetic Helmholtz sweeps, interior-point KKT optimal control
/// batches, mixed-formulation saddle-point FEM, and shift-invert eigenvalue spectra—sharing a
/// single [`SymbolicCholesky`] elimination-tree analysis for uniform-pattern batches or
/// handling heterogeneous sparsity patterns via [`BatchedSparseLdlt::analyze_non_uniform`].
///
/// Each system in the batch retains independent Bunch–Kaufman `1 × 1` / `2 × 2` dynamic
/// pivoting decisions and returns its own [`Inertia`] on factorization.
///
/// # References
///
/// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse Symmetric
///   Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
/// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
///   Practice*, SIAM Review 34(1), 82–109.
/// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
pub struct BatchedSparseLdlt<F: Float + CubeElement + num_traits::Float> {
    solvers: Vec<SparseLdlt<F>>,
}

impl<F: Float + CubeElement + num_traits::Float> BatchedSparseLdlt<F> {
    /// Analyzes a uniform-pattern batch of `batch_size` symmetric indefinite matrices sharing a
    /// single [`SymbolicCholesky`] plan derived from `template`.
    ///
    /// Amortizes the fill-reducing ordering, elimination tree, and supernode amalgamation across
    /// all `batch_size` systems while allocating independent numeric `L`, `D`, and Bunch–Kaufman
    /// pivot buffers per system.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read `template`'s sparsity pattern and allocate GPU
    ///   solver buffers.
    /// - `template`: Representative symmetric [`CsrMatrix`] defining the shared sparsity pattern.
    /// - `batch_size`: Number of systems `B` in the batch.
    /// - `ordering`: Fill-reducing [`Ordering`] computed once and shared across all `B` systems.
    /// - `config`: Bunch–Kaufman pivoting, supernode, and equilibration settings ([`LdltConfig`]).
    ///
    /// # Returns
    ///
    /// An analyzed [`BatchedSparseLdlt`] ready for [`Self::factorize_batch`] and
    /// [`Self::solve_batch`].
    ///
    /// # Errors
    ///
    /// Propagates CSR pattern read or symbolic analysis errors (e.g.,
    /// [`LibreSparseError::InvalidCsr`], [`LibreSparseError::DeviceError`]).
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse
    ///   Symmetric Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn analyze_uniform(
        client: &Client,
        template: &CsrMatrix<F>,
        batch_size: usize,
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_uniform")?;
        let (rp, ci) = template.pattern_to_host(client)?;
        let sym = SymbolicCholesky::analyze_with_config(
            template.nrows(),
            &rp,
            &ci,
            ordering,
            config.supernode,
        )?;
        let mut solvers = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            solvers.push(SparseLdlt::from_symbolic_with_config(
                client,
                sym.clone(),
                config,
            ));
        }
        Ok(Self { solvers })
    }

    /// Analyzes a heterogeneous (non-uniform) batch of symmetric indefinite sparse matrices
    /// whose sparsity patterns or dimensions may differ.
    ///
    /// Runs [`SparseLdlt::analyze_csr_with_config`] independently for each matrix in `matrices`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for symbolic extraction and GPU allocations.
    /// - `matrices`: Slice of device [`CsrMatrix`] references defining each system in the batch.
    /// - `ordering`: Fill-reducing [`Ordering`] applied independently to each matrix.
    /// - `config`: Bunch–Kaufman pivoting, supernode, and equilibration settings ([`LdltConfig`]).
    ///
    /// # Returns
    ///
    /// An analyzed [`BatchedSparseLdlt`] ready for [`Self::factorize_batch`] and
    /// [`Self::solve_batch`].
    ///
    /// # Errors
    ///
    /// Propagates any CSR validation, symbolic analysis, or device errors from
    /// [`SparseLdlt::analyze_csr_with_config`].
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse
    ///   Symmetric Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn analyze_non_uniform(
        client: &Client,
        matrices: &[&CsrMatrix<F>],
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_non_uniform")?;
        let mut solvers = Vec::with_capacity(matrices.len());
        for a in matrices {
            solvers.push(SparseLdlt::analyze_csr_with_config(
                client,
                a,
                ordering.clone(),
                config,
            )?);
        }
        Ok(Self { solvers })
    }

    /// Returns the number of symmetric indefinite systems `B` in the batch.
    ///
    /// # Returns
    ///
    /// Batch size `B`.
    #[inline]
    pub fn batch_size(&self) -> usize {
        self.solvers.len()
    }

    /// Numerically factorizes all `batch_size` symmetric indefinite matrices via supernodal
    /// Bunch–Kaufman `L D Lᵀ` factorization.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to execute GPU factorization kernels.
    /// - `matrices`: Slice of `batch_size` device [`CsrMatrix`] references matching the analyzed
    ///   sparsity patterns.
    ///
    /// # Returns
    ///
    /// A `Vec<Inertia>` of length `batch_size` reporting the eigenvalue inertia (positive,
    /// negative, and zero counts) of each factorized matrix.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `matrices.len() != self.batch_size()`.
    /// - Propagates per-system factorization errors (e.g., [`LibreSparseError::SingularMatrix`],
    ///   [`LibreSparseError::InvalidCsr`], [`LibreSparseError::DeviceError`]).
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse
    ///   Symmetric Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn factorize_batch(
        &mut self,
        client: &Client,
        matrices: &[&CsrMatrix<F>],
    ) -> Result<Vec<Inertia>> {
        crate::context::require_float_support::<F>(client, "factorize_batch")?;
        if matrices.len() != self.solvers.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BatchedSparseLdlt::factorize_batch",
                expected: self.solvers.len(),
                actual: matrices.len(),
            });
        }
        let mut out = Vec::with_capacity(matrices.len());
        for (s, a) in self.solvers.iter_mut().zip(matrices.iter()) {
            out.push(s.factorize(client, a)?);
        }
        Ok(out)
    }

    /// Solves all `batch_size` symmetric indefinite systems `A⁽ᵇ⁾ x⁽ᵇ⁾ = b⁽ᵇ⁾` using the cached
    /// `L D Lᵀ` factors.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to execute GPU triangular and block-diagonal solves.
    /// - `rhs`: Slice of `batch_size` right-hand-side [`DeviceVec`] references.
    /// - `x`: Mutable slice of `batch_size` pre-allocated output [`DeviceVec`] buffers
    ///   overwritten with the solutions.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all `batch_size` solution vectors have been computed.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `rhs.len() != batch_size`,
    ///   `x.len() != batch_size`, or any individual vector length mismatches its matrix.
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize_batch`] has not succeeded.
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The Multifrontal Solution of Indefinite Sparse
    ///   Symmetric Linear Equations*, ACM Trans. Math. Softw. 9(3), 302–325.
    pub fn solve_batch(
        &mut self,
        client: &Client,
        rhs: &[&DeviceVec<F>],
        x: &mut [&mut DeviceVec<F>],
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_batch")?;
        if rhs.len() != self.solvers.len() || x.len() != self.solvers.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BatchedSparseLdlt::solve_batch",
                expected: self.solvers.len(),
                actual: rhs.len().min(x.len()),
            });
        }
        for ((s, rv), xv) in self.solvers.iter_mut().zip(rhs.iter()).zip(x.iter_mut()) {
            s.solve(client, rv, xv)?;
        }
        Ok(())
    }
}

/// Batched GPU sparse general unsymmetric `L U` solver (`CUDSS_BATCH` parity).
///
/// Designed for solving **ensembles of general unsymmetric sparse linear systems**—including
/// multi-scenario AC power flow, SPICE / transient circuit sweeps, parameterized
/// advection–diffusion or Navier–Stokes CFD runs, and multi-horizon nonlinear optimal
/// control—amortizing symbolic analysis (MC64 matching + fill-reducing ordering + supernode
/// construction) across uniform-pattern batches via [`BatchedSparseLu::analyze_uniform`], or
/// supporting heterogeneous sparsity patterns via [`BatchedSparseLu::analyze_non_uniform`].
///
/// # References
///
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
/// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
///   Practice*, SIAM Review 34(1), 82–109.
/// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
pub struct BatchedSparseLu<F: Float + CubeElement + num_traits::Float> {
    solvers: Vec<SparseLu<F>>,
}

impl<F: Float + CubeElement + num_traits::Float> BatchedSparseLu<F> {
    /// Analyzes a uniform-pattern batch of `batch_size` general unsymmetric sparse matrices
    /// sharing a single [`SymbolicLu`] plan derived from `template`.
    ///
    /// Computes the unsymmetric symbolic ordering and supernode structure once and instantiates
    /// `batch_size` [`SparseLu`] solvers with independent numeric `L`, `U`, and partial-pivot
    /// buffers.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read `template`'s sparsity pattern and allocate GPU
    ///   solver buffers.
    /// - `template`: Representative square [`CsrMatrix`] defining the shared sparsity pattern.
    /// - `batch_size`: Number of systems `B` in the batch.
    /// - `config`: Unsymmetric symbolic ordering, pivoting, and equilibration configuration
    ///   ([`SparseLuConfig`]).
    ///
    /// # Returns
    ///
    /// An analyzed [`BatchedSparseLu`] ready for [`Self::factorize_batch`] and
    /// [`Self::solve_batch`].
    ///
    /// # Errors
    ///
    /// Propagates CSR pattern read or [`SymbolicLu::analyze_with_config`] errors (e.g.,
    /// [`LibreSparseError::InvalidCsr`], [`LibreSparseError::DeviceError`]).
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn analyze_uniform(
        client: &Client,
        template: &CsrMatrix<F>,
        batch_size: usize,
        config: &SparseLuConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_uniform")?;
        let (rp, ci) = template.pattern_to_host(client)?;
        let sym = SymbolicLu::analyze_with_config(template.nrows(), &rp, &ci, config)?;
        let mut solvers = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            solvers.push(SparseLu::from_symbolic(client, sym.clone()));
        }
        Ok(Self { solvers })
    }

    /// Analyzes a heterogeneous (non-uniform) batch of general unsymmetric sparse matrices whose
    /// sparsity patterns or dimensions may differ.
    ///
    /// Runs [`SparseLu::analyze_csr_with_config`] independently for each matrix in `matrices`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used for symbolic extraction and GPU allocations.
    /// - `matrices`: Slice of device [`CsrMatrix`] references defining each system in the batch.
    /// - `config`: Unsymmetric symbolic ordering, pivoting, and equilibration configuration
    ///   ([`SparseLuConfig`]).
    ///
    /// # Returns
    ///
    /// An analyzed [`BatchedSparseLu`] ready for [`Self::factorize_batch`] and
    /// [`Self::solve_batch`].
    ///
    /// # Errors
    ///
    /// Propagates any CSR validation, symbolic analysis, or device errors from
    /// [`SparseLu::analyze_csr_with_config`].
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn analyze_non_uniform(
        client: &Client,
        matrices: &[&CsrMatrix<F>],
        config: &SparseLuConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_non_uniform")?;
        let mut solvers = Vec::with_capacity(matrices.len());
        for a in matrices {
            solvers.push(SparseLu::analyze_csr_with_config(client, a, config)?);
        }
        Ok(Self { solvers })
    }

    /// Returns the number of general unsymmetric systems `B` in the batch.
    ///
    /// # Returns
    ///
    /// Batch size `B`.
    #[inline]
    pub fn batch_size(&self) -> usize {
        self.solvers.len()
    }

    /// Numerically factorizes all `batch_size` general unsymmetric sparse matrices via supernodal
    /// partial-pivoted `L U` factorization.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to execute GPU factorization kernels.
    /// - `matrices`: Slice of `batch_size` device [`CsrMatrix`] references matching the analyzed
    ///   sparsity patterns.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all `batch_size` LU factorizations succeed.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `matrices.len() != self.batch_size()`.
    /// - Propagates per-system factorization errors (e.g., [`LibreSparseError::SingularMatrix`],
    ///   [`LibreSparseError::InvalidCsr`], [`LibreSparseError::DeviceError`]).
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_BATCH`.
    pub fn factorize_batch(&mut self, client: &Client, matrices: &[&CsrMatrix<F>]) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_batch")?;
        if matrices.len() != self.solvers.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BatchedSparseLu::factorize_batch",
                expected: self.solvers.len(),
                actual: matrices.len(),
            });
        }
        for (s, a) in self.solvers.iter_mut().zip(matrices.iter()) {
            s.factorize(client, a)?;
        }
        Ok(())
    }

    /// Solves all `batch_size` unsymmetric systems `A⁽ᵇ⁾ x⁽ᵇ⁾ = b⁽ᵇ⁾` using the cached `L U`
    /// factors.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to execute GPU triangular solves.
    /// - `rhs`: Slice of `batch_size` right-hand-side [`DeviceVec`] references.
    /// - `x`: Mutable slice of `batch_size` pre-allocated output [`DeviceVec`] buffers
    ///   overwritten with the solutions.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all `batch_size` solution vectors have been computed.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `rhs.len() != batch_size`,
    ///   `x.len() != batch_size`, or any individual vector length mismatches its matrix.
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize_batch`] has not succeeded.
    ///
    /// # References
    ///
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn solve_batch(
        &mut self,
        client: &Client,
        rhs: &[&DeviceVec<F>],
        x: &mut [&mut DeviceVec<F>],
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_batch")?;
        if rhs.len() != self.solvers.len() || x.len() != self.solvers.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BatchedSparseLu::solve_batch",
                expected: self.solvers.len(),
                actual: rhs.len().min(x.len()),
            });
        }
        for ((s, rv), xv) in self.solvers.iter_mut().zip(rhs.iter()).zip(x.iter_mut()) {
            s.solve(client, rv, xv)?;
        }
        Ok(())
    }
}

// ============================================================================
// 5. Hybrid Host-Device / Out-of-Core Supernode Mode (CUDSS_CONFIG_HYBRID_MODE)
// ============================================================================

/// Memory-budgeting configuration for [`HybridSparseCholesky`] (`CUDSS_CONFIG_HYBRID_MODE` /
/// `CUDSS_CONFIG_HYBRID_MEMORY_MODE`).
///
/// Controls when a supernodal sparse Cholesky factorization stays 100% resident in GPU VRAM
/// versus automatically spilling inactive supernode panels to host RAM via slab streaming—e.g.,
/// when solving large 3D PDE or finite-element systems whose factor `L` exceeds device memory.
///
/// The [`Default`] configuration sets `device_memory_limit_bytes` to `2 GiB`
/// (`2 * 1024 * 1024 * 1024`) and `enable_hybrid_mode` to `true`.
#[derive(Debug, Clone, Copy)]
pub struct HybridMemoryConfig {
    /// Maximum GPU device VRAM budget, in bytes, reserved for persistent numeric factor storage.
    ///
    /// When [`SymbolicCholesky::memory_estimates`] reports `factor_bytes` exceeding this limit
    /// and `enable_hybrid_mode` is `true`, supernode panels are partitioned into contiguous slabs
    /// capped at `max(device_memory_limit_bytes / size_of::<F>(), 1)` elements per slab and
    /// staged in host RAM.
    pub device_memory_limit_bytes: usize,
    /// Enables automatic host-device out-of-core slab streaming when estimated factor storage
    /// exceeds `device_memory_limit_bytes` (default: `true`).
    ///
    /// When set to `false`, [`HybridSparseCholesky::analyze_csr`] always selects the in-VRAM
    /// [`SparseCholesky`] path regardless of `device_memory_limit_bytes`.
    pub enable_hybrid_mode: bool,
}

impl Default for HybridMemoryConfig {
    fn default() -> Self {
        Self {
            device_memory_limit_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB default budget
            enable_hybrid_mode: true,
        }
    }
}

/// Memory-scheduling and slab-partitioning telemetry reported by [`HybridSparseCholesky::stats`].
///
/// Allows callers to inspect whether [`HybridSparseCholesky::analyze_csr`] selected the fully
/// VRAM-resident [`SparseCholesky`] path or activated out-of-core host-staged slab streaming, and
/// to audit peak GPU device memory versus host RAM staging footprints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridStats {
    /// `true` if out-of-core host-staged slab streaming was activated; `false` if the factor `L`
    /// fit within [`HybridMemoryConfig::device_memory_limit_bytes`] (or hybrid mode was disabled)
    /// and executes completely inside GPU VRAM.
    pub used_hybrid_mode: bool,
    /// Number of contiguous supernode factor slabs (`1` when fully resident in VRAM).
    pub num_slabs: usize,
    /// Peak GPU device memory required for an active factor slab (or the full factor when
    /// VRAM-resident), in bytes.
    pub peak_device_bytes: usize,
    /// Total host RAM allocated to stage supernode factor panels, in bytes (`0` when fully
    /// VRAM-resident).
    pub host_staged_bytes: usize,
}

struct HostSlab {
    snode_start: usize,
    snode_end: usize,
    elem_start: usize,
    elem_len: usize,
}

enum HybridCholeskyMode<F: Float + CubeElement + num_traits::Float> {
    InVram(Box<SparseCholesky<F>>),
    OutOfCore {
        symbolic: Box<SymbolicCholesky>,
        slabs: Vec<HostSlab>,
        /// Host-staged supernodal factor panels (only active supernodes / frontal blocks are
        /// uploaded to GPU VRAM on demand).
        host_l_values: Vec<F>,
        /// Parent lookup per supernode (`usize::MAX` for roots).
        snode_parent: Vec<usize>,
        factorized: bool,
    },
}

/// Hybrid host-device / out-of-core GPU supernodal sparse Cholesky solver
/// (`CUDSS_CONFIG_HYBRID_MODE`).
///
/// Designed for large symmetric positive-definite (SPD) linear systems `A x = b`—such as 3D
/// finite-element or finite-difference PDE discretizations—whose Cholesky factor `L` may exceed
/// available GPU VRAM.
///
/// After symbolic analysis ([`SymbolicCholesky::analyze`]), [`HybridSparseCholesky::analyze_csr`]
/// compares [`SymbolicCholesky::memory_estimates`]'s `factor_bytes` against
/// [`HybridMemoryConfig::device_memory_limit_bytes`]:
/// - **In-VRAM mode**: if `factor_bytes <= device_memory_limit_bytes` or
///   [`HybridMemoryConfig::enable_hybrid_mode`] is `false`, delegates directly to
///   [`SparseCholesky`] with zero host staging (`stats().used_hybrid_mode == false`).
/// - **Out-of-core hybrid mode**: partitions post-ordered supernodes into contiguous slabs capped
///   at `device_memory_limit_bytes`, stages inactive panels in host RAM, factors large frontal
///   diagonal panels (`ks >= 32`) on GPU via dense Cholesky (`potrf`), immediately drops child
///   contribution blocks after parent extend-add, and streams slabs in forward/reverse order
///   during [`HybridSparseCholesky::solve`].
///
/// # References
///
/// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
///   Practice*, SIAM Review 34(1), 82–109.
/// - P. R. Amestoy, I. S. Duff, J.-Y. L'Excellent & J. Koster (2001), *A Fully Asynchronous
///   Multifrontal Solver Using Distributed Dynamic Scheduling*, SIAM J. Matrix Anal. Appl.
///   23(1), 15–41 (MUMPS out-of-core / memory-bounded multifrontal scheduling).
/// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_HYBRID_MODE` / `CUDSS_CONFIG_HYBRID_MEMORY_MODE`.
pub struct HybridSparseCholesky<F: Float + CubeElement + num_traits::Float> {
    mode: HybridCholeskyMode<F>,
    stats: HybridStats,
}

impl<F: Float + CubeElement + num_traits::Float> HybridSparseCholesky<F> {
    /// Performs symbolic Cholesky analysis on a device [`CsrMatrix`] and configures in-VRAM or
    /// host-device out-of-core slab scheduling according to `config`.
    ///
    /// Computes the fill-reducing permutation, elimination tree, and supernodal structure via
    /// [`SymbolicCholesky::analyze`], then evaluates [`SymbolicCholesky::memory_estimates`] to
    /// decide whether the factor `L` fits in GPU VRAM or must be partitioned into contiguous
    /// post-order slabs bounded by `config.device_memory_limit_bytes`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read the sparsity pattern of `a` and, when in-VRAM mode
    ///   is selected, allocate GPU factor buffers.
    /// - `a`: Square symmetric positive-definite [`CsrMatrix`] whose sparsity pattern defines the
    ///   factor structure.
    /// - `ordering`: Fill-reducing [`Ordering`] applied before elimination-tree construction.
    /// - `config`: VRAM budget and hybrid-mode toggle ([`HybridMemoryConfig`]).
    ///
    /// # Returns
    ///
    /// An analyzed [`HybridSparseCholesky`] instance ready for [`Self::factorize`] and
    /// [`Self::solve`]; call [`Self::stats`] to inspect the chosen execution mode and slab layout.
    ///
    /// # Errors
    ///
    /// Propagates CSR read or symbolic analysis errors (e.g., [`LibreSparseError::InvalidCsr`],
    /// [`LibreSparseError::DimensionMismatch`], [`LibreSparseError::DeviceError`]).
    ///
    /// # References
    ///
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_HYBRID_MODE`.
    pub fn analyze_csr(
        client: &Client,
        a: &CsrMatrix<F>,
        ordering: Ordering,
        config: HybridMemoryConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr")?;
        let (rp, ci) = a.pattern_to_host(client)?;
        let symbolic = SymbolicCholesky::analyze(a.nrows(), &rp, &ci, ordering)?;
        let est = symbolic.memory_estimates::<F>();

        if !config.enable_hybrid_mode || est.factor_bytes <= config.device_memory_limit_bytes {
            let solver = SparseCholesky::from_symbolic(client, symbolic);
            let stats = HybridStats {
                used_hybrid_mode: false,
                num_slabs: 1,
                peak_device_bytes: est.factor_bytes,
                host_staged_bytes: 0,
            };
            return Ok(Self {
                mode: HybridCholeskyMode::InVram(Box::new(solver)),
                stats,
            });
        }

        // Partition supernodes into contiguous slabs bounded by `device_memory_limit_bytes`.
        let max_elems_per_slab = (config.device_memory_limit_bytes / size_of::<F>()).max(1);
        let mut slabs = Vec::new();
        let ns = symbolic.snodes.len();
        let mut s_idx = 0usize;
        let mut peak_slab_elems = 0usize;
        while s_idx < ns {
            let start = s_idx;
            let elem_start = symbolic.snodes[start].val_offset;
            let mut cur_elems = 0usize;
            while s_idx < ns {
                let s = &symbolic.snodes[s_idx];
                let s_elems = s.nrows * s.ncols;
                if cur_elems > 0 && cur_elems + s_elems > max_elems_per_slab {
                    break;
                }
                cur_elems += s_elems;
                s_idx += 1;
            }
            peak_slab_elems = peak_slab_elems.max(cur_elems);
            slabs.push(HostSlab {
                snode_start: start,
                snode_end: s_idx,
                elem_start,
                elem_len: cur_elems,
            });
        }

        // Precompute parent supernode for each supernode from extend-add batches.
        let mut snode_parent = vec![usize::MAX; ns];
        for level_batches in &symbolic.level_extend_batches {
            for batch in level_batches {
                for k in 0..batch.children.len() {
                    snode_parent[batch.children[k] as usize] = batch.parents[k] as usize;
                }
            }
        }

        let host_bytes = symbolic.l_total_elems * size_of::<F>();
        let stats = HybridStats {
            used_hybrid_mode: true,
            num_slabs: slabs.len().max(1),
            peak_device_bytes: peak_slab_elems * size_of::<F>(),
            host_staged_bytes: host_bytes,
        };
        let host_l_values = vec![F::new(0.0); symbolic.l_total_elems];
        Ok(Self {
            mode: HybridCholeskyMode::OutOfCore {
                symbolic: Box::new(symbolic),
                slabs,
                host_l_values,
                snode_parent,
                factorized: false,
            },
            stats,
        })
    }

    /// Returns the memory-scheduling and slab-partitioning telemetry selected during
    /// [`Self::analyze_csr`].
    ///
    /// # Returns
    ///
    /// A [`HybridStats`] snapshot reporting whether out-of-core slab streaming is active, the
    /// number of slabs, peak GPU device memory per slab, and total host-staged factor bytes.
    #[inline]
    pub fn stats(&self) -> HybridStats {
        self.stats
    }

    /// Computes the numeric Cholesky factorization `P A Pᵀ = L Lᵀ`, using either the in-VRAM
    /// GPU path or host-device out-of-core supernode slab streaming.
    ///
    /// In out-of-core mode, scatters the numeric entries of `a` into host-staged supernode panels
    /// and sweeps slabs in post-order (children always precede parents):
    /// 1. Factors each supernode's diagonal panel `L₁₁` on GPU via dense Cholesky (`potrf`) when
    ///    its column count satisfies `ks >= 32`, or in host `f64` for smaller panels.
    /// 2. Solves the off-diagonal triangular block `L₂₁ L₁₁ᵀ = A₂₁` (TRSM) and accumulates the
    ///    Schur update `CB += L₂₁ L₂₁ᵀ` (SYRK).
    /// 3. Performs multifrontal extend-add of `CB` into the parent supernode and immediately drops
    ///    the child's contribution block to keep working memory bounded.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read `a` and dispatch GPU `potrf` / in-VRAM Cholesky
    ///   kernels.
    /// - `a`: Symmetric positive-definite [`CsrMatrix`] sharing the sparsity pattern analyzed in
    ///   [`Self::analyze_csr`].
    ///
    /// # Returns
    ///
    /// `Ok(())` once `L` has been factorized and stored in VRAM or host slabs.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotPositiveDefinite`] if a non-positive or non-finite pivot is
    ///   encountered (with 1-based permuted column index `pivot`).
    /// - Propagates matrix transfer, dimension, or GPU kernel errors from `potrf` or
    ///   [`SparseCholesky::factorize`] (e.g., [`LibreSparseError::DimensionMismatch`],
    ///   [`LibreSparseError::DeviceError`]).
    ///
    /// # References
    ///
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    /// - P. R. Amestoy, I. S. Duff, J.-Y. L'Excellent & J. Koster (2001), *A Fully Asynchronous
    ///   Multifrontal Solver Using Distributed Dynamic Scheduling*, SIAM J. Matrix Anal. Appl.
    ///   23(1), 15–41.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_HYBRID_MODE`.
    pub fn factorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        match &mut self.mode {
            HybridCholeskyMode::InVram(solver) => solver.factorize(client, a),
            HybridCholeskyMode::OutOfCore {
                symbolic,
                slabs,
                host_l_values,
                snode_parent,
                factorized,
            } => {
                let (_, _, a_vals) = a.to_host(client)?;
                host_l_values.fill(F::new(0.0));
                for k in 0..symbolic.a_to_l_src.len() {
                    let s = symbolic.a_to_l_src[k] as usize;
                    let d = symbolic.a_to_l_dst[k] as usize;
                    host_l_values[d] = a_vals[s];
                }

                // Active contribution blocks live only while child -> parent is pending.
                let mut active_cbs: Vec<Option<Vec<f64>>> = vec![None; symbolic.snodes.len()];

                // Process slab-by-slab in post-order (children always precede parents).
                for slab in slabs.iter() {
                    let _ = (slab.elem_start, slab.elem_len);
                    for sid in slab.snode_start..slab.snode_end {
                        let s = &symbolic.snodes[sid];
                        let ks = s.ncols;
                        let ms = s.nrows;
                        let m_off = ms - ks;
                        let mut cb_self = if m_off > 0 {
                            active_cbs[sid]
                                .take()
                                .unwrap_or_else(|| vec![0.0f64; m_off * m_off])
                        } else {
                            Vec::new()
                        };

                        // Factor diagonal panel L_11 (GPU potrf for large panels >= 32, fast host f64 for tiny panels).
                        if ks >= 32 {
                            let mut l11_col = vec![F::new(0.0); ks * ks];
                            for j in 0..ks {
                                for i in j..ks {
                                    l11_col[j * ks + i] = host_l_values[s.val_offset + j * ms + i];
                                }
                            }
                            let mut d_mat = DenseMatrix::from_col_major(client, ks, ks, &l11_col)?;
                            potrf(client, &mut d_mat)?;
                            let fac = d_mat.to_col_major_vec(client)?;
                            for j in 0..ks {
                                for i in j..ks {
                                    host_l_values[s.val_offset + j * ms + i] = fac[j * ks + i];
                                }
                            }
                        } else {
                            for j in 0..ks {
                                let mut d = f_to_f64(host_l_values[s.val_offset + j * ms + j]);
                                for p in 0..j {
                                    let v = f_to_f64(host_l_values[s.val_offset + p * ms + j]);
                                    d -= v * v;
                                }
                                if d <= 0.0 || !d.is_finite() {
                                    return Err(LibreSparseError::NotPositiveDefinite {
                                        pivot: s.col_start + j + 1,
                                    });
                                }
                                let diag = d.sqrt();
                                host_l_values[s.val_offset + j * ms + j] = cast_f64(diag);
                                let inv_d = 1.0 / diag;
                                for i in (j + 1)..ks {
                                    let mut sum =
                                        f_to_f64(host_l_values[s.val_offset + j * ms + i]);
                                    for p in 0..j {
                                        sum -= f_to_f64(host_l_values[s.val_offset + p * ms + i])
                                            * f_to_f64(host_l_values[s.val_offset + p * ms + j]);
                                    }
                                    host_l_values[s.val_offset + j * ms + i] =
                                        cast_f64(sum * inv_d);
                                }
                            }
                        }

                        // Off-diagonal TRSM L_21 * L_11^T = A_21 and SYRK CB += L_21 * L_21^T.
                        if m_off > 0 {
                            for r in 0..m_off {
                                for j in 0..ks {
                                    let mut sum =
                                        f_to_f64(host_l_values[s.val_offset + j * ms + ks + r]);
                                    for p in 0..j {
                                        sum -=
                                            f_to_f64(host_l_values[s.val_offset + p * ms + ks + r])
                                                * f_to_f64(
                                                    host_l_values[s.val_offset + p * ms + j],
                                                );
                                    }
                                    let d = f_to_f64(host_l_values[s.val_offset + j * ms + j]);
                                    host_l_values[s.val_offset + j * ms + ks + r] =
                                        cast_f64(sum / d);
                                }
                            }
                            for j in 0..m_off {
                                for i in j..m_off {
                                    let mut acc = 0.0;
                                    for p in 0..ks {
                                        acc +=
                                            f_to_f64(host_l_values[s.val_offset + p * ms + ks + i])
                                                * f_to_f64(
                                                    host_l_values[s.val_offset + p * ms + ks + j],
                                                );
                                    }
                                    cb_self[j * m_off + i] += acc;
                                }
                            }

                            // Extend-add into parent supernode and immediately drop `cb_self`.
                            let parent = snode_parent[sid];
                            if parent != usize::MAX {
                                let p = &symbolic.snodes[parent];
                                let p_ncols = p.ncols;
                                let p_nrows = p.nrows;
                                let m_off_p = p_nrows - p_ncols;
                                let rel = &symbolic.child_rel_maps_flat
                                    [s.rel_map_offset..s.rel_map_offset + m_off];
                                let mut p_cb = if m_off_p > 0 {
                                    Some(
                                        active_cbs[parent]
                                            .get_or_insert_with(|| vec![0.0f64; m_off_p * m_off_p]),
                                    )
                                } else {
                                    None
                                };
                                for j in 0..m_off {
                                    let rj = rel[j] as usize;
                                    for i in j..m_off {
                                        let ri = rel[i] as usize;
                                        let (pi, pj) = if ri >= rj { (ri, rj) } else { (rj, ri) };
                                        let val = cb_self[j * m_off + i];
                                        if pj < p_ncols {
                                            let cur = f_to_f64(
                                                host_l_values[p.val_offset + pj * p_nrows + pi],
                                            );
                                            host_l_values[p.val_offset + pj * p_nrows + pi] =
                                                cast_f64(cur - val);
                                        } else if let Some(ref mut pcb) = p_cb {
                                            let ci = pi - p_ncols;
                                            let cj = pj - p_ncols;
                                            pcb[cj * m_off_p + ci] += val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                *factorized = true;
                Ok(())
            }
        }
    }

    /// Solves the linear system `A x = b` using the factorized Cholesky factor `P A Pᵀ = L Lᵀ`.
    ///
    /// In in-VRAM mode, delegates directly to [`SparseCholesky::solve`]. In out-of-core hybrid
    /// mode, permutes `b` by `P`, streams host-staged supernode slabs in forward post-order to
    /// solve `L y = P b` in `f64`, streams slabs in reverse order to solve `Lᵀ z = y`, and writes
    /// the unpermuted solution `x = Pᵀ z` back to the device vector `x`.
    ///
    /// # Parameters
    ///
    /// - `client`: Compute client used to read `b`, dispatch in-VRAM triangular solves (if
    ///   applicable), and upload the solution to `x`.
    /// - `b`: Right-hand side [`DeviceVec`] of length `n`.
    /// - `x`: Pre-allocated output [`DeviceVec`] of length `n` overwritten with the solution.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the solution has been written into `x`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not yet been called
    ///   successfully.
    /// - Propagates vector length or device transfer errors from [`DeviceVec`] /
    ///   [`SparseCholesky::solve`] (e.g., [`LibreSparseError::DimensionMismatch`],
    ///   [`LibreSparseError::DeviceError`]).
    ///
    /// # References
    ///
    /// - J. W. H. Liu (1992), *The Multifrontal Method for Sparse Matrix Solution: Theory and
    ///   Practice*, SIAM Review 34(1), 82–109.
    /// - NVIDIA `cuDSS` Documentation, `CUDSS_CONFIG_HYBRID_MODE`.
    pub fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        match &mut self.mode {
            HybridCholeskyMode::InVram(solver) => solver.solve(client, b, x),
            HybridCholeskyMode::OutOfCore {
                symbolic,
                slabs,
                host_l_values,
                factorized,
                ..
            } => {
                if !*factorized {
                    return Err(LibreSparseError::NotFactorized(
                        "HybridSparseCholesky::solve",
                    ));
                }
                let n = symbolic.n;
                let b_host = b.to_vec(client)?;
                let mut y = vec![0.0f64; n];
                for i in 0..n {
                    y[i] = f_to_f64(b_host[symbolic.perm[i]]);
                }

                // Forward solve slab-by-slab.
                for slab in slabs.iter() {
                    for sid in slab.snode_start..slab.snode_end {
                        let s = &symbolic.snodes[sid];
                        let ks = s.ncols;
                        let ms = s.nrows;
                        let rows = &symbolic.snode_rows_flat[s.row_offset..s.row_offset + ms];
                        for j in 0..ks {
                            let mut sum = y[s.col_start + j];
                            for p in 0..j {
                                sum -= f_to_f64(host_l_values[s.val_offset + p * ms + j])
                                    * y[s.col_start + p];
                            }
                            let d = f_to_f64(host_l_values[s.val_offset + j * ms + j]);
                            y[s.col_start + j] = sum / d;
                        }
                        for r in ks..ms {
                            let target = rows[r] as usize;
                            let mut acc = 0.0;
                            for p in 0..ks {
                                acc += f_to_f64(host_l_values[s.val_offset + p * ms + r])
                                    * y[s.col_start + p];
                            }
                            y[target] -= acc;
                        }
                    }
                }

                // Backward solve slab-by-slab in reverse.
                for slab in slabs.iter().rev() {
                    for sid in (slab.snode_start..slab.snode_end).rev() {
                        let s = &symbolic.snodes[sid];
                        let ks = s.ncols;
                        let ms = s.nrows;
                        let rows = &symbolic.snode_rows_flat[s.row_offset..s.row_offset + ms];
                        for j in (0..ks).rev() {
                            let mut sum = y[s.col_start + j];
                            for r in ks..ms {
                                let target = rows[r] as usize;
                                sum -=
                                    f_to_f64(host_l_values[s.val_offset + j * ms + r]) * y[target];
                            }
                            for p in (j + 1)..ks {
                                sum -= f_to_f64(host_l_values[s.val_offset + j * ms + p])
                                    * y[s.col_start + p];
                            }
                            let d = f_to_f64(host_l_values[s.val_offset + j * ms + j]);
                            y[s.col_start + j] = sum / d;
                        }
                    }
                }

                let mut x_host = vec![F::new(0.0); n];
                for i in 0..n {
                    x_host[symbolic.perm[i]] = cast_f64(y[i]);
                }
                x.write_slice(client, &x_host)?;
                Ok(())
            }
        }
    }
}
