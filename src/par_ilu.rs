//! Chow–Patel fine-grained parallel GPU incomplete factorizations (`ParIC` / `ParILU`).
//!
//! Traditional level-scheduled `IC(0)` and `ILU(0)` factorizations suffer from serial DAG
//! wavefront dependencies during numeric setup, making frequent refactorization expensive in
//! time-stepping, nonlinear Newton–Krylov, or continuation loops. This module implements the
//! fine-grained fixed-point parallel factorization of Chow & Patel (2015), assigning one GPU
//! thread per nonzero entry with zero wavefront barriers and zero floating-point atomics:
//!
//! - [`ParIc0Preconditioner`]: Fixed-point GPU `IC(0)` (`A ≈ Pᵀ L Lᵀ P`) running 1 kernel launch
//!   per sweep across all lower-triangle nonzeros. Guarantees positive diagonals and symmetric
//!   positive-definite (SPD) application, making it ideal for [`pcg_solve`](crate::pcg_solve) and
//!   [`lobpcg_solve`](crate::lobpcg_solve).
//! - [`ParIlu0Preconditioner`]: Fixed-point GPU `ILU(0)` (`A ≈ Pᵀ L U P`) running 2 kernel
//!   launches per sweep (`U` then unit-lower `L` using freshly updated `U` for Gauss–Seidel-like
//!   convergence). Designed for general nonsymmetric Krylov solvers such as
//!   [`gmres_solve`](crate::gmres_solve), [`fgmres_solve`](crate::fgmres_solve),
//!   [`bicgstab_solve`](crate::bicgstab_solve), and [`idrs_solve`](crate::idrs_solve).
//! - Optional symmetric reordering ([`Ordering::Natural`], [`Ordering::Rcm`], [`Ordering::Amd`],
//!   or [`Ordering::Custom`] from [`multicolor_order`](crate::multicolor_order)) fused directly
//!   into the triangular gather/scatter maps at zero extra apply launch cost.
//! - Two triangular-solve application modes via [`ParIluApplyMode`]: exact coalesced level-packed
//!   `SpTRSV` ([`ParIluApplyMode::ExactSpTrsv`]) or 100% wavefront-free iterative Jacobi/Neumann
//!   triangular sweeps ([`ParIluApplyMode::JacobiIter`], Anzt, Chow & Dongarra 2015).
//!
//! All GPU kernels use `≤ 7` storage buffers, zero `u64`, zero floating-point atomics, and
//! perform zero allocations during [`ParIlu0Preconditioner::refactorize`],
//! [`ParIc0Preconditioner::refactorize`], and [`Preconditioner::apply`] for portability across
//! CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//!
//! # References
//! - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
//!   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
//! - H. Anzt, E. Chow, and J. Dongarra, *Iterative Sparse Triangular Solves for Preconditioning*,
//!   Euro-Par 2015: Parallel Processing, LNCS 9233, pp. 650–661, 2015.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::nrm2;
use crate::descriptors::Uplo;
use crate::error::{LibreSparseError, Result};
use crate::ordering::{Ordering, build_permuted_csr_pattern, resolve_square_ordering};
use crate::sptrsv::{LevelPackedTriangular, gather_perm_vec};
use crate::symbolic::invert_permutation;
use crate::traits::Preconditioner;
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

/// Triangular-solve application mode for [`ParIc0Preconditioner`] and [`ParIlu0Preconditioner`].
///
/// Controls the trade-off during [`Preconditioner::apply`] between exact triangular solves
/// (strongest preconditioning quality per Krylov iteration, subject to DAG wavefront depth) and
/// purely SpMV-parallel iterative triangular solves (zero wavefront barriers, ideal when the
/// triangular DAG has many narrow levels).
///
/// # References
/// - H. Anzt, E. Chow, and J. Dongarra, *Iterative Sparse Triangular Solves for Preconditioning*,
///   Euro-Par 2015, LNCS 9233, pp. 650–661, 2015.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParIluApplyMode {
    /// Exact coalesced level-packed GPU `SpTRSV` on the computed Chow–Patel factors (default).
    ///
    /// Delivers the highest preconditioning accuracy and matches exact triangular solves on the
    /// fixed-point factors. Pair with [`Ordering::Custom`] from
    /// [`multicolor_order`](crate::multicolor_order) to reduce wavefront DAG depth to the graph
    /// chromatic number.
    #[default]
    ExactSpTrsv,
    /// Wavefront-free iterative Jacobi / truncated Neumann triangular solve:
    /// `x^(t+1) = D⁻¹ (b - T_strict x^(t))`, starting from `x^(0) = D⁻¹ b`, performing `sweeps`
    /// SpMV-style sweeps per triangular factor (`L` and `Lᵀ` or `U`).
    ///
    /// Eliminates all DAG level barriers so every row executes in parallel on GPU. Recommended
    /// with `sweeps = 3..=6` on matrices with deep, low-parallelism triangular DAGs. Because
    /// `JacobiIter` only approximates `L⁻¹` and `U⁻¹`, verify convergence when pairing with
    /// [`pcg_solve`](crate::pcg_solve) (for non-exact SPD solves, [`fgmres_solve`](crate::fgmres_solve)
    /// or [`fcg_solve`](crate::fcg_solve) is unconditionally safe).
    JacobiIter {
        /// Number of Jacobi sweeps executed per triangular factor (`>= 1`; clamped to at least `1`).
        sweeps: usize,
    },
}

/// Configuration for [`ParIc0Preconditioner`] and [`ParIlu0Preconditioner`].
///
/// Controls the number of Chow–Patel fixed-point factorization sweeps, the triangular solve
/// application strategy, optional diagonal stabilization, and symmetric fill/parallelism
/// reordering.
#[derive(Debug, Clone)]
pub struct ParIluConfig {
    /// Number of Chow–Patel fixed-point factorization sweeps (default: `5`; clamped to `>= 1`).
    ///
    /// Typically `3`–`8` sweeps closely match exact serial `IC(0)` / `ILU(0)` Krylov iteration
    /// counts while running completely in parallel across all nonzeros on GPU.
    pub sweeps: usize,
    /// Triangular solve strategy used during [`Preconditioner::apply`] (default:
    /// [`ParIluApplyMode::ExactSpTrsv`]).
    pub apply_mode: ParIluApplyMode,
    /// Optional positive diagonal shift added to `A[i, i]` before factorization to stabilize
    /// indefinite, nearly singular, or weakly diagonally dominant matrices (default: `0.0`).
    pub diag_shift: f64,
    /// Symmetric reordering applied to `P A Pᵀ` before factorization (default:
    /// [`Ordering::Natural`]).
    ///
    /// Use [`Ordering::Rcm`] for cache/bandwidth locality, [`Ordering::Amd`] for reduced fill in
    /// higher-level factorizations, or [`Ordering::Custom`] with
    /// [`multicolor_order`](crate::multicolor_order) to collapse `ExactSpTrsv` DAG depth to
    /// `num_colors`. The permutation is fused into the apply gather/scatter maps at zero extra
    /// kernel launch cost.
    pub ordering: Ordering,
}

impl Default for ParIluConfig {
    fn default() -> Self {
        Self {
            sweeps: 5,
            apply_mode: ParIluApplyMode::ExactSpTrsv,
            diag_shift: 0.0,
            ordering: Ordering::Natural,
        }
    }
}

// ============================================================================
// GPU Kernels: ParIC(0) / ParIC(k)
// ============================================================================

/// Gather lower-triangle `a_l_vals` (with fill-in zeros when `src_map[p] < 0` and optional
/// diagonal shift) and compute `d_sqrt[i] = sqrt(max(a_ii + diag_shift, eps))`.
#[cube(launch_unchecked)]
fn par_ic_gather_a_kernel<F: Float + CubeElement>(
    src_vals: &[F],
    src_map: &[i32],
    l_rc: &[i32],
    a_l_vals: &mut [F],
    d_sqrt: &mut [F],
    l_nnz_u32: u32,
    diag_shift: InputScalar,
) {
    let diag_shift = diag_shift.get::<F>();
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let l_nnz = l_nnz_u32 as usize;
    let zero = F::new(0.0_f32);
    let eps = F::new(1.0e-12_f32);

    let mut p = ABSOLUTE_POS;
    while p < l_nnz {
        let s = src_map[p];
        let mut v = if s >= 0i32 {
            src_vals[s as usize]
        } else {
            zero
        };
        let i = l_rc[2 * p] as usize;
        let j = l_rc[2 * p + 1] as usize;
        if i == j {
            v += diag_shift;
            a_l_vals[p] = v;
            let safe = if v > eps { v } else { eps };
            d_sqrt[i] = F::sqrt(safe);
        } else {
            a_l_vals[p] = v;
        }
        p += stride;
    }
}

/// Chow–Patel diagonal-scaled initialization of `L`: `L[i, i] = d_sqrt[i]`,
/// `L[i, j] = a_l_vals[p] / d_sqrt[j]` for `i > j`.
#[cube(launch_unchecked)]
fn par_ic_init_l_kernel<F: Float>(
    l_rc: &[i32],
    a_l_vals: &[F],
    d_sqrt: &[F],
    l_vals: &mut [F],
    l_nnz_u32: u32,
) {
    let mut p = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let l_nnz = l_nnz_u32 as usize;
    while p < l_nnz {
        let i = l_rc[2 * p] as usize;
        let j = l_rc[2 * p + 1] as usize;
        if i == j {
            l_vals[p] = d_sqrt[i];
        } else {
            l_vals[p] = a_l_vals[p] / d_sqrt[j];
        }
        p += stride;
    }
}

/// One fine-grained Chow–Patel `ParIC` fixed-point sweep (1 thread per lower-triangle nonzero,
/// double-buffered `l_in -> l_out`, 7 storage buffers, zero atomics, zero wavefront barriers).
///
/// `meta_ptrs` packs `l_row_ptr[0..n+1]` followed by `l_diag_ptr[0..n]`.
#[cube(launch_unchecked)]
fn par_ic_sweep_kernel<F: Float>(
    meta_ptrs: &[i32],
    l_rc: &[i32],
    a_l_vals: &[F],
    l_in: &[F],
    l_out: &mut [F],
    inv_diag: &mut [F],
    l_nnz_u32: u32,
    n_u32: u32,
) {
    let mut p = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let l_nnz = l_nnz_u32 as usize;
    let n = n_u32 as usize;
    let diag_off = n + 1;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let floor_rel = F::new(1.0e-12_f32);

    while p < l_nnz {
        let i = l_rc[2 * p] as usize;
        let j = l_rc[2 * p + 1] as usize;
        let row_i_start = meta_ptrs[i] as usize;
        if i == j {
            let mut sum = zero;
            let mut q = row_i_start;
            while q < p {
                let v = l_in[q];
                sum += v * v;
                q += 1;
            }
            let a_ii = a_l_vals[p];
            let rem = a_ii - sum;
            let abs_a = F::abs(a_ii);
            let floor = if abs_a > one {
                abs_a * floor_rel
            } else {
                floor_rel
            };
            let safe = if rem > floor { rem } else { floor };
            let l_ii = F::sqrt(safe);
            l_out[p] = l_ii;
            inv_diag[i] = one / l_ii;
        } else {
            let row_j_start = meta_ptrs[j] as usize;
            let diag_j = meta_ptrs[diag_off + j] as usize;
            let mut pi = row_i_start;
            let mut pj = row_j_start;
            let mut sum = zero;
            while pi < p && pj < diag_j {
                let ci = l_rc[2 * pi + 1];
                let cj = l_rc[2 * pj + 1];
                if ci == cj {
                    sum += l_in[pi] * l_in[pj];
                    pi += 1;
                    pj += 1;
                } else if ci < cj {
                    pi += 1;
                } else {
                    pj += 1;
                }
            }
            let l_jj = l_in[diag_j];
            l_out[p] = (a_l_vals[p] - sum) / l_jj;
        }
        p += stride;
    }
}

/// Evaluate nonlinear Chow–Patel `ParIC` residual `res[p] = A_L[p] - (L L^T)[p]` for each
/// lower-triangle nonzero `p`.
#[cube(launch_unchecked)]
fn par_ic_residual_kernel<F: Float>(
    meta_ptrs: &[i32],
    l_rc: &[i32],
    a_l_vals: &[F],
    l_vals: &[F],
    res_out: &mut [F],
    l_nnz_u32: u32,
    n_u32: u32,
) {
    let mut p = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let l_nnz = l_nnz_u32 as usize;
    let diag_off = (n_u32 as usize) + 1;
    let zero = F::new(0.0_f32);

    while p < l_nnz {
        let i = l_rc[2 * p] as usize;
        let j = l_rc[2 * p + 1] as usize;
        let row_i_start = meta_ptrs[i] as usize;
        let row_j_start = meta_ptrs[j] as usize;
        let diag_j = meta_ptrs[diag_off + j] as usize;
        let mut pi = row_i_start;
        let mut pj = row_j_start;
        let mut sum = zero;
        while pi <= p && pj <= diag_j {
            let ci = l_rc[2 * pi + 1];
            let cj = l_rc[2 * pj + 1];
            if ci == cj {
                sum += l_vals[pi] * l_vals[pj];
                pi += 1;
                pj += 1;
            } else if ci < cj {
                pi += 1;
            } else {
                pj += 1;
            }
        }
        res_out[p] = a_l_vals[p] - sum;
        p += stride;
    }
}

// ============================================================================
// GPU Kernels: ParILU(0) / ParILU(k)
// ============================================================================

/// Gather `a_u_vals` and `d_diag` (with optional `diag_shift` on diagonal entries), and initialize
/// `u_vals` with `a_u_vals` (clamping near-zero diagonals).
#[cube(launch_unchecked)]
fn par_ilu_init_u_kernel<F: Float + CubeElement>(
    src_vals: &[F],
    u_src_map: &[i32],
    u_rc: &[i32],
    a_u_vals: &mut [F],
    u_vals: &mut [F],
    d_scale: &mut [F],
    u_nnz_u32: u32,
    diag_shift: InputScalar,
) {
    let diag_shift = diag_shift.get::<F>();
    let mut q = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let u_nnz = u_nnz_u32 as usize;
    let zero = F::new(0.0_f32);
    let eps = F::new(1.0e-12_f32);

    while q < u_nnz {
        let s = u_src_map[q];
        let mut v = if s >= 0i32 {
            src_vals[s as usize]
        } else {
            zero
        };
        let i = u_rc[2 * q] as usize;
        let j = u_rc[2 * q + 1] as usize;
        if i == j {
            v += diag_shift;
            a_u_vals[q] = v;
            let abs_v = F::abs(v);
            let safe = if abs_v > eps {
                v
            } else if v < zero {
                zero - eps
            } else {
                eps
            };
            u_vals[q] = safe;
            d_scale[i] = safe;
        } else {
            a_u_vals[q] = v;
            u_vals[q] = v;
        }
        q += stride;
    }
}

/// Gather `a_l_vals` and initialize `l_vals[p] = a_l_vals[p] / d_scale[j]` for strict lower `L`.
#[cube(launch_unchecked)]
fn par_ilu_init_l_kernel<F: Float>(
    src_vals: &[F],
    l_src_map: &[i32],
    l_rc: &[i32],
    d_scale: &[F],
    a_l_vals: &mut [F],
    l_vals: &mut [F],
    l_nnz_u32: u32,
) {
    let mut p = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let l_nnz = l_nnz_u32 as usize;
    let zero = F::new(0.0_f32);
    while p < l_nnz {
        let s = l_src_map[p];
        let v = if s >= 0i32 {
            src_vals[s as usize]
        } else {
            zero
        };
        let j = l_rc[2 * p + 1] as usize;
        a_l_vals[p] = v;
        l_vals[p] = v / d_scale[j];
        p += stride;
    }
}

/// Chow–Patel `ParILU` upper-factor sweep (1 thread per nonzero `q` of CSC `U`; 7 storage buffers):
/// `u_out[q] = a_u_vals[q] - sum_{k < i} L[i, k] * U[k, j]`.
///
/// `meta_ptrs` packs `l_row_ptr[0..n+1] || u_col_ptr[0..n+1] || u_diag_ptr[0..n]`.
#[cube(launch_unchecked)]
fn par_ilu_sweep_u_kernel<F: Float>(
    meta_ptrs: &[i32],
    l_rc: &[i32],
    u_rc: &[i32],
    a_u_vals: &[F],
    l_in: &[F],
    u_in: &[F],
    u_out: &mut [F],
    inv_diag: &mut [F],
    u_nnz_u32: u32,
    n_u32: u32,
) {
    let mut q = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let u_nnz = u_nnz_u32 as usize;
    let u_ptr_off = (n_u32 as usize) + 1;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let eps = F::new(1.0e-12_f32);

    while q < u_nnz {
        let i = u_rc[2 * q] as usize;
        let j = u_rc[2 * q + 1] as usize;
        let l_start = meta_ptrs[i] as usize;
        let l_end = meta_ptrs[i + 1] as usize;
        let u_start = meta_ptrs[u_ptr_off + j] as usize;

        let mut pl = l_start;
        let mut pu = u_start;
        let mut sum = zero;
        while pl < l_end && pu < q {
            let kl = l_rc[2 * pl + 1];
            let ku = u_rc[2 * pu];
            if kl == ku {
                sum += l_in[pl] * u_in[pu];
                pl += 1;
                pu += 1;
            } else if kl < ku {
                pl += 1;
            } else {
                pu += 1;
            }
        }
        let val = a_u_vals[q] - sum;
        if i == j {
            let abs_v = F::abs(val);
            let safe = if abs_v > eps {
                val
            } else if val < zero {
                zero - eps
            } else {
                eps
            };
            u_out[q] = safe;
            inv_diag[i] = one / safe;
        } else {
            u_out[q] = val;
        }
        q += stride;
    }
}

/// Chow–Patel `ParILU` strict-lower-factor sweep (1 thread per nonzero `p` of CSR `L`;
/// 7 storage buffers, reading freshly updated `u_cur` for faster Gauss-Seidel-like convergence):
/// `l_out[p] = (a_l_vals[p] - sum_{k < j} L[i, k] * U[k, j]) / U[j, j]`.
#[cube(launch_unchecked)]
fn par_ilu_sweep_l_kernel<F: Float>(
    meta_ptrs: &[i32],
    l_rc: &[i32],
    u_rc: &[i32],
    a_l_vals: &[F],
    l_in: &[F],
    u_cur: &[F],
    l_out: &mut [F],
    l_nnz_u32: u32,
    n_u32: u32,
) {
    let mut p = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let l_nnz = l_nnz_u32 as usize;
    let n = n_u32 as usize;
    let u_ptr_off = n + 1;
    let u_diag_off = 2 * (n + 1);
    let zero = F::new(0.0_f32);

    while p < l_nnz {
        let i = l_rc[2 * p] as usize;
        let j = l_rc[2 * p + 1] as usize;
        let l_start = meta_ptrs[i] as usize;
        let u_start = meta_ptrs[u_ptr_off + j] as usize;
        let u_diag_j = meta_ptrs[u_diag_off + j] as usize;

        let mut pl = l_start;
        let mut pu = u_start;
        let mut sum = zero;
        while pl < p && pu < u_diag_j {
            let kl = l_rc[2 * pl + 1];
            let ku = u_rc[2 * pu];
            if kl == ku {
                sum += l_in[pl] * u_cur[pu];
                pl += 1;
                pu += 1;
            } else if kl < ku {
                pl += 1;
            } else {
                pu += 1;
            }
        }
        let u_jj = u_cur[u_diag_j];
        l_out[p] = (a_l_vals[p] - sum) / u_jj;
        p += stride;
    }
}

/// Evaluate nonlinear Chow–Patel `ParILU` residual on `U` (`res_u[q] = A_U[q] - (LU)[i,j]`).
#[cube(launch_unchecked)]
fn par_ilu_res_u_kernel<F: Float>(
    meta_ptrs: &[i32],
    l_rc: &[i32],
    u_rc: &[i32],
    a_u_vals: &[F],
    l_vals: &[F],
    u_vals: &[F],
    res_u: &mut [F],
    u_nnz_u32: u32,
    n_u32: u32,
) {
    let mut q = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let u_nnz = u_nnz_u32 as usize;
    let u_ptr_off = (n_u32 as usize) + 1;
    let zero = F::new(0.0_f32);

    while q < u_nnz {
        let i = u_rc[2 * q] as usize;
        let j = u_rc[2 * q + 1] as usize;
        let l_start = meta_ptrs[i] as usize;
        let l_end = meta_ptrs[i + 1] as usize;
        let u_start = meta_ptrs[u_ptr_off + j] as usize;
        let mut pl = l_start;
        let mut pu = u_start;
        let mut sum = zero;
        while pl < l_end && pu < q {
            let kl = l_rc[2 * pl + 1];
            let ku = u_rc[2 * pu];
            if kl == ku {
                sum += l_vals[pl] * u_vals[pu];
                pl += 1;
                pu += 1;
            } else if kl < ku {
                pl += 1;
            } else {
                pu += 1;
            }
        }
        res_u[q] = a_u_vals[q] - (sum + u_vals[q]);
        q += stride;
    }
}

/// Evaluate nonlinear Chow–Patel `ParILU` residual on `L` (`res_l[p] = A_L[p] - (LU)[i,j]`).
#[cube(launch_unchecked)]
fn par_ilu_res_l_kernel<F: Float>(
    meta_ptrs: &[i32],
    l_rc: &[i32],
    u_rc: &[i32],
    a_l_vals: &[F],
    l_vals: &[F],
    u_vals: &[F],
    res_l: &mut [F],
    l_nnz_u32: u32,
    n_u32: u32,
) {
    let mut p = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let l_nnz = l_nnz_u32 as usize;
    let n = n_u32 as usize;
    let u_ptr_off = n + 1;
    let u_diag_off = 2 * (n + 1);
    let zero = F::new(0.0_f32);

    while p < l_nnz {
        let i = l_rc[2 * p] as usize;
        let j = l_rc[2 * p + 1] as usize;
        let l_start = meta_ptrs[i] as usize;
        let u_start = meta_ptrs[u_ptr_off + j] as usize;
        let u_diag_j = meta_ptrs[u_diag_off + j] as usize;
        let mut pl = l_start;
        let mut pu = u_start;
        let mut sum = zero;
        while pl < p && pu < u_diag_j {
            let kl = l_rc[2 * pl + 1];
            let ku = u_rc[2 * pu];
            if kl == ku {
                sum += l_vals[pl] * u_vals[pu];
                pl += 1;
                pu += 1;
            } else if kl < ku {
                pl += 1;
            } else {
                pu += 1;
            }
        }
        res_l[p] = a_l_vals[p] - (sum + l_vals[p] * u_vals[u_diag_j]);
        p += stride;
    }
}

/// Scatter CSC `U` values into row-major CSR `U` values (`u_csr[k] = u_csc[csc_to_csr[k]]`) so
/// `LevelPackedTriangular` and iterative Jacobi `SpTRSV` can read `U` directly by row.
#[cube(launch_unchecked)]
fn gather_u32_map_kernel<F: Float>(src: &[F], map: &[u32], dst: &mut [F], len_u32: u32) {
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    while k < len {
        dst[k] = src[map[k] as usize];
        k += stride;
    }
}

// ============================================================================
// GPU Kernels: Wavefront-Free Iterative Jacobi Triangular Solve
// ============================================================================

/// Initialize `x[i] = b[i]` (when `is_unit == 1`) or `x[i] = b[i] * inv_diag[i]` (when `0`).
#[cube(launch_unchecked)]
fn jacobi_trsv_init_kernel<F: Float>(
    b: &[F],
    inv_diag: &[F],
    x: &mut [F],
    n_u32: u32,
    is_unit: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        if is_unit != 0u32 {
            x[i] = b[i];
        } else {
            x[i] = b[i] * inv_diag[i];
        }
        i += stride;
    }
}

/// One wavefront-free Jacobi triangular sweep:
/// `x_out[i] = (b[i] - sum_{k in strict_T[i]} t_vals[k] * x_in[t_col[k]]) * inv_diag_i`.
/// (6–7 storage buffers, zero atomics, 100% parallel across all `n` rows.)
#[cube(launch_unchecked)]
fn jacobi_trsv_sweep_kernel<F: Float>(
    t_row_ptr: &[i32],
    t_col_ind: &[i32],
    t_vals: &[F],
    inv_diag: &[F],
    b: &[F],
    x_in: &[F],
    x_out: &mut [F],
    n_u32: u32,
    is_unit: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let zero = F::new(0.0_f32);
    while row < n {
        let start = t_row_ptr[row] as usize;
        let end = t_row_ptr[row + 1] as usize;
        let mut sum = zero;
        let mut k = start;
        while k < end {
            let c = t_col_ind[k] as usize;
            sum += t_vals[k] * x_in[c];
            k += 1;
        }
        let rem = b[row] - sum;
        if is_unit != 0u32 {
            x_out[row] = rem;
        } else {
            x_out[row] = rem * inv_diag[row];
        }
        row += stride;
    }
}

/// Precomputed strict-off-diagonal CSR factor for wavefront-free Jacobi iterative triangular solve.
struct JacobiStrictTriFactor {
    row_ptr: Handle,
    col_ind: Handle,
    values: Handle,
    src_map: Handle,
    nnz_strict: usize,
    is_unit: bool,
}

impl JacobiStrictTriFactor {
    fn from_csr_pattern<F: Float>(
        client: &Client,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        uplo: Uplo,
        is_unit: bool,
    ) -> Self {
        let mut s_rp = Vec::with_capacity(n + 1);
        let mut s_ci = Vec::new();
        let mut s_map = Vec::new();
        s_rp.push(0i32);
        for r in 0..n {
            let start = row_ptr[r] as usize;
            let end = row_ptr[r + 1] as usize;
            for (k, &c_i32) in col_ind.iter().enumerate().take(end).skip(start) {
                let c = c_i32 as usize;
                let keep = match uplo {
                    Uplo::Lower => c < r,
                    Uplo::Upper => c > r,
                };
                if keep {
                    s_ci.push(c_i32);
                    s_map.push(k as u32);
                }
            }
            s_rp.push(s_ci.len() as i32);
        }
        let nnz_strict = s_ci.len();
        let rp_h = client.create_from_slice(i32::as_bytes(&s_rp));
        let ci_h = if nnz_strict == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&s_ci))
        };
        let map_h = if nnz_strict == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&s_map))
        };
        let val_h = client.empty(nnz_strict.max(1) * size_of::<F>());
        Self {
            row_ptr: rp_h,
            col_ind: ci_h,
            values: val_h,
            src_map: map_h,
            nnz_strict,
            is_unit,
        }
    }

    fn update_values<F: Float + CubeElement>(
        &self,
        client: &Client,
        src_vals: &Handle,
        src_nnz: usize,
    ) {
        if self.nnz_strict > 0 {
            gather_perm_vec::<F>(
                client,
                src_vals,
                src_nnz,
                &self.src_map,
                &self.values,
                self.nnz_strict,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve<F: Float + CubeElement>(
        &self,
        client: &Client,
        n: usize,
        inv_diag: &Handle,
        b: &Handle,
        x_out: &Handle,
        x_alt: &Handle,
        sweeps: usize,
    ) {
        if n == 0 {
            return;
        }
        let (cc, cd) = launch_config_1d(n);
        let is_unit_u32 = if self.is_unit { 1u32 } else { 0u32 };
        let eff_sweeps = sweeps.max(1);
        // Choose initial destination so that after `eff_sweeps` swaps the final result lands in `x_out`.
        let mut cur_in = if eff_sweeps.is_multiple_of(2) {
            x_out.clone()
        } else {
            x_alt.clone()
        };
        let mut cur_out = if eff_sweeps.is_multiple_of(2) {
            x_alt.clone()
        } else {
            x_out.clone()
        };
        unsafe {
            jacobi_trsv_init_kernel::launch_unchecked::<F>(
                client,
                cc.clone(),
                cd,
                BufferArg::from_raw_parts(b.clone(), n),
                BufferArg::from_raw_parts(inv_diag.clone(), n),
                BufferArg::from_raw_parts(cur_in.clone(), n),
                n as u32,
                is_unit_u32,
            );
        }
        if self.nnz_strict == 0 {
            if eff_sweeps % 2 == 1 {
                let src = DeviceVec::<F>::from_handle(cur_in, n);
                let mut dst = DeviceVec::<F>::from_handle(x_out.clone(), n);
                let _ = dst.copy_from(client, &src);
            }
            return;
        }
        for _ in 0..eff_sweeps {
            unsafe {
                jacobi_trsv_sweep_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    BufferArg::from_raw_parts(self.row_ptr.clone(), n + 1),
                    BufferArg::from_raw_parts(self.col_ind.clone(), self.nnz_strict),
                    BufferArg::from_raw_parts(self.values.clone(), self.nnz_strict),
                    BufferArg::from_raw_parts(inv_diag.clone(), n),
                    BufferArg::from_raw_parts(b.clone(), n),
                    BufferArg::from_raw_parts(cur_in.clone(), n),
                    BufferArg::from_raw_parts(cur_out.clone(), n),
                    n as u32,
                    is_unit_u32,
                );
            }
            core::mem::swap(&mut cur_in, &mut cur_out);
        }
    }
}

// ============================================================================
// ParIc0Preconditioner (Chow–Patel Fixed-Point GPU Incomplete Cholesky)
// ============================================================================

/// Chow–Patel fine-grained parallel GPU Incomplete Cholesky preconditioner (`A ≈ Pᵀ L Lᵀ P`).
///
/// Computes an approximate `IC(0)` lower-triangular factor `L` on GPU by solving the nonlinear
/// fixed-point equations `(L Lᵀ)[i, j] = (P A Pᵀ)[i, j]` on the lower-triangle sparsity pattern
/// `S(L)` via `config.sweeps` parallel sweeps (1 kernel launch per sweep, 1 GPU thread per
/// nonzero, zero wavefront barriers, zero floating-point atomics). Diagonal entries are clamped
/// to a positive floor during each sweep so `L Lᵀ` remains strictly symmetric positive definite
/// (SPD).
///
/// # Use Cases & Krylov Pairing
/// - Preferred over serial/level-scheduled [`Ic0Preconditioner`](crate::Ic0Preconditioner) when
///   matrices must be **refactorized frequently** (nonlinear Newton–Krylov, implicit time
///   stepping, interior-point optimization) or when the lower-triangular DAG has deep wavefronts.
/// - Pairs with [`pcg_solve`](crate::pcg_solve) and [`lobpcg_solve`](crate::lobpcg_solve) for
///   SPD linear systems and generalized symmetric eigenvalue problems (with
///   [`ParIluApplyMode::ExactSpTrsv`], the preconditioner operator `M⁻¹ = Pᵀ L⁻ᵀ L⁻¹ P` is
///   strictly SPD).
///
/// # References
/// - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
///   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
/// - H. Anzt, E. Chow, and J. Dongarra, *Iterative Sparse Triangular Solves for Preconditioning*,
///   Euro-Par 2015, LNCS 9233, pp. 650–661, 2015.
pub struct ParIc0Preconditioner<F: Float> {
    n: usize,
    src_nnz: usize,
    src_pattern_id: u64,
    sweeps: usize,
    apply_mode: ParIluApplyMode,
    diag_shift: f64,
    l_nnz: usize,
    // Lower-triangle Chow-Patel GPU structures.
    meta_ptrs: Handle, // l_row_ptr[0..n+1] || l_diag_ptr[0..n]
    l_rc: Handle,      // [i, j] pairs, len = 2 * l_nnz
    src_map: Handle,   // len = l_nnz (-1 for fill-in positions in ParIC(k))
    a_l_vals: Handle,
    d_sqrt: Handle,
    l_vals_a: Handle,
    l_vals_b: Handle,
    inv_diag: Handle,
    // Transpose map L_CSR -> L^T_CSR (for exact/Jacobi upper solve L^T x = y).
    l_to_lt_map: Handle,
    lt_vals: Handle,
    // Apply paths: level-packed SpTRSV (with fused P) + optional Jacobi iterative apply.
    l_packed: LevelPackedTriangular<F>,
    lt_packed: LevelPackedTriangular<F>,
    r_to_l_perm: Handle,
    l_to_lt_perm: Handle,
    lt_to_z_perm: Handle,
    // Optional ordering & Jacobi apply buffers.
    has_perm: bool,
    perm_dev: Handle,
    inv_perm_dev: Handle,
    jac_l: Option<JacobiStrictTriFactor>,
    jac_lt: Option<JacobiStrictTriFactor>,
    scratch_a: Handle,
    scratch_b: Handle,
    scratch_c: Handle,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ParIc0Preconditioner<F> {
    /// Analyze and factorize a symmetric positive-definite [`CsrMatrix`] using the default
    /// [`ParIluConfig`] (`5` Chow–Patel sweeps, [`ParIluApplyMode::ExactSpTrsv`],
    /// [`Ordering::Natural`], `diag_shift = 0.0`).
    ///
    /// Convenience wrapper around [`Self::from_csr_with_config`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to allocate buffers and launch GPU kernels.
    /// - `a`: Square symmetric positive-definite sparse matrix in CSR format (only the lower
    ///   triangle of `P A Pᵀ` is accessed during factorization).
    ///
    /// # Returns
    /// A ready-to-apply [`ParIc0Preconditioner`] whose symbolic structures can be reused across
    /// repeated calls to [`Self::refactorize`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::NumericalBreakdown`] if any row is missing a structural diagonal.
    /// - [`LibreSparseError::DeviceError`] if device-to-host pattern readout fails.
    ///
    /// # References
    /// - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
    ///   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        Self::from_csr_with_config(client, a, &ParIluConfig::default())
    }

    /// Analyze the sparsity pattern of a symmetric positive-definite [`CsrMatrix`] and compute
    /// its Chow–Patel parallel `IC(0)` factorization on GPU with explicit [`ParIluConfig`].
    ///
    /// Performs symbolic analysis once (resolving `config.ordering`, extracting the sorted lower
    /// triangle `L` and its transpose map `Lᵀ`, fusing `P` into level-packed `SpTRSV` or Jacobi
    /// apply structures, and pre-allocating all GPU scratch buffers) and then executes
    /// [`Self::refactorize`] to compute the numeric factor `L`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for device allocations and kernel launches.
    /// - `a`: Square symmetric positive-definite sparse matrix in CSR format.
    /// - `config`: Configuration specifying sweep count, apply mode, diagonal shift, and
    ///   symmetric ordering.
    ///
    /// # Returns
    /// A ready-to-apply [`ParIc0Preconditioner`] implementing [`Preconditioner`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidConfig`] if `config.ordering` specifies an invalid custom
    ///   permutation.
    /// - [`LibreSparseError::NumericalBreakdown`] if any ordered row is missing a structural
    ///   diagonal entry.
    /// - [`LibreSparseError::DeviceError`] if device-to-host pattern readout fails.
    ///
    /// # References
    /// - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
    ///   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
    /// - H. Anzt, E. Chow, and J. Dongarra, *Iterative Sparse Triangular Solves for Preconditioning*,
    ///   Euro-Par 2015, LNCS 9233, pp. 650–661, 2015.
    pub fn from_csr_with_config(
        client: &Client,
        a: &CsrMatrix<F>,
        config: &ParIluConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr_with_config")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ParIc0Preconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let (rp, ci) = a.pattern_to_host(client)?;
        let perm = resolve_square_ordering(n, &rp, &ci, &config.ordering)?;
        let (p_rp, p_ci, p_src_map) = build_permuted_csr_pattern(n, n, &rp, &ci, &perm, &perm)?;
        Self::from_pattern_and_csr(client, a, &perm, &p_rp, &p_ci, &p_src_map, config)
    }

    /// Build a Chow–Patel GPU `ParIC` preconditioner on an arbitrary sorted square lower/full CSR
    /// pattern `(pat_rp, pat_ci, pat_src_map)` in permuted coordinates `perm` (shared by `ParIc0`
    /// and fill-level `IckPreconditioner`). `pat_src_map[k] == -1` marks fill-in entries.
    pub(crate) fn from_pattern_and_csr(
        client: &Client,
        a: &CsrMatrix<F>,
        perm: &[usize],
        pat_rp: &[i32],
        pat_ci: &[i32],
        pat_src_map: &[i32],
        config: &ParIluConfig,
    ) -> Result<Self> {
        let n = a.nrows();
        let has_perm = perm.iter().enumerate().any(|(i, &p)| i != p);
        let inv_perm = invert_permutation(perm);

        // Extract strictly sorted lower triangle (including mandatory diagonal) from `pat_*`.
        let mut l_rp = Vec::with_capacity(n + 1);
        let mut l_ci = Vec::new();
        let mut l_rc = Vec::new();
        let mut l_src_map = Vec::new();
        let mut l_diag_ptr = vec![0i32; n];
        l_rp.push(0i32);

        for r in 0..n {
            let start = pat_rp[r] as usize;
            let end = pat_rp[r + 1] as usize;
            let mut has_diag = false;
            for k in start..end {
                let c = pat_ci[k] as usize;
                if c <= r {
                    if c == r {
                        has_diag = true;
                        l_diag_ptr[r] = l_ci.len() as i32;
                    }
                    l_ci.push(c as i32);
                    l_rc.push(r as i32);
                    l_rc.push(c as i32);
                    l_src_map.push(pat_src_map[k]);
                }
            }
            if !has_diag {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: 0,
                    reason: format!("ParIC: missing structural diagonal at ordered row {r}"),
                });
            }
            l_rp.push(l_ci.len() as i32);
        }

        let l_nnz = l_ci.len();

        // Build L^T CSR pattern + direct gather map `l_to_lt_map` from L_CSR -> L^T_CSR.
        let mut lt_counts = vec![0usize; n];
        for &c in &l_ci {
            lt_counts[c as usize] += 1;
        }
        let mut lt_rp = Vec::with_capacity(n + 1);
        lt_rp.push(0i32);
        for &cnt in &lt_counts {
            lt_rp.push(lt_rp.last().copied().unwrap() + cnt as i32);
        }
        let mut lt_cursor: Vec<usize> = lt_rp[..n].iter().map(|&v| v as usize).collect();
        let mut lt_ci = vec![0i32; l_nnz];
        let mut l_to_lt = vec![0u32; l_nnz];
        for r in 0..n {
            let rs = l_rp[r] as usize;
            let re = l_rp[r + 1] as usize;
            for (off, &c_i32) in l_ci[rs..re].iter().enumerate() {
                let c = c_i32 as usize;
                let dst = lt_cursor[c];
                lt_ci[dst] = r as i32;
                l_to_lt[dst] = (rs + off) as u32;
                lt_cursor[c] += 1;
            }
        }

        // Pack meta_ptrs = l_rp || l_diag_ptr.
        let mut meta_ptrs_host = Vec::with_capacity(2 * n + 1);
        meta_ptrs_host.extend_from_slice(&l_rp);
        meta_ptrs_host.extend_from_slice(&l_diag_ptr);

        let meta_ptrs = client.create_from_slice(i32::as_bytes(&meta_ptrs_host));
        let l_rc_h = if l_nnz == 0 {
            client.empty(2 * size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&l_rc))
        };
        let src_map_h = if l_nnz == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&l_src_map))
        };
        let l_to_lt_map = if l_nnz == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&l_to_lt))
        };

        let l_packed = LevelPackedTriangular::<F>::from_csr_pattern(
            client,
            n,
            &l_rp,
            &l_ci,
            Uplo::Lower,
            false,
        );
        let lt_packed = LevelPackedTriangular::<F>::from_csr_pattern(
            client,
            n,
            &lt_rp,
            &lt_ci,
            Uplo::Upper,
            false,
        );

        // Fuse P into r -> l_packed -> lt_packed -> z permutation maps!
        let r_to_l_vec: Vec<u32> = l_packed
            .perm_host()
            .iter()
            .map(|&ord| perm[ord as usize] as u32)
            .collect();
        let l_inv = l_packed.inv_perm_host();
        let l_to_lt_vec: Vec<u32> = lt_packed
            .perm_host()
            .iter()
            .map(|&ord| l_inv[ord as usize])
            .collect();
        let lt_inv = lt_packed.inv_perm_host();
        let lt_to_z_vec: Vec<u32> = (0..n).map(|orig| lt_inv[inv_perm[orig]]).collect();

        let r_to_l_perm = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&r_to_l_vec))
        };
        let l_to_lt_perm = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&l_to_lt_vec))
        };
        let lt_to_z_perm = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&lt_to_z_vec))
        };

        let perm_u32: Vec<u32> = perm.iter().map(|&v| v as u32).collect();
        let inv_perm_u32: Vec<u32> = inv_perm.iter().map(|&v| v as u32).collect();
        let perm_dev = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&perm_u32))
        };
        let inv_perm_dev = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&inv_perm_u32))
        };

        let (jac_l, jac_lt) = match config.apply_mode {
            ParIluApplyMode::JacobiIter { .. } => (
                Some(JacobiStrictTriFactor::from_csr_pattern::<F>(
                    client,
                    n,
                    &l_rp,
                    &l_ci,
                    Uplo::Lower,
                    false,
                )),
                Some(JacobiStrictTriFactor::from_csr_pattern::<F>(
                    client,
                    n,
                    &lt_rp,
                    &lt_ci,
                    Uplo::Upper,
                    false,
                )),
            ),
            ParIluApplyMode::ExactSpTrsv => (None, None),
        };

        let mut precond = Self {
            n,
            src_nnz: a.nnz(),
            src_pattern_id: a.pattern_id(),
            sweeps: config.sweeps.max(1),
            apply_mode: config.apply_mode,
            diag_shift: config.diag_shift,
            l_nnz,
            meta_ptrs,
            l_rc: l_rc_h,
            src_map: src_map_h,
            a_l_vals: client.empty(l_nnz.max(1) * size_of::<F>()),
            d_sqrt: client.empty(n.max(1) * size_of::<F>()),
            l_vals_a: client.empty(l_nnz.max(1) * size_of::<F>()),
            l_vals_b: client.empty(l_nnz.max(1) * size_of::<F>()),
            inv_diag: client.empty(n.max(1) * size_of::<F>()),
            l_to_lt_map,
            lt_vals: client.empty(l_nnz.max(1) * size_of::<F>()),
            l_packed,
            lt_packed,
            r_to_l_perm,
            l_to_lt_perm,
            lt_to_z_perm,
            has_perm,
            perm_dev,
            inv_perm_dev,
            jac_l,
            jac_lt,
            scratch_a: client.empty(n.max(1) * size_of::<F>()),
            scratch_b: client.empty(n.max(1) * size_of::<F>()),
            scratch_c: client.empty(n.max(1) * size_of::<F>()),
            _marker: PhantomData,
        };
        precond.refactorize(client, a)?;
        Ok(precond)
    }

    /// Recompute the numeric `ParIC` factor `L` on GPU from an updated matrix `a` sharing the
    /// same sparsity pattern (**zero GPU allocations, zero host synchronization, zero wavefront
    /// barriers**).
    ///
    /// Executes the Chow–Patel fixed-point iteration on the lower-triangle pattern `S(L)`:
    /// 1. Gathers `A_L` (adding `diag_shift` on the diagonal) and initializes
    ///    `L^(0)[i, i] = sqrt(max(A[i, i], ε))`, `L^(0)[i, j] = A[i, j] / L^(0)[j, j]` (`i > j`).
    /// 2. Runs `sweeps` double-buffered parallel sweeps (`1` thread per lower-triangle nonzero)
    ///    updating `L[i, i] = sqrt(max(A[i, i] - ∑_{k < i} L[i, k]², floor))` and
    ///    `L[i, j] = (A[i, j] - ∑_{k < j} L[i, k] L[j, k]) / L[j, j]` (`i > j`).
    /// 3. Gathers `Lᵀ` values on GPU and refreshes the level-packed `SpTRSV` or Jacobi apply
    ///    buffers in place.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to launch the GPU factorization kernels.
    /// - `a`: Updated square CSR matrix with identical dimensions, `nnz`, and sparsity
    ///   `pattern_id` as the matrix passed to [`Self::from_csr`] / [`Self::from_csr_with_config`].
    ///
    /// # Returns
    /// `Ok(())` once the GPU factorization and apply buffers have been updated in place.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions, `nnz`, or `pattern_id` do not
    ///   match the analyzed sparsity pattern.
    ///
    /// # References
    /// - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
    ///   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
    pub fn refactorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        if a.nrows() != self.n || a.ncols() != self.n || a.nnz() != self.src_nnz {
            return Err(LibreSparseError::InvalidCsr(
                "ParIc0Preconditioner::refactorize: matrix dimensions/nnz do not match analysis"
                    .into(),
            ));
        }
        if a.pattern_id() != self.src_pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "ParIc0Preconditioner::refactorize: matrix sparsity pattern does not match analysis"
                    .into(),
            ));
        }
        if self.n == 0 || self.l_nnz == 0 {
            return Ok(());
        }

        let shift_f: F = <F as num_traits::NumCast>::from(self.diag_shift).unwrap();
        let meta_len = 2 * self.n + 1;
        let l_nnz = self.l_nnz;
        let (cc_l, cd_l) = launch_config_1d(l_nnz);

        // 1. Gather A_L values + compute initial diagonal sqrt.
        unsafe {
            par_ic_gather_a_kernel::launch_unchecked::<F>(
                client,
                cc_l.clone(),
                cd_l,
                a.values_arg(),
                BufferArg::from_raw_parts(self.src_map.clone(), l_nnz),
                BufferArg::from_raw_parts(self.l_rc.clone(), 2 * l_nnz),
                BufferArg::from_raw_parts(self.a_l_vals.clone(), l_nnz),
                BufferArg::from_raw_parts(self.d_sqrt.clone(), self.n),
                l_nnz as u32,
                InputScalar::new(shift_f, F::elem_type_native()),
            );
        }
        // Initialize L^(0) into l_vals_a.
        unsafe {
            par_ic_init_l_kernel::launch_unchecked::<F>(
                client,
                cc_l.clone(),
                cd_l,
                BufferArg::from_raw_parts(self.l_rc.clone(), 2 * l_nnz),
                BufferArg::from_raw_parts(self.a_l_vals.clone(), l_nnz),
                BufferArg::from_raw_parts(self.d_sqrt.clone(), self.n),
                BufferArg::from_raw_parts(self.l_vals_a.clone(), l_nnz),
                l_nnz as u32,
            );
        }

        // 2. Run `self.sweeps` Chow–Patel fixed-point sweeps (ping-pong l_vals_a <-> l_vals_b).
        let (cc_s, cd_s) = launch_config_1d(l_nnz);
        for _ in 0..self.sweeps {
            unsafe {
                par_ic_sweep_kernel::launch_unchecked::<F>(
                    client,
                    cc_s.clone(),
                    cd_s,
                    BufferArg::from_raw_parts(self.meta_ptrs.clone(), meta_len),
                    BufferArg::from_raw_parts(self.l_rc.clone(), 2 * l_nnz),
                    BufferArg::from_raw_parts(self.a_l_vals.clone(), l_nnz),
                    BufferArg::from_raw_parts(self.l_vals_a.clone(), l_nnz),
                    BufferArg::from_raw_parts(self.l_vals_b.clone(), l_nnz),
                    BufferArg::from_raw_parts(self.inv_diag.clone(), self.n),
                    l_nnz as u32,
                    self.n as u32,
                );
            }
            core::mem::swap(&mut self.l_vals_a, &mut self.l_vals_b);
        }

        // 3. Gather L^T values and update apply structures on GPU (zero allocs).
        unsafe {
            gather_u32_map_kernel::launch_unchecked::<F>(
                client,
                cc_s,
                cd_s,
                BufferArg::from_raw_parts(self.l_vals_a.clone(), l_nnz),
                BufferArg::from_raw_parts(self.l_to_lt_map.clone(), l_nnz),
                BufferArg::from_raw_parts(self.lt_vals.clone(), l_nnz),
                l_nnz as u32,
            );
        }

        match self.apply_mode {
            ParIluApplyMode::ExactSpTrsv => {
                self.l_packed
                    .update_values(client, &self.l_vals_a, l_nnz, Some(&self.inv_diag));
                self.lt_packed
                    .update_values(client, &self.lt_vals, l_nnz, Some(&self.inv_diag));
            }
            ParIluApplyMode::JacobiIter { .. } => {
                if let Some(ref jl) = self.jac_l {
                    jl.update_values::<F>(client, &self.l_vals_a, l_nnz);
                }
                if let Some(ref jlt) = self.jac_lt {
                    jlt.update_values::<F>(client, &self.lt_vals, l_nnz);
                }
            }
        }
        Ok(())
    }

    /// Compute the relative nonlinear Chow–Patel factorization residual restricted to the lower
    /// sparsity pattern `S(L)`: `‖(A - L Lᵀ)|_{S(L)}‖_F / ‖A|_{S(L)}‖_F`.
    ///
    /// Measures how closely the fixed-point factor `L` satisfies the exact `IC(0)` equations on
    /// `S(L)`. Useful as a diagnostic when tuning [`ParIluConfig::sweeps`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to evaluate the residual kernel and Frobenius
    ///   norms on GPU.
    ///
    /// # Returns
    /// The relative Frobenius norm of the nonlinear residual in `[0, ∞)` (returns `0.0` for an
    /// empty matrix).
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if the GPU norm reduction readout fails.
    ///
    /// # References
    /// - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
    ///   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
    pub fn nonlinear_residual(&self, client: &Client) -> Result<f64> {
        crate::context::require_float_support::<F>(client, "nonlinear_residual")?;
        if self.l_nnz == 0 {
            return Ok(0.0);
        }
        let res = DeviceVec::<F>::zeros(client, self.l_nnz);
        let (cc, cd) = launch_config_1d(self.l_nnz);
        unsafe {
            par_ic_residual_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                BufferArg::from_raw_parts(self.meta_ptrs.clone(), 2 * self.n + 1),
                BufferArg::from_raw_parts(self.l_rc.clone(), 2 * self.l_nnz),
                BufferArg::from_raw_parts(self.a_l_vals.clone(), self.l_nnz),
                BufferArg::from_raw_parts(self.l_vals_a.clone(), self.l_nnz),
                res.as_array_arg(),
                self.l_nnz as u32,
                self.n as u32,
            );
        }
        let a_vec = DeviceVec::<F>::from_handle(self.a_l_vals.clone(), self.l_nnz);
        let r_nrm = num_traits::ToPrimitive::to_f64(&nrm2(client, &res)?).unwrap_or(0.0);
        let a_nrm = num_traits::ToPrimitive::to_f64(&nrm2(client, &a_vec)?).unwrap_or(1.0);
        Ok(r_nrm / a_nrm.max(1.0e-30))
    }

    /// Return the number of stored nonzeros in the lower-triangular factor `L` (including the
    /// diagonal).
    ///
    /// # Returns
    /// Total nonzero count `nnz(L)`.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        self.l_nnz
    }

    /// Return the number of DAG wavefront levels in the level-packed `L` triangular factor.
    ///
    /// Relevant when using [`ParIluApplyMode::ExactSpTrsv`] to gauge triangular-solve parallelism;
    /// smaller level counts indicate higher GPU occupancy per wavefront.
    ///
    /// # Returns
    /// Number of sequential level launches required to solve `L y = b` in `ExactSpTrsv` mode.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.l_packed.num_levels()
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for ParIc0Preconditioner<F> {
    /// Apply the incomplete Cholesky preconditioner `z = Pᵀ L⁻ᵀ L⁻¹ P r` on GPU with zero memory
    /// allocations.
    ///
    /// Executes either exact coalesced level-packed `SpTRSV` ([`ParIluApplyMode::ExactSpTrsv`])
    /// or wavefront-free iterative Jacobi sweeps ([`ParIluApplyMode::JacobiIter`]) for both `L`
    /// and `Lᵀ`, with the symmetric permutation `P` fused into the gather/scatter maps.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `r`: Input residual vector of length `n`.
    /// - `z`: Output preconditioned vector of length `n` (overwritten in place).
    ///
    /// # Returns
    /// `Ok(())` once `z` contains the preconditioned vector.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `r.len() != n` or `z.len() != n`.
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ParIc0Preconditioner::apply",
                expected: self.n,
                actual: if r.len() != self.n { r.len() } else { z.len() },
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        match self.apply_mode {
            ParIluApplyMode::ExactSpTrsv => {
                gather_perm_vec::<F>(
                    client,
                    r.handle(),
                    self.n,
                    &self.r_to_l_perm,
                    &self.scratch_a,
                    self.n,
                );
                self.l_packed
                    .solve_permuted(client, &self.scratch_a, &self.scratch_b);
                gather_perm_vec::<F>(
                    client,
                    &self.scratch_b,
                    self.n,
                    &self.l_to_lt_perm,
                    &self.scratch_a,
                    self.n,
                );
                self.lt_packed
                    .solve_permuted(client, &self.scratch_a, &self.scratch_b);
                gather_perm_vec::<F>(
                    client,
                    &self.scratch_b,
                    self.n,
                    &self.lt_to_z_perm,
                    z.handle(),
                    self.n,
                );
            }
            ParIluApplyMode::JacobiIter { sweeps } => {
                let b_h = if self.has_perm {
                    gather_perm_vec::<F>(
                        client,
                        r.handle(),
                        self.n,
                        &self.perm_dev,
                        &self.scratch_c,
                        self.n,
                    );
                    &self.scratch_c
                } else {
                    r.handle()
                };
                let jl = self.jac_l.as_ref().unwrap();
                let jlt = self.jac_lt.as_ref().unwrap();
                // L y = P r  (result in scratch_a)
                jl.solve::<F>(
                    client,
                    self.n,
                    &self.inv_diag,
                    b_h,
                    &self.scratch_a,
                    &self.scratch_b,
                    sweeps,
                );
                // L^T x_ord = y  (result in scratch_c if permuted, else z directly)
                let out_h = if self.has_perm {
                    &self.scratch_c
                } else {
                    z.handle()
                };
                jlt.solve::<F>(
                    client,
                    self.n,
                    &self.inv_diag,
                    &self.scratch_a,
                    out_h,
                    &self.scratch_b,
                    sweeps,
                );
                if self.has_perm {
                    gather_perm_vec::<F>(
                        client,
                        &self.scratch_c,
                        self.n,
                        &self.inv_perm_dev,
                        z.handle(),
                        self.n,
                    );
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// ParIlu0Preconditioner (Chow–Patel Fixed-Point GPU Incomplete LU)
// ============================================================================

/// Chow–Patel fine-grained parallel GPU Incomplete LU preconditioner (`A ≈ Pᵀ L U P`).
///
/// Computes a unit-lower-triangular factor `L` (CSR) and upper-triangular factor `U` (CSC during
/// factorization, scattered to CSR for apply) on GPU by solving the nonlinear fixed-point
/// equations `(L U)[i, j] = (P A Pᵀ)[i, j]` on the sparsity pattern `S(L + U)` in `config.sweeps`
/// parallel sweeps (2 kernel launches per sweep: `U` first, then `L` reading the freshly updated
/// `U` for faster Gauss–Seidel-like convergence; 1 GPU thread per nonzero, zero wavefront
/// barriers, zero floating-point atomics).
///
/// # Use Cases & Krylov Pairing
/// - Preferred over level-scheduled [`Ilu0Preconditioner`](crate::Ilu0Preconditioner) when
///   general nonsymmetric matrices must be **refactorized frequently** (transient CFD, Jacobian
///   updates in Newton–Krylov solvers, coupled multiphysics) or when DAG depth limits setup
///   throughput.
/// - Pairs with general nonsymmetric Krylov solvers: [`gmres_solve`](crate::gmres_solve),
///   [`fgmres_solve`](crate::fgmres_solve), [`bicgstab_solve`](crate::bicgstab_solve), and
///   [`idrs_solve`](crate::idrs_solve). For SPD systems, prefer [`ParIc0Preconditioner`].
///
/// # References
/// - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
///   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
/// - H. Anzt, E. Chow, and J. Dongarra, *Iterative Sparse Triangular Solves for Preconditioning*,
///   Euro-Par 2015, LNCS 9233, pp. 650–661, 2015.
pub struct ParIlu0Preconditioner<F: Float> {
    n: usize,
    src_nnz: usize,
    src_pattern_id: u64,
    sweeps: usize,
    apply_mode: ParIluApplyMode,
    diag_shift: f64,
    l_nnz: usize,
    u_nnz: usize,
    // Chow-Patel GPU structures.
    meta_ptrs: Handle, // l_row_ptr[0..n+1] || u_col_ptr[0..n+1] || u_diag_ptr[0..n]
    l_rc: Handle,
    u_rc: Handle,
    l_src_map: Handle,
    u_src_map: Handle,
    a_l_vals: Handle,
    a_u_vals: Handle,
    d_scale: Handle,
    l_vals_a: Handle,
    l_vals_b: Handle,
    u_vals_a: Handle,
    u_vals_b: Handle,
    inv_diag: Handle,
    // Map CSC U -> CSR U for triangular solve apply.
    u_csc_to_csr: Handle,
    u_csr_vals: Handle,
    // Level-packed SpTRSV (with fused P) + optional Jacobi iterative apply.
    l_packed: LevelPackedTriangular<F>,
    u_packed: LevelPackedTriangular<F>,
    r_to_l_perm: Handle,
    l_to_u_perm: Handle,
    u_to_z_perm: Handle,
    has_perm: bool,
    perm_dev: Handle,
    inv_perm_dev: Handle,
    jac_l: Option<JacobiStrictTriFactor>,
    jac_u: Option<JacobiStrictTriFactor>,
    scratch_a: Handle,
    scratch_b: Handle,
    scratch_c: Handle,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ParIlu0Preconditioner<F> {
    /// Analyze and factorize a square [`CsrMatrix`] using the default [`ParIluConfig`]
    /// (`5` Chow–Patel sweeps, [`ParIluApplyMode::ExactSpTrsv`], [`Ordering::Natural`],
    /// `diag_shift = 0.0`).
    ///
    /// Convenience wrapper around [`Self::from_csr_with_config`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to allocate buffers and launch GPU kernels.
    /// - `a`: Square sparse matrix in CSR format.
    ///
    /// # Returns
    /// A ready-to-apply [`ParIlu0Preconditioner`] whose symbolic structures can be reused across
    /// repeated calls to [`Self::refactorize`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::NumericalBreakdown`] if any row is missing a structural diagonal.
    /// - [`LibreSparseError::DeviceError`] if device-to-host pattern readout fails.
    ///
    /// # References
    /// - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
    ///   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        Self::from_csr_with_config(client, a, &ParIluConfig::default())
    }

    /// Analyze the sparsity pattern of a square [`CsrMatrix`] and compute its Chow–Patel
    /// parallel `ILU(0)` factorization on GPU with explicit [`ParIluConfig`].
    ///
    /// Performs symbolic analysis once (resolving `config.ordering`, splitting `P A Pᵀ` into
    /// strict-lower CSR `L` and upper CSC/CSR `U`, fusing `P` into level-packed `SpTRSV` or
    /// Jacobi apply structures, and pre-allocating all GPU scratch buffers) and then runs
    /// [`Self::refactorize`] to compute the numeric factors `L` and `U`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for device allocations and kernel launches.
    /// - `a`: Square sparse matrix in CSR format.
    /// - `config`: Configuration specifying sweep count, apply mode, diagonal shift, and
    ///   symmetric ordering.
    ///
    /// # Returns
    /// A ready-to-apply [`ParIlu0Preconditioner`] implementing [`Preconditioner`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidConfig`] if `config.ordering` specifies an invalid custom
    ///   permutation.
    /// - [`LibreSparseError::NumericalBreakdown`] if any ordered row is missing a structural
    ///   diagonal entry.
    /// - [`LibreSparseError::DeviceError`] if device-to-host pattern readout fails.
    ///
    /// # References
    /// - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
    ///   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
    /// - H. Anzt, E. Chow, and J. Dongarra, *Iterative Sparse Triangular Solves for Preconditioning*,
    ///   Euro-Par 2015, LNCS 9233, pp. 650–661, 2015.
    pub fn from_csr_with_config(
        client: &Client,
        a: &CsrMatrix<F>,
        config: &ParIluConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr_with_config")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ParIlu0Preconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let (rp, ci) = a.pattern_to_host(client)?;
        let perm = resolve_square_ordering(n, &rp, &ci, &config.ordering)?;
        let (p_rp, p_ci, p_src_map) = build_permuted_csr_pattern(n, n, &rp, &ci, &perm, &perm)?;
        Self::from_pattern_and_csr(client, a, &perm, &p_rp, &p_ci, &p_src_map, config)
    }

    /// Build a Chow–Patel GPU `ParILU` preconditioner on an arbitrary sorted square CSR pattern
    /// `(pat_rp, pat_ci, pat_src_map)` in permuted coordinates `perm` (shared by `ParIlu0` and
    /// fill-level `IlukPreconditioner`). `pat_src_map[k] == -1` marks fill-in entries.
    pub(crate) fn from_pattern_and_csr(
        client: &Client,
        a: &CsrMatrix<F>,
        perm: &[usize],
        pat_rp: &[i32],
        pat_ci: &[i32],
        pat_src_map: &[i32],
        config: &ParIluConfig,
    ) -> Result<Self> {
        let n = a.nrows();
        let has_perm = perm.iter().enumerate().any(|(i, &p)| i != p);
        let inv_perm = invert_permutation(perm);

        // Split sorted pattern into strict-lower L (CSR) and upper+diag U (both CSR and CSC).
        let mut l_rp = Vec::with_capacity(n + 1);
        let mut l_ci = Vec::new();
        let mut l_rc = Vec::new();
        let mut l_src_map = Vec::new();

        let mut u_csr_rp = Vec::with_capacity(n + 1);
        let mut u_csr_ci = Vec::new();
        let mut u_col_counts = vec![0usize; n];
        l_rp.push(0i32);
        u_csr_rp.push(0i32);

        for r in 0..n {
            let start = pat_rp[r] as usize;
            let end = pat_rp[r + 1] as usize;
            let mut has_diag = false;
            for k in start..end {
                let c = pat_ci[k] as usize;
                if c < r {
                    l_ci.push(c as i32);
                    l_rc.push(r as i32);
                    l_rc.push(c as i32);
                    l_src_map.push(pat_src_map[k]);
                } else {
                    if c == r {
                        has_diag = true;
                    }
                    u_csr_ci.push(c as i32);
                    u_col_counts[c] += 1;
                }
            }
            if !has_diag {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: 0,
                    reason: format!("ParILU: missing structural diagonal at ordered row {r}"),
                });
            }
            l_rp.push(l_ci.len() as i32);
            u_csr_rp.push(u_csr_ci.len() as i32);
        }

        let l_nnz = l_ci.len();
        let u_nnz = u_csr_ci.len();

        // Build CSC for U (sorted ascending by row within each column) + u_csc_to_csr map.
        let mut u_col_ptr = Vec::with_capacity(n + 1);
        u_col_ptr.push(0i32);
        for &cnt in &u_col_counts {
            u_col_ptr.push(u_col_ptr.last().copied().unwrap() + cnt as i32);
        }
        let mut u_cursor: Vec<usize> = u_col_ptr[..n].iter().map(|&v| v as usize).collect();
        let mut u_rc = vec![0i32; 2 * u_nnz];
        let mut u_src_map = vec![0i32; u_nnz];
        let mut u_diag_ptr = vec![0i32; n];
        let mut u_csc_to_csr = vec![0u32; u_nnz];

        let mut u_csr_idx = 0usize;
        for r in 0..n {
            let start = pat_rp[r] as usize;
            let end = pat_rp[r + 1] as usize;
            for k in start..end {
                let c = pat_ci[k] as usize;
                if c >= r {
                    let q = u_cursor[c];
                    u_rc[2 * q] = r as i32;
                    u_rc[2 * q + 1] = c as i32;
                    u_src_map[q] = pat_src_map[k];
                    if r == c {
                        u_diag_ptr[c] = q as i32;
                    }
                    u_csc_to_csr[u_csr_idx] = q as u32;
                    u_csr_idx += 1;
                    u_cursor[c] += 1;
                }
            }
        }

        let mut meta_ptrs_host = Vec::with_capacity(3 * n + 2);
        meta_ptrs_host.extend_from_slice(&l_rp);
        meta_ptrs_host.extend_from_slice(&u_col_ptr);
        meta_ptrs_host.extend_from_slice(&u_diag_ptr);

        let meta_ptrs = client.create_from_slice(i32::as_bytes(&meta_ptrs_host));
        let l_rc_h = if l_nnz == 0 {
            client.empty(2 * size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&l_rc))
        };
        let u_rc_h = if u_nnz == 0 {
            client.empty(2 * size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&u_rc))
        };
        let l_src_map_h = if l_nnz == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&l_src_map))
        };
        let u_src_map_h = if u_nnz == 0 {
            client.empty(size_of::<i32>())
        } else {
            client.create_from_slice(i32::as_bytes(&u_src_map))
        };
        let u_csc_to_csr_h = if u_nnz == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&u_csc_to_csr))
        };

        let l_packed = LevelPackedTriangular::<F>::from_csr_pattern(
            client,
            n,
            &l_rp,
            &l_ci,
            Uplo::Lower,
            true,
        );
        let u_packed = LevelPackedTriangular::<F>::from_csr_pattern(
            client,
            n,
            &u_csr_rp,
            &u_csr_ci,
            Uplo::Upper,
            false,
        );

        let r_to_l_vec: Vec<u32> = l_packed
            .perm_host()
            .iter()
            .map(|&ord| perm[ord as usize] as u32)
            .collect();
        let l_inv = l_packed.inv_perm_host();
        let l_to_u_vec: Vec<u32> = u_packed
            .perm_host()
            .iter()
            .map(|&ord| l_inv[ord as usize])
            .collect();
        let u_inv = u_packed.inv_perm_host();
        let u_to_z_vec: Vec<u32> = (0..n).map(|orig| u_inv[inv_perm[orig]]).collect();

        let r_to_l_perm = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&r_to_l_vec))
        };
        let l_to_u_perm = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&l_to_u_vec))
        };
        let u_to_z_perm = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&u_to_z_vec))
        };

        let perm_u32: Vec<u32> = perm.iter().map(|&v| v as u32).collect();
        let inv_perm_u32: Vec<u32> = inv_perm.iter().map(|&v| v as u32).collect();
        let perm_dev = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&perm_u32))
        };
        let inv_perm_dev = if n == 0 {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&inv_perm_u32))
        };

        let (jac_l, jac_u) = match config.apply_mode {
            ParIluApplyMode::JacobiIter { .. } => (
                Some(JacobiStrictTriFactor::from_csr_pattern::<F>(
                    client,
                    n,
                    &l_rp,
                    &l_ci,
                    Uplo::Lower,
                    true,
                )),
                Some(JacobiStrictTriFactor::from_csr_pattern::<F>(
                    client,
                    n,
                    &u_csr_rp,
                    &u_csr_ci,
                    Uplo::Upper,
                    false,
                )),
            ),
            ParIluApplyMode::ExactSpTrsv => (None, None),
        };

        let mut precond = Self {
            n,
            src_nnz: a.nnz(),
            src_pattern_id: a.pattern_id(),
            sweeps: config.sweeps.max(1),
            apply_mode: config.apply_mode,
            diag_shift: config.diag_shift,
            l_nnz,
            u_nnz,
            meta_ptrs,
            l_rc: l_rc_h,
            u_rc: u_rc_h,
            l_src_map: l_src_map_h,
            u_src_map: u_src_map_h,
            a_l_vals: client.empty(l_nnz.max(1) * size_of::<F>()),
            a_u_vals: client.empty(u_nnz.max(1) * size_of::<F>()),
            d_scale: client.empty(n.max(1) * size_of::<F>()),
            l_vals_a: client.empty(l_nnz.max(1) * size_of::<F>()),
            l_vals_b: client.empty(l_nnz.max(1) * size_of::<F>()),
            u_vals_a: client.empty(u_nnz.max(1) * size_of::<F>()),
            u_vals_b: client.empty(u_nnz.max(1) * size_of::<F>()),
            inv_diag: client.empty(n.max(1) * size_of::<F>()),
            u_csc_to_csr: u_csc_to_csr_h,
            u_csr_vals: client.empty(u_nnz.max(1) * size_of::<F>()),
            l_packed,
            u_packed,
            r_to_l_perm,
            l_to_u_perm,
            u_to_z_perm,
            has_perm,
            perm_dev,
            inv_perm_dev,
            jac_l,
            jac_u,
            scratch_a: client.empty(n.max(1) * size_of::<F>()),
            scratch_b: client.empty(n.max(1) * size_of::<F>()),
            scratch_c: client.empty(n.max(1) * size_of::<F>()),
            _marker: PhantomData,
        };
        precond.refactorize(client, a)?;
        Ok(precond)
    }

    /// Recompute the numeric `ParILU` factors `L` and `U` on GPU from an updated matrix `a`
    /// sharing the same sparsity pattern (**zero GPU allocations, zero host synchronization, zero
    /// wavefront barriers**).
    ///
    /// Executes the Chow–Patel fixed-point iteration on `S(L + U)`:
    /// 1. Gathers `A_U` (adding `diag_shift` on the diagonal) and initializes `U^(0) = A_U` (with
    ///    near-zero pivots clamped) and `L^(0)[i, j] = A_L[i, j] / U^(0)[j, j]` (`i > j`).
    /// 2. Runs `sweeps` parallel sweeps (`1` GPU thread per nonzero), alternating:
    ///    - `U[i, j] = A[i, j] - ∑_{k < i} L[i, k] U[k, j]` (`i ≤ j`), and
    ///    - `L[i, j] = (A[i, j] - ∑_{k < j} L[i, k] U[k, j]) / U[j, j]` (`i > j`), reading the
    ///      freshly updated `U` for accelerated Gauss–Seidel-like convergence.
    /// 3. Scatters CSC `U` into CSR `U` and updates the level-packed `SpTRSV` or Jacobi apply
    ///    structures in place.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to launch the GPU factorization kernels.
    /// - `a`: Updated square CSR matrix with identical dimensions, `nnz`, and sparsity
    ///   `pattern_id` as the matrix passed to [`Self::from_csr`] / [`Self::from_csr_with_config`].
    ///
    /// # Returns
    /// `Ok(())` once the GPU factors and apply buffers have been updated in place.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions, `nnz`, or `pattern_id` do not
    ///   match the analyzed sparsity pattern.
    ///
    /// # References
    /// - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
    ///   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
    pub fn refactorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        if a.nrows() != self.n || a.ncols() != self.n || a.nnz() != self.src_nnz {
            return Err(LibreSparseError::InvalidCsr(
                "ParIlu0Preconditioner::refactorize: matrix dimensions/nnz do not match analysis"
                    .into(),
            ));
        }
        if a.pattern_id() != self.src_pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "ParIlu0Preconditioner::refactorize: matrix sparsity pattern does not match analysis"
                    .into(),
            ));
        }
        if self.n == 0 || self.u_nnz == 0 {
            return Ok(());
        }

        let shift_f: F = <F as num_traits::NumCast>::from(self.diag_shift).unwrap();
        let meta_len = 3 * self.n + 2;
        let l_nnz = self.l_nnz;
        let u_nnz = self.u_nnz;

        // 1. Gather A_U and initialize U^(0) and diagonal scale.
        let (cc_u, cd_u) = launch_config_1d(u_nnz);
        unsafe {
            par_ilu_init_u_kernel::launch_unchecked::<F>(
                client,
                cc_u.clone(),
                cd_u,
                a.values_arg(),
                BufferArg::from_raw_parts(self.u_src_map.clone(), u_nnz),
                BufferArg::from_raw_parts(self.u_rc.clone(), 2 * u_nnz),
                BufferArg::from_raw_parts(self.a_u_vals.clone(), u_nnz),
                BufferArg::from_raw_parts(self.u_vals_a.clone(), u_nnz),
                BufferArg::from_raw_parts(self.d_scale.clone(), self.n),
                u_nnz as u32,
                InputScalar::new(shift_f, F::elem_type_native()),
            );
        }
        if l_nnz > 0 {
            let (cc_l, cd_l) = launch_config_1d(l_nnz);
            unsafe {
                par_ilu_init_l_kernel::launch_unchecked::<F>(
                    client,
                    cc_l,
                    cd_l,
                    a.values_arg(),
                    BufferArg::from_raw_parts(self.l_src_map.clone(), l_nnz),
                    BufferArg::from_raw_parts(self.l_rc.clone(), 2 * l_nnz),
                    BufferArg::from_raw_parts(self.d_scale.clone(), self.n),
                    BufferArg::from_raw_parts(self.a_l_vals.clone(), l_nnz),
                    BufferArg::from_raw_parts(self.l_vals_a.clone(), l_nnz),
                    l_nnz as u32,
                );
            }
        }

        // 2. Run `self.sweeps` Chow–Patel fixed-point sweeps (U then L using fresh U).
        let (cc_l, cd_l) = launch_config_1d(l_nnz.max(1));
        for _ in 0..self.sweeps {
            unsafe {
                par_ilu_sweep_u_kernel::launch_unchecked::<F>(
                    client,
                    cc_u.clone(),
                    cd_u,
                    BufferArg::from_raw_parts(self.meta_ptrs.clone(), meta_len),
                    BufferArg::from_raw_parts(self.l_rc.clone(), (2 * l_nnz).max(2)),
                    BufferArg::from_raw_parts(self.u_rc.clone(), 2 * u_nnz),
                    BufferArg::from_raw_parts(self.a_u_vals.clone(), u_nnz),
                    BufferArg::from_raw_parts(self.l_vals_a.clone(), l_nnz.max(1)),
                    BufferArg::from_raw_parts(self.u_vals_a.clone(), u_nnz),
                    BufferArg::from_raw_parts(self.u_vals_b.clone(), u_nnz),
                    BufferArg::from_raw_parts(self.inv_diag.clone(), self.n),
                    u_nnz as u32,
                    self.n as u32,
                );
            }
            core::mem::swap(&mut self.u_vals_a, &mut self.u_vals_b);

            if l_nnz > 0 {
                unsafe {
                    par_ilu_sweep_l_kernel::launch_unchecked::<F>(
                        client,
                        cc_l.clone(),
                        cd_l,
                        BufferArg::from_raw_parts(self.meta_ptrs.clone(), meta_len),
                        BufferArg::from_raw_parts(self.l_rc.clone(), 2 * l_nnz),
                        BufferArg::from_raw_parts(self.u_rc.clone(), 2 * u_nnz),
                        BufferArg::from_raw_parts(self.a_l_vals.clone(), l_nnz),
                        BufferArg::from_raw_parts(self.l_vals_a.clone(), l_nnz),
                        BufferArg::from_raw_parts(self.u_vals_a.clone(), u_nnz),
                        BufferArg::from_raw_parts(self.l_vals_b.clone(), l_nnz),
                        l_nnz as u32,
                        self.n as u32,
                    );
                }
                core::mem::swap(&mut self.l_vals_a, &mut self.l_vals_b);
            }
        }

        // 3. Gather CSC U -> CSR U and update apply structures on GPU (zero allocs).
        unsafe {
            gather_u32_map_kernel::launch_unchecked::<F>(
                client,
                cc_u,
                cd_u,
                BufferArg::from_raw_parts(self.u_vals_a.clone(), u_nnz),
                BufferArg::from_raw_parts(self.u_csc_to_csr.clone(), u_nnz),
                BufferArg::from_raw_parts(self.u_csr_vals.clone(), u_nnz),
                u_nnz as u32,
            );
        }

        match self.apply_mode {
            ParIluApplyMode::ExactSpTrsv => {
                self.l_packed
                    .update_values(client, &self.l_vals_a, l_nnz.max(1), None);
                self.u_packed
                    .update_values(client, &self.u_csr_vals, u_nnz, Some(&self.inv_diag));
            }
            ParIluApplyMode::JacobiIter { .. } => {
                if let Some(ref jl) = self.jac_l {
                    jl.update_values::<F>(client, &self.l_vals_a, l_nnz.max(1));
                }
                if let Some(ref ju) = self.jac_u {
                    ju.update_values::<F>(client, &self.u_csr_vals, u_nnz);
                }
            }
        }
        Ok(())
    }

    /// Compute the relative nonlinear Chow–Patel factorization residual restricted to the
    /// combined sparsity pattern `S(L + U)`: `‖(A - L U)|_{S(L + U)}‖_F / ‖A|_{S(L + U)}‖_F`.
    ///
    /// Measures how closely the fixed-point factors `L` and `U` satisfy the exact `ILU(0)`
    /// equations on `S(L + U)`. Useful as a diagnostic when tuning [`ParIluConfig::sweeps`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to evaluate the residual kernels and
    ///   Frobenius norms on GPU.
    ///
    /// # Returns
    /// The relative Frobenius norm of the nonlinear residual in `[0, ∞)` (returns `0.0` for an
    /// empty matrix).
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if the GPU norm reduction readout fails.
    ///
    /// # References
    /// - E. Chow and A. Patel, *Fine-Grained Parallel Incomplete LU Factorization*,
    ///   SIAM J. Sci. Comput., 37(2):C169–C193, 2015.
    pub fn nonlinear_residual(&self, client: &Client) -> Result<f64> {
        crate::context::require_float_support::<F>(client, "nonlinear_residual")?;
        if self.u_nnz == 0 {
            return Ok(0.0);
        }
        let meta_len = 3 * self.n + 2;
        let res_u = DeviceVec::<F>::zeros(client, self.u_nnz);
        let (cc_u, cd_u) = launch_config_1d(self.u_nnz);
        unsafe {
            par_ilu_res_u_kernel::launch_unchecked::<F>(
                client,
                cc_u,
                cd_u,
                BufferArg::from_raw_parts(self.meta_ptrs.clone(), meta_len),
                BufferArg::from_raw_parts(self.l_rc.clone(), (2 * self.l_nnz).max(2)),
                BufferArg::from_raw_parts(self.u_rc.clone(), 2 * self.u_nnz),
                BufferArg::from_raw_parts(self.a_u_vals.clone(), self.u_nnz),
                BufferArg::from_raw_parts(self.l_vals_a.clone(), self.l_nnz.max(1)),
                BufferArg::from_raw_parts(self.u_vals_a.clone(), self.u_nnz),
                res_u.as_array_arg(),
                self.u_nnz as u32,
                self.n as u32,
            );
        }
        let ru = num_traits::ToPrimitive::to_f64(&nrm2(client, &res_u)?).unwrap_or(0.0);
        let au_vec = DeviceVec::<F>::from_handle(self.a_u_vals.clone(), self.u_nnz);
        let au = num_traits::ToPrimitive::to_f64(&nrm2(client, &au_vec)?).unwrap_or(0.0);

        let (rl, al) = if self.l_nnz > 0 {
            let res_l = DeviceVec::<F>::zeros(client, self.l_nnz);
            let (cc_l, cd_l) = launch_config_1d(self.l_nnz);
            unsafe {
                par_ilu_res_l_kernel::launch_unchecked::<F>(
                    client,
                    cc_l,
                    cd_l,
                    BufferArg::from_raw_parts(self.meta_ptrs.clone(), meta_len),
                    BufferArg::from_raw_parts(self.l_rc.clone(), 2 * self.l_nnz),
                    BufferArg::from_raw_parts(self.u_rc.clone(), 2 * self.u_nnz),
                    BufferArg::from_raw_parts(self.a_l_vals.clone(), self.l_nnz),
                    BufferArg::from_raw_parts(self.l_vals_a.clone(), self.l_nnz),
                    BufferArg::from_raw_parts(self.u_vals_a.clone(), self.u_nnz),
                    res_l.as_array_arg(),
                    self.l_nnz as u32,
                    self.n as u32,
                );
            }
            let rl = num_traits::ToPrimitive::to_f64(&nrm2(client, &res_l)?).unwrap_or(0.0);
            let al_vec = DeviceVec::<F>::from_handle(self.a_l_vals.clone(), self.l_nnz);
            let al = num_traits::ToPrimitive::to_f64(&nrm2(client, &al_vec)?).unwrap_or(0.0);
            (rl, al)
        } else {
            (0.0, 0.0)
        };

        Ok(ru.hypot(rl) / au.hypot(al).max(1.0e-30))
    }

    /// Return the total number of stored nonzeros across `L` (strictly lower triangle) and `U`
    /// (diagonal plus strictly upper triangle).
    ///
    /// # Returns
    /// Combined nonzero count `nnz(L_strict) + nnz(U)`.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        self.l_nnz + self.u_nnz
    }

    /// Return the number of DAG wavefront levels in the level-packed `L` triangular factor.
    ///
    /// Relevant when using [`ParIluApplyMode::ExactSpTrsv`] to gauge triangular-solve parallelism;
    /// smaller level counts indicate higher GPU occupancy per wavefront.
    ///
    /// # Returns
    /// Number of sequential level launches required to solve `L y = b` in `ExactSpTrsv` mode.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.l_packed.num_levels()
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for ParIlu0Preconditioner<F> {
    /// Apply the incomplete LU preconditioner `z = Pᵀ U⁻¹ L⁻¹ P r` on GPU with zero memory
    /// allocations.
    ///
    /// Executes either exact coalesced level-packed `SpTRSV` ([`ParIluApplyMode::ExactSpTrsv`])
    /// or wavefront-free iterative Jacobi sweeps ([`ParIluApplyMode::JacobiIter`]) for unit-lower
    /// `L` followed by upper `U`, with the symmetric permutation `P` fused into the gather/scatter
    /// maps.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `r`: Input residual vector of length `n`.
    /// - `z`: Output preconditioned vector of length `n` (overwritten in place).
    ///
    /// # Returns
    /// `Ok(())` once `z` contains the preconditioned vector.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `r.len() != n` or `z.len() != n`.
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ParIlu0Preconditioner::apply",
                expected: self.n,
                actual: if r.len() != self.n { r.len() } else { z.len() },
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        match self.apply_mode {
            ParIluApplyMode::ExactSpTrsv => {
                gather_perm_vec::<F>(
                    client,
                    r.handle(),
                    self.n,
                    &self.r_to_l_perm,
                    &self.scratch_a,
                    self.n,
                );
                self.l_packed
                    .solve_permuted(client, &self.scratch_a, &self.scratch_b);
                gather_perm_vec::<F>(
                    client,
                    &self.scratch_b,
                    self.n,
                    &self.l_to_u_perm,
                    &self.scratch_a,
                    self.n,
                );
                self.u_packed
                    .solve_permuted(client, &self.scratch_a, &self.scratch_b);
                gather_perm_vec::<F>(
                    client,
                    &self.scratch_b,
                    self.n,
                    &self.u_to_z_perm,
                    z.handle(),
                    self.n,
                );
            }
            ParIluApplyMode::JacobiIter { sweeps } => {
                let b_h = if self.has_perm {
                    gather_perm_vec::<F>(
                        client,
                        r.handle(),
                        self.n,
                        &self.perm_dev,
                        &self.scratch_c,
                        self.n,
                    );
                    &self.scratch_c
                } else {
                    r.handle()
                };
                let jl = self.jac_l.as_ref().unwrap();
                let ju = self.jac_u.as_ref().unwrap();
                jl.solve::<F>(
                    client,
                    self.n,
                    &self.inv_diag,
                    b_h,
                    &self.scratch_a,
                    &self.scratch_b,
                    sweeps,
                );
                let out_h = if self.has_perm {
                    &self.scratch_c
                } else {
                    z.handle()
                };
                ju.solve::<F>(
                    client,
                    self.n,
                    &self.inv_diag,
                    &self.scratch_a,
                    out_h,
                    &self.scratch_b,
                    sweeps,
                );
                if self.has_perm {
                    gather_perm_vec::<F>(
                        client,
                        &self.scratch_c,
                        self.n,
                        &self.inv_perm_dev,
                        z.handle(),
                        self.n,
                    );
                }
            }
        }
        Ok(())
    }
}
