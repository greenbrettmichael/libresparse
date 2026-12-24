# Sparse Formats, SpBLAS & Solvers

`libresparse` provides drop-in parity with `cuSPARSE 12.x` and `cuDSS 0.7.x` across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.

## Sparse Matrix Formats

| Format | Types | Best For |
|---|---|---|
| **CSR (32-bit & 64-bit)** | `CsrMatrix`, `CsrMatrix64`, `ComplexCsrMatrix`, `ComplexCsrMatrix64` | General sparse ops, PDEs, >2B-nnz matrices |
| **CSC & COO** | `CscMatrix`, `ComplexCscMatrix`, `CooMatrix` | Column-oriented ops, GPU assembly (`coo_to_csr`, `coo_to_csr_i64`) |
| **Fixed Block-Sparse (BSR)** | `BsrMatrix`, `ComplexBsrMatrix` | Coupled multi-DOF FEM/CFD (`b = 2..16`) |
| **Variable Block-Sparse (VBSR)** | `VbsrMatrix`, `BlockSchurEliminator` | Bundle adjustment & Ceres-style camera/landmark Schur complements |
| **Sliced ELL (`SELL-C-σ`)** | `SellCsMatrix`, `SellCsConfig` | Skewed & FEM SpMV/SpMM (**5.23×** vs `cuSPARSE CSR SpMM`) |
| **Blocked-ELL** | `BlockedEllMatrix` | Structured block-sparse SpMM (**8.50×** vs `cuSPARSE BLOCKED_ELL`) |
| **Sparse Vectors** | `SparseVec` | `gather_vec`, `scatter_vec`, `spvv`, `spvec_axpby`, `spvec_rot` |

## Sparse BLAS & Matrix Algebra

- **SpMV / SpMM / SDDMM**: `csr_spmv`, `csr_spmv_op`, `csr_spmm`, `csr_sddmm`, `bsr_spmv`, `bsr_spmm`, `vbsr_spmv`, `sellcs_spmv`, `sellcs_spmm`, `blocked_ell_spmv`, `blocked_ell_spmm`, plus Tensor Core `csr_spmm_f16`/`bf16`/`mixed` and `csr_sddmm_f16`/`bf16`/`mixed`.
- **Triangular Solves**: Level-scheduled `CsrTriangularAnalysis`, `csr_sptrsv`, `csr_spsm`, `bsr_sptrsv`, `bsr_spsm` (and 64-bit `i64` variants).
- **Sparse Algebra**: `csr_transpose` (`CsrTransposePlan`), `csr_geam` (`CsrGeamPlan`, up to **15.5×** vs `cuSPARSE`), `csr_spgemm` (`CsrSpgemmPlan`, up to **2.82×** vs `cuSPARSE`), `csr_gram` ($A^T A$), `csr_prune`, `csr_sort_indices`, and full `i64` `csr_spgemm_i64` (unsupported in `cuSPARSE 12.8`).

## Sparse Direct Solvers (`cuDSS` Parity)

| Solver | Symmetry | Highlights |
|---|---|---|
| `SparseCholesky` / `SparseCholesky64` | SPD | Supernodal multifrontal GPU Cholesky; beats `cuDSS 0.7.0` by **1.51×** on 3D $40^3$ `f32` (and **1.21×** on Vulkan SPIR-V) |
| `SparseLdlt` / `SparseLdlt64` | Symmetric Indefinite | Exact inertia (`Inertia`), Bunch–Kaufman pivoting, zero-reanalysis `factorize_shifted_diag` |
| `SparseLu` / `SparseLu64` | Non-Symmetric | Partial pivoting, MC64 + Ruiz equilibration, normal & transpose solves |
| `SparseQr` / `SparseQr64` | Rectangular / Overdetermined | Multifrontal Householder QR with COLAMD ordering |
| **Production Extensions** | All | `BatchedSparseCholesky/Ldlt/Lu`, `SparseSchurSolver`, `HybridSparseCholesky` (out-of-core), `MemoryEstimate`, `LogDetResult`, Takahashi `diag_inv`, built-in IR (`IrConfig`) |
| **Banded Direct** | Tridiagonal / Pentadiagonal | `gtsv2`, `gtsv2_nopivot`, `gtsv2_strided_batch`, `gpsv_strided_batch` (real & complex) |

## Iterative Krylov Solvers

All Krylov solvers accept any [`LinearOperator`] (or [`RectangularOperator`]) and [`Preconditioner`]:

- **SPD**: `PcgSolver` (`pcg_solve`), flexible `FcgSolver` (`fcg_solve`)
- **Symmetric Indefinite**: `MinresSolver` (`minres_solve`)
- **Non-Symmetric**: `GmresSolver` (`gmres_solve`), `FgmresSolver` (`fgmres_solve`), `BiCgStabSolver` (`bicgstab_solve`), `IdrsSolver` (`idrs_solve`)
- **Least Squares**: `CgnrSolver` (`cgnr_solve`), `LsqrSolver` (`lsqr_solve`), `LsmrSolver` (`lsmr_solve`)

```rust
use libresparse::prelude::*;

fn sparse_lu_example<R: Backend>(
    ctx: &GpuContext<R>,
    a: &CsrMatrix<R, f64>,
    b: &DeviceVec<R, f64>,
) -> libresparse::Result<DeviceVec<R, f64>> {
    let mut lu = SparseLu::analyze_csr(ctx, a, Ordering::Colamd)?;
    lu.factorize(ctx, a, &SparseLuConfig::default())?;
    let mut x = ctx.zeros::<f64>(a.nrows());
    lu.solve(ctx, b, &mut x)?;
    Ok(x)
}
```

See [Sparse, Formats, Direct & AMG Benchmarks](/benchmarks/sparse) for cross-backend charts.
