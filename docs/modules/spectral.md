# Spectral, Randomized, Tensors & Stochastic Trace

`libresparse` covers dense and sparse eigensolvers, randomized matrix approximations, multilinear tensor decompositions, and matrix-free trace/diagonal estimators — all GPU-resident.

## Dense Spectral Decompositions

- **Symmetric Standard & Generalized**: `syevd` (divide-and-conquer), `sygvd` ($A x = \lambda B x$, types 1–3).
- **Non-Symmetric**: Hessenberg reduction (`gehrd`, `orghr`), real Schur decomposition (`gees`), and general eigenvalues/vectors (`geev` — **1.89×** faster than `cuSOLVER Xgeev` at `n = 256 f64`).
- **SVD**: Thin & full `gesvd` (**2.48×** faster than `cuSOLVER Dgesvd` at `1024²`), plus strided-batched `syevd_strided_batched` and `gesvd_strided_batched`.

## Sparse Iterative Eigensolvers

- **LOBPCG**: `lobpcg_solve` and `lobpcg_solve_generalized` with any [`Preconditioner`] (e.g., `AmgPreconditioner` scaling to 1M-DOF PDEs in **150 ms** in `f32`).
- **Thick-Restart Lanczos**: `lanczos_eig` and `B`-inner-product `lanczos_eig_b_inner`.
- **Krylov–Schur / Implicitly Restarted Arnoldi**: `arnoldi_eig` for non-symmetric sparse spectra (`LargestMagnitude`, `LargestReal`, `SmallestReal`, `LargestImag`).
- **Shift-and-Invert Interior Eigensolvers**: `shift_invert_sym_eig` and `shift_invert_nonsym_eig` backed by GPU `SparseLdlt` / `SparseLu`.

## Randomized Low-Rank & Matrix-Free Approximations

| Method | Entry Points | Highlights |
|---|---|---|
| **Randomized SVD (HMT)** | `rsvd_csr`, `rsvd_csr_pair`, `rsvd_dense`, `rsvd_operator` | Power iterations + subspace iteration; **3.50×** faster than native CUDA HMT on `500K × 100K` (`8M` nnz) |
| **Randomized Nyström** | `nystrom_approx`, `nystrom_approx_csr`, `nystrom_approx_dense`, `nystrom_pcg_solve` | Positive-semidefinite low-rank approximation & `NystromPreconditioner` for kernel/ridge systems |
| **Interpolative & CUR** | `interpolative_decomp`, `cur_decomp` | Column/row/two-sided ID (`IdMethod::Randomized` / `Deterministic`) and CUR decomposition using actual matrix columns/rows |

## Tensor Decompositions (`DenseTensor`)

- **Tucker / HOSVD / HOOI**: `hosvd`, `hosvd_with_config`, `tucker_hooi` (`TuckerDecomposition`).
- **Canonical Polyadic (CP-ALS)**: `cp_als` (`CpDecomposition`) with GPU `mttkrp` (Matricized Tensor Times Khatri–Rao Product).
- **Tensor-Train (TT)**: `tt_svd`, `tt_round` (`TtTensor`) for high-order tensor compression.

## Stochastic Trace & Diagonal Estimation

- **Hutch++**: `hutchpp_trace` (optimal $O(1/\varepsilon)$ variance reduction using Gaussian, Rademacher, or Sphere probes).
- **Matrix-Function Trace (SLQ + Hutch++)**: `hutchpp_trace_fun`, `hutchpp_trace_fun_with` ($\log\det A$, $\operatorname{tr}(A^{-1})$, $\operatorname{tr}(A^\alpha)$, custom $f(\lambda)$), and `hutchpp_trace_expmv` ($\operatorname{tr}(e^{tA})$).
- **XTrace & XDiag**: `xtrace`, `xtrace_diag`, `xtrace_diag_nonsym` (exchangeable leave-one-out variance-reduced trace and full diagonal estimation with standard error estimates).

```rust
use libresparse::prelude::*;

fn trace_logdet<R: Backend>(
    ctx: &GpuContext<R>,
    a: &CsrMatrix<R, f64>,
) -> libresparse::Result<TraceResult> {
    let cfg = MatrixFunTraceConfig::new(MatrixFunction::Log, 48).with_lanczos_steps(25);
    hutchpp_trace_fun(ctx, a, &cfg)
}
```
