# Preconditioners, AMG & Ordering

`libresparse` offers a complete GPU-native preconditioning hierarchy — from lightweight Jacobi and asynchronous Chow–Patel factorizations up to 1M-DOF Smoothed-Aggregation Algebraic Multigrid and two-level spectral domain decomposition.

## Algebraic Multigrid (`AmgPreconditioner`)

- **Coarsening**: Smoothed Aggregation (`SA-AMG`) and Parallel Maximal Independent Set (`PMIS-AMG`).
- **Smoothers**: Polynomial Chebyshev, L1-Jacobi (`L1JacobiSmoother`), Weighted Jacobi, and GPU Multicolor Gauss–Seidel (`MulticolorGsSmoother` via GPU Jones–Plassmann–Luby graph coloring `gpu_graph_coloring`).
- **Cycles & Refactor**: V-cycle, W-cycle, K-cycle, plus fast numeric-only `update_values` refactorization.
- **Performance**: On 2D $1024^2$ (`1.05M` DOFs, `f64`), SA-AMG + PCG solves in **30.3 ms** (**43.3 ms** on Vulkan SPIR-V) — **398× faster** than native `cuSPARSE IC(0)-PCG` and **2.31× faster** than `cuDSS 0.7.0` (and **96.8× faster** than `cuDSS` on 3D $80^3$; `f32` reaches **10.1 ms** CUDA / **11.6 ms** SPIR-V / **15.2 ms** WGSL).

## Domain Decomposition (`AdditiveSchwarzPreconditioner`)

- One-level and two-level **Additive Schwarz** and **Restricted Additive Schwarz (RAS)** (`SchwarzVariant`, `SchwarzConfig`).
- Supports Nicolaides constant and GenEO/spectral coarse spaces (`CoarseSpaceKind`) for high-contrast ($\kappa = 10^6$) heterogeneous PDEs.
- Local subdomain solvers (`LocalSolverKind`): `SparseCholesky`, `SparseLu`, `Ic0`, `Ilu0`.

## Asynchronous & Fill-In Incomplete Factorizations

| Preconditioner | Type | Highlights |
|---|---|---|
| `ParIc0Preconditioner` / `ParIlu0Preconditioner` | Async GPU Chow–Patel | Fine-grained parallel sweeps + Jacobi/triangular apply; **28.5× faster** PCG than `cuSPARSE IC(0)` on 2D $512^2$ |
| `Ic0Preconditioner` / `Ilu0Preconditioner` | Level-Scheduled | Exact zero-fill incomplete Cholesky / LU (`1.24×` faster fac than `cusparseDcsric02`) |
| `IckPreconditioner` / `IlukPreconditioner` | Level-of-Fill `k` | Symbolic `IC(k)` / `ILU(k)` with numeric-only refactorization |
| `IlutPreconditioner` | Dual-Threshold | Drop tolerance + max fill per row for indefinite/advection-dominated systems |
| `BsrIc0Preconditioner` / `BsrIlu0Preconditioner` | Block-Sparse | Block incomplete factorizations for `BsrMatrix` |
| `SpaiPreconditioner` / `AinvPreconditioner` | Sparse Approximate Inverse | Pure SpMV application (`0.02–0.17 ms`), **10.3×–28.6×** faster Krylov than `cuSPARSE` |
| `BlockJacobiPreconditioner` / `JacobiPreconditioner` | Diagonal / Block | Zero-overhead baseline preconditioners |
| `NystromPreconditioner` | Randomized Low-Rank | Nyström spectral preconditioner for kernel / ridge / SPD systems |

## Ordering, Graph Partitioning & Equilibration

- **Fill-Reducing Orderings**: `Ordering::Amd`, `Ordering::Colamd`, `Ordering::NestedDissection` (multilevel bisection), plus `k_way_partition` / `k_way_partition_csr`.
- **Bandwidth & Parallelism**: Reverse Cuthill–McKee (`rcm_order`, `rcm_order_csr`, `csr_bandwidth_and_profile`) and graph coloring (`multicolor_order`, `gpu_graph_coloring`).
- **Equilibration & Matching**: GPU Ruiz ($\ell_\infty$ / $\ell_2$) and Sinkhorn–Knopp scaling (`equilibrate_csr`, **10.9 ms** for 1.05M rows) and weighted bipartite maximum matching (`mc64_matching`, `mc64_matching_csr`) for numerically hard indefinite/unsymmetric direct solves.
