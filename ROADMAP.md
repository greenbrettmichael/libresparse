# libresparse Roadmap

`libresparse` is structured into three progressive tiers designed to replace vendor-locked CUDA math libraries (`cuBLAS`, `cuSPARSE`, `cuSOLVER`, `cuDSS`, and `CUB`) for GPU-accelerated scientific computing and nonlinear least-squares solvers (such as `qaso`).

---

## Tier 1 — Iterative / Sparse-Vector Core (`cuBLAS L1` + `cuSPARSE SpMV`) [Implemented]

Foundation for device-resident sparse iterative linear algebra with zero per-iteration host-device synchronization:

- **Device containers (`src/types.rs`)**
  - `DeviceVec<R, F>`: typed GPU vector wrapper with `from_slice`, `zeros`, `fill`, `uninit`, `to_vec`, `copy_from`, and `clone_device`.
  - `DeviceScalar<R, F>`: 1-element device buffer keeping reduction outputs and Krylov step sizes GPU-resident.
  - `CsrMatrix<R, F>`: validated 0-based `i32` CSR sparse matrix with on-device diagonal extraction.
- **BLAS Level-1 & fused Krylov kernels (`src/blas1.rs`)**
  - `scal` / `scal_device` ($x \leftarrow \alpha x$) and `axpy` / `axpy_device` ($y \leftarrow \alpha x + y$).
  - Multi-stage parallel GPU tree reductions (`dot`, `dot_into`, `dot_into_with_scratch`, `inf_norm`, `inf_norm_into`, `iamax`) with deterministic tie-breaking and grid-stride loops safe across arbitrary vector sizes and WebGPU workgroup limits.
  - Fused PCG kernels (`compute_alpha`, `compute_beta`, `pcg_update_x_r`, `pcg_update_p`).
- **Deterministic CSR SpMV (`src/spmv.rs`)**
  - `csr_spmv` ($y \leftarrow \alpha A x + \beta y$) with fixed-order per-row accumulation for bit-reproducibility and BLAS-compliant $\beta = 0$ overwrite semantics.
- **Preconditioned Conjugate Gradient (`src/pcg.rs`)**
  - `LinearOperator` and `Preconditioner` traits.
  - `IdentityPreconditioner` and GPU-constructed `JacobiPreconditioner` (plus future block-Jacobi extensions for structured Hessians).
  - `pcg_solve` with configurable `PcgConfig` (`max_iters`, `rtol`, `atol`, `check_interval`) and `PcgReport`.

---

## Tier 2 — Dense Direct Solvers (`cuSOLVER Dense` + `cuBLAS L2/L3`) [Planned]

Portable dense linear algebra and factorizations targeting Levenberg-Marquardt / Gauss-Newton normal equations and small-to-medium dense blocks:

- **Column-major BLAS-2 / BLAS-3**
  - Column-major `gemv` ($y \leftarrow \alpha A x + \beta y$ and transposed $A^T x$).
  - `trsm` / `trsv` triangular solves and symmetric rank-$k$ updates (`syrk`) backed by `cubecl-matmul`.
- **Blocked Dense Cholesky (`potrf` + `potrs`)**
  - Lower-triangular blocked Cholesky factorization (`potrf`) with device-resident non-SPD status reporting (critical for adaptive damping in Levenberg-Marquardt).
  - Triangular solve (`potrs`) via two-stage `trsm` backed by `cubecl-matmul`.
- **Blocked Householder QR (`geqrf` + `ormqr` + `trsv`)**
  - Panel Householder reflector generation with compact WY block representation ($I - Y T Y^T$).
  - Trailing-matrix updates via `cubecl-matmul`, orthogonal application (`ormqr`), and back-substitution (`trsv`) for rank-deficient / ill-conditioned least-squares subproblems.

---

## Tier 3 — Sparse Direct SPD Cholesky (`cuDSS` + `CUB` Radix Sort) [Planned]

High-performance sparse direct solver for large structured SPD systems (bundle adjustment, SLAM, FEM, interior-point KKT systems):

- **Symbolic Analysis (CPU)**
  - Fill-reducing orderings (Approximate Minimum Degree / AMD, nested dissection / METIS bindings).
  - Elimination tree (`etree`), post-ordering, column counts, and supernode amalgamation.
- **GPU Supernodal / Multifrontal Numeric Factorization**
  - Batched small-panel dense `potrf` and `trsm` kernels for leaf and small supernodes.
  - Large frontal matrix updates (`syrk` / `gemm`) accelerated by `cubecl-matmul`.
  - Parallel extend-add / scatter-add assembly into parent frontal matrices.
- **Sparse Triangular Solve (`SpTRSV`)**
  - Level-scheduled (DAG wavefront) forward and backward sparse triangular solves on GPU.
- **Deterministic GPU CSR Assembly**
  - Portable CubeCL GPU radix sort (replacing `CUB::DeviceRadixSort`) for fast, deterministic COO-to-CSR assembly and duplicate merging directly on device.
