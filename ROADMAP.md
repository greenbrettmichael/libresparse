# libresparse Roadmap

`libresparse` is structured into three progressive tiers designed to replace vendor-locked CUDA math libraries (`cuBLAS`, `cuSPARSE`, `cuSOLVER`, `cuDSS`, and `CUB`) for GPU-accelerated scientific computing and nonlinear least-squares solvers.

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

## Tier 2 — Dense Direct Solvers (`cuSOLVER Dense` + `cuBLAS L2/L3`) [Implemented]

Portable column-major dense linear algebra and direct factorizations targeting Levenberg-Marquardt / Gauss-Newton normal equations, dense Schur complements, and ill-conditioned least-squares subproblems:

- **Column-major dense container & BLAS enums (`src/dense.rs`)**
  - `DenseMatrix<R, F>` with explicit leading dimension `ld >= nrows`, host/device transfers (`from_col_major`, `from_col_major_ld`, `from_row_major`, `to_col_major_vec`, `to_row_major_vec`), device constructors (`uninit`, `zeros`, `fill`, `identity`, `copy_from`, `clone_device`), and `LinearOperator<R, F>` integration with `pcg_solve`.
  - Standard BLAS layout/operation enums: `Transpose`, `Uplo`, `Diag`, `Side`.
- **Column-major BLAS Level-2 (`src/blas2.rs`)**
  - `gemv` ($y \leftarrow \alpha \operatorname{op}(A) x + \beta y$): 2D K-sliced `32×8` kernel for `NoTrans` (coalesced column reads, zero inner barriers) and workgroup-per-column tree reduction for `Trans`, with BLAS-compliant $\beta = 0$ overwrite semantics.
  - Blocked `trsv` ($x \leftarrow \operatorname{op}(A)^{-1} x$, panel size `NB = 32`) supporting all 8 `Uplo × Transpose × Diag` combinations.
- **Column-major BLAS Level-3 (`src/blas3.rs`)**
  - Multi-tier register-blocked shared-memory tiled `gemm` and `syrk` with arbitrary submatrix `(offset, ld)` support and zero temporary matrix copies: `64×64×16` (`4×4` per thread) for large shapes, `32×32×16` (`2×2` per thread) for higher SM occupancy on small/skinny shapes, and `16×16×16` Split-K reduction for small-output / large-K products.
  - Blocked `trsm` (`NB = 32`) supporting all 16 `Side × Uplo × Transpose × Diag` combinations with BLAS-compliant $\alpha = 0$ overwrite semantics.
- **Blocked Dense Cholesky (`src/cholesky.rs`)**
  - Lower-triangular right-looking blocked Cholesky factorization (`potrf`) with zero-sync device-resident non-SPD pivot detection (`potrf_device_status` + `CholeskyStatus`) for adaptive damping in Levenberg-Marquardt.
  - Triangular solve (`potrs` for multi-RHS matrices via `trsm`, and `potrs_vec` for single-vector RHS via `trsv`).
- **Blocked Householder QR (`src/qr.rs`)**
  - In-place blocked Householder QR factorization (`geqrf`, `NB = 32`) with warp-parallel panel updates (plus shared-memory reduction fallback for WGSL) and compact WY block representation ($I - Y T Y^T$) built via Split-K Gram $G = Y^T Y$ and a single-warp triangular recurrence.
  - Orthogonal factor application (`ormqr`, `ormqr_vec`) and end-to-end least-squares / square linear solvers (`qr_solve`, `qr_solve_mat`).

---

## Tier 3 — Sparse Direct SPD Cholesky (`cuDSS` + `CUB` Radix Sort) [Planned]

High-performance sparse direct solver for large structured SPD systems (bundle adjustment, SLAM, FEM, interior-point KKT systems):

- **Symbolic Analysis (CPU)**
  - Fill-reducing orderings (Approximate Minimum Degree / AMD, nested dissection / METIS bindings).
  - Elimination tree (`etree`), post-ordering, column counts, and supernode amalgamation.
- **GPU Supernodal / Multifrontal Numeric Factorization**
  - Batched small-panel dense `potrf` and `trsm` kernels for leaf and small supernodes.
  - Large frontal matrix updates (`syrk` / `gemm`) accelerated by the Tier 2 tiled BLAS-3 micro-kernels.
  - Parallel extend-add / scatter-add assembly into parent frontal matrices.
- **Sparse Triangular Solve (`SpTRSV`)**
  - Level-scheduled (DAG wavefront) forward and backward sparse triangular solves on GPU.
- **Deterministic GPU CSR Assembly**
  - Portable CubeCL GPU radix sort (replacing `CUB::DeviceRadixSort`) for fast, deterministic COO-to-CSR assembly and duplicate merging directly on device.
