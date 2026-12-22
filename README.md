# libresparse

Portable GPU dense and sparse matrix linear solver library built on [CubeCL](https://github.com/tracel-ai/cubecl).

`libresparse` provides a vendor-neutral Rust alternative to CUDA math libraries (`cuBLAS`, `cuSPARSE`, `cuSOLVER`, `cuDSS`) for scientific computing and nonlinear least-squares solvers, targeting CUDA, Vulkan/WGPU, and Metal backends from a single set of CubeCL kernels.

## Current Status: Tiers 1–14 Complete

### Tier 1 — Iterative / Sparse-Vector Core (`cuBLAS L1` + `cuSPARSE SpMV`)
- **Ergonomic context & device containers**: `GpuContext<R>` (`Backend`, `Scalar`, `prelude::*`, `sync`, `flush`, `memory_cleanup`, `csr_from_host_usize`), `DeviceVec<R, T>` (`write_slice`), `DeviceScalar<R, F>` (`write_value`), and validated 0-based `CsrMatrix<R, F>` (`from_host_usize`, GPU `sort_indices`).
- **BLAS Level-1**: `scal`, `scal_device`, `axpy`, `axpy_device`, multi-stage parallel GPU tree reductions (`dot`, `dot_into`, `inf_norm`, `inf_norm_into`, `iamax`), and low-level fused PCG update kernels (`low_level::{compute_alpha, compute_beta, pcg_update_x_r, pcg_update_p}`).
- **Deterministic CSR SpMV**: `csr_spmv` (`y <- alpha * A * x + beta * y`) with fixed-order per-row accumulation for bit-reproducible outputs and BLAS-compliant `beta == 0` overwrite semantics.
- **Preconditioned Conjugate Gradient**: `pcg_solve` and zero-allocation workspace-reusable `PcgSolver` with object-safe `LinearOperator` / `Preconditioner` traits, unified `IterativeConfig` / `#[must_use] SolveReport`, `IdentityPreconditioner`, and GPU-constructed `JacobiPreconditioner`. Inner iterations execute entirely on device with zero allocations and zero host-device synchronizations between periodic `check_interval` residual checks.

### Tier 2 — Dense Direct Solvers (`cuSOLVER Dense` + `cuBLAS L2/L3`)
- **Column-major dense container & zero-copy views**: `DenseMatrix<R, F>` (`from_vec`, `into_vec`, `write_col_major`, `write_row_major`) with explicit leading dimension `ld`, zero-copy `DenseView` / `DenseViewMut` (`submatrix`, `col`, `cols`, `rows`, `copy_from`), `LinearOperator` integration, and BLAS enums (`Transpose`, `Uplo`, `Diag`, `Side`).
- **BLAS Level-2**: `gemv` (2D K-sliced `NoTrans`, zero-SMEM warp-reduced `Trans`, and high-occupancy small-matrix tiles) and warp-accelerated blocked `trsv` (fused `256`-wide `f64` / `1024`-wide `f32` panels with parallel warp-inverted diagonals and `plane_shuffle`, supporting all 8 `Uplo × Transpose × Diag` combinations).
- **BLAS Level-3**: Multi-tier tiled `gemm` / `gemm_view`, `syrk` / `syrk_view`, and `trsm` / `trsm_view` (strict IEEE `f32` `vec4` double-buffered XOR-swizzled tiles reaching ~21 TFLOP/s, `64×64`/`32×32` `f64` tiles, compact triangular dispatch, and Split-K) with arbitrary submatrix views, plus fused macro-panel warp-accelerated `trsm` (`128`-wide `f64` / `256`-wide `f32` SMEM panels, all 16 `Side × Uplo × Transpose × Diag` combinations).
- **Blocked Dense Cholesky**: Lower-triangular `potrf`, zero-sync `potrf_device_status` + `CholeskyStatus` (reporting the 1-based non-SPD pivot index without stalling the GPU pipeline), `potrs`, `potrs_vec`, and stateful `DenseCholesky` implementing `DirectSolver`.
- **Blocked Householder QR**: In-place `geqrf` (compact WY block representation with fused `Y`/Gram extraction, zero-alloc SMEM `op(T) W`, and fused single-launch `apply_larfb`), orthogonal application (`ormqr`, `ormqr_vec`), and least-squares / square direct solvers (`qr_solve`, `qr_solve_mat`).

### Tier 3 — Sparse Direct SPD Cholesky (`cuDSS` / `cuSOLVER Sparse` + `CUB` Radix Sort)
- **Portable GPU Radix Sort & Deterministic COO-to-CSR**: Pure-`u32` 4-bit LSD radix sort (`radix_sort_u32_pairs`, `radix_sort_u32_pairs_device`) with recursive Blelloch scan (2 KB SMEM, zero atomics, ~2.0 B keys/s on CUDA and ~1.8 B keys/s on Vulkan/WGSL) powering deterministic duplicate-merging GPU COO-to-CSR assembly (`coo_to_csr`, `coo_to_csr_device`) and GPU `CsrMatrix::sort_indices`.
- **Level-Scheduled GPU CSR SpTRSV**: `CsrTriangularAnalysis` (`analyze` / `analyze_csr`) + `csr_sptrsv` for `Lower`/`Upper`, `NonUnit`/`Unit` triangular solves with zero atomics and pattern-mismatch validation.
- **CPU Symbolic Analysis & AMD Ordering**: Quotient-graph Approximate Minimum Degree (`Ordering::Amd`), `Ordering::Natural`, and `Ordering::Custom`, Liu elimination tree, post-ordering, Gilbert–Ng–Peyton exact column counts, relaxed supernode amalgamation (`SupernodeConfig`), static contribution-block liveness workspace packing, conflict-free child-rank extend-add batches, and deterministic forward-solve gather tables (`SymbolicCholesky`).
- **GPU Supernodal / Multifrontal Sparse Cholesky**: `SparseCholesky<R, F>` (`analyze_csr`, `analyze`, `factorize`, `factorize_device_status`, `solve`, `solve_mat`, implementing `DirectSolver`) with **zero GPU workspace allocations**, **zero float atomics**, and **zero host sync** during numeric refactorization and solve — combining batched shared-memory small-supernode kernels with Tier 2 BLAS-3 large-front updates.

### Tier 4 — Ceres & Iterative Completeness (`cuSPARSE` / `cuBLAS Batched` / Krylov / Mixed-Precision)
- **GPU CSR Transpose, Transpose SpMV & SpMM**: Deterministic `csr_transpose`, reusable `CsrTransposePlan` (`update_values` in a single coalesced launch), `csr_spmv_op`, and 4-column register-tiled `csr_spmm` (**3.1×–5.8× faster than `cusparseSpMM` in `f64`**, **>1.1 TFLOP/s in `f32`**).
- **Strided-Batched Dense BLAS & LAPACK**: `BatchedDenseMatrix<R, F>`, `gemm_strided_batched`, `syrk_strided_batched`, `potrf_strided_batched` / `potrf_strided_batched_device_status`, `trsm_strided_batched`, `potrs_strided_batched`, and `potrs_vec_strided_batched` (zero-barrier tiny kernels + bank-conflict-free cooperative SMEM kernels up to `32×32`, beating `cuBLAS`/`cuSOLVER` by **1.2×–6.0×**).
- **GPU Sparse & Block Preconditioners**: Precomputed zero-branch wavefront `Ic0Preconditioner` and `Ilu0Preconditioner` with reciprocal-diagonal division-free SpTRSV and async `refactorize_unchecked` (beating `cusparseCsric02`/`cusparseCsrilu02` + `cusparseSpSV` across both `f64` and `f32`), plus `BlockJacobiPreconditioner`.
- **General, Rectangular & Indefinite Krylov Solvers**: Damped normal-equations `cgnr_solve` / `CgnrSolver` (`RectangularOperator` + `CsrTransposePair`), right-preconditioned `bicgstab_solve` / `BiCgStabSolver` and restarted `gmres_solve` / `GmresSolver`, and symmetric indefinite `minres_solve` / `MinresSolver` — all sharing `IterativeConfig` and `SolveReport` with zero-allocation workspace reuse.
- **Mixed-Precision Iterative Refinement & LM Helpers**: `mixed_precision_dense_cholesky_solve` (**2.3×–3.5× speedup** over pure `f64` to `~1e-13` residual), `mixed_precision_sparse_cholesky_solve` (**1.3×–1.7× speedup**), plus `axpby`, `nrm2`, `cast_vec`, `cast_dense`, `csr_cast_values`, `dense_add_diagonal`, `csr_add_diagonal`, `csr_scale_cols`, and `csr_row_norms_sq`.

### Tier 5 — Full Library Completeness (`cuSPARSE BSR/SpGEMM/64I` + `cuSOLVER LU/Eig/SVD` + `cuDSS Indefinite LDL^T`)
- **Upper Cholesky & Triangular CSR Ingestion**: `potrf_uplo`, `potrf_uplo_device_status`, `potrs_uplo`, `potrs_vec_uplo` supporting both `Uplo::Lower` and `Uplo::Upper` (**1.3×–4.4× faster than `cuSOLVER` in `f64`**), plus `CsrMatrix::from_symmetric_triangle`.
- **64-bit Index CSR & Block-Sparse Row (`BSR`)**: `CsrMatrix64<R, F>` + `csr_spmv_i64` (2-limb portable `u32` indexing compatible with WebGPU/WGSL), and `BsrMatrix<R, F>` (`from_host`, `from_csr`, `to_csr`) with specialized `bsr_spmv`, `bsr_spmv_op`, and `bsr_transpose` (**up to 1.07 TB/s in `f64`**).
- **Sparse Matrix Algebra (`GeAM`, `SpGEMM`, `Gram`)**: GPU `csr_geam` / `CsrGeamPlan`, two-phase hash-based GPU `csr_spgemm` / `CsrSpgemmPlan` (**2.0×–3.2× faster than `cusparseSpGEMM`**), and normal-equations `csr_gram` ($J^T J$).
- **Multilevel Nested Dissection Ordering**: Pure-Rust multilevel heavy-edge coarsening, greedy/BFS bisection with FM vertex-separator refinement, and AMD leaf ordering (`Ordering::NestedDissection`) cutting 3D `24³` Cholesky fill by **12.7%** and `f64` factorization time by **1.45×–1.63×**.
- **Sparse Symmetric Indefinite $L D L^T$ (`SparseLdlt`)**: GPU multifrontal supernodal solver (`analyze_csr`, `analyze`, `factorize`, `factorize_device_status`, `solve`, `solve_mat`, `solve_mat_in_place`, implementing `DirectSolver`) with zero-sync blocked Bunch–Kaufman $1{\times}1$/$2{\times}2$ pivoting (`BK_PANEL_NB = 32`), BLAS-3 trailing updates, SMEM-resident small-supernode solves, exact inertia tracking (`Inertia`, `LdltInertiaStatus`), and multi-RHS solves.
- **Dense LU with Partial Pivoting**: Two-level blocked `getrf` / `getrf_device_status` (`NB = 128`, `IB = 16`) with warp-level pivot argmax, deferred left swaps, `getrs` / `getrs_vec` (**2.9×–3.8× faster than `cuSOLVER` in `f64`**), `lu_solve`, `lu_solve_mat`, and stateful `DenseLu` implementing `DirectSolver`.
- **Dense Symmetric Eigensolver & Thin SVD**: Blocked GPU Householder tridiagonalization (`sytrd`) + persistent-pool bottom-up level-parallel Cuppen Divide-and-Conquer (`stedc`) with GPU-resident root assembly and compact-WY back-transformation (`syevd`), plus blocked GPU bidiagonalization (`gebrd`) + Chan's R-SVD (`gesvd`, **1.17×–1.72× faster than `cuSOLVER` in `f64`**).
- **Ecosystem I/O & Interoperability**: Always-available pure-Rust Matrix Market (`.mtx`) loader (`{CsrMatrix,DenseMatrix}::from_matrix_market_{str,reader,file}`), plus optional zero-friction adapters for `nalgebra`, `sprs`, and `faer`.

### Tier 6 — Generalized Eigen, Batched LU/QR, Sparse Direct Unsymmetric LU & Multifrontal QR
- **Generalized Symmetric-Definite Eigensolver (`sygvd`)**: Supports all three standard formulations (`GenEigType::{AxLambdaBx, ABxLambdaX, BAxLambdaX}`) and `Uplo::{Lower, Upper}` via `potrf_uplo` + congruence `trsm` + `syevd` + eigenvector back-transformation (**1.00× parity with `cuSOLVER` at `f64 n=512`**).
- **Strided-Batched Dense LU & QR**: `getrf_strided_batched` / `getrf_strided_batched_device_status` (`BatchedLuPivots`, `BatchedLuStatus`), `getrs_strided_batched`, `getrs_vec_strided_batched`, `geqrf_strided_batched`, `ormqr_strided_batched`, and `qr_solve_strided_batched` — combining register-resident tiny-block kernels with cooperative SMEM kernels up to `64×64` (**up to 4.3× faster `getrf` and 2.5× faster `getrs` than `cuBLAS`**, and **1.01×–1.18× faster `geqrf` than `cuBLAS`**).
- **Sparse Direct Unsymmetric LU (`SparseLu`)**: Multifrontal supernodal LU (`SymbolicLu`, `SparseLuConfig`, `Ordering::Colamd`, Hopcroft–Karp diagonal matching, `analyze_csr`, `factorize`, `factorize_device_status`, `solve`, `solve_op`, `solve_mat`, `solve_mat_op`, implementing `DirectSolver`) with supernode partial pivoting, optional diagonal perturbation, zero float atomics, and zero-allocation refactorization/solve.
- **Sparse Direct Multifrontal Householder QR (`SparseQr`)**: Column-elimination-tree multifrontal QR (`SymbolicQr`, `analyze_csr`, `factorize`, `solve_least_squares`, `solve_least_squares_mat`, `solve`, `solve_mat`, implementing `DirectSolver`) for overdetermined least-squares and rank-deficient sparse systems on CUDA, Vulkan/SPIR-V, and WebGPU/WGSL.

### Tier 7 — Optimization, Bundle Adjustment (Ceres) & Flexible/Refined Solvers
- **Variable-Block Sparse (`VBSR`) & GPU Schur Complement Elimination**: `VbsrMatrix<R, F>` (`vbsr_spmv`, `vbsr_spmv_op`, `update_values`) for heterogeneous parameter blocks (`6×6`/`9×9` cameras × `3×3` landmarks) with warp-parallel row reduction (**1.73×–3.60× faster than NVIDIA `cuSPARSE` CSR across all 8 scaled BA workloads**, reaching **1.01 TB/s** in `f32` and **900 GB/s** in `f64`), plus `BlockSchurEliminator<R, F>` (`factorize_c`, `eliminate_rhs`, `eliminate_dense` for `DENSE_SCHUR`, `build_csr_plan` / `eliminate_csr` for `SPARSE_SCHUR`, `apply_schur` / `as_linear_operator` for `ITERATIVE_SCHUR`, and `back_substitute`) using Split-K `3×3` register-tiled symmetric SMEM GPU assembly and batched-SMEM supernodal `SparseCholesky` (`BA-320x16K` `SPARSE_SCHUR` at **0.98× of `cuDSS 0.7.0`** in `f32` [`1.00 ms`] and **0.90×** in `f64` [`3.02 ms`]; `elim_csr` in **0.23 ms `f32` / 0.96 ms `f64`**; `BA-800x40K` `ITERATIVE_SCHUR` in **0.77 ms `f32` / 3.87 ms `f64`**).
- **Least-Squares & Flexible Krylov Solvers**: Golub–Kahan `LsqrSolver` / `lsqr_solve` and `LsmrSolver` / `lsmr_solve` for preconditioned damped rectangular least squares without squaring $\kappa(A)$ (**1.07× faster than `cuSPARSE+cuBLAS` in `f64` and `0.82×` in `f32`** on `200K×80K`), variable-preconditioner `FgmresSolver` / `fgmres_solve` with level-packed SMEM-ring `ILU(0)` (**2.43× faster in `f64` and 1.30× faster in `f32` than `cuSPARSE+cuBLAS`** on `400²` `FGMRES(30)+ILU0`) and truncated `FcgSolver` / `fcg_solve`, plus low-memory right-preconditioned `IdrsSolver` / `idrs_solve` (`IDR(s)`).
- **Mixed-Precision Iterative Refinement (Indefinite, Unsymmetric & GMRES-IR)**: `mixed_precision_dense_lu_solve` (**6.64× CUDA / 6.36× WGPU-SPIRV** speedup over `f64` at `n = 8192`), `mixed_precision_sparse_ldlt_{refine,solve}` (**2.08×** over `f64` and **1.63× faster than `cuDSS f64`** on 3D `24³`), `mixed_precision_sparse_lu_{refine,solve}`, and generic Carson–Higham `mixed_precision_gmres_ir_refine` wrapping any `DirectSolver<R, f32>` inside `f64` `FGMRES`.
- **Rank-Revealing Dense Least Squares**: 3-kernel zero-sync fused blocked BLAS-3 column-pivoted Householder QR (`geqp3`, `qr_pivoted_solve`, `qr_pivoted_solve_mat`) with 100%-aligned vectorized `GEMV` and Drmac–Bujanovic safe norm downdates (**423 GFLOP/s `f32` / 203 GFLOP/s `f64`** at `4096×2048`, **0.68×** of unpivoted `cuSOLVER dgeqrf`), plus divide-and-conquer SVD minimum-2-norm least squares (`gelsd`, `gelsd_mat`, **1.75×–1.80× faster than `cuSOLVER gesvd+gemv`** in `f64`).

### Tier 8 — Algebraic Multigrid (AMG) & Block-Sparse (`BSR`) Preconditioners
- **GPU-Native Smoothers & Graph Coloring**: Portable GPU Jones–Plassmann–Luby `gpu_graph_coloring` (`GraphColoring`), unconditionally convergent `L1JacobiSmoother`, SpMV-only polynomial `ChebyshevSmoother` + `estimate_spectral_radius`, and parallel `MulticolorGsSmoother` (forward/backward/symmetric Gauss–Seidel & SOR).
- **Smoothed-Aggregation & Classical PMIS AMG (`AmgPreconditioner`)**: GPU strength-of-connection, parallel MIS-2 aggregation (`Coarsening::SmoothedAggregation`) and PMIS C/F splitting (`Coarsening::ClassicalPmis`), smoothed prolongators, Galerkin coarse operators $A_c = P^T A P$, V/W/K-cycles, exact `DenseCholesky`/`SparseCholesky`/`DenseLu` coarse solves, and pattern-reusing `refactorize`. Delivers mesh-independent $O(N)$ PCG convergence (`12–14` iters `f64`, `6` iters `f32` up to `768²` / `590K` DOFs) — beating `cuSPARSE IC(0)-PCG` solve by **264×–304×** on 2D `512²`/`768²` `f64` and beating `cuDSS 0.7.0` factor+solve by **20.4×** on 3D `64³` `f64` (**75.7×** end-to-end).
- **BSR Algebra & Preconditioners**: Block-tiled `bsr_spmm` (**1.05×–1.44× faster than `cuSPARSE bsrmm` in `f64`** and **1.70×–2.47× faster in `f32`**, reaching **2.46 TFLOP/s** CUDA / **1.78 TFLOP/s** SPIR-V / **1.37 TFLOP/s** WGSL), level-scheduled `BsrTriangularAnalysis` + `bsr_sptrsv` (with register-resident `b = 3, 4` fast paths), GPU `BsrIc0Preconditioner` & `BsrIlu0Preconditioner`, and hash-based `BsrSpgemmPlan` + `bsr_spgemm` + `bsr_gram`.

### Tier 9 — Sparse Iterative Eigensolvers & Truncated / Randomized SVD
- **Preconditioned Block Eigensolver (`LOBPCG`)**: Standard ($Ax = \lambda x$) and generalized ($Ax = \lambda Bx$) symmetric sparse eigensolvers (`lobpcg_solve`, `lobpcg_solve_generalized`) with BLAS-3 `apply_mat` operators/preconditioners, contiguous `[X, W, P]` subspace projections, adaptive SVQB, and soft locking — achieving mesh-independent AMG-preconditioned convergence (`17–18` iters `f64`, `7` iters `f32` up to `262K` DOFs) and beating `cuSPARSE LOBPCG+IC(0)` by **42.7× (`f64`) / 48.3× (`f32`)** on `2D 256²` (**27.3× even on WebGPU/WGSL**).
- **Krylov Spectral Solvers (ARPACK / SLEPc Parity)**: Double-buffered GPU **Thick-Restart Lanczos** (`lanczos_eig`, `lanczos_eig_b_inner`) and **Krylov–Schur / Implicitly Restarted Arnoldi** (`arnoldi_eig`, LAPACK `dgeev` conjugate-pair packing) with single-sync GPU-accumulated CGS2 full reorthogonalization — beating native `cuSPARSE+cuBLAS` across all 5 `f32` Lanczos benchmarks (**1.19×–1.95×**) and on `2D 256²` / `3D 48³` in `f64` (**1.15×–1.32×**).
- **Shift-and-Invert Spectral Transformation**: Interior eigenpair solvers (`ShiftInvertSymOperator` / `shift_invert_sym_eig` via `SparseLdlt` with exact Sylvester `Inertia`, and `ShiftInvertNonSymOperator` / `shift_invert_nonsym_eig` via `SparseLu`) beating `cuDSS 0.7.0` factorization by **1.78×–2.34×** and end-to-end interior solve by **1.17×–1.60×** across `2D 128²`, `2D 256²`, and `3D 24³`.
- **Randomized & Truncated SVD (HMT)**: GPU `rsvd_csr`, `rsvd_csr_pair`, `rsvd_dense`, and matrix-free `rsvd_operator` using pure-`u32` GPU Gaussian sketching, tall-skinny `vec4` BLAS-3 power iteration, zero-sync fused GPU Shifted Cholesky-QR3 (with Householder fallback), and `f64` Golub–Kahan small-core SVD — beating native `cuSPARSE+cuSOLVER` sparse `rSVD` (`100K×40K`) by **2.93×–3.36× (`f64`) / 2.11×–2.20× (`f32`)**, beating native `cuBLAS+cuSOLVER` dense `rSVD` (`4096×2048`) by **1.94×–1.99× (`f32` CUDA, 1.36×–1.48× even on WGSL) / 1.14× (`f64`, `k=32`)**, and beating full `cuSOLVER gesvd` by **108×–304×**.

### Tier 10 — Sparse Robustness, Equilibration & Asynchronous GPU Preconditioners
- **Bandwidth & Parallel Coloring Orderings**: George–Liu Reverse Cuthill–McKee (`Ordering::Rcm`, `rcm_order`, `rcm_order_csr`, `csr_bandwidth_and_profile`, reducing scrambled `2D 256²` bandwidth by **254×** and `3D 48³` by **63×**), GPU `multicolor_order`, and GPU `csr_permute` / `csr_permute_symmetric`.
- **MC64 Weighted Bipartite Matching & GPU Equilibration**: Duff–Koster `mc64_matching` / `mc64_matching_csr` and GPU iterative Ruiz ($\ell_\infty$/$\ell_2$) & Sinkhorn ($\ell_1$) `equilibrate_csr` (`2.86 ms` `f64` / `1.38 ms` `f32` on `2D 512²` / `262K` rows), wired into `SparseLu` and `SparseLdlt` (preserving exact Sylvester `Inertia`) — beating `cuDSS 0.7.0` end-to-end by **1.56×–1.68×** on zero-diagonal ill-scaled `2D 128²` and **1.93×–2.31×** with **5.2×–11.6× tighter residuals** on ill-scaled indefinite `KKT-96²`.
- **Chow–Patel Asynchronous GPU `ParIC(0)` & `ParILU(0)`**: Zero-wavefront GPU fixed-point `ParIc0Preconditioner` and `ParIlu0Preconditioner` with zero-alloc `refactorize`, optional multicolor ordering, and pure-SpMV `JacobiIter` apply — **8.1×–13.1× faster refactorization** than `cuSPARSE csric02`/`csrilu02` and **39.1× (`f64`) / 18.7× (`f32`) faster `PCG` solve** on `2D 256²`.
- **Fill-Level & Dual-Threshold Incomplete Factorizations**: Exact Saad symbolic `IC(k)` (`IckPreconditioner`) and `ILU(k)` (`IlukPreconditioner`) with exact wavefront OR async Chow–Patel GPU refactorization (`0.192 ms` `f64` / `0.136 ms` `f32` for `ILU(1)`), plus dual-threshold `IlutPreconditioner` (`ILUT(p, τ)`) cutting `2D 256²` convection-diffusion GMRES iterations by **7.1×** (`163 → 23`).
- **Sparse Approximate Inverse Preconditioners (`SPAI` & `SAINV`/`AINV`)**: GPU-native Left-SPAI (`SpaiPreconditioner` via $H = A A^T$ + warp-parallel SMEM batched Cholesky, `12–13 µs` single-SpMV apply, zero-alloc `refactorize`, plus `PowerOfA` and Grote–Huckle `Adaptive`) and Benzi–Cullum–Tůma breakdown-free SPD `SAINV` / nonsymmetric `AINV` (`AinvPreconditioner`, 2-SpMV/SpMM apply) — beating `cuSPARSE IC(0)-PCG` by **44.1× (`f64`) / 29.6× (`f32`)** and `cuSPARSE ILU(0)-GMRES` by **11.7× (`f64`) / 11.0× (`f32`)** on `2D 256²`.

### Tier 11 — Dense LAPACK, Rank Updates & Variable-Batched Completeness
- **Non-Symmetric Dense Eigensolver (`geev`), Real Schur (`gees`) & Hessenberg (`gehrd` / `orghr`)**: Blocked GPU Householder Hessenberg reduction (`gehrd`, `orghr`), real Schur decomposition (`gees`, `SchurOrder` Sylvester block reordering), and full general non-symmetric eigensolver (`geev`, Parlett–Reinsch radix-2 balancing, multi-shift Francis QR with Aggressive Early Deflation, and parallel `dtrevc3` right/left eigenvectors) — beating `cuSOLVER cusolverDnXgeev` on eigenvalue-only `n = 256` by **1.89× (`f64`) / 1.21× (`f32`)**.
- **Blocked Dense Symmetric Indefinite Bunch–Kaufman (`sytrf` / `sytrs` / `DenseLdlt`)**: Blocked $1{\times}1$/$2{\times}2$ pivoted $L D L^T$ / $U D U^T$ (`sytrf`, `sytrs`, `sytrs_vec`, `sytrf_solve`, `sytrf_solve_mat`, `DenseLdlt` implementing `DirectSolver`) with exact Sylvester `Inertia` reporting — beating `cuSOLVER cusolverDn{D,S}sytrf` across `n = 512..2048` by **1.39×–2.29× (`f64`)** and **2.03×–4.48× (`f32`)** (**1.70×–3.71× faster even on WebGPU/WGSL**).
- **Low-Rank Cholesky & QR Updates/Downdates**: Fused register-resident GPU rank-1 / rank-$k$ Cholesky updates and hyperbolic downdates (`cholupdate`, `cholupdate_rank_k`, `Uplo::{Lower, Upper}`, **2.90× faster than full `potrf`** at `n = 2048` `f64`), plus GPU Givens QR updates (`qrupdate_rank1`, `qr_insert_col`, `qr_delete_col`, `qr_append_row`, `qr_delete_row`, **8.67× faster rank-1 update** and **33.2× faster column insert** than full `geqrf` at `n = 2048` `f64`).
- **Variable-Size Batched BLAS/LAPACK & Strided-Batched Spectral Solvers**: Heterogeneous `VariableBatchedMatrix` with cached zero-upload tile/tier schedules (`gemm`/`trsm`/`potrf`/`potrs`/`getrf`/`getrs`/`geqrf`/`ormqr`/`qr_solve_vbatched`, beating CUDA 12.8 on **all 10/10 tested `1,000 × 4..64` benchmarks**: **2.15× `gemm` / 1.52× `trsm` / 1.44× `potrf` / 2.81× `getrf` / 4.19× `geqrf` `f64`** and **1.76× `gemm` / 1.20× `trsm` / 1.91× `potrf` / 1.20× `getrf` / 2.97× `geqrf` `f32`**), plus 2D-CTA Brent–Luk SMEM Jacobi `syevd_strided_batched` and `gesvd_strided_batched` beating `cuSOLVER gesvdjBatched` on **7/8 tested `(3×3..32×32)` configs by 1.12×–233×** and `cuSOLVER syevjBatched` by **1.40×–19.4×** on `3×3` and `8×8`.

### Tier 12 — Complex Arithmetic (`Complex<f32>` / `Complex<f64>`)
- **Split-SoA Complex Containers, BLAS L1–L3 & Sparse Algebra**: `Complex<F>`, `ComplexOp`, `ComplexSymmetry`, `ComplexDeviceVec`, `ComplexDenseMatrix`, `ComplexCsrMatrix`, `ComplexLinearOperator`, `ComplexPreconditioner`, `ComplexDirectSolver`, BLAS L1–L3 (`zdotc`, `zdotu`, `znrm2`, `zscal`, `zdscal`, `zaxpy`, `zaxpby`, `zconj`, `ziamax`, fused `zgemv`, `ztrsv`, 3M Gauss `zgemm`, `zherk`, `zsyrk`, recursive SMEM `ztrsm`), and sparse algebra (`zcsr_spmv`, `zcsr_spmv_op`, `zcsr_spmm`, SMEM ring-buffer `zcsr_sptrsv`) — beating native CUDA 12.8 across **all 7 `f64` benchmarks**: `zgemm 2048²` (**1.42×**, `915.0 GF/s`; **1.43×** on SPIR-V; `23.05 TF/s` CUDA / `23.60 TF/s` SPIR-V / `19.01 TF/s` WGSL in `f32`), `zherk` (**1.23× / 1.13×**), `ztrsm 1024²` (**1.07×**, `551.3 GF/s`), `zcsr_spmv` (**1.38×**, `414.3 GB/s`), and `zcsr_spmm` (**2.65×** CUDA / **2.00×** SPIR-V).
- **Complex Dense Direct & Spectral Solvers**: Two-level macro-blocked zero-sync `zpotrf`/`zpotrs`/`ComplexDenseCholesky` and `zgetrf`/`zgetrs`/`zlu_solve`/`ComplexDenseLu`, 8-warp compact-WY `zgeqrf`/`zunmqr`/`zqr_solve`/`ComplexDenseQr`, Hermitian eigensolver `zheevd`, generalized Hermitian-definite `zhegvd`, and complex thin/full SVD `zgesvd` (**1.36× faster in `f64` and 1.02× faster in `f32` than `cuSOLVER Zgesvd`** at `n = 512`; **1.34× faster even on Vulkan SPIR-V**).
- **Complex Sparse Direct & Complex Krylov Solvers**: 100% GPU-resident level-batched SMEM `ComplexSparseCholesky` ($L L^H$), `ComplexSparseLdlt` in both `Hermitian` ($L D L^H$ with GPU Bunch–Kaufman pivoting and exact `Inertia`) and `Symmetric` ($L D L^T$ for Helmholtz/EM) modes, `ComplexSparseLu` (`NoTrans`/`Trans`/`ConjTrans`), and `ComplexSparseQr` (square & overdetermined), plus GPU preconditioners (`ComplexIdentity`, `ComplexJacobi`, SMEM ring-buffer `ComplexIc0`/`ComplexIlu0`) and complex Krylov solvers (zero-sync GPU-resident `zpcg_solve` & `zcocg_solve`, BLAS-2 CGS2 `zgmres_solve`, `zbicgstab_solve`, `zminres_solve`, and `zcsym_solve`).

### Tier 13 — Matrix Functions, 64-bit Scale & Zero-Copy Systems Interop
- **Matrix Functions & Sparse Krylov Exponential Actions**: Higham (2005/2009) scaling-and-squaring Padé `expm` & `zexpm` (**1.03× faster than native `cuBLAS + cuSOLVER`** at `n = 512 f64`), scaled product-form Denman–Beavers principal square root `sqrtm` & `zsqrtm`, QR/Cholesky-accelerated QDWH polar decomposition `polar` (**2.15×–2.71× faster in `f64`** and **3.83×–3.97× faster in `f32` than `cuSOLVER gesvd`** — beating `cuSOLVER` by **1.83×–2.42× even on Vulkan SPIR-V and WebGPU/WGSL**), plus adaptive-substep Krylov exponential actions `expmv`, `expmv_symmetric`, and complex `zexpmv` ($e^{tA} v$, Schrödinger propagators $e^{-itH}\psi$).
- **Full 64-Bit Index (`i64`) Sparse Pipeline & Direct Solvers**: Portable split-`u32` `(lo, hi)` GPU kernels compatible with CUDA, Vulkan SPIR-V, and WebGPU/WGSL: `CsrMatrix64` (`from_csr32`, `to_csr32`, `from_coo_i64`, `update_values`, `LinearOperator`/`RectangularOperator`), `csr_spmv_op_i64`, `csr_spmm_i64` (**1.88×–3.38× faster than `cuSPARSE CUSPARSE_INDEX_64I` in `f64`**, **1.51× in `f32`**), `csr_transpose_i64`, `csr_geam_i64`, `csr_spgemm_i64` (supported end-to-end whereas `cuSPARSE 12.8` rejects 64-bit SpGEMM), level-scheduled `CsrTriangularAnalysis64` + `csr_sptrsv_i64` (**1.09×–1.17× faster than `cuSPARSE SpSV 64I`**), and value-sharing 64-bit direct solvers (`SparseCholesky64` at **1.00× parity** with 32-bit `SparseCholesky`, `SparseLdlt64`, `SparseLu64`, `SparseQr64`).
- **Zero-Copy External GPU Buffer Interop & Full C99 ABI Parity**: Export raw `CUdeviceptr` (`CudaBufferView`) and `wgpu::Buffer` / Vulkan `VkBuffer` (`WgpuBufferView`, `GpuContext::wgpu_with_setup` / `from_wgpu_setup`) handles in **0.016–0.023 ms**, with zero-host-roundtrip D2D import/export sustaining **395–509 GB/s on CUDA**, **390 GB/s on SPIR-V**, and **420 GB/s on WGSL** (**187×–391× faster** than PCIe host round-trips), plus **100% C99 ABI parity** across all 13 tiers in [`capi/include/libresparse.h`](capi/include/libresparse.h).

### Tier 14 — Control Theory, Matrix Equations & Extended Matrix Functions
- **Dense Linear Matrix Equations**: Bartels–Stewart real-Schur continuous & discrete Sylvester (`sylvester`, `dsylvester`), continuous & discrete Lyapunov (`lyap`, `dlyap` via Barraud), and **Hammarling (1982) Cholesky-factor Lyapunov (`lyap_chol`)** computing upper-triangular $R$ directly ($X = R^T R$) without squaring condition numbers.
- **Algebraic Riccati Equations (`care` & `dare`)**: Continuous-time ARE (`care` with Laub's Hamiltonian real Schur, **100% GPU Roberts/Byers Matrix Sign Function** — **6.30× faster** than Schur at `n = 128 f64`, **0.92×** of native `cuBLAS + cuSOLVER` at `n = 256 f64` with `1.16e-15` residual — and optional Kleinman–Newton polishing), plus discrete-time ARE (`dare` via **100% GPU Structure-Preserving Doubling Algorithm SDA** hitting **1.00× exact parity** with `cuBLAS + cuSOLVER` at `n = 128 f64` and `2.0e-16` residual).
- **Extended Matrix Functions & Fréchet Derivatives**: Inverse scaling-and-squaring Gauss–Legendre Padé principal matrix logarithm (`logm`, `zlogm`), arbitrary real matrix powers (`powm`, `zpowm`), and 100% GPU **Al-Mohy & Higham (2009) coupled Padé Fréchet derivative `expm_frechet`** (**1.40× faster at `n = 128` and 1.09× faster at `n = 512` than native `cuBLAS + cuSOLVER` in `f64`**).
- **Large-Scale Sparse Low-Rank Lyapunov & Sylvester Solvers**: GPU Extended Krylov Subspace Method (`lyap_low_rank_eksm`, `sylvester_low_rank_eksm`) and Low-Rank ADI (`lyap_low_rank_adi` with automatic Wachspress shifts, symbolic analysis reuse, exact $O(p^2 n)$ residuals, and QR+SVD compression) — solving `10,000`-state 2D Laplacians in **64–71 ms (`f64`, `4.4e-7`–`7.9e-7`)** and **31.9 ms (`f32`, 1.13× faster end-to-end than the bare `cuDSS 0.7.0 + cuSPARSE + cuBLAS` GPU kernel core)**, with full C99 ABI parity (`ls_sylvester`..`ls_sylvester_low_rank_eksm`).

See [ROADMAP.md](ROADMAP.md) for full architectural details across all fourteen implemented tiers.

## Feature Flags

| Feature | Description |
| --- | --- |
| `cuda` | Enables the CubeCL CUDA backend (`GpuContext::cuda`, `CudaRuntime`). |
| `wgpu` | Enables the CubeCL WGPU backend (`GpuContext::wgpu`, `WgpuRuntime`) using WGSL/Vulkan/Metal. |
| `wgpu-spirv` | Enables Vulkan SPIR-V code generation via WGPU (`cubecl/wgpu-spirv`). |
| `nalgebra-interop` | Enables `DenseMatrix::{from_nalgebra, to_nalgebra}` and `DeviceVec::{from_nalgebra, to_nalgebra}` (`nalgebra 0.35`). |
| `sprs-interop` | Enables `CsrMatrix::{from_sprs, to_sprs}` (`sprs 0.11`, CSR & CSC). |
| `faer-interop` | Enables `{DenseMatrix, DeviceVec, CsrMatrix}::{from_faer, to_faer}` (`faer 0.24`). |
| `all-interop` | Enables all three ecosystem interop adapters (`nalgebra-interop`, `sprs-interop`, `faer-interop`). |

No backend or interop feature is enabled by default so downstream crates choose their target runtime and dependencies explicitly.

## Precision Notes (`f32` vs `f64`)

- **`f64` (double precision)** is fully supported on **CUDA** (`--features cuda`) and **Vulkan** devices exposing `shaderFloat64` (`--features wgpu-spirv`).
- **`f32` (single precision)** is supported on all backends, including **WebGPU/WGSL** and **Metal** (`--features wgpu`), where native 64-bit floating point is unavailable.

## Quickstart

Add `libresparse` to your `Cargo.toml` with your desired backend feature (no direct `cubecl` dependency required):

```toml
[dependencies]
libresparse = { git = "https://github.com/greenbrettmichael/libresparse", features = ["cuda"] }
```

### Sparse SPD solve with Jacobi-PCG (Tier 1)

```rust
use libresparse::prelude::*;
use libresparse::{IterativeConfig, JacobiPreconditioner, pcg_solve};

fn main() -> libresparse::Result<()> {
    let ctx = GpuContext::cuda(0); // or GpuContext::wgpu()

    let a = ctx.csr_from_host(
        3, 3,
        &[0, 2, 5, 7],
        &[0, 1, 0, 1, 2, 1, 2],
        &[2.0f64, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0],
    )?;
    let b = ctx.vec_from_slice(&[1.0f64, 0.0, 1.0]);
    let mut x = ctx.zeros::<f64>(3);

    let precond = JacobiPreconditioner::from_csr(&ctx, &a)?;
    let cfg = IterativeConfig { max_iters: 100, rtol: 1e-10, ..Default::default() };

    pcg_solve(&ctx, &a, &precond, &b, &mut x, &cfg)?.into_result()?;
    println!("x = {:?}", x.to_vec(&ctx)?); // [1.0, 1.0, 1.0]
    Ok(())
}
```

### Dense SPD Cholesky & Least-Squares QR (Tier 2)

```rust
use libresparse::prelude::*;
use libresparse::{potrf, potrs_vec, qr_solve};

fn main() -> libresparse::Result<()> {
    let ctx = GpuContext::cuda(0);

    // Dense SPD Cholesky solve: A * x = b
    let mut a = ctx.dense_from_row_major(2, 2, &[4.0f64, 2.0, 2.0, 3.0])?;
    let mut b = ctx.vec_from_slice(&[10.0f64, 8.0]);
    potrf(&ctx, &mut a)?;          // A <- L (lower Cholesky factor)
    potrs_vec(&ctx, &a, &mut b)?;  // b <- A^{-1} b = [1.75, 1.5]

    // Overdetermined linear least squares: min_x ||J x - r||_2
    let mut j = ctx.dense_from_row_major(3, 2, &[1.0f64, 0.0, 0.0, 1.0, 1.0, 1.0])?;
    let r = ctx.vec_from_slice(&[1.0f64, 2.0, 2.0]);
    let x = qr_solve(&ctx, &mut j, &r)?;
    println!("chol = {:?}, qr = {:?}", b.to_vec(&ctx)?, x.to_vec(&ctx)?);
    Ok(())
}
```

### Sparse Direct SPD Cholesky & GPU COO-to-CSR (Tier 3)

```rust
use libresparse::prelude::*;
use libresparse::{Ordering, SparseCholesky};

fn main() -> libresparse::Result<()> {
    let ctx = GpuContext::cuda(0);

    // Assemble a symmetric 3x3 tridiagonal SPD matrix on GPU from unsorted COO triplets.
    let a = ctx.csr_from_coo(
        3, 3,
        &[0, 0, 1, 1, 1, 2, 2],
        &[0, 1, 0, 1, 2, 1, 2],
        &[2.0f64, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0],
    )?;

    // Symbolic analysis once per sparsity pattern, numeric factorization repeatable with zero allocs.
    let mut solver = SparseCholesky::analyze_csr(&ctx, &a, Ordering::Amd)?;
    solver.factorize(&ctx, &a)?;

    let b = ctx.vec_from_slice(&[1.0f64, 0.0, 1.0]);
    let mut x = ctx.zeros::<f64>(3);
    solver.solve(&ctx, &b, &mut x)?;
    println!("x = {:?}", x.to_vec(&ctx)?); // [1.0, 1.0, 1.0]
    Ok(())
}
```

## Benchmark Highlights (`f64` / `f32`, RTX 4090 Laptop)

Head-to-head median latencies against native NVIDIA **cuBLAS + cuSPARSE + cuSOLVER (CUDA 12.8)** on identical workloads (see [benches/RESULTS.md](benches/RESULTS.md) for complete `f64`/`f32` tables across CPU, CUDA, WGPU-SPIRV, and WGPU):

### Tier 1 (`cuBLAS L1` + `cuSPARSE`)

| Workload | Native cuBLAS / cuSPARSE | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `axpy` (10M `f64`) | 466.4 µs (514.6 GB/s) | 467.7 µs (513.1 GB/s) | 486.4 µs (493.5 GB/s) | **1.00×** |
| `dot` (10M `f64`) | 290.1 µs (551.5 GB/s) | 292.6 µs (546.8 GB/s) | 330.2 µs (484.5 GB/s) | **0.99×** |
| `SpMV` 500×500 (`ALG1`) | 23.17 µs | **11.78 µs** | **14.51 µs** | **1.97×** |
| `PCG` 250×250 (400 it) | 12.71 ms | **9.85 ms** | 21.79 ms | **1.29×** |
| `PCG` 500×500 (800 it) | 44.09 ms | **36.19 ms** | 60.50 ms | **1.22×** |

### Tier 2 (`cuBLAS L2/L3` + `cuSOLVER Dense`)

| Workload | Native cuBLAS / cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `gemv NoTrans` (`f64`, 1024×1024) | 11.9 µs (704 GB/s) | **9.7 µs (865 GB/s)** | 31.6 µs (266 GB/s) | **1.23×** |
| `gemv Trans` (`f64`, 2048×2048) | 37.4 µs (897 GB/s) | **30.4 µs (1107 GB/s)** | 41.2 µs (816 GB/s) | **1.23×** |
| `gemm` (`f64`, 2048×2048×2048) | 26.93 ms (638 GFLOP/s) | **24.42 ms (703 GFLOP/s)** | **24.66 ms (697 GFLOP/s)** | **1.10×** |
| `syrk` (`f64`, 1024×1024, Lower) | 4.00 ms (269 GFLOP/s) | **1.80 ms (596 GFLOP/s)** | **1.86 ms (576 GFLOP/s)** | **2.22×** |
| `syrk` (`f64`, 2048×2048, Lower) | 15.84 ms (542 GFLOP/s) | **12.40 ms (693 GFLOP/s)** | **12.61 ms (681 GFLOP/s)** | **1.28×** |
| `gemm` (`f32`, 2048×2048×2048) | 591.0 µs (29.1 TFLOP/s) | 824.4 µs (20.8 TFLOP/s) | 926.5 µs (18.5 TFLOP/s) | **0.72×** |
| `syrk` (`f32`, 1024×1024, Lower) | 90.2 µs (11.9 TFLOP/s) | **59.9 µs (17.9 TFLOP/s)** | 118.2 µs (9.1 TFLOP/s) | **1.50×** |
| `syrk` (`f32`, 2048×2048, Lower) | 388.4 µs (22.1 TFLOP/s) | 415.1 µs (20.7 TFLOP/s) | 517.6 µs (16.6 TFLOP/s) | **0.94×** |
| `trsm` (`f64`, 512, `nrhs=64`) | 620.2 µs | **145.1 µs** | **271.6 µs** | **4.27×** |
| `trsm` (`f64`, 1024, `nrhs=64`) | 1.41 ms | **0.38 ms** | **0.56 ms** | **3.71×** |
| `potrf` (`f64`, 1024×1024) | 3.49 ms | **2.33 ms** | **3.26 ms** | **1.50×** |
| `potrs` (`f64`, 1024, `nrhs=64`) | 2.81 ms | **0.73 ms** | **1.03 ms** | **3.85×** |
| `potrs` (`f32`, 1024, `nrhs=64`) | 366.7 µs | 382.2 µs | 492.3 µs | **0.96×** |
| `geqrf` (`f64`, 512×512) | 4.48 ms | 4.50 ms | 5.05 ms | **1.00×** |
| `geqrf` (`f64`, 1024×1024) | 11.90 ms | 14.12 ms | 15.58 ms | 0.84× |
| `ormqr` (`f64`, 1024×1024, `r=64`) | 2.52 ms | **1.60 ms** | **2.29 ms** | **1.57×** |

### Tier 3 (`cuSOLVER Sparse` + `cuSPARSE SpSV` + `CUB` Radix Sort)

| Workload | Native cuSOLVER Sp / cuSPARSE | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `radix_sort_u32_pairs` (4M keys) | — | **1.999 ms (2.00 B/s)** | **2.217 ms (1.80 B/s)** | — |
| `coo_to_csr` (`f32`, 898K COO, 2× dup) | — | **0.549 ms (1.64 B/s)** | **0.896 ms (1.00 B/s)** | — |
| `csr_sptrsv` (`f64`, 200×200, 399 lvls) | 1.148 ms | **0.872 ms** | **0.971 ms** | **1.32×** |
| `SparseCholesky` Symbolic (`150×150`, AMD) | 255.10 ms | **27.31 ms** | **30.14 ms** | **9.34×** |
| `SparseCholesky` Factor (`f64`, `150×150`) | 6.372 ms | **4.404 ms** | **5.806 ms** | **1.45×** |
| `SparseCholesky` Factor (`f32`, `150×150`) | 5.351 ms | **1.569 ms** | **2.135 ms** | **3.41×** |
| `SparseCholesky` Solve (`f64`, `150×150`, 1 RHS) | 4.467 ms | **3.041 ms** | **3.199 ms** | **1.47×** |
| `SparseCholesky` Solve (`f32`, `150×150`, 1 RHS) | 3.644 ms | **1.308 ms** | **1.568 ms** | **2.79×** |

### Tier 4 (`cuSPARSE` / `cuBLAS Batched` / `IC(0)` & `ILU(0)` / Mixed-Precision)

| Workload | Native cuSPARSE / cuBLAS / cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `csr_transpose` (`f64`, 200×200, 199K nnz) | 0.079 ms | **0.053 ms** (`0.005 ms` plan) | 0.104 ms | **1.49×** |
| `csr_spmm` (`f64`, 200×200 × 64) | 0.459 ms | **0.083 ms (306 GF/s)** | **0.113 ms (226 GF/s)** | **5.53×** |
| `csr_spmm` (`f32`, 200×200 × 64) | 0.060 ms | **0.023 ms (1.12 TF/s)** | **0.041 ms (630 GF/s)** | **2.61×** |
| `gemm_strided_batched` (`f64`, 4096 × 9×9) | 105.0 µs | **18.1 µs (331 GF/s)** | **35.4 µs (169 GF/s)** | **5.80×** |
| `gemm_strided_batched` (`f32`, 4096 × 16×16) | 34.3 µs | **19.7 µs (1.71 TF/s)** | **33.7 µs (996 GF/s)** | **1.74×** |
| `potrf_strided_batched` (`f64`, 4096 × 9×9) | 121.8 µs | **50.5 µs** | **108.2 µs** | **2.41×** |
| `potrs_strided_batched` (`f64`, 4096 × 16×16) | 493.0 µs | **91.8 µs (366 GF/s)** | **140.7 µs (239 GF/s)** | **5.37×** |
| `potrs_strided_batched` (`f32`, 4096 × 16×16) | 80.1 µs | **29.6 µs (1.13 TF/s)** | **71.0 µs (473 GF/s)** | **2.71×** |
| `IC(0)` Factor / Apply (`f64`, 200×200) | 1.076 ms / 1.740 ms | **0.835 ms / 1.191 ms** | 1.299 ms / **1.132 ms** | **1.29× / 1.46×** |
| `IC(0)-PCG` End-to-End (`f64`, 200×200) | 98.97 ms | **56.92 ms** | **70.13 ms** | **1.74×** |
| `ILU(0)` Factor / Apply (`f64`, 200×200) | 0.912 ms / 1.739 ms | **0.738 ms / 0.871 ms** | 0.919 ms / **1.297 ms** | **1.24× / 2.00×** |
| Mixed-Precision Dense Cholesky (`n=2048`) | 11.78 ms (pure `f64`) | **3.38 ms** (`3.1e-13`, 1 it) | **3.31 ms** (`3.8e-14`, 1 it) | **3.49×** |
| Mixed-Precision Sparse Cholesky (`150×150`) | 9.95 ms (pure `f64`) | **6.25 ms** (`1.6e-13`, 1 it) | **6.29 ms** (`1.5e-13`, 1 it) | **1.59×** |

### Tier 5 (`cuSPARSE BSR/SpGEMM/64I` + `cuSOLVER LU/Eig/SVD` + `cuDSS Indefinite LDL^T`)

| Workload | Native cuSPARSE / cuSOLVER / cuDSS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `potrf(U)` / `potrs(U)` (`f64`, 2048, `nrhs=32`) | 17.14 ms / 6.51 ms | **10.61 ms / 1.88 ms** | **12.73 ms / 2.81 ms** | **1.62× / 3.46×** |
| `csr_spmv_i64` (`f64`, 400×400, 798K nnz) | 0.025 ms | **0.025 ms (678 GB/s)** | 0.066 ms (253 GB/s) | **1.00×** |
| `bsr_spmv` (`f64`, `b=6`, 3.77M nnz) | 0.039 ms | **0.030 ms (1069 GB/s)** | 0.072 ms (444 GB/s) | **1.30×** |
| `csr_geam` full / plan reuse (`f64`, 22.5K) | 0.074 / 0.035 ms | **0.071 / 0.013 ms** | 0.205 / 0.056 ms | **1.04× / 2.69×** |
| `csr_spgemm` full / plan reuse (`f64`, 14.4K) | 0.571 / 0.147 ms | **0.177 / 0.074 ms** | **0.406 / 0.122 ms** | **3.23× / 1.99×** |
| `NestedDissection` vs `AMD` (`f64`, 3D `24³`) | 13.58 ms (AMD) | **9.37 ms (−12.7% fill)** | **10.59 ms (−12.7% fill)** | **1.45×** |
| `SparseLdlt` 3D `16³` fac / solve (`f64` / `f32`) | 2.23/0.49 ms (`f64`), 1.11/0.31 ms (`f32`) | 6.61/0.87 ms (`f64`), 3.90/0.58 ms (`f32`) | 7.37/1.38 ms (`f64`), 4.47/0.94 ms (`f32`) | — |
| `getrf` / `getrs` (`f64`, 1024, `nrhs=32`) | 5.19 ms / 2.20 ms | 6.91 ms / **0.57 ms** | 7.32 ms / **1.11 ms** | 0.75× / **3.85×** |
| `syevd` (`f64`, `n=256` / `n=1024`) | 6.13 ms / 30.82 ms | **6.10 ms** / 64.70 ms | 7.16 ms / 58.48 ms | **1.00×** / 0.48× |
| `gesvd` (`f64`, `512×512` / `2048×256`) | 76.56 ms / 31.25 ms | **44.47 ms / 26.73 ms** | **44.46 ms / 26.48 ms** | **1.72× / 1.17×** |

### Tier 6 (`cuSOLVER sygvd` + `cuBLAS Batched LU/QR` + `cuDSS General LU` + Sparse Multifrontal QR)

| Workload | Native cuBLAS / cuSOLVER / cuDSS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `sygvd` (`f64`, `n=512` / `n=1024`) | 20.84 ms / 42.43 ms | **20.73 ms** / 63.96 ms | 23.61 ms / 66.69 ms | **1.01×** / 0.66× |
| `getrf` / `getrs` batched (`f64`, `65K × 6×6`) | 0.157 / 0.283 ms | 0.188 / **0.115 ms** | 0.280 / **0.198 ms** | 0.84× / **2.46×** |
| `getrf` / `getrs` batched (`f64`, `16K × 16×16`) | 0.352 / 0.534 ms | 0.453 / **0.269 ms** | 0.599 / **0.398 ms** | 0.78× / **1.99×** |
| `getrf` batched (`f64`, `512 × 64×64`) | 1.765 ms (50.7 GF/s) | **0.407 ms (219.6 GF/s)** | **0.541 ms (165.3 GF/s)** | **4.34×** |
| `geqrf` batched (`f64`, `4K × 32×16` / `512 × 64×32`) | 0.697 / 0.693 ms | **0.639 / 0.598 ms** | 0.827 / **0.651 ms** | **1.09× / 1.16×** |
| `geqrf` batched (`f32`, `4K × 32×16`) | 0.219 ms | **0.176 ms (317 GF/s)** | 0.222 ms (252 GF/s) | **1.24×** |
| `SparseLu` 3D `24³` fac / sol1 (`f64` / `f32`) | 10.81/0.87 ms (`f64`), 4.04/0.50 ms (`f32`) | 23.46/2.36 ms (`f64`), 18.14/2.01 ms (`f32`) | 32.44/4.90 ms (`f64`), 19.86/3.33 ms (`f32`) | — |
| `SparseQr` 2D LS `80²` (`25K×6.4K`, ND) fac / ls1 | — *(no GPU cuDSS QR)* | **66.62 / 13.83 ms** (`f64`), **31.26 / 7.80 ms** (`f32`) | 71.36 / 18.93 ms (`f64`), 31.85 / 9.65 ms (`f32`) | — |

### Tier 7 Scaled (VBSR / Block Schur, Scaled Krylov, `geqp3` / `gelsd`, Mixed-Precision IR vs CUDA 12.8)

| Workload | Native cuBLAS / cuSPARSE / cuSOLVER / cuDSS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `vbsr_spmv` `BA-320x16K` (`f64`, `4.32M` nnz, N / T) | 0.108 / 0.111 ms (`cuSPARSE`) | **0.049 / 0.039 ms (716 / 900 GB/s)** | **0.091 / 0.083 ms** | **2.20× / 2.85×** |
| `vbsr_spmv` `BA-800x40K` (`f32`, `10.8M` nnz, N / T) | 0.155 / 0.165 ms (`cuSPARSE`) | **0.043 / 0.052 ms (1.01 / 0.84 TB/s)** | **0.079 / 0.086 ms** | **3.60× / 3.17×** |
| `BlockSchur` `BA-320x16K` `SPARSE_SCHUR` (`f64` / `f32`) | 2.72 / 0.98 ms (`cuDSS 0.7.0`) | **3.02 ms** (`0.90×`) / **1.00 ms** (`0.98×`) | **4.23** / 2.10 ms (`WGSL: 1.56 ms`) | **0.90× / 0.98×** |
| `BlockSchur` `BA-800x40K` `SPARSE_SCHUR` (`f64` / `f32`) | 2.88 / 1.29 ms (`cuDSS 0.7.0`) | **5.19 ms** (`0.55×`) / **1.73 ms** (`0.75×`) | **6.61** ms (`WGSL: 2.60 ms`) | **0.55× / 0.75×** |
| `BlockSchur` `BA-800x40K` `ITERATIVE_SCHUR` (`f64` / `f32`) | — *(no native VBSR Schur)* | **3.87 ms** (`f64`) / **0.77 ms** (`f32`) | **5.08 ms** (`f64`) / 2.54 ms (`WGSL: 1.38 ms`) | — |
| `LSQR` `200K×80K` damped (`f64` 16 it / `f32` 8 it) | 4.12 / 1.03 ms (`cuSPARSE+cuBLAS`) | **3.85 ms** (`1.07×`) / **1.26 ms** (`0.82×`) | 6.72 / 4.22 ms | **1.07× / 0.82×** |
| `FGMRES(30)+ILU0` 2D CD `400²` (`f64` 16 it / `f32` 8 it) | 64.98 / 14.70 ms (`cuSPARSE+cuBLAS`) | **26.69 ms** (`2.43×`) / **11.35 ms** (`1.30×`) | **31.06 ms** (`2.09×`) / 35.89 ms | **2.43× / 1.30×** |
| `geqp3` `4096×2048` (`f64` / `f32`) | 96.48 / 13.29 ms *(unpivoted `geqrf`)* | **140.98 ms (203 GF/s)** / **67.63 ms (423 GF/s)** | 153.44 / 84.13 ms | **0.68×** of unpivoted |
| `gelsd` `1024×1024` / `2048×1024` (`f64`) | 215.15 / 298.02 ms (`gesvd+gemv`) | **119.62 / 170.01 ms** | **115.24 / 183.58 ms** | **1.80× / 1.75×** |
| `DenseLu` `n=8192` (`f64` / `f32→f64` IR) | 646.13 / 61.45 ms (`DSgesv`) | **603.16 ms** (`1.07×`) / **84.98 ms (7.09× IR)** | **612.96** / **95.38 ms (6.43× IR)** | **1.07×** (`f64`) |
| `SparseLdlt` 3D `24³` (`f64` / `f32→f64` IR) | 10.58 ms (`cuDSS f64`) | 13.06 / **6.32 ms (2.07× IR)** | 19.22 / **10.13 ms** | **1.67×** vs `cuDSS f64` |

### Tier 8 Scaled (Algebraic Multigrid, GPU Smoothers & BSR Algebra/Preconditioners vs CUDA 12.8)

| Workload | Native cuSPARSE / cuDSS 0.7.0 | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `bsr_spmm` `b=3`, `nrhs=32` (`f64` / `f32`) | 0.606 / 0.232 ms (`bsrmm`) | **0.421 ms (447 GF/s)** / **0.094 ms (2.00 TF/s)** | 0.653 / **0.135 ms** (`WGSL: 0.196 ms`) | **1.44× / 2.47×** |
| `bsr_spmm` `b=4`, `nrhs=32` (`f64` / `f32`) | 0.595 / 0.267 ms (`bsrmm`) | 0.664 ms / **0.136 ms (2.46 TF/s)** | 0.643 / **0.188 ms** (`WGSL: 0.245 ms`) | 0.90× / **1.96×** |
| `bsr_ic0` PCG `b=3` `128²` (`f64` 15 it / `f32` 5 it) | 27.58 / 4.85 ms (`bsric02`) | **28.74 / 5.55 ms** | 36.31 / **5.27 ms** (`WGSL: 7.62 ms`) | **0.96× / 0.87×** |
| `bsr_spgemm` num / `bsr_gram` `b=3` (`f64` / `f32`) | — *(no native BSR SpGEMM)* | **0.093 / 0.714 ms** (`f64`), **0.075 / 0.537 ms** (`f32`) | **0.169 / 1.144** (`f64`), **0.152 / 1.037** (`f32`) | — |
| `SA-AMG` `2D 512²` `f64` (`setup` / `ref` / `PCG`) | 17.0 / 1,370 ms (`IC(0)`) · 912 ms (`cuDSS`) | **19.8 / 13.3 / 5.19 ms** (12 it) | 45.8 / 18.1 / **7.21 ms** (12 it) | **264×** vs `IC(0)` PCG (**36.5×** vs `cuDSS`) |
| `SA-AMG` `2D 768²` `f64` (`setup` / `ref` / `PCG`) | 38.3 / 3,230 ms (`IC(0)`) · 46.4 ms (`cuDSS` f+s) | **29.3 / 11.7 / 10.62 ms** (14 it) | 54.4 / 22.1 / **14.49 ms** (14 it) | **304×** vs `IC(0)` PCG (**2.08×** vs `cuDSS` f+s) |
| `SA-AMG` `3D 64³` `f64` (`setup` / `PCG`) | 7.6 / 49.4 ms (`IC(0)`) · 675 ms (`cuDSS` f+s) | **23.1 / 10.00 ms** (18 it) | 55.6 / **11.91 ms** (18 it) | **4.95×** vs `IC(0)` PCG (**20.4×** vs `cuDSS` f+s) |
| `SA-AMG` `2D 768²` `f32` (`setup` / `ref` / `PCG`) | 36.1 / 86.6 ms (`IC(0)`) · 23.5 ms (`cuDSS` f+s) | **30.5 / 9.0 / 3.49 ms** (6 it) | 46.6 / 15.1 / **4.00 ms** (`WGSL: 3.94 ms`) | **24.8×** vs `IC(0)` PCG (**1.89×** vs `cuDSS` f+s) |
| `SA-AMG` `3D 64³` `f32` (`setup` / `PCG`) | 6.6 / 4.52 ms (`IC(0)`) · 102 ms (`cuDSS` f+s) | **28.1 / 2.15 ms** (6 it) | 54.6 / **4.04 ms** (`WGSL: 3.99 ms`) | **2.11×** vs `IC(0)` PCG (**3.38×** vs `cuDSS` f+s) |

### Tier 9 Scaled (LOBPCG, Thick-Restart Lanczos, Krylov–Schur Arnoldi, Shift-and-Invert & Randomized SVD vs CUDA 12.8)

| Workload | Native cuBLAS / cuSPARSE / cuSOLVER / cuDSS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `LOBPCG+AMG` `2D 256²` (`k=8`, `f64` / `f32`) | 5,020.1 / 718.8 ms (`IC(0)`) | **117.6 ms** (17 it) / **14.88 ms** (7 it) | **152.2** / **23.92 ms** (`WGSL: 26.33 ms`) | **42.7× / 48.3×** |
| `LOBPCG+AMG` `2D 512²` (`262K`, `k=8`, `f64` / `f32`) | — *(mesh-independent AMG)* | **394.0 ms** (18 it) / **30.08 ms** (7 it) | **494.1** / **46.06 ms** (`WGSL: 47.36 ms`) | — |
| `LOBPCG+AMG` `3D 48³` (`111K`, `k=8`, `f64` / `f32`) | 948.1 / 147.7 ms (`IC(0)`) | **264.4 ms** (25 it) / **32.96 ms** (12 it) | **332.6** / **55.58 ms** (`WGSL: 60.08 ms`) | **3.59× / 4.48×** |
| `Lanczos(SA)` `2D 256²` (`k=8, m=48`, `f64` / `f32`) | 323.6 / 164.8 ms (`cuSPARSE`) | **245.6 / 116.1 ms** | 541.7 / 339.4 ms (`WGSL: 341.4 ms`) | **1.32× / 1.42×** |
| `Lanczos(LA)` `2D 256²` (`k=8, m=48`, `f64` / `f32`) | 314.6 / 151.5 ms (`cuSPARSE`) | **252.3 / 77.66 ms** | 545.3 / 234.2 ms (`WGSL: 235.5 ms`) | **1.25× / 1.95×** |
| `Lanczos(SA)` `3D 48³` (`k=8, m=48`, `f64` / `f32`) | 185.5 / 72.76 ms (`cuSPARSE`) | **161.5 / 39.70 ms** | 288.1 / 107.4 ms (`WGSL: 110.5 ms`) | **1.15× / 1.83×** |
| `Arnoldi(LM)` `2D 256²` (`k=8, m=36`, `f64` / `f32`) | — *(no native GPU Arnoldi)* | **126.3 / 62.52 ms** | **231.7 / 171.0 ms** (`WGSL: 182.0 ms`) | — |
| `ShiftInv-Sym` `2D 256²` (`f64` fac+eig / `f32` fac+eig) | 207.1+58.8 / 201.8+25.5 ms (`cuDSS`) | **116.4+77.7** / **112.9+80.1 ms** | **113.1+104.6** / **109.5+114.2 ms** (`WGSL: 113.3+112.6`) | **1.37× / 1.18×** (**1.78×** fac) |
| `ShiftInv-Sym` `3D 24³` (`f64` fac+eig / `f32` fac+eig) | 91.6+44.6 / 84.4+27.3 ms (`cuDSS`) | **45.2+71.4** / **38.0+50.7 ms** | **51.8+96.3** / **41.3+121.8 ms** (`WGSL: 42.0+120.2`) | **1.17× / 1.26×** (**2.03×–2.22×** fac) |
| `rsvd_csr` `100K×40K` (`k=32, q=2`, `f64` / `f32`) | 65.64 / 21.75 ms (`cuSPARSE+cuSOLVER`) | **19.54 / 9.89 ms** | **24.95 / 10.61 ms** (`WGSL: 12.53 ms`) | **3.36× / 2.20×** |
| `rsvd_dense` `4096×2048` (`k=32, q=2`, `f64` / `f32`) | 14.83 / 3.68 ms *(full `gesvd`: 1,397 / 326 ms)* | **12.99 ms (325 GF/s)** / **1.85 ms (2,280 GF/s)** | 15.39 / **1.96 ms** (`WGSL: 2.49 ms`) | **1.14× / 1.99×** (**176×** vs `sgesvd`) |

### Tier 10 Scaled (ParIC/ParILU, IC(k)/ILU(k)/ILUT, SPAI/AINV, MC64 & Equilibrated Direct Solves vs CUDA 12.8)

| Workload | Native cuSPARSE / cuDSS 0.7.0 | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `ParIc0` refac `2D 256²` (`f64` / `f32`) | 1.945 / 1.024 ms (`csric02`) | **0.169 / 0.078 ms** | **0.302 / 0.176 ms** (`WGSL: 0.202 ms`) | **11.5× / 13.1×** |
| `ParIc0(jac4)` PCG `2D 256²` (`f64` / `f32`) | 583.9 / 155.3 ms (`csric02+SpSV`) | **14.94 / 8.30 ms** | **33.84 / 18.88 ms** (`WGSL: 19.34 ms`) | **39.1× / 18.7×** |
| `SPAI(A)` PCG `2D 256²` (`f64` / `f32`) | 583.9 / 155.3 ms (`csric02+SpSV`) | **13.25 / 6.76 ms** (`12–13 µs` apply) | **28.25 / 15.33 ms** (`WGSL: 16.86 ms`) | **44.1× / 23.0×** |
| `SAINV` PCG `2D 256²` (`f64` / `f32`) | 583.9 / 155.3 ms (`csric02+SpSV`) | **19.94 / 5.25 ms** (`210/130 it`) | **24.84 / 10.49 ms** (`WGSL: 10.64 ms`) | **29.3× / 29.6×** |
| `SPAI(A)` / `SAINV` PCG `3D 48³` (`f64` / `f32`) | 31.89 / 10.12 ms (`csric02+SpSV`) | **4.64 / 1.84 ms** | **6.86 / 3.97 ms** (`WGSL: 4.09 ms`) | **6.88× / 5.49×** |
| `ParIlu0` refac `2D 256²` (`f64` / `f32`) | 1.225 / 1.097 ms (`csrilu02`) | **0.152 / 0.104 ms** | **0.304 / 0.307 ms** (`WGSL: 0.274 ms`) | **8.06× / 10.5×** |
| `ILU(1)` async refac / GMRES `2D 256²` (`f64`) | 1.225 / 438.2 ms (`csrilu02`) | **0.192 / 68.99 ms** (`65 it`) | **0.381 / 101.65 ms** | **6.38× / 6.35×** |
| `AINV` GMRES(30) `2D 256²` (`f64` / `f32`) | 438.2 / 114.1 ms (`csrilu02+SpSV`) | **37.50 / 10.41 ms** | **71.39 / 29.98 ms** (`WGSL: 32.41 ms`) | **11.7× / 11.0×** |
| `AINV` GMRES(30) `3D 40³` (`f64` / `f32`) | 38.07 / 13.77 ms (`csrilu02+SpSV`) | **10.10 / 3.44 ms** | **26.10 / 10.98 ms** (`WGSL: 8.88 ms`) | **3.77× / 4.01×** |
| `SparseLu(Mc64Ruiz)` `ZeroDiag 128²` (`f64` / `f32`) | 54.81 / 53.11 ms (`cuDSS 0.7.0`) | **35.11 / 31.54 ms** (`1.2e-16` / `6.6e-8`) | **36.62 / 36.21 ms** (`WGSL: 33.10 ms`) | **1.56× / 1.68×** |
| `SparseLdlt(RuizInf)` `KKT-96²` (`f64` / `f32`) | 46.01 / 45.48 ms (`cuDSS`, `3.5e-11` / `1.8e-2`) | **23.89 / 19.73 ms** (`3.0e-12` / `3.4e-3`) | **36.40 / 23.86 ms** (`WGSL: 21.44 ms`) | **1.93× / 2.31×** |
| GPU `RuizInf` equilibration `2D 512²` (`262K`) | — | **2.86 ms** (`f64`) / **1.38 ms** (`f32`) | 7.16 / 3.87 ms (`WGSL: 2.71 ms`) | — |

### Tier 11 (Non-Symmetric Eigen, Bunch–Kaufman `sytrf`, Low-Rank Updates, Variable-Batched & Batched Spectral vs CUDA 12.8)

| Workload | Native cuBLAS / cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `geev(val)` `n=256` (`f64` / `f32`) | 46.02 / 22.86 ms (`Xgeev`) | **24.30 / 18.95 ms** | **24.27 / 19.08 ms** (`WGSL: 19.48 ms`) | **1.89× / 1.21×** |
| `sytrf` `n=512` (`f64` / `f32`) | 10.02 / 9.27 ms (`sytrf`) | **4.37 / 2.07 ms** | **5.92** / 11.87 ms (`WGSL: 2.50 ms`) | **2.29× / 4.48×** |
| `sytrf` / `sytrs` `n=2048` (`f64`, `nrhs=32`) | 49.01 / 21.83 ms (`sytrf`) | **35.15 / 11.56 ms** | **40.12 / 11.88 ms** | **1.39× / 1.89×** |
| `sytrf` / `sytrs` `n=2048` (`f32`, `nrhs=32`) | 37.28 / 16.55 ms (`sytrf`) | **18.32 / 10.62 ms** | **28.49 / 11.40 ms** (`WGSL: 21.98 / 11.36`) | **2.03× / 1.56×** |
| `cholupdate` r1 vs `potrf` (`n=2048`, `f64`) | 7.458 ms (full `dpotrf`) | **2.745 ms** (`7.949` full) | **4.395 ms** | **2.72×** (**2.90×** vs own) |
| `qrupdate_rank1` / `qr_insert_col` (`n=2048`, `f64`) | 44.417 ms (full `dgeqrf`) | **6.945 / 1.811 ms** | **8.829 / 2.364 ms** | **6.40× / 24.5×** (**8.67× / 33.2×** vs own) |
| `vbatched` `1K×4..64` `gemm` / `getrf` / `geqrf` (`f64`) | 0.477 / 1.047 / 5.058 ms | **0.222 / 0.372 / 1.208 ms** | **0.296 / 0.681 / 1.418 ms** | **2.15× / 2.81× / 4.19×** |
| `vbatched` `1K×4..64` `trsm` / `potrf` (`f64`) | 0.195 / 0.252 ms | **0.128 / 0.175 ms** | 0.220 / 0.301 ms | **1.52× / 1.44×** |
| `vbatched` `1K×4..64` `gemm` / `getrf` / `geqrf` (`f32`) | 0.074 / 0.219 / 2.715 ms | **0.042 / 0.182 / 0.914 ms** | 0.115 / 0.307 / **1.415 ms** (`WGSL: 0.105 / 0.257 / 1.012`) | **1.76× / 1.20× / 2.97×** |
| `vbatched` `1K×4..64` `trsm` / `potrf` (`f32`) | 0.065 / 0.130 ms | **0.054 / 0.068 ms** | 0.120 / 0.161 ms (`WGSL: 0.114 / 0.154`) | **1.20× / 1.91×** |
| `syevd` / `gesvd` batched `10K×3×3` (`f64`) | 1.320 / 20.468 ms (`syevj`/`gesvdj`) | **0.068 / 0.088 ms** | **0.144 / 0.166 ms** | **19.4× / 232.6×** |
| `syevd` / `gesvd` batched `4K×8×8` (`f64` / `f32`) | 2.33 / 18.04 (`f64`), 0.17 / 2.62 (`f32`) | **1.17 / 1.62** (`f64`), **0.12 / 0.14** (`f32`) | **2.08 / 2.42** (`f64`), 0.18 / **0.22** (`f32`) | **1.98× / 11.1×** (`f64`), **1.40× / 18.2×** (`f32`) |
| `gesvd` batched `1K×16×16` (`f64` / `f32`) | 11.28 / 1.00 ms (`gesvdj`) | **6.71 / 0.39 ms** | **6.96 / 0.47 ms** (`WGSL: 0.34 ms`) | **1.68× / 2.56×** (`WGSL: 2.98×`) |

### Tier 12 (Complex BLAS-3, Sparse Algebra, Dense Direct, Spectral, Sparse Direct & Krylov vs CUDA 12.8)

| Workload | Native cuBLAS / cuSPARSE / cuSOLVER / cuDSS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `zgemm` `4096×4096` (`f64` / `f32`) | 858.37 / 30.04 ms (`640.5 GF/s` / `18.30 TF/s`) | **568.22 / 20.19 ms** (`967.5 GF/s` / `27.23 TF/s`) | **568.46** / 29.63 ms (`WGSL: 22.95 ms / 23.96 TF/s`) | **1.51× / 1.49×** (`WGSL: 1.31×`) |
| `zherk` `4096×4096` (`f64` / `f32`) | 444.73 / 15.91 ms | **391.55 / 15.64 ms** (`702.0 GF/s` / `17.58 TF/s`) | **391.96** / 19.51 ms (`WGSL: 14.80 ms / 18.57 TF/s`) | **1.14× / 1.02×** (`WGSL: 1.08×`) |
| `ztrsm` `2048×2048` (`f64`) | 70.75 ms (485.6 GF/s) | **47.40 ms (724.8 GF/s)** | **49.31 ms (696.8 GF/s)** | **1.49×** (SPIR-V **1.43×**) |
| `zcsr_spmv` 2D `512²` / 3D `64³` (`f64`, 262K) | 0.072 / 0.095 ms (`498 / 480 GB/s`) | **0.043 / 0.057 ms** (`827.4 / 799.3 GB/s`) | 0.087 / 0.098 ms (`409 / 466 GB/s`) | **1.67× / 1.67×** |
| `zcsr_spmm` 2D `512²` / 3D `64³ × 32` (`f64`) | 2.805 / 3.793 ms | **1.073 / 1.453 ms** | **1.062 / 1.496 ms** | **2.61× / 2.61×** (SPIR-V **2.64× / 2.54×**) |
| `zpotrf` `4096×4096` (`f64` / `f32`) | 148.44 / 5.22 ms | **161.53** / 15.89 ms (`567.2 GF/s` / `5.77 TF/s`) | **165.76 / 13.28 ms** (`6.90 TF/s`, `WGSL: 6.43 TF/s`) | **0.92×** / 0.33× |
| `zgetrf` `4096×4096` (`f64` / `f32`, Multi-CTA CALU) | 329.78 / 18.96 ms (`555.7 GF/s`) | **275.54** / 36.19 ms (`665.1 GF/s` / `5.06 TF/s`) | **280.40 / 35.02 ms** (`653.5 GF/s` / `5.23 TF/s`, `WGSL: 4.39 TF/s`) | **1.20×** / 0.52× (SPIR-V **1.18×**) |
| `zgeqrf` `4096×4096` (`f64` / `f32`, Multi-CTA TSQR) | 696.38 / 45.16 ms | 868.17 / 115.69 ms (`422.2 GF/s` / `3.17 TF/s`) | **841.93 / 107.66 ms** (`435.3 GF/s` / `3.40 TF/s`, `WGSL: 2.85 TF/s`) | **0.80×** / 0.39× (SPIR-V **0.83×**) |
| `zgesvd` `1024×1024` (`f64` / `f32`) | 488.65 / 115.81 ms (`Zgesvd`/`Cgesvd`) | **337.17 / 102.76 ms** | **340.71** / 129.98 ms (`WGSL: 168.93 ms`) | **1.45× / 1.13×** (SPIR-V **1.43×**) |
| `ComplexSparseCholesky` 3D `24³` / `Lu` 3D `20³` (`f64`/`f32`) | 14.57/3.32 & 13.04/2.70 ms (`cuDSS`) | **50.54/18.48** & **48.74/19.49 ms** fac | 59.34/25.65 & 52.27/23.99 ms (`WGSL: 27.45 / 26.67 ms`) | 0.29× / 0.27× (`f64`) |
| `ComplexSparseLdlt` Herm / Sym 3D `16³` (`f64`/`f32`) | 7.58/1.50 & 7.62/1.48 ms (`cuDSS`) | **18.20/9.31** & 23.62/13.36 ms fac | 20.49/12.23 & **22.15/11.73 ms** (`WGSL: 12.92 / 12.25 ms`) | 0.42× / 0.32× (`f64`) |
| `ComplexSparseQr` 2D `128²` (`f64`/`f32`, 16.4K) | — (unsupported in cuDSS) | **208.02**/71.50 ms fac (**13.23**/5.35 ms slv) | 210.23/**54.72 ms** fac (`WGSL: 64.09 / 4.36 ms`) | — |
| `zpcg`+Jacobi / `zbicgstab`+ILU0 (`256²`, 65K, `f64`/`f32`) | — | **2.54/1.03** & **11.22/3.56 ms** | 4.47/2.42 & 12.04/5.86 ms (`WGSL: 2.47 / 5.41 ms`) | — |
| `zcocg`+Jacobi / `zcsym` (`128²` Helmholtz, `f64`/`f32`) | — | **3.85/2.60** & **16.88/9.77 ms** | 7.87/6.04 & 49.60/39.98 ms (`WGSL: 6.27 / 33.76 ms`) | — |

### Tier 13 (Matrix Functions, Full `i64` Sparse Pipeline & Zero-Copy GPU Buffer Interop vs CUDA 12.8)

| Workload | Native cuBLAS / cuSPARSE 64I / cuSOLVER / cuDSS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `expm` `n=512` (`f64`, Higham Padé) | 7.866 ms (`cuBLAS+cuSOLVER`) | **7.602 ms** | 8.665 ms | **1.03×** |
| `polar` `256×256` (`f64` / `f32`, QDWH vs SVD) | 23.836 / 10.676 ms (`gesvd`) | **8.800 / 2.692 ms** | **10.569** ms (`WGSL: 4.407 ms`) | **2.71× / 3.97×** (`WGSL: 2.42×`) |
| `polar` `512×256` (`f64` / `f32`, QDWH vs SVD) | 23.295 / 11.811 ms (`gesvd`) | **10.836 / 3.080 ms** | **12.723** ms (`WGSL: 5.032 ms`) | **2.15× / 3.83×** (`WGSL: 2.35×`) |
| `expmv` / `expmv_sym` / `zexpmv` (`256²`, `f64`, 31 mv) | — | **35.62 / 20.77 / 46.35 ms** | 118.48 / 69.87 / 150.37 ms | — |
| `csr_spmm_i64` `256² × 16` (`f64` / `f32`) | 150.91 / 32.64 µs (`cuSPARSE 64I`) | **44.62 / 21.55 µs** | **130.27** / 101.27 µs (`WGSL: 86.30 µs`) | **3.38× / 1.51×** (SPIR-V **1.16×**) |
| `csr_sptrsv_i64` `256²` Lower (`f64`) | 1,125.05 µs (`cuSPARSE SpSV 64I`) | **962.07 µs** | 1,176.86 µs | **1.17×** |
| `csr_spgemm_i64` `100²` / `256²` (`f64`) | *unsupported (`cuSPARSE 12.8` 32-bit only)* | **2.582 / 17.601 ms** | 4.515 / 29.787 ms | *cuSPARSE N/A* |
| `SparseCholesky64` `256²` ND Factor (`f64` / `f32`) | 3.182 / 1.873 ms (`cuDSS 64I`) | **8.556 / 2.622 ms** (**1.00×** vs `i32`) | 11.322 ms (`WGSL: 3.384 ms`, **1.00×** vs `i32`) | 0.37× / 0.71× |
| Zero-Copy View / D2D (`122 MB f64`, `61 MB f32`) | 0.506 / 0.255 ms (`cudaMemcpyDtoD`) | **0.017 ms** view · **0.647 / 0.270 ms** (**337× / 391×** vs Host RT) | **0.023 ms** view · **0.656 ms** (`390 GB/s`; `WGSL: 0.305 ms / 420 GB/s`) | **337×–391×** vs Host RT |

### Tier 14 (Control Theory, Riccati, Extended Matrix Functions & Sparse Low-Rank Lyapunov vs CUDA 12.8)

| Workload | Native cuBLAS / cuSOLVER / cuDSS 0.7.0 | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `expm_frechet` `n=128` / `n=512` (`f64`, Coupled Padé) | 1.217 / 13.597 ms (`cuBLAS+cuSOLVER`) | **0.867 / 12.481 ms** | 1.611 / 14.303 ms (`WGSL f32: 2.70 ms`) | **1.40× / 1.09×** |
| `dare` `n=128` / `n=256` (`f64`, GPU SDA, `2e-16` resid) | 6.564 / 14.730 ms (`cuBLAS+cuSOLVER`) | **6.571 / 15.668 ms** | 9.868 / 19.430 ms (`WGSL f32: 10.14 ms`) | **1.00× / 0.94×** |
| `care` `n=128` / `n=256` (`f64`, GPU Sign, `1.2e-15` resid) | 8.186 / 23.312 ms (`cuBLAS+cuSOLVER`) | **9.989 / 25.380 ms** (**6.30×** vs Schur) | 13.668 / 31.671 ms (`WGSL f32: 14.11 ms`) | 0.82× / **0.92×** |
| `logm` / `powm(0.35)` `n=256` (`f64`, Padé `[8/8]`) | 36.408 ms / — (`cuBLAS+cuSOLVER`) | 45.484 / 46.854 ms | 61.991 / 63.428 ms (`WGSL f32: 33.14 ms`) | 0.80× |
| `lyap_low_rank_eksm` `64²` / `100²` (`f32`, end-to-end vs core) | 19.177 / 35.979 ms (`cuDSS+cuSPARSE+cuBLAS` core) | **16.919 / 31.948 ms** (`f64: 35.1 / 71.3 ms`) | 30.092 / 65.462 ms (`WGSL: 26.9 / 54.9 ms`) | **1.13× / 1.13×** |
| `lyap_low_rank_adi` `100²` (`10K`, `f32` / `f64`, Wachspress) | 39.231 / 48.315 ms (`cuDSS` core) | **38.806** / 64.294 ms (`7.9e-7` resid) | 72.639 / 89.469 ms (`WGSL: 57.17 ms`) | **1.01×** / 0.75× |

## C / C++ Bindings (`libresparse-capi`)

`capi/` provides a self-contained, panic-safe C99 / C++11 ABI (`liblibresparse.so` / `liblibresparse.a` + [`capi/include/libresparse.h`](capi/include/libresparse.h) + [`capi/CMakeLists.txt`](capi/CMakeLists.txt)) designed for native C/C++ libraries such as **Ceres Solver**, PyTorch/JAX extensions, scientific codes, and FFI wrappers:

- **Runtime backend & precision selection**: Compile with `--features "cuda,wgpu-spirv"` (or any single backend `cuda`, `wgpu`, `wgpu-spirv`) and pick `LS_BACKEND_AUTO`, `LS_BACKEND_CUDA`, `LS_BACKEND_WGPU_SPIRV`, or `LS_BACKEND_WGPU` and `LS_DTYPE_F32` / `LS_DTYPE_F64` at runtime.
- **Full Tiers 1–14 ABI parity**: BLAS L1/L2/L3, CSR/BSR/VBSR & 64-bit `CsrMatrix64` sparse algebra (`spmv`, `spmm`, `transpose`, `geam`, `spgemm`, `gram`, `sptrsv`, COO assembly, symmetric-triangle upload, zero-alloc value updates), `BlockSchurEliminator`, dense direct/eigen/SVD/rank-updates/strided- & variable-batched solvers (`potrf`/`potrs`, `geqrf`/`geqp3`/`gelsd`, `DenseLu`, `sytrf`, `syevd`, `sygvd`, `gesvd`, `geev`, `gees`, `cholupdate`, `qrupdate`, batched LU/QR/Cholesky/eigen/SVD), 32-bit & 64-bit sparse direct solvers (`SparseCholesky{,64}`, `SparseLdlt{,64}`, `SparseLu{,64}`, `SparseQr{,64}`), mixed-precision `f32`→`f64` iterative refinement, AMG/BSR/ParIC/ParILU/IC(k)/ILU(k)/ILUT/SPAI/AINV preconditioners, MC64/Ruiz equilibration & RCM ordering, sparse eigensolvers & randomized SVD (`LOBPCG`, Lanczos, Arnoldi, Shift-and-Invert, `rSVD`), full Tier 12 Complex BLAS/dense/spectral/sparse/Krylov stack, Tier 13 matrix functions (`expm`, `zexpm`, `sqrtm`, `zsqrtm`, `polar`, `expmv`, `zexpmv`), Tier 14 control & matrix-equation solvers (`sylvester`, `dsylvester`, `lyap`, `lyap_chol`, `dlyap`, `care`, `dare`, `logm`, `zlogm`, `powm`, `zpowm`, `expm_frechet`, `lyap_low_rank_eksm`, `lyap_low_rank_adi`, `sylvester_low_rank_eksm`), Krylov solvers (`PCG`, `CGNR`, `LSQR`, `LSMR`, `BiCGSTAB`, `GMRES`, `FGMRES`, `IDR(s)`, `FCG`, `MINRES`) with zero-copy C callbacks, and zero-copy external CUDA device pointer interop (`ls_vec_get_cuda_ptr`, `ls_vec_from_cuda_ptr`, `ls_vec_copy_to_cuda_ptr`).

```bash
# Build shared & static C libraries (CUDA + Vulkan/WGPU-SPIRV)
cargo build --release -p libresparse-capi --features "cuda,wgpu-spirv"

# Compile & run the strict C99 test suite and C++17 Ceres-style LM example via CMake
cmake -S capi -B build-capi -DLIBRESPARSE_FEATURES="cuda,wgpu-spirv"
cmake --build build-capi
ctest --test-dir build-capi --output-on-failure
./build-capi/ceres_style_lm
```

See [`capi/examples/ceres_style_lm.cpp`](capi/examples/ceres_style_lm.cpp) for a complete C++17 integration example covering `SPARSE_NORMAL_CHOLESKY`, `DENSE_QR`, damped `CGNR`, and matrix-free `ITERATIVE_SCHUR` callbacks.

## Running Tests & Benchmarks

```bash
# CUDA backend (runs both f32 and f64 suites; requires CUDA toolkit / CUDA_PATH)
cargo test --features cuda
cargo bench --features cuda

# WGPU backend (runs f32 suite)
cargo test --features wgpu
cargo bench --features wgpu

# WGPU Vulkan SPIR-V backend (runs f32 and f64 suites)
cargo test --features wgpu-spirv
cargo bench --features wgpu-spirv

# Native NVIDIA reference benchmarks (exact same workloads)
g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
  benches/cuda_baseline.cpp -lcudart -lcublas -lcusparse -lnvrtc -lcuda \
  -o target/cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/cuda_baseline

g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
  benches/tier2_cuda_baseline.cpp -lcudart -lcublas -lcusolver \
  -o target/tier2_cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/tier2_cuda_baseline

g++ -O3 -std=c++17 -Wno-deprecated-declarations -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
  benches/tier3_cuda_baseline.cpp -lcudart -lcusparse -lcusolver \
  -o target/tier3_cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/tier3_cuda_baseline

g++ -O3 -std=c++17 -Wno-deprecated-declarations -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
  benches/tier4_cuda_baseline.cpp -lcudart -lcublas -lcusparse -lcusolver \
  -o target/tier4_cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/tier4_cuda_baseline

g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -I/usr/local/include \
  -L"$CUDA_PATH/lib64" -L/usr/local/lib \
  benches/tier5_cuda_baseline.cpp -lcudart -lcublas -lcusparse -lcusolver -lcudss \
  -o target/tier5_cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/tier5_cuda_baseline
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
