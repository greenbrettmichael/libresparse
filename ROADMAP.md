# libresparse Roadmap

`libresparse` is structured into progressive tiers designed to replace vendor-locked CUDA math libraries (`cuBLAS`, `cuSPARSE`, `cuSOLVER`, `cuDSS`, and `CUB`) for GPU-accelerated scientific computing, bundle adjustment, optimization, PDE/FEM simulation, and spectral analysis.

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
  - `IdentityPreconditioner` and GPU-constructed `JacobiPreconditioner`.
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

## Tier 3 — Sparse Direct SPD Cholesky (`cuDSS` + `CUB` Radix Sort) [Implemented]

High-performance sparse direct solver and deterministic sparse assembly targeting structured SPD systems (bundle adjustment, SLAM, FEM, interior-point KKT systems):

- **Deterministic GPU Radix Sort & COO-to-CSR Assembly (`src/radix_sort.rs`)**
  - Portable 4-bit LSD radix sort (`radix_sort_u32_pairs`, `radix_sort_u32_pairs_device`) built on a pure-`u32` recursive Blelloch exclusive scan (`<= 2 KB` shared memory, zero atomics, 2D grid dispatch safe under WebGPU's 65,535 limit).
  - Deterministic GPU COO-to-CSR conversion (`coo_to_csr`, `coo_to_csr_device`): stable `(col, row)` lexicographic radix sort, fixed-order duplicate value summation, and lock-free binary-search `row_ptr` construction.
- **Level-Scheduled GPU CSR SpTRSV (`src/sptrsv.rs`)**
  - `CsrTriangularAnalysis::analyze` + `csr_sptrsv` executing DAG wavefront levels on GPU with zero atomics and deterministic per-row accumulation across `Lower`/`Upper` and `NonUnit`/`Unit` modes.
- **Pure-Rust CPU Symbolic Analysis (`src/symbolic.rs`)**
  - Fill-reducing orderings: Approximate Minimum Degree (`Ordering::Amd`, quotient-graph Amestoy–Davis–Duff with dense-row deferral, aggressive element absorption, and hash-based supervariable merging), `Ordering::Natural`, and `Ordering::Custom`.
  - Liu path-compressed elimination tree, iterative DFS post-ordering, Gilbert–Ng–Peyton exact column counts, relaxed supernode amalgamation (`SupernodeConfig`), elimination-tree level schedules, static contribution-block liveness interval workspace packing, conflict-free child-rank extend-add batches, CSR-to-`L` scatter maps, and deterministic forward-solve gather tables (`SymbolicCholesky`).
- **GPU Supernodal / Multifrontal Numeric Cholesky (`src/sparse_cholesky.rs`)**
  - `SparseCholesky<R, F>` (`analyze`, `analyze_with_config`, `from_symbolic`, `factorize`, `factorize_device_status`, `solve`, `solve_mat`) with **zero GPU workspace allocations**, **zero float atomics**, and **zero host synchronization** during `factorize_device_status` and `solve`.
  - Hybrid execution: fused shared-memory batched `potrf + trsm`, batched `32×32` SMEM `syrk`, and batched conflict-free extend-add for small supernodes, seamlessly switching to Tier 2 blocked `potrf_submatrix`, `trsm_submatrix`, `syrk_submatrix`, `gemm_submatrix`, and multi-CTA `large_extend_add_kernel` for large frontal matrices.

---

## Tier 4 — Ceres & Iterative Completeness (`cuSPARSE` / `cuBLAS Batched` / Krylov / Mixed-Precision) [Implemented]

Completes the full GPU sparse/dense solver stack required by nonlinear least-squares solvers (Ceres-style bundle adjustment / Levenberg-Marquardt), PDE discretizations, and non-symmetric / indefinite iterative systems:

- **Deterministic GPU CSR Transpose, Transpose SpMV & SpMM (`src/spmm.rs`)**
  - `csr_transpose` & reusable `CsrTransposePlan` (`analyze`, `transpose`, `update_values`): 1-pass `u32` counting-sort scatter with CTA-bounded shared-memory row lookup + deterministic per-row insertion/heapsort and coalesced single-launch value updates (`update_values`).
  - `csr_spmv_op` supporting both `Transpose::NoTrans` and `Transpose::Trans`.
  - `csr_spmm` ($C \leftarrow \alpha \operatorname{op}(A) B + \beta C$) with 4-column register-tiled coalesced kernels reaching >1.1 TFLOP/s (`f32`) / >300 GFLOP/s (`f64`).
- **Strided-Batched Dense BLAS & LAPACK (`src/batched.rs`)**
  - `BatchedDenseMatrix<R, F>` + `BatchedCholeskyStatus` for fixed-size batched blocks ($3{\times}3$ points, $6{\times}6$/$9{\times}9$ cameras, $16{\times}16$/$32{\times}32$ Schur blocks).
  - `gemm_strided_batched`, `syrk_strided_batched`, `potrf_strided_batched`, `potrf_strided_batched_device_status`, `trsm_strided_batched`, `potrs_strided_batched`, and `potrs_vec_strided_batched`, combining zero-barrier register kernels for tiny blocks with bank-conflict-free cooperative shared-memory `potrf`/`potrs` kernels for `n <= 32`.
- **GPU Sparse & Block Preconditioners (`src/precond.rs`, `src/sptrsv.rs`)**
  - `Ic0Preconditioner`: wavefront GPU `IC(0)` factorization with precomputed zero-branch inner-product schedules, reciprocal diagonal storage, async `refactorize_unchecked` + host-checked `refactorize`, and division-free `csr_sptrsv_inv_diag` application.
  - `Ilu0Preconditioner`: combined `L+U` wavefront GPU `ILU(0)` factorization with precomputed zero-branch elimination schedules, async `refactorize_unchecked` / `refactorize`, and division-free upper triangular solve.
  - `BlockJacobiPreconditioner`: fixed-size GPU diagonal block extraction + batched Cholesky refactorization and single-launch solve.
- **General, Rectangular & Indefinite Krylov Solvers (`src/krylov.rs`)**
  - `RectangularOperator` + `CsrTransposePair` (`update_values`) and damped normal-equations `cgnr_solve` for $(J^T J + \operatorname{diag}(d)^2) x = J^T b$ without forming $J^T J$.
  - `bicgstab_solve` (right-preconditioned BiCGSTAB) and `gmres_solve` (restarted right-preconditioned GMRES($m$) with modified Gram-Schmidt and Givens rotations) for non-symmetric systems.
  - `minres_solve` (preconditioned Lanczos MINRES) for symmetric indefinite / KKT saddle-point systems.
- **Mixed-Precision Iterative Refinement & LM Helpers (`src/refinement.rs`, `src/blas1.rs`, `src/dense.rs`, `src/types.rs`)**
  - `mixed_precision_dense_cholesky_solve`, `mixed_precision_sparse_cholesky_solve`, and `mixed_precision_sparse_cholesky_refine`: `f32` Cholesky factorization paired with `f64` residual evaluation and iterative refinement achieving full `f64` accuracy (`~1e-13`) at `f32` factorization speed (**1.4×–3.5×** speedup over pure `f64`).
  - Device-resident LM / scaling utilities: `axpby`, `nrm2`, `nrm2_into`, `cast_vec`, `cast_vec_into`, `cast_dense`, `csr_cast_values`, `dense_add_diagonal`, `csr_add_diagonal`, `csr_scale_cols`, and `csr_row_norms_sq`.

---

## Tier 5 — Full Library Completeness (`cuSPARSE BSR/SpGEMM/64I` + `cuSOLVER LU/Eig/SVD` + `cuDSS Indefinite LDL^T`) [Implemented]

Completes full drop-in coverage across dense/sparse direct linear algebra, block-sparse storage, large-scale 64-bit indexing, sparse matrix algebra, multilevel graph ordering, and eigendecomposition/SVD:

- **Upper Cholesky & Triangular CSR Ingestion (`src/cholesky.rs`, `src/types.rs`)**
  - `potrf_uplo`, `potrf_uplo_device_status`, `potrs_uplo`, and `potrs_vec_uplo` supporting both `Uplo::Lower` and `Uplo::Upper` right-looking blocked Cholesky and triangular solves.
  - `CsrMatrix::from_symmetric_triangle` expanding upper- or lower-triangle symmetric CSR input into full symmetric CSR storage.
- **64-bit Index CSR (`src/types.rs`, `src/spmv.rs`)**
  - `CsrMatrix64<R, F>` storing `i64` row pointers / column indices as portable `(lo, hi)` `u32` limb pairs safe on WebGPU/WGSL, paired with deterministic `csr_spmv_i64`.
- **Block-Sparse Row Container & Kernels (`src/bsr.rs`)**
  - `BsrMatrix<R, F>` (`from_host`, `from_csr`, `to_csr`, `to_host`) with specialized warp-accelerated `bsr_spmv`, `bsr_spmv_op` (`NoTrans` / `Trans`), and `bsr_transpose` (reaching >1.0 TB/s on `b = 6` `f64`).
- **GPU Sparse Matrix Algebra (`src/spgemm.rs`)**
  - `csr_geam` & reusable `CsrGeamPlan` ($C = \alpha A + \beta B$) with deterministic merged-row symbolic/numeric kernels.
  - Two-phase hash-based GPU `csr_spgemm` & reusable `CsrSpgemmPlan` ($C = A B$, shared-memory hash accumulator with global-hash overflow fallback) and `csr_gram` ($G = J^T J$).
- **Multilevel Nested Dissection Ordering (`src/ordering.rs`, `src/symbolic.rs`)**
  - `Ordering::NestedDissection` and `nested_dissection_order`: heavy-edge multilevel graph coarsening, multi-seed greedy/BFS bisection with FM vertex-separator refinement, and AMD ordering on small leaf subgraphs.
- **GPU Sparse Symmetric Indefinite $L D L^T$ (`src/sparse_ldlt.rs`)**
  - `SparseLdlt<R, F>` (`analyze`, `analyze_with_config`, `from_symbolic`, `factorize`, `factorize_device_status`, `solve`, `solve_mat`) with `LdltConfig`, `Inertia`, and `LdltInertiaStatus`.
  - Zero-sync blocked Bunch–Kaufman $1{\times}1$/$2{\times}2$ pivoting (`BK_PANEL_NB = 32`) with BLAS-3 `gemm_submatrix` trailing updates, SMEM-resident small-supernode factor/solve kernels, and zero float atomics.
- **Blocked Dense LU with Partial Pivoting (`src/lu.rs`)**
  - Two-level right-looking blocked `getrf` / `getrf_device_status` (`NB = 128`, `IB = 16`, `LuStatus`, `LuPivots`) with warp-level pivot argmax, fused panel swaps + `TRSM`, and single-pass deferred left swaps, plus `getrs`, `getrs_vec`, `lu_solve`, and `lu_solve_mat`.
- **Dense Symmetric Eigensolver & Dense Thin SVD (`src/eigen.rs`, `src/svd.rs`)**
  - `syevd` (`EigJob`, `EigenResult`): GPU blocked Householder tridiagonalization (`sytrd`) with fused panel updates and rank-2k GEMM, persistent-pool bottom-up level-parallel Cuppen Divide-and-Conquer (`stedc`) with Gu–Eisenstat secular solver and GPU-resident root assembly, and GPU compact-WY back-transformation (`ormtr`).
  - `gesvd` (`SvdJob`, `SvdResult`): GPU blocked Householder bidiagonalization (`gebrd`) with Chan's R-SVD for tall/wide matrices, Jordan–Wielandt `stedc` bidiagonal SVD, and GPU compact-WY orthogonal back-transformation (`ormbr`).

---

## Tier 6 — Generalized Eigen, Batched LU/QR, Sparse Direct Unsymmetric LU & Multifrontal QR [Implemented]

Completes full direct-solver coverage across generalized symmetric-definite eigensystems, strided-batched LU & QR factorizations, general nonsymmetric sparse direct LU, and rank-revealing / overdetermined sparse multifrontal QR:

- **Dense Generalized Symmetric-Definite Eigensolver (`src/eigen.rs`)**
  - `sygvd` (`GenEigType::{AxLambdaBx, ABxLambdaX, BAxLambdaX}`): Cholesky reduction of $B = L L^T$ (or $U^T U$) via `potrf_uplo`, two-sided congruence reduction to standard symmetric form via `trsm`, `syevd` eigendecomposition, and eigenvector back-transformation matching LAPACK `dsygvd`/`ssygvd` and `cusolverDn{D,S}sygvd` conventions.
- **Strided-Batched Dense LU & QR (`src/batched.rs`)**
  - Strided-batched LU with partial pivoting: `getrf_strided_batched`, zero-sync `getrf_strided_batched_device_status` (`BatchedLuPivots`, `BatchedLuStatus`), `getrs_strided_batched` (`NoTrans`/`Trans`, arbitrary `nrhs`), and `getrs_vec_strided_batched`, combining register-resident warp/single-thread kernels for small blocks (`n <= 16`) with bank-conflict-free cooperative shared-memory kernels for `n <= 64` and blocked GPU fallback for arbitrary `n`.
  - Strided-batched Householder QR: `geqrf_strided_batched`, `ormqr_strided_batched` (`Left`/`Right`, `NoTrans`/`Trans`), and `qr_solve_strided_batched` (square and overdetermined least-squares), with cooperative shared-memory kernels for small/medium fronts and portable GPU fallback for arbitrary `(m, n)`.
- **Sparse Direct Unsymmetric Multifrontal LU (`src/sparse_lu.rs`, `src/ordering.rs`, `src/symbolic.rs`)**
  - `Ordering::Colamd` (`low_level::colamd_order`) column approximate minimum degree ordering + Hopcroft–Karp maximum-cardinality bipartite diagonal matching (`maximum_matching_row_perm`).
  - `SymbolicLu` & `SparseLu<R, F>` (`SparseLuConfig`, `analyze`, `analyze_csr`, `analyze_with_config`, `analyze_csr_with_config`, `from_symbolic`, `factorize`, `factorize_device_status`, `solve`, `solve_op`, `solve_mat`, `solve_mat_op`, implementing `DirectSolver`) with static-envelope multifrontal supernodal LU ($P Q_r A P^T = \tilde{L}\tilde{U}$), partial pivoting inside every supernode diagonal block, optional diagonal pivot perturbation, zero float atomics, zero workspace allocations on refactorization/solve, and hybrid batched SMEM + Tier-2 BLAS-3/TRSV execution across `StreamPool`.
- **Sparse Direct Multifrontal Householder QR (`src/sparse_qr.rs`, `src/symbolic.rs`)**
  - `SymbolicQr` & `SparseQr<R, F>` (`analyze`, `analyze_csr`, `from_symbolic`, `factorize`, `solve_least_squares`, `solve_least_squares_mat`, `solve`, `solve_mat`, implementing `DirectSolver` for square systems) computing $Q R = A P$ via column elimination trees ($A^T A$ symbolic structure with `Ordering::Colamd` / `Ordering::NestedDissection` / `Ordering::Amd`), conflict-free frontal extend-add assembly, hybrid batched SMEM + Tier-2 blocked Householder `geqrf`/`ormqr` frontal factorization, and GPU triangular back-substitution.

---

## C / C++ ABI Bindings (`libresparse-capi`) [Implemented]

Portable C99 / C++11 shared & static library interface (`capi/`) enabling native C/C++ solvers such as **Ceres Solver** to consume `libresparse` across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL (`wgpu`):

- **Self-contained C99/C++11 header & ABI (`capi/include/libresparse.h`, `capi/src/`)**
  - 203 `extern "C"` symbols (`ls_*`) covering context lifecycle, containers, BLAS L1–L3, sparse algebra, dense & strided-batched solvers, sparse direct solvers (`SparseCholesky`, `SparseLdlt`, `SparseLu`, `SparseQr`), mixed-precision refinement, preconditioners, and Krylov solvers with zero-copy stack-borrowed `LsVec` callback operators (`LsApplyFn`).
  - Panic-safe FFI boundary (`catch_unwind`), fixed-width enums, POD `_default()` config structs, thread-local error messages (`ls_last_error_message`), CMake imported target (`libresparse::libresparse`), strict C99 test suite (`capi/tests/test_c_api.c`), and a Ceres-style Levenberg-Marquardt C++17 reference example (`capi/examples/ceres_style_lm.cpp`).

---

## Tier 7 — Optimization, Bundle Adjustment (Ceres) & Flexible/Refined Solvers [Implemented]

Delivers end-to-end GPU acceleration for nonlinear least-squares, bundle adjustment (`SPARSE_SCHUR` / `DENSE_SCHUR` / `ITERATIVE_SCHUR`), interior-point optimization (Ipopt / Clarabel / HiGHS), and ill-conditioned rectangular systems:

- **Variable-Block Sparse (`VBSR`) & GPU Schur Complement Elimination (`src/vbsr.rs`)**
  - `VbsrMatrix<R, F>` storing heterogeneous block-sparse matrices with arbitrary row/column block partitions (e.g., mixed `6×6` / `9×9` camera blocks paired with `3×3` landmark blocks), `update_values`, `vbsr_spmv`, and `vbsr_spmv_op` (`NoTrans` & `Trans` combining adaptive warp/group-parallel reduction kernels with 1-thread-per-row kernels, `col_len == 3` fast paths, packed `u32` metadata, `<= 5` storage buffers, zero float atomics — **1.73×–3.52× faster than NVIDIA `cuSPARSE` CSR** on scaled `BA-320x16K` and `BA-800x40K`).
  - `BlockSchurEliminator<R, F>` (`analyze` via flat sorted `Vec`, pipelined `factorize_c` with 4-byte `any_fail` flag, `eliminate_rhs`, `eliminate_dense` for `DENSE_SCHUR`, `build_csr_plan` / `SchurCsrPlan` / `eliminate_csr` for `SPARSE_SCHUR`, `apply_schur` / `as_linear_operator` / `SchurLinearOperator` for `ITERATIVE_SCHUR`, and `back_substitute`), performing per-landmark GPU Cholesky $C_k = L_k L_k^T$ and $Y = E L_C^{-T}$ with `c_dim == 3` fast paths to form $S = B - Y Y^T$ and $g_S = g_B - E C^{-1} g_C$ directly on device.
- **Least-Squares & Flexible Krylov Solvers (`src/krylov_ext.rs`)**
  - Workspace-reusable and convenience Golub–Kahan solvers `LsqrSolver` / `lsqr_solve` and `LsmrSolver` / `lsmr_solve` for $M$-preconditioned damped rectangular least-squares $\min \|Ax - b\|_2^2 + \|Dx\|_2^2$ without squaring the condition number as in `CGNR`.
  - Flexible Krylov solvers `FgmresSolver` / `fgmres_solve` (right-preconditioned Arnoldi with separate `Z` basis, **1.54× faster than `cuSPARSE+cuBLAS`** on `400²` `f64`) and `FcgConfig` / `FcgSolver` / `fcg_solve` (Notay's truncated flexible CG with BLAS-2 `gemv` ring-buffer orthogonalization), plus right-preconditioned `IdrsConfig` / `IdrsSolver` / `idrs_solve` (Induced Dimension Reduction $\text{IDR}(s)$ with Sleijpen–van der Vorst $\omega$-stabilization).
- **Mixed-Precision Iterative Refinement for Indefinite & Unsymmetric Solvers (`src/refinement.rs`)**
  - Extended `src/refinement.rs` with `mixed_precision_dense_lu_solve` (**6.58× CUDA / 6.17× WGPU-SPIRV** speedup at `n = 8192`), `mixed_precision_sparse_ldlt_refine`, `mixed_precision_sparse_ldlt_solve` (**2.06×** over `f64` and **1.61× faster than `cuDSS f64`** on 3D `24³`), `mixed_precision_sparse_lu_refine`, `mixed_precision_sparse_lu_solve`, and generic Carson–Higham `mixed_precision_gmres_ir_refine<R, A, S>` (wrapping any `DirectSolver<R, f32>` as a right preconditioner inside `f64` `fgmres_solve`).
- **Rank-Revealing Dense Least Squares (`src/geqp3.rs`, `src/svd.rs`)**
  - Zero-sync fused blocked BLAS-3 column-pivoted Householder QR (`geqp3`, `Geqp3Result`, `NB = 32` `f64` / `64` `f32`, 4 kernel launches/col, single end-of-factorization `jpvt` readback, device-side Drmac–Bujanovic norm-cancellation recomputation, and trailing `gemm_submatrix` — **1.69×–4.57× CUDA / 10.8×–12.1× WGPU-SPIRV** faster than the initial implementation) and rank-revealing solvers (`qr_pivoted_solve`, `qr_pivoted_solve_mat`, `QrPivotedSolveResult`, `QrPivotedSolveMatResult`).
  - Divide-and-conquer SVD minimum-2-norm least-squares solvers (`gelsd`, `gelsd_mat`, `GelsdResult`, `GelsdMatResult`) reusing `gesvd(SvdJob::Thin)` with GPU singular-value filtering (**1.71×–1.96× faster than `cuSOLVER gesvd+gemv`** in `f64`).
- **Verification & Scaled Benchmarks (`tests/tier7.rs`, `benches/tier7.rs`, `benches/tier7_cuda_baseline.cpp`)**
  - Full integration test coverage across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU-WGSL (`f32`), plus scaled head-to-head benchmarks against native CUDA 12.8 (`cuBLAS`, `cuSPARSE`, `cuSOLVER`, `cuDSS 0.7.0`) on `BA-320x16K`/`BA-800x40K`, `200K×80K` `LSQR`/`LSMR`, `400²` `FGMRES`/`IDR(s)`/`FCG`, `4096×2048` `geqp3`, `2048×1024` `gelsd`, and `n = 8192` / `256²` / `24³` mixed-precision IR.

---

## Tier 8 — Algebraic Multigrid (AMG) & Block-Sparse (`BSR`) Preconditioners [Implemented]

Delivers mesh-independent $O(N)$ iterative convergence for large 2D/3D elliptic PDEs, structural mechanics, elasticity, and multi-DOF FEM discretizations across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL (`wgpu`):

- **GPU-Native Smoothers & Parallel Graph Coloring (`src/smoothers.rs`)**
  - `gpu_graph_coloring` (`GraphColoring`): deterministic GPU Jones–Plassmann–Luby parallel multi-coloring using a portable pure-`u32` hash priority and zero float atomics (colors `512²` 2D Poisson in `2.03 ms` CUDA / `2.67 ms` SPIR-V / `3.16 ms` WGSL).
  - `L1JacobiSmoother`: unconditionally convergent $\ell_1$-Jacobi smoother (`D_{\ell_1,i} = |a_{ii}| + \sum_{j \ne i} |a_{ij}|`) with `refactorize` and zero-sync `Smoother` / `Preconditioner` application (`15 µs` `f64` / `11 µs` `f32` on `512²`).
  - `ChebyshevSmoother` & `estimate_spectral_radius`: 100% SpMV-based degree-$k$ Chebyshev polynomial smoother with GPU power-iteration spectral-radius estimation on $D^{-1} A$ (zero triangular solve bottlenecks, `65 µs` `f64` / `41 µs` `f32` on `512²`).
  - `MulticolorGsSmoother`: parallel multicolored forward/backward/symmetric Gauss–Seidel and SOR sweeps (`SweepDirection::{Forward, Backward, Symmetric}`) executing one independent GPU launch per color class (`97 µs` `f64` symmetric sweep on `512²`).
- **Smoothed-Aggregation & Classical PMIS Algebraic Multigrid (`src/amg.rs`)**
  - `AmgPreconditioner<R, F>` (`AmgConfig`, `Coarsening::{SmoothedAggregation, ClassicalPmis}`, `CycleType::{V, W, K}`, `SmootherKind::{Chebyshev, L1Jacobi, MulticolorGs}`, `CoarseSolverKind::{DenseCholesky, SparseCholesky, DenseLu}`, `AmgHierarchyStats`):
    - GPU strength-of-connection filtering, parallel MIS-2 greedy aggregation (`SmoothedAggregation`) and Luby/PMIS C/F splitting (`ClassicalPmis`), tentative & Jacobi-smoothed prolongators $P = (I - \omega D^{-1} A) T$, Galerkin triple-product coarse operators $A_c = P^T A P$ reusing `csr_spgemm` + `csr_transpose`, V/W/K-cycle traversal, and exact coarse-level solves via `DenseCholesky`, `SparseCholesky`, or `DenseLu`.
    - Pattern-reusing `refactorize` rebuilding coarse operators, smoothers, and coarse factorizations for nonlinear/time-stepping loops (`11.66 ms` on `768²` `f64`, `8.99 ms` `f32`).
    - Achieves mesh-independent $O(N)$ PCG convergence (`12 → 12 → 14` iters `f64`, `6 → 6 → 6` `f32` across `256² → 512² → 768²`, `oc = 1.34`), beating `cuSPARSE IC(0)-PCG` solve by **264×–304×** on 2D `512²`/`768²` `f64` (`10.62 ms` vs `3,230 ms`) and beating `cuDSS 0.7.0` factor+solve by **20.4×** on 3D `64³` `f64` (`33.1 ms` setup+solve vs `675 ms` factor+solve; **75.7×** end-to-end).
- **BSR Algebra & Preconditioner Completeness (`src/bsr.rs`)**
  - `bsr_spmm` ($C \leftarrow \alpha \operatorname{op}(A) B + \beta C$): block-tiled GPU BSR SpMM beating `cuSPARSE bsrmm` by **1.05×–1.44× in `f64`** (up to `557 GFLOP/s`) and **1.70×–2.47× in `f32`** (up to **`2.46 TFLOP/s`** CUDA, **`1.78 TFLOP/s`** SPIR-V, and **`1.37 TFLOP/s`** WGSL).
  - `BsrTriangularAnalysis` + `bsr_sptrsv`: level-scheduled GPU BSR triangular solve with register-resident `b = 3, 4` fast paths and arbitrary block size fallback (`Lower`/`Upper`, `NonUnit`/`Unit`, zero atomics).
  - `BsrIc0Preconditioner` & `BsrIlu0Preconditioner`: level-scheduled GPU block incomplete Cholesky (`BSR-IC(0)`) and block incomplete LU (`BSR-ILU(0)`) preconditioners with cached diagonal-block factorizations/inverses, `refactorize`, and zero-sync `Preconditioner` application.
  - `BsrSpgemmPlan` + `bsr_spgemm` + `bsr_gram`: two-phase hash-based GPU BSR×BSR sparse matrix multiplication ($C = A B$) and normal equations ($A^T A$) with reusable symbolic plans (`0.093 ms` numeric `b=3` `128²` `f64` / `0.075 ms` `f32`).
- **Verification & Scaled Benchmarks (`tests/tier8.rs`, `benches/tier8.rs`, `benches/tier8_cuda_baseline.cpp`)**
  - Full integration test coverage across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU-WGSL (`f32`), plus head-to-head benchmarks against native CUDA 12.8 (`cuSPARSE` `bsrmm`/`bsrsv2`/`bsric02`/`bsrilu02`/`csric02` + `cuDSS 0.7.0`).

---

## Tier 9 — Sparse Iterative Eigensolvers & Truncated / Randomized SVD [Implemented]

Extends spectral and low-rank decompositions from dense matrices to large-scale sparse and matrix-free operators with BLAS-3 block `apply_mat` / `apply_transpose_mat` acceleration across CUDA, Vulkan SPIR-V, and WebGPU/WGSL:

- **Shared Spectral Infrastructure (`src/spectral_common.rs`, `src/traits.rs`, `src/blas3.rs`)**
  - Unified `EigenTarget`, `NonSymEigenTarget`, `SparseEigenResult`, and `NonSymEigenResult` (LAPACK `dgeev` real/imag conjugate-pair column packing), BLAS-3 `LinearOperator::apply_mat` / `RectangularOperator::apply_mat` / `Preconditioner::apply_mat` across `CsrMatrix`, `CsrTransposePair`, `BsrMatrix`, `DenseMatrix`, `JacobiPreconditioner`, `AmgPreconditioner`, and `IdentityPreconditioner`.
  - Pure-`u32` GPU Box–Muller Gaussian PRNG (WebGPU/WGSL & Vulkan SPIR-V `f64`-safe), fused GPU block-residual & column-norm reductions, BLAS-3 **Cholesky-QR2** tall-skinny orthonormalization (`thin_qr_orthonormalize_host_r`, with automatic Householder `geqrf`+`ormqr` fallback and 128-slice Split-K Gram GEMMs), plus host `f64` EISPACK `tred2`/`tql2` symmetric eigensolver, Francis double-shift real Schur decomposition with exact `1×1`/`2×2` Sylvester block reordering, and Hestenes one-sided Jacobi small SVD (`cpu_small_svd`).
- **Preconditioned Block Eigensolver (`LOBPCG`, `src/lobpcg.rs`)**
  - Standard ($Ax = \lambda x$) and generalized ($Ax = \lambda Bx$, $B$ SPD) symmetric sparse eigensolver (`lobpcg_solve`, `lobpcg_solve_generalized`, `LobpcgConfig`) working with arbitrary `LinearOperator` and `Preconditioner` implementations (including `AmgPreconditioner` and `JacobiPreconditioner`), featuring contiguous `[X, W, P]` single-GEMM subspace projections, adaptive SVQB $B$-orthonormalization, soft locking, and zero `B`-copy fast paths when $B = I$.
  - Achieves mesh-independent convergence with `AmgPreconditioner` (`17 → 18` iters `f64`, `7 → 7` iters `f32` across `2D 256² → 512²` / `262K` DOFs), beating `cuSPARSE LOBPCG+IC(0)` by **42.7× in `f64`** (`117.59 ms` vs `5,020 ms`) and **48.3× in `f32`** (`14.88 ms` vs `718.8 ms`, **27.3× even on WebGPU/WGSL**) on `2D 256²`, and by **3.59× `f64` / 4.48× `f32`** on `3D 48³`.
- **Krylov Spectral Solvers — ARPACK / SLEPc Parity (`src/krylov_eigen.rs`)**
  - **Thick-Restart Lanczos** (`lanczos_eig`, `lanczos_eig_b_inner`, `LanczosConfig`, Wu–Simon 2000) supporting all four `EigenTarget`s and $B$-inner-product operators, with double-buffered GPU Krylov bases and single-sync GPU-accumulated CGS2 full reorthogonalization — beating native `cuSPARSE+cuBLAS` across all 5 `f32` workloads (**1.19×–1.95×**) and on `2D 256²` LA/SA & `3D 48³` SA in `f64` (**1.15×–1.32×**).
  - **Krylov–Schur / Implicitly Restarted Arnoldi** (`arnoldi_eig`, `ArnoldiConfig`, Stewart 2001) supporting all five `NonSymEigenTarget`s (`LM`, `SM`, `LR`, `SR`, `LI`) with unconditionally backward-stable real-Schur restarts and conjugate-pair preservation (`42.2 ms` `f64` / `28.8 ms` `f32` on `2D 128²`, `126.3 ms` `f64` / `62.5 ms` `f32` on `2D 256²`).
- **Shift-and-Invert Spectral Transformation (`src/shift_invert.rs`)**
  - `ShiftInvertSymOperator` + `shift_invert_sym_eig` (reusing GPU `SparseLdlt` on $A - \sigma B$ with exact Sylvester `Inertia` eigenvalue counting + $B$-inner-product Lanczos) and `ShiftInvertNonSymOperator` + `shift_invert_nonsym_eig` (reusing GPU `SparseLu` + Krylov–Schur Arnoldi).
  - Beats `cuDSS 0.7.0` factorization by **1.78×–2.34×** (`f64` & `f32`) and end-to-end interior eigenpair solve by **1.17×–1.60×** across `2D 128²`, `2D 256²`, and `3D 24³` (`max_res ≤ 1.4e-12` in `f64`, with `2×` faster factorization than `cuDSS 0.7.0` even on Vulkan SPIR-V and WebGPU/WGSL).
- **Randomized & Truncated SVD — Halko–Martinsson–Tropp (`src/rsvd.rs`)**
  - `rsvd_csr`, `rsvd_csr_pair`, `rsvd_dense`, and matrix-free `rsvd_operator` (`RsvdConfig`, `TruncatedSvdResult`) for both tall and wide matrices using GPU Gaussian sketching, BLAS-3 `csr_spmm`/`gemm` power iteration, Cholesky-QR2 stabilization, `f64` CPU one-sided Jacobi small SVD (`l ≤ 128`, GPU `gesvd` fallback for `l > 128`), and direct `Vt = Vt_hat * Q_B^T` lifting.
  - Beats native `cuSPARSE+cuSOLVER` sparse `rSVD` (`100K×40K`, `1.6M` nnz, `q=2`) by **2.93×–3.36× in `f64`** (`12.11 / 19.54 ms` vs `35.51 / 65.64 ms`) and **2.10×–2.11× in `f32`** (`5.98 / 10.37 ms` vs `12.60 / 21.75 ms`, **1.74×–1.76× faster even on WGSL**); dense `4096×2048` `f64` (`k=32`) reaches `13.65 ms` (`309.8 GFLOP/s`), **1.09× faster** than `cuBLAS+cuSOLVER` and **102× faster** than full `cuSOLVER gesvd`.
- **Verification & Scaled Benchmarks (`tests/tier9.rs`, `benches/tier9.rs`, `benches/tier9_cuda_baseline.cpp`)**
  - Full 3-backend integration test coverage (30/30 passing across CUDA `f32`/`f64`, WGPU-SPIRV `f32`/`f64`, and WGPU-WGSL `f32`), plus scaled head-to-head benchmarks against native CUDA 12.8 (`cuBLAS` + `cuSPARSE` + `cuSOLVER` + `cuDSS 0.7.0`).

---

## Tier 10 — Sparse Robustness, Equilibration & Asynchronous GPU Preconditioners [Implemented]

Hardens sparse direct and preconditioned iterative solvers on ill-conditioned, poorly scaled, zero-diagonal, and high-frequency refactorization workloads (circuit simulation, CFD, interior-point KKT systems) across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL (`wgpu`):

- **Bandwidth & Parallel Coloring Orderings (`src/ordering.rs`, `src/smoothers.rs`)**
  - `Ordering::Rcm`, `rcm_order`, `rcm_order_csr`, and `csr_bandwidth_and_profile`: George–Liu pseudo-peripheral root finder + Reverse Cuthill–McKee traversal reducing randomly scrambled `2D 256²` bandwidth by **254.4×** (`65,135 → 256`, `127.6×` profile) and `3D 48³` bandwidth by **63.1×** (`110,489 → 1,752`, `32.2×` profile).
  - `multicolor_order` (`GraphColoring::ordering`), GPU `csr_permute`, and GPU `csr_permute_symmetric` (pure-`u32`, zero atomics), wired across `SymbolicCholesky`, `SparseLdlt`, `SparseLu`, `SparseQr`, and `capi` (`LS_ORDERING_RCM = 4`).
- **MC64 Weighted Bipartite Matching & GPU Equilibration (`src/equilibration.rs`, `src/sparse_lu.rs`, `src/sparse_ldlt.rs`)**
  - `mc64_matching` / `mc64_matching_csr` (`Mc64Result`): Duff–Koster `MC64` Option-5 shortest-augmenting-path maximum-product bipartite matching with dual variables ($|e^{u_i} a_{i,\sigma(i)} e^{v_{\sigma(i)}}| = 1$, off-diagonals $\le 1$).
  - `equilibrate_csr` (`EquilibrationMethod::{None, RuizInf, RuizL2, SinkhornL1, Mc64, Mc64Ruiz}`, `EquilibrationConfig`, `EquilibrationResult`): 100% GPU iterative Ruiz ($\ell_\infty$/$\ell_2$) and Sinkhorn ($\ell_1$) equilibration (`2.86 ms` `f64` / `1.38 ms` `f32` on `2D 512²` / `262K` rows, `1.31M` nnz, 7 iters to `0.0002` imbalance), with symmetric $D_s A D_s$ preservation for SPD/indefinite systems.
  - Integrated into `SparseLu` (`SparseLuConfig::equilibration`, fusing MC64 row permutation $Q_r$ + GPU scaling in `factorize`/`solve`/`solve_op`/`solve_mat`/`solve_mat_op`) and `SparseLdlt` (`LdltConfig::equilibration`, preserving exact Sylvester `Inertia`): beats `cuDSS 0.7.0` end-to-end by **1.56× (`f64`) / 1.68× (`f32`)** on zero-diagonal ill-scaled `2D 128²` (`10^10` span) and by **1.93× (`f64`) / 2.31× (`f32`)** with **5.2×–11.6× tighter residuals** on ill-scaled indefinite `KKT-96²`.
- **Chow–Patel Asynchronous Fixed-Point GPU Incomplete Factorizations (`src/par_ilu.rs`)**
  - `ParIc0Preconditioner<R, F>` and `ParIlu0Preconditioner<R, F>` (`ParIluConfig`, `ParIluApplyMode::{ExactSpTrsv, JacobiIter { sweeps }}`, `nonlinear_residual`): zero-wavefront GPU fixed-point `ParIC(0)` / `ParILU(0)` sweeps with zero-alloc `refactorize`, optional `Ordering` (including `multicolor_order` fused into `LevelPackedTriangular`), and pure-SpMV `JacobiIter` triangular apply.
  - Achieves **11.0×–13.1× faster `IC(0)` refactorization** (`0.169 ms` `f64` / `0.078 ms` `f32` vs `1.945 / 1.024 ms`) and **8.06×–10.5× faster `ILU(0)` refactorization** (`0.152 ms` `f64` / `0.104 ms` `f32` vs `1.225 / 1.097 ms`) than `cuSPARSE csric02`/`csrilu02` on `2D 256²`; with `JacobiIter(4)` apply, beats `cuSPARSE IC(0)-PCG` solve by **39.1× (`f64`) / 18.7× (`f32`)** (`14.94 / 8.30 ms` vs `583.9 / 155.3 ms`).
- **Fill-Level & Threshold Incomplete Factorizations (`src/ilu_fill.rs`)**
  - `IckPreconditioner<R, F>` (`IckConfig`) and `IlukPreconditioner<R, F>` (`IlukConfig`): exact Saad symbolic `IC(k)` / `ILU(k)` fill-level analysis paired with either exact GPU wavefront factorization OR `use_par_factor: true` Chow–Patel async factorization (`0.192 ms` `f64` / `0.136 ms` `f32` `ILU(1)` refactorize — **14.4×–17.1× faster** than exact wavefront `ILU(1)` and **6.38×–8.07× faster** than `cuSPARSE ILU(0)`), zero-alloc `refactorize`, and fused permutation `LevelPackedTriangular` apply.
  - `IlutPreconditioner<R, F>` (`IlutConfig`): Saad dual-threshold `ILUT(p, τ)` in `f64` with $O(\text{nnz})$ sparse accumulator, optional `Ordering` and `EquilibrationMethod` (fusing MC64 $Q_r$ + symmetric $P$), cutting `2D 256²` convection-diffusion GMRES iterations by **7.1×** (`163 → 23` in `f64`, `80 → 16` in `f32`).
- **Sparse Approximate Inverse Preconditioners (`src/spai.rs`)**
  - `SpaiPreconditioner<R, F>` (`SpaiConfig`, `SpaiPattern::{SparsityOfA, PowerOfA(p), Adaptive { max_nnz_per_row, residual_tol }}`): GPU-native Left-SPAI via `CsrTransposePlan` + `CsrSpgemmPlan` ($H = A A^T$) + warp-parallel SMEM batched Cholesky (`s ≤ 36`, automatic `f64` Householder QR fallback for hub rows), zero-alloc GPU `refactorize`, and single-`csr_spmv` `apply` / single-`csr_spmm` `apply_mat` (`12–13 µs` per apply on `2D 256²`, beating `cuSPARSE IC(0)-PCG` by **44.1× `f64` / 27.1× `f32`** and `cuSPARSE ILU(0)-GMRES` by **8.53× `f64` / 4.51× `f32`**).
  - `AinvPreconditioner<R, F>` (`AinvConfig`): Benzi–Cullum–Tůma breakdown-free stabilized SPD `SAINV` ($M = Z D^{-1} Z^T$, $d_j = z_j^T A z_j > 0$, works in `PCG` and block `LOBPCG`) and nonsymmetric `AINV` ($M = Z D^{-1} W^T$) applying in 2 `csr_spmv` / `csr_spmm` launches (`29.3×–29.6×` faster SPD `PCG` and `11.0×–11.7×` faster nonsymmetric `GMRES` than `cuSPARSE` on `2D 256²`).
- **Verification & Scaled Benchmarks (`tests/tier10.rs`, `benches/tier10.rs`, `benches/tier10_cuda_baseline.cpp`)**
  - Full 3-backend integration test coverage (25/25 passing across CUDA `f32`/`f64`, WGPU-SPIRV `f32`/`f64`, and WGPU-WGSL `f32`), plus scaled head-to-head benchmarks against native CUDA 12.8 (`cuSPARSE csric02`/`csrilu02` + `SpSV` and `cuDSS 0.7.0`).

---

## Tier 11 — Dense LAPACK, Rank Updates & Variable-Batched Completeness [Implemented]

Closes the remaining dense LAPACK and batched linear algebra gaps for control theory, robotics, physics simulation, active-set optimization, and general `cuSOLVER` parity across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL (`wgpu`):

- **Non-Symmetric Dense Eigensolver (`geev`), Real Schur (`gees`) & Hessenberg (`gehrd` / `orghr`) (`src/geev.rs`)**
  - Blocked GPU Householder Hessenberg reduction (`gehrd`, `HessenbergResult`, `NB = 32` compact-WY `Y`/`T` panel + BLAS-3 trailing `gemm`) and orthogonal factor materialization (`orghr`).
  - Real Schur decomposition (`gees`, `SchurResult`, `SchurOrder`, exact `1×1`/`2×2` Sylvester block reordering) and general non-symmetric eigensolver (`geev`, `GeevResult`, `EigVecSide::{None, Vectors}`, Parlett–Reinsch radix-2 balancing `dgebal`/`dgebak`, blocked CPU `dlahr2` fast path for `n < 768`, tightly-packed multi-shift Francis QR with Aggressive Early Deflation (`dlaqr3`/`dlaqr5`), and parallel real-Schur right/left eigenvector solver `dtrevc3`).
  - Beats native `cuSOLVER cusolverDnXgeev` on eigenvalue-only `n = 256` by **1.89× in `f64`** (`24.30 ms` vs `46.02 ms`) and **1.21× in `f32`** (`18.95 ms` vs `22.86 ms`, beating `cuSOLVER` even on Vulkan SPIR-V and WebGPU/WGSL).
- **Blocked Dense Symmetric Indefinite Factorization (`sytrf` / `sytrs` / `DenseLdlt`, `src/sytrf.rs`)**
  - Blocked dense Bunch–Kaufman $L D L^T$ / $U D U^T$ (`sytrf`, `sytrs`, `sytrs_vec`, `sytrf_solve`, `sytrf_solve_mat`, `DenseLdlt`, `SytrfPivots`, `SytrfResult`, implementing `DirectSolver`) with `Uplo::{Lower, Upper}`, $1{\times}1$/$2{\times}2$ pivoting (`NB = 64`), BLAS-3 `gemm_submatrix` trailing updates, and exact Sylvester `Inertia` reporting.
  - Beats native `cuSOLVER cusolverDn{D,S}sytrf` across all tested sizes (`n = 512, 1024, 2048`): **1.39×–2.29× faster in `f64`** (`4.37 / 13.18 / 35.15 ms` vs `10.02 / 21.83 / 49.01 ms`, `sytrs` up to **1.89× faster**) and **2.03×–4.48× faster in `f32`** (`2.07 / 6.99 / 18.32 ms` vs `9.27 / 18.55 / 37.28 ms`; even WebGPU/WGSL beats `cuSOLVER` by **1.70×–3.71×**).
- **Low-Rank Cholesky & QR Updates/Downdates (`src/rank_updates.rs`)**
  - Fused register-resident GPU rank-1 and rank-$k$ (`kb = 8`) Cholesky updates and hyperbolic downdates (`cholupdate`, `cholupdate_rank_k`, `UpdateSign::{Add, Sub}`, `Uplo::{Lower, Upper}`) achieving **2.90× speedup over full `potrf`** (`2.745 ms` vs `7.949 ms` at `n = 2048` `f64`) and **2.72× faster than native `cuSOLVER dpotrf`**.
  - GPU Givens-rotation QR updates (`qrupdate_rank1`, `qr_insert_col`, `qr_delete_col`, `qr_append_row`, `qr_delete_row`) delivering **8.67× (`f64`) / 5.23× (`f32`) speedup** for rank-1 QR updates and **33.2× (`f64`) / 22.7× (`f32`) speedup** for column insertion over full `geqrf` at `n = 2048` (**24.5× / 8.69× faster than native `cuSOLVER geqrf`**).
- **Variable-Size Batched BLAS/LAPACK (`*_vbatched`) & Strided-Batched Spectral Solvers (`src/vbatched.rs`)**
  - `VariableBatchedMatrix<R, F>` with immutable `Arc`-shared heterogeneous per-batch `(m_i, n_i)` layouts, zero-upload cached tile/tier dispatch schedules, `32×32×16` register-blocked `gemm` with CTA-uniform quadrant pruning, `NB = 8` full-warp `col_tile = 32` SMEM-panel `trsm`, `NB = 4` Rectangular Full Packed SMEM `potrf` with Newton-refined `rsqrt` and single-warp `f64` diagonal factor, multi-tier SMEM + L2-panel `getrf` with overlapped scaling/pivot-scan, and WGSL-uniform GPU kernels (`gemm_vbatched`, `trsm_vbatched`, `potrf_vbatched`, `potrf_vbatched_device_status`, `potrs_vbatched`, `getrf_vbatched`, `getrf_vbatched_device_status`, `getrs_vbatched`, `geqrf_vbatched`, `ormqr_vbatched`, `qr_solve_vbatched`) — beating native CUDA 12.8 on **all 10/10 tested `1,000 × (4..64)` benchmarks** across both precisions: **2.15× (`gemm`)**, **1.52× (`trsm`)**, **1.44× (`potrf`)**, **2.81× (`getrf`)**, and **4.19× (`geqrf`) in `f64`**, and **1.76× (`gemm`)**, **1.20× (`trsm`)**, **1.91× (`potrf`)**, **1.20× (`getrf`)**, and **2.97× (`geqrf`) in `f32`**.
  - `syevd_strided_batched` and `gesvd_strided_batched` (`BatchedEigenResult`, `BatchedSvdResult`) combining closed-form Cardano / register-resident tiny kernels (`n <= 4`) with 2D-CTA `(kt_dim, num_pairs)` Brent–Luk round-robin SMEM Jacobi kernels (`5 <= n <= 32`, bank-conflict-free `max_n + 1` stride, WGSL-uniform early sweep skip) and large-block fallback — beating native `cuSOLVER gesvdjBatched` on **7/8 tested `(f64/f32) × (3×3..32×32)` configs by 1.12×–233×** and beating `cuSOLVER syevjBatched` by **1.40×–19.4×** on `3×3` and `8×8`.
- **Verification & Scaled Benchmarks (`tests/tier11.rs`, `benches/tier11.rs`, `benches/tier11_cuda_baseline.cpp`)**
  - Full 3-backend integration test coverage (25/25 passing across CUDA `f32`/`f64`, WGPU-SPIRV `f32`/`f64`, and WGPU-WGSL `f32`), plus head-to-head benchmarks against native CUDA 12.8 (`cuBLAS`, `cuSOLVER` `Xgeev`/`sytrf`/`potrf`/`geqrf`/`XsyevjBatched`/`gesvdjBatched`).

---

## Tier 12 — Complex Arithmetic (`Complex<f32>` / `Complex<f64>`) [Implemented]

Adds first-class split-real/imag (SoA) complex, Hermitian, and complex-symmetric support for electromagnetics/RF, acoustics, Helmholtz/frequency-domain FEM/BEM, signal processing, and quantum chemistry/DFT across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL (`wgpu`):

- **Core Complex Containers, BLAS L1–L3 & Sparse Algebra (`src/complex.rs`, `src/context.rs`)**
  - `Complex<F>` host scalar (`#[repr(C)]`, arithmetic operators, `conj`, `norm_sqr`, `norm`, Smith-safe `inv`/`div`), `ComplexOp::{NoTrans, Trans, ConjTrans}`, `ComplexSymmetry::{Hermitian, Symmetric}`, `ComplexDeviceVec<R, F>`, `ComplexDenseMatrix<R, F>`, `ComplexCsrMatrix<R, F>` (split `(re, im)` SoA buffers for 100% coalesced GPU loads and direct Tier-2 BLAS reuse), `ComplexDotScratch`, `ComplexLinearOperator`, `ComplexPreconditioner`, `ComplexDirectSolver`, and `GpuContext` convenience constructors.
  - Complex BLAS L1–L3: zero-sync `zdot_into_with_scratch` / `znrm2_sq_into_with_scratch`, `zdotc` (sesquilinear $x^H y$), `zdotu` (bilinear $x^T y$), `znrm2`, `zscal`, `zdscal`, `zaxpy`, `zaxpby`, `zconj`, `ziamax`, fused complex `zgemv`, `ztrsv`, 3M Gauss-multiplied `zgemm` (**915.0 GF/s `f64` CUDA / 919.0 GF/s SPIR-V — 1.42×–1.43× faster than `cuBLAS Zgemm`**; **23.05 TF/s `f32` CUDA / 23.60 TF/s SPIR-V / 19.01 TF/s WGSL**), `zherk` (**1.23× / 1.13× faster than `cuBLAS Zherk` in `f64`** across CUDA and SPIR-V; **0.99×** parity in `f32`), `zsyrk`, and register-buffered SMEM `32×8` + recursive divide-and-conquer `ztrsm` (**551.3 GF/s `f64` — 1.07× faster than `cuBLAS Ztrsm`**; all 24 `Side × Uplo × ComplexOp × Diag` combinations).
  - Complex Sparse Algebra: `zcsr_spmv` (**414.3 GB/s `f64` — 1.38× faster than `cuSPARSE`**, **1.00× parity in `f32`**), `zcsr_spmv_op` (`NoTrans` / `Trans` / `ConjTrans`), `zcsr_spmm` (**2.65× faster than `cuSPARSE` in `f64`** on CUDA and **2.00× faster on SPIR-V**), and `ComplexLevelPackedTriangular` SMEM circular ring-buffer wavefront `zcsr_sptrsv` (`solve_pair` with fused `gather_complex_perm`).
- **Complex Dense Direct Solvers (`src/complex_dense.rs`)**
  - Two-level macro-blocked zero-sync Hermitian Positive-Definite Cholesky (`zpotrf`, `zpotrs`, `zpotrs_vec`, `ComplexDenseCholesky`, `Uplo::{Lower, Upper}`, padded `32×33` SMEM `zpotf2_panel_kernel` reaching **567.2 GF/s `f64` / 5.77–6.90 TF/s `f32`** at `4096²` — **0.92×** of `cuSOLVER Zpotrf`), **Multi-CTA Complex CALU** (`zgetrf`, `zgetrs`, `zgetrs_vec`, `zlu_solve`, `zlu_solve_mat`, `ComplexDenseLu`, `NoTrans`/`Trans`/`ConjTrans` with `ib = 16` tournament pivoting, fused `zcalu_trsm_and_laswp_kernel`, and macro-blocked trailing `zgemm` — **275.5 ms / 665.1 GF/s CUDA & 280.4 ms / 653.5 GF/s SPIR-V at `4096²`, beating `cuSOLVER Zgetrf` by 1.20× / 1.18×**), and **Multi-CTA Complex TSQR** (`zgeqrf`, `zunmqr`/`zormqr`, `zqr_solve`, `zqr_solve_mat`, `ComplexDenseQr` with `P* = round(sqrt(pm / cb))` parallel CTA blocks, `plane_sum` warp reductions, 5-stage Householder reconstruction, `zherk` Gram matrix, fused SMEM `zlarfb` apply, and up to 4-subpanel compact-WY merging — **435.3 GF/s `f64` / 3.40 TF/s `f32`** at `4096²`).
- **Complex Spectral Solvers (`src/complex_spectral.rs`)**
  - Hermitian eigensolver `zheevd` (`ComplexEigenResult`), generalized Hermitian-definite eigensolver `zhegvd` (all 3 `GenEigType` formulations), and complex thin/full SVD `zgesvd` (`ComplexSvdResult`, **87.58 ms vs 121.96 ms at `512²` (1.39×)** and **337.17 ms vs 488.65 ms `f64` (1.45× CUDA / 1.43× SPIR-V)** + **102.76 ms vs 115.81 ms `f32` (1.13×)** at `1024²` vs `cuSOLVER`) using preallocated reduction workspaces, fused single-CTA `zlatrd`/`zlabrd` kernels, `stedc`, and GPU compact-WY back-transformation.
- **Complex Sparse Direct Solvers (`src/complex_sparse.rs`)**
  - 100% GPU-resident level-batched SMEM solvers with preallocated solve workspaces and BLAS-3 off-diagonal cutoffs: `ComplexSparseCholesky` ($L L^H$ with conjugate-aware CSR scatter and fused parent contribution-block scatter — `7.99/3.89 ms` factor on `10K`, `50.54/18.48 ms` on 3D `24³`), GPU-resident `ComplexSparseLdlt` supporting **both** `ComplexSymmetry::Hermitian` ($L D L^H$ with batched Bunch–Kaufman $1{\times}1$/$2{\times}2$ pivoting, SMEM pivot-column cache, and exact GPU atomic `Inertia` — `7.12/3.28 ms` on `4K`, `16.78/7.27 ms` on `16.4K`, `18.20/9.31 ms` on 3D `16³`) **and** `ComplexSymmetry::Symmetric` ($L D L^T$ for Helmholtz/EM/acoustics — `9.54/3.94 ms` on `4K`, `20.84/9.92 ms` SPIR-V on `16.4K`), `ComplexSparseLu` (`13.55/6.98 ms` on `10K`, `48.74/19.49 ms` on 3D `20³`, `NoTrans`/`Trans`/`ConjTrans`), and `ComplexSparseQr` (square and overdetermined rectangular sparse least-squares with `64×4`-group small-front kernels, preallocated `ZgeqrfWorkspace`, and fused parent CB scatter/RHS propagation).
- **Complex Preconditioners & Complex Krylov Solvers (`src/complex_krylov.rs`)**
  - GPU preconditioners: `ComplexIdentityPreconditioner`, `ComplexJacobiPreconditioner`, and SMEM ring-buffer wavefront `ComplexIc0Preconditioner` / `ComplexIlu0Preconditioner` (`solve_pair` in 5 launches/apply, zero per-apply allocations or storage fences).
  - Iterative solvers (workspace-reusable structs + convenience functions): zero-sync GPU-resident `ComplexPcgSolver`/`zpcg_solve` (Hermitian SPD), contiguous-basis BLAS-2 CGS2 `ComplexGmresSolver`/`zgmres_solve` (1 sync per Arnoldi step with complex Givens rotations), fused-kernel `ComplexBiCgStabSolver`/`zbicgstab_solve` (general non-Hermitian), `ComplexMinresSolver`/`zminres_solve` (Hermitian indefinite), and specialized **complex-symmetric** ($A = A^T \ne A^H$) zero-sync GPU-resident `ComplexCocgSolver`/`zcocg_solve` (van der Vorst–Melissen COCG using `zdotu`) and `ComplexCsymSolver`/`zcsym_solve` (Bunse-Gerstner–Stöver CSYM tridiagonalization).
- **Verification & Benchmarks (`tests/tier12.rs`, `benches/tier12.rs`, `benches/scale_tier12.rs`, `benches/tier12_cuda_baseline.cpp`, `benches/scale_tier12_cuda_baseline.cpp`)**
  - Full 3-backend integration test coverage (25/25 passing across CUDA `f32`/`f64`, WGPU-SPIRV `f32`/`f64`, and WGPU-WGSL `f32`, including `768×768` and `1600×64` multi-CTA CALU/TSQR tests), plus both standard and scaled-up out-of-L2 (`4096²` BLAS-3/dense, `262K`-DOF 2D/3D sparse, `1024²` spectral, 2D/3D ND sparse direct, `65.5K` Krylov) head-to-head benchmarks against native CUDA 12.8 (`cuBLAS` + `cuSPARSE` + `cuSOLVER` + `cuDSS 0.7.0`).

---

## Tier 13 — Matrix Functions, 64-bit Scale & Zero-Copy Systems Interop [Implemented]

Expands `libresparse` into exponential integrators, billion-nonzero graphs, zero-copy GPU library integration, and 100% C99 ABI parity across all thirteen tiers on CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL (`wgpu`):

- **Matrix Functions & Sparse Krylov Actions (`src/matfun.rs`)**
  - **Dense Matrix Exponential (`expm`, `zexpm`)**: Higham (2005/2009) scaling-and-squaring diagonal Padé approximants ($[3/3], [5/5], [7/7], [9/9], [13/13]$ with exact normalized coefficients $b_k / b_0$ avoiding `f32` overflow), fused GPU linear-combination kernels, `getrf`/`getrs` / `zgetrf`/`zgetrs` solves, and repeated BLAS-3 squaring — beating native `cuBLAS + cuSOLVER` at `n = 512` `f64` (**7.602 ms vs 7.866 ms, 1.03×**).
  - **Principal Matrix Square Root (`sqrtm`, `zsqrtm`, `SqrtmConfig`, `SqrtmResult`)**: Product-form Denman–Beavers iteration with determinantal/Frobenius scaling (`Y_k`, `Z_k`, `M_k`) and GPU Frobenius convergence check via `block_reduce_sum`, converging in `3–5` iterations to machine precision (`f32`/`f64`, real & complex).
  - **Polar Decomposition (`polar`, `PolarConfig`, `PolarResult`)**: Nakatsukasa–Bai–Gygi QR-based Dynamically Weighted Halley (QDWH) iteration (`A = U H`, $U^T U = I$, $H$ symmetric PSD) for square and tall ($m \ge n$) matrices, dynamically switching from `geqrf` to Cholesky (`potrf` + `trsm`) once $L_k \ge 1/\sqrt{100}$ — beating `cuSOLVER gesvd` by **2.15×–2.71× in `f64`** (`8.80 / 10.84 ms` vs `23.84 / 23.30 ms`, **1.83×–2.26× faster even on Vulkan SPIR-V**) and **3.83×–3.97× in `f32`** (`2.69 / 3.08 ms` vs `10.68 / 11.81 ms`, **2.35×–2.42× faster even on WebGPU/WGSL**).
  - **Sparse & Matrix-Free Krylov Exponential Actions (`expmv`, `expmv_symmetric`, `zexpmv`, `ExpmvConfig`, `ExpmvResult`)**: Adaptive-substep Sidje-style Krylov projection ($y = e^{tA} v$) via Arnoldi (`expmv`), symmetric Lanczos (`expmv_symmetric`), and complex Arnoldi (`zexpmv` for Schrödinger propagators $e^{-itH}\psi$) with double-pass CGS2 reorthogonalization and `f64` Padé-13 small-subspace evaluation, working seamlessly with `CsrMatrix`, `CsrMatrix64`, `ComplexCsrMatrix`, and arbitrary `LinearOperator` / `ComplexLinearOperator`.
- **Full 64-Bit Index (`i64`) Sparse Pipeline & Direct Solvers (`src/types.rs`, `src/csr64.rs`)**
  - Extended `CsrMatrix64<R, F>` with `from_csr32`, checked `to_csr32`, `from_coo_i64`, `update_values`, `to_host`, `LinearOperator`, and `RectangularOperator`.
  - Portable split-`u32` `(lo, hi)` GPU kernels (100% WebGPU/WGSL-safe with zero native 64-bit shader integer requirements): `csr_spmv_op_i64` (`NoTrans`/`Trans`), `csr_spmm_i64` (**1.88×–3.38× faster than `cuSPARSE CUSPARSE_INDEX_64I` in `f64`**, **1.16× faster even on Vulkan SPIR-V**, and **1.51× faster in `f32`**), `csr_transpose_i64`, `csr_geam_i64`, `csr_spgemm_i64` (supported end-to-end whereas **`cuSPARSE 12.8` `cusparseSpGEMM` rejects `CUSPARSE_INDEX_64I`**), and level-scheduled `CsrTriangularAnalysis64` + `csr_sptrsv_i64` (**1.09×–1.17× faster than `cuSPARSE SpSV 64I` in `f64`**).
  - Full 64-bit sparse direct solver wrappers sharing GPU value buffers with zero index-conversion overhead: `SparseCholesky64` (**1.00× parity** with 32-bit `SparseCholesky` across CUDA, Vulkan SPIR-V, and WGSL), `SparseLdlt64`, `SparseLu64`, and `SparseQr64` (both square and overdetermined least squares).
- **Zero-Copy External GPU Buffer Interop (`src/gpu_interop.rs`, `src/context.rs`)**
  - Backend-neutral `GpuBufferDesc` + `GpuBufferBackend`, zero-copy CUDA driver views (`CudaBufferView` exposing raw `CUdeviceptr`, `cuMemcpyDtoD_v2` D2D import/export via `vec_as_cuda_view`, `dense_as_cuda_view`, `csr_as_cuda_views`, `vec_from_cuda_ptr`, `vec_copy_to_cuda_ptr`, `dense_from_cuda_ptr`, `dense_copy_to_cuda_ptr`, `csr_from_cuda_ptrs`, plus `cuda_device_alloc`/`cuda_device_free` and thread-safe primary-context `ensure_context`), and WGPU/Vulkan interop (`GpuContext::wgpu_with_setup`, `GpuContext::from_wgpu_setup`, `WgpuBufferView` exposing `wgpu::Buffer` + Vulkan `VkBuffer` handle extraction, `vec_as_wgpu_view`, `dense_as_wgpu_view`, `vec_from_wgpu_buffer`, `vec_copy_to_wgpu_buffer`, `dense_from_wgpu_buffer`, `dense_copy_to_wgpu_buffer` with GPU-only same-slab scratch staging).
  - View export runs in constant **0.016–0.023 ms**, and zero-host-roundtrip D2D transfers sustain **395–509 GB/s on CUDA**, **390 GB/s on Vulkan SPIR-V**, and **420 GB/s on WebGPU/WGSL** (**187×–391× faster** than PCIe host round-trips at 61–122 MB).
- **Full C99 / C++11 ABI Parity (`capi/`, Tiers 1–13)**
  - Expanded [`capi/include/libresparse.h`](capi/include/libresparse.h) and `libresparse-capi` (`capi/src/{tier7_11,complex,tier13}.rs`) to 100% parity with Tiers 7–13: VBSR & `BlockSchurEliminator`, `LSQR`/`LSMR`/`FGMRES`/`IDR(s)`/`FCG`, `geqp3`/`gelsd`, mixed-precision IR, AMG & smoothers, BSR algebra/preconditioners, `LOBPCG`/Lanczos/Arnoldi/Shift-and-Invert/`rSVD`, RCM/MC64/Ruiz equilibration/`ParIC`/`ParILU`/`IC(k)`/`ILU(k)`/`ILUT`/`SPAI`/`AINV`, `geev`/`gees`/`sytrf`/`cholupdate`/`qrupdate`/`vbatched`/batched eigen & SVD, complete Tier 12 Complex stack, Tier 13 `expm`/`zexpm`/`sqrtm`/`zsqrtm`/`polar`/`expmv`/`zexpmv`, `CsrMatrix64` & 64-bit direct solvers, and zero-copy `ls_vec_get_cuda_ptr`/`ls_vec_from_cuda_ptr`/`ls_vec_copy_to_cuda_ptr` interop — verified under strict C99 `-Wall -Wextra -Werror -pedantic` and C++17 via CMake + `ctest` on both CUDA and Vulkan SPIR-V.
- **Verification & Benchmarks (`tests/tier13.rs`, `benches/tier13.rs`, `benches/tier13_cuda_baseline.cpp`)**
  - Full 3-backend integration test coverage (29/29 passing across CUDA `f32`/`f64`, WGPU-SPIRV `f32`/`f64`, and WGPU-WGSL `f32`), 100% C99/C++17 `ctest` pass, zero `clippy -D warnings` lints across all feature combinations, and head-to-head benchmarks against native CUDA 12.8 (`cuBLAS` + `cuSOLVER` + `cuSPARSE 64I` + `cuDSS 0.7.0 64I`).

---

## Tier 14 — Control Theory, Matrix Equations & Extended Matrix Functions [Implemented]

Brings full SLICOT / `scipy.linalg` / MATLAB Control Systems Toolbox & `M-M.E.S.S.` capability to `libresparse` across CUDA, Vulkan (`wgpu-spirv`), WebGPU/WGSL (`wgpu`), and the C99/C++11 ABI:

- **Dense Linear Matrix Equations (`src/mat_eq.rs`)**
  - **Continuous & Discrete Sylvester (`sylvester`, `dsylvester`)**: Bartels–Stewart real-Schur quasi-triangular block solvers for $A X + X B = C$ and $A X B + X = C$ supporting rectangular $m \times n$ solutions with $1{\times}1$/$2{\times}2$ ($4 \times 4$ Kronecker) diagonal blocks and GPU BLAS-3 back-transformation $X = U Y V^T$.
  - **Continuous & Discrete Lyapunov (`lyap`, `lyap_chol`, `dlyap`)**: Real-Schur Bartels–Stewart solver for $A X + X A^T + Q = 0$, **Hammarling (1982) Cholesky-factor Lyapunov solver** (`lyap_chol`) computing upper-triangular $R$ directly ($X = R^T R$) for $A (R^T R) + (R^T R) A^T + B B^T = 0$ without ever forming $B B^T$ (preserving half the condition number), and **Barraud discrete-time Lyapunov solver** (`dlyap`) for $A X A^T - X + Q = 0$.
- **Algebraic Riccati Equations (`src/riccati.rs`)**
  - **Continuous-Time ARE (`care`, `CareMethod::{Auto, Schur, SignFunction}`, `RiccatiConfig`, `RiccatiResult`)**: Solves $A^T X + X A - X B R^{-1} B^T X + Q = 0$ for the stabilizing symmetric solution $X$ and optimal LQR gain $K = R^{-1} B^T X$ via **Laub's $2n \times 2n$ Hamiltonian real Schur method** (exact `SchurOrder` left-half-plane ordering) for small/moderate systems, **100% GPU Roberts/Byers Matrix Sign Function** with determinantal scaling + GPU QR least-squares extraction (**6.30× faster** than Hamiltonian Schur at `n = 128 f64`, **0.92×** of native `cuBLAS + cuSOLVER` at `n = 256 f64` with `1.16e-15` residual), and optional **Kleinman–Newton Lyapunov polishing**.
  - **Discrete-Time ARE (`dare`)**: Solves $A^T X A - X - A^T X B (R + B^T X B)^{-1} B^T X A + Q = 0$ and LQR gain $K = (R + B^T X B)^{-1} B^T X A$ via the **100% GPU Structure-Preserving Doubling Algorithm (SDA)** (`getrf`/`getrs` + `gemm`), achieving quadratically convergent `2.0e-16`–`3.5e-16` residuals in 6 iterations at **1.00× parity** with native `cuBLAS + cuSOLVER` (`6.571 ms` vs `6.564 ms` at `n = 128 f64`, `0.94×` at `n = 256 f64`).
- **Extended Matrix Functions & Fréchet Derivatives (`src/matfun.rs`)**
  - **Principal Matrix Logarithm (`logm`, `zlogm`, `LogmConfig`, `LogmResult`, `ComplexLogmResult`)**: GPU inverse scaling-and-squaring via Denman–Beavers `sqrtm`/`zsqrtm` followed by partial-fraction **Gauss–Legendre Padé $[3/3]..[8/8]$** evaluation ($2^s \sum_j w_j (I + t_j X)^{-1} X$) for real and complex matrices.
  - **Arbitrary Real Matrix Power (`powm`, `zpowm`, `PowmConfig`, `PowmResult`, `ComplexPowmResult`)**: Computes $A^p$ for arbitrary real $p \in \mathbb{R}$ via exact binary exponentiation + `logm`/`expm` fractional splitting (with fast paths for integer powers, $p = -1$, and $p = \pm 0.5$).
  - **Fréchet Derivative of the Matrix Exponential (`expm_frechet`, `ExpmFrechetResult`)**: 100% GPU **Al-Mohy & Higham (2009) coupled Padé differentiation** computing $(e^A, L_{\exp}(A, E))$ while reusing a single `getrf` LU factorization for both solves — **beating native `cuBLAS + cuSOLVER` by 1.40× at `n = 128`** (`0.867 ms` vs `1.217 ms`) and **1.09× at `n = 512`** (`12.481 ms` vs `13.597 ms`) in `f64`.
- **Large-Scale Sparse Low-Rank Lyapunov & Sylvester Solvers (`src/sparse_lyap.rs`)**
  - **Extended Krylov Subspace Method (`lyap_low_rank_eksm`, `sylvester_low_rank_eksm`, `EksmConfig`, `LowRankLyapResult`, `LowRankSylvesterResult`)**: Interleaves $A^k B$ (`csr_spmm`) and $A^{-k} B$ (`SparseCholesky` for symmetric negative definite $A$, `SparseLu` for general Hurwitz $A$), two-pass GPU block CGS2 orthogonalization, projected dense Lyapunov/Sylvester solves, exact residual checks, and QR+SVD rank truncation — solving `10,000`-state 2D Laplacians in **71.3 ms (`f64`, `4.4e-7`) / 31.9 ms (`f32`, `1.13×` faster end-to-end than the bare `cuDSS 0.7.0 + cuSPARSE + cuBLAS` GPU kernel core)**.
  - **Low-Rank ADI Iteration (`lyap_low_rank_adi`, `LowRankAdiConfig`)**: Computes $X \approx Z Z^T$ via shifted sparse solves $(A + p_k I)^{-1} W_k$ with **automatic Wachspress elliptic shifts**, symbolic sparsity analysis reuse across shifts, exact $O(p^2 n)$ residual tracking, and GPU QR+SVD factor compression — solving `10,000`-state 2D Laplacians in **64.3 ms (`f64`, `7.9e-7`) / 38.8 ms (`f32`, `1.01×` vs `cuDSS 0.7.0` core)**.
- **Full C99 / C++11 ABI Parity, Verification & Benchmarks (`capi/src/tier14.rs`, `tests/tier14.rs`, `benches/tier14.rs`, `benches/tier14_cuda_baseline.cpp`)**
  - 15 new C99 ABI functions in [`capi/include/libresparse.h`](capi/include/libresparse.h) (`ls_sylvester`, `ls_dsylvester`, `ls_lyap`, `ls_lyap_chol`, `ls_dlyap`, `ls_care`, `ls_dare`, `ls_logm`, `ls_zlogm`, `ls_powm`, `ls_zpowm`, `ls_expm_frechet`, `ls_lyap_low_rank_eksm`, `ls_lyap_low_rank_adi`, `ls_sylvester_low_rank_eksm`) with default config constructors and strict C99/C++17 `ctest` coverage on CUDA and Vulkan SPIR-V.
  - Full 3-backend integration test coverage (20/20 passing across CUDA `f32`/`f64`, WGPU-SPIRV `f32`/`f64`, and WGPU-WGSL `f32`), zero `clippy -D warnings` across all 4 feature sets, and head-to-head benchmarks against native CUDA 12.8 (`cuBLAS` + `cuSOLVER` + `cuSPARSE` + `cuDSS 0.7.0`).

---

## Tier 15 — Complete `cuSPARSE` & `cuDSS` Drop-In Parity [Implemented]

Closes the remaining high-impact gaps needed for `libresparse` to act as a comprehensive, portable drop-in replacement for NVIDIA `cuSPARSE` 12.x and `cuDSS` 0.7.x across CUDA, Vulkan (`wgpu-spirv`), WebGPU/WGSL (`wgpu`), and the C99/C++11 ABI:

- **Missing `cuSPARSE` Generic Core Operations (`src/sparse_ops.rs`)**
  - **Sparse Triangular Solve with Multiple Dense RHS (`SpSM` / `cusparseSpSM`)**: Level-scheduled GPU `csr_spsm`, `csr_spsm_i64`, `zcsr_spsm`, and `bsr_spsm` solving $\operatorname{op}(A) X = \alpha B$ with multi-RHS column tiling — **beating native `cuSPARSE SpSM` by 1.06× on `2D-256²` (`nrhs = 32`, `f64`: `1.694 ms` vs `1.788 ms`)**.
  - **Sampled Dense-Dense Matrix Multiplication (`SDDMM` / `cusparseSDDMM`)**: GPU `csr_sddmm` / `zcsr_sddmm` computing $C_{\text{sparse}} \leftarrow \alpha (\operatorname{op}(A)\operatorname{op}(B)) \odot \operatorname{spy}(C) + \beta C$ via a zero-expansion coalesced `16 × 64` SMEM row-tiled kernel — reaching **`104.1 GF/s` (`f64`, 0.95× native `cuSPARSE`) / `106.2 GF/s` (`f32`)** on `65K × 65K` (`1.05M` nnz, `k = 64`).
  - **Sparse Vector Primitives (`SpVec` / `cusparseSpVV`, `Gather`, `Scatter`, `Axpby`, `Rot`)**: `SparseVec<R, F>` and `ComplexSparseVec<R, F>` containers with fused 2-pass GPU `spvv_dot` / `zspvv_dot`, `gather_vec`, `scatter_vec`, `spvec_axpby`, and sparse Givens `spvec_rot`.
- **Sparse Format Conversions, Pruning & Complex Sparse Parity (`src/sparse_ops.rs`)**
  - **CSC & COO Ecosystem**: `CscMatrix<R, F>` / `ComplexCscMatrix<R, F>` containers with zero-copy CSR-transpose duality (`csr_to_csc`, `csc_to_csr`, `csc_spmv`, `csc_spmm`) for SciPy / MATLAB / SuiteSparse / Julia compatibility, plus `csr_to_coo`, `coo_spmv`, `coo_to_csr_i64`, and `zcoo_to_csr`.
  - **Sparse ↔ Dense & GPU Pruning (`cusparseSparseToDense`, `cusparseDenseToSparse`, `pruneCsr2csr`)**: GPU `csr_to_dense`, `dense_to_csr` (with drop tolerance $\tau$), `csr_prune`, `csr_sort_indices`, and `csr_merge_duplicates`.
  - **Full Complex Sparse Parity**: `ComplexCsrMatrix64<R, F>`, `ComplexBsrMatrix<R, F>`, `zcsr_transpose`, `zcsr_geam`, `zcsr_spgemm` (**1.24× faster than native `cuSPARSE` in `f64`**: `2.160 ms` vs `2.686 ms`), and 64-bit complex direct solver wrappers (`ComplexSparseCholesky64`, `ComplexSparseLdlt64`, `ComplexSparseLu64`, `ComplexSparseQr64`).
- **GPU Tridiagonal & Pentadiagonal Banded Solvers (`src/banded.rs`)**
  - **Tridiagonal Solvers (`gtsv2`, `gtsv2_nopivot`, `gtsv2_strided_batch`, `gtsv2_nopivot_strided_batch`, `zgtsv2*`)**: Zero-allocation 1-CTA-per-system 2-sided register-Thomas + SMEM-PCR (`gtsv2_nopivot_batch` `1024 × 1024`: **3,026 Meq/s `f64` — 1.52× faster than `cuSPARSE`**; **14,988 Meq/s `f32`, 0.93× parity**; **9,593–10,883 Meq/s** on Vulkan/WGSL) plus boundary-only 2-sided register Parallel Separator Partitioning beating `cuSPARSE` on single-system `gtsv2_nopivot` (`m = 262,144`: **1.33× `f64` / 1.16× `f32`**) and accelerating pivoted `gtsv2` (`m = 65,536`) by **199×** over sequential pivoting (`0.201 ms f64 / 0.125 ms f32`, zero mid-pipeline host syncs).
  - **Batched Pentadiagonal Solvers (`gpsv_strided_batch`, `zgpsv_strided_batch`)**: Single-launch coalesced `16 × 16` SMEM-tiled GPU pentadiagonal LU solver — **8.01× faster than native `cuSPARSE gpsvInterleavedBatch` in `f64`** (`0.825 ms` vs `6.605 ms`; **6.18×** on Vulkan SPIR-V) and **1.37× faster in `f32`** (`0.289 ms` vs `0.396 ms`; **1.14×** on Vulkan SPIR-V).
- **`cuDSS` Production Capabilities (`src/sparse_direct.rs`)**
  - **Batched Sparse Direct Solvers (`CUDSS_BATCH`)**: `BatchedSparseCholesky`, `BatchedSparseLdlt`, and `BatchedSparseLu` supporting GPU-uniform batches (shared symbolic analysis, SMEM + unlimited-width global supernode kernels, and single-launch 32-thread CTA batched solves) and non-uniform batches — **beating native `cuDSS 0.7.0` by 2.10×–2.43× on factorization (1.36×–1.38× end-to-end) on `64 × 32²` and 1.60×–1.66× on `32 × 64²` (with WebGPU/WGSL also beating native `cuDSS`!)**.
  - **General Sparse Schur Complement Mode (`CUDSS_CONFIG_SCHUR_MODE`)**: `SparseSchurSolver` (Cholesky / $LDL^T$ / LU) extracting exact boundary Schur complements $S = A_{22} - A_{21} A_{11}^{-1} A_{12}$ (dense or sparse CSR) for arbitrary Schur index sets, with split `forward_eliminate` and `back_substitute` hooks.
  - **Built-In Iterative Refinement, Factor Introspection, `logdet`, Shifted Refactor & Takahashi Selected Inversion**:
    - Configurable same-precision GPU iterative refinement (`IrConfig`, `solve_refined`, `solve_mat_refined`) across `SparseCholesky`, `SparseLdlt`, and `SparseLu`.
    - `cuDSS`-style diagnostics (`FactorDiagnostics`, `memory_estimates()`, `factor_nnz()`, `perm_row()`/`perm_col()`, `extract_diag()`, `num_perturbed_pivots()`, `set_pivot_epsilon()`, and exact `logdet()`).
    - **Takahashi Selected Inversion (`selected_diag_inv`)**: $O(\operatorname{nnz}(L))$ exact $\operatorname{diag}(A^{-1})$ extraction from supernodal $L$ / $LDL^T$ factors.
    - **Zero-Reanalysis Shifted Refactorization (`factorize_shifted`, `factorize_diag_shifted`)** across `SparseCholesky`, `SparseLdlt`, and `SparseLu`.
  - **Hybrid Host–Device / Out-of-Core Supernode Mode (`HybridSparseCholesky`, `HybridMemoryConfig`)**: Strict VRAM-budget slab staging enabling `3D-24³` factorizations within a **2.0–2.5 MB** VRAM cap (**15×–16×** tighter than `cuDSS`'s 32–37 MB floor) with **1.20× faster OOC solve** than `cuDSS` in `f64` (`3.031 ms` vs `3.627 ms`).
- **Full C99 / C++11 ABI Parity, Verification & Benchmarks (`capi/src/tier15.rs`, `tests/tier15.rs`, `benches/tier15.rs`, `benches/tier15_cuda_baseline.cpp`)**
  - 34 new C99 ABI functions in [`capi/include/libresparse.h`](capi/include/libresparse.h) covering `SpVec`, `SpSM`, `SDDMM`, `CSC`/`CSR`/Dense/Prune conversions, `gtsv2`/`gpsv` banded solvers, `cuDSS` diagnostics/IR/`logdet`/shifted refactor/Takahashi, `SparseSchur`, `BatchedSparseCholesky`, and `HybridSparseCholesky`, passing strict C99 (`-Wall -Wextra -Werror -pedantic`) and C++17 `ctest` across CUDA and Vulkan SPIR-V.
  - 25/25 multi-backend integration tests passing across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU/WGSL (`f32`), zero `clippy -D warnings` across all 4 feature sets, and head-to-head benchmarks against native CUDA 12.8 (`cuSPARSE 12.8`) + `cuDSS 0.7.0`.

---

## Tier 16 — Specialized GPU Sparse Formats, Domain Decomposition & Python/DLPack Interop [Implemented]

Completes `cuSPARSE`'s high-throughput GPU-native matrix formats (`SELL-C-σ` & `Blocked-ELL`), adds scalable overlapping two-level domain-decomposition preconditioning, and opens zero-copy Python/ML ecosystem access across CUDA, Vulkan (`wgpu-spirv`), WebGPU/WGSL (`wgpu`), and the C99/C++11 ABI:

- **Specialized GPU Sparse Formats (`src/sparse_formats.rs`)**
  - **`SELL-C-σ` (`SellCsMatrix<R, F>`, `SellCsConfig`)**: Sliced ELLPACK with configurable slice height (`C = 32` default) and local row-length sorting window `σ`, supporting `csr_to_sellcs`, `csr_to_sellcs_with_config`, `sellcs_to_csr`, zero-divergence coalesced `sellcs_spmv` / `sellcs_spmv_op`, and tiled `sellcs_spmm` — matching native `cuSPARSE SLICED_ELL` on `48³` FEM `f64` SpMV (`0.030 ms` vs `0.029 ms`, **4.43× faster than CSR**), slashing skewed power-law fill ratio **4.95×** (`10.54 → 2.13`) and SpMV latency **4.35×**, and beating native `cuSPARSE CSR SpMM (K=32)` by **5.23× (`f64`, 4.18× SPIR-V)** and **3.76× (`f32`, 1.86× WGSL)**.
  - **`Blocked-ELL` (`BlockedEllMatrix<R, F>`)**: Full `CUSPARSE_FORMAT_BLOCKED_ELL` parity with `csr_to_blocked_ell`, `bsr_to_blocked_ell`, `blocked_ell_to_csr`, `blocked_ell_spmv` / `blocked_ell_spmv_op`, and SMEM/register-tiled `blocked_ell_spmm` — beating native `cuSPARSE BLOCKED_ELL` across **all `f64` configurations by 1.65×–8.50×** (`0.274 ms` vs `2.330 ms` on `b=16, K=32`; **6.85× faster on Vulkan SPIR-V**) and beating `cuSPARSE BLOCKED_ELL` in `f32` on `b=16` by **2.00× (`K=32`, 1.18× even on WebGPU/WGSL)** and **1.16× (`K=64`)**.
- **Domain Decomposition Preconditioners (`src/ordering.rs`, `src/schwarz.rs`)**
  - **Multilevel `k`-Way Graph Partitioning**: `k_way_partition` / `k_way_partition_csr` recursive multilevel bisection with greedy FM boundary refinement producing balanced, low-cut subdomain decompositions.
  - **Overlapping One- and Two-Level Additive Schwarz (`AdditiveSchwarzPreconditioner<R, F>`, `SchwarzConfig`)**: Implements symmetric `Additive`, `ScaledAdditive` (partition-of-unity SPD, safe for `PCG`), and `Restricted` (`RAS`, for `GMRES`/`BiCGSTAB`) variants with configurable overlap depth $\delta \ge 0$, pluggable local direct subdomain solvers (`LocalSolverKind::{Cholesky, Ldlt, Lu}` with batched dense GPU path for small subdomains), and three two-level coarse spaces (`CoarseSpaceKind::{None, Nicolaides, Spectral, ExactSchurInterface}`, with `ExactSchurInterface` delegating directly to Tier 15 `SparseSchurSolver` for 1-iteration exact interface condensation) — cutting `128×128` high-contrast (`κ=10³`) iterations by **3.0× (`PCG`) / 5.45× (`RAS+GMRES`)** and cutting `κ=10⁶` `f64` iterations nearly **2× (`790 → 425`)**.
- **Zero-Copy Python (`PyO3`) + DLPack v1.0 Bindings (`python/`)**
  - Native Python package (`libresparse`) built with `PyO3` + `maturin` implementing the **DLPack v1.0 protocol (`__dlpack__` / `__dlpack_device__` / `from_dlpack`)** with CUDA `device_id` validation for zero-copy GPU tensor/buffer exchange with PyTorch, CuPy, and JAX (built directly on Tier 13 `gpu_interop`).
  - First-class `scipy.sparse` (`csr_matrix`, `csc_matrix`, `bsr_matrix`, `coo_matrix`) ingestion and export exposing `CsrMatrix`, `SellCsMatrix`, `BlockedEllMatrix`, `DeviceVec`, `DenseMatrix`, `SparseCholesky`/`SparseLdlt`/`SparseLu`/`SparseQr` (with `refactorize`), `Preconditioner` (`amg`, `schwarz`, `ilu0`, `ic0`, `jacobi`), `pcg`/`gmres`/`bicgstab`/`minres`, `sddmm_inplace`/`spsm`, `lobpcg`, and `rsvd` — passing 6/6 end-to-end `pytest` suites with zero compiler warnings.
- **Full C99 / C++11 ABI Parity, Verification & Benchmarks (`capi/src/tier16.rs`, `tests/tier16.rs`, `benches/tier16.rs`, `benches/tier16_cuda_baseline.cpp`)**
  - 14 new C99 ABI functions in [`capi/include/libresparse.h`](capi/include/libresparse.h) (`ls_sellcs_*`, `ls_blocked_ell_*`, `ls_k_way_partition_csr`, `ls_schwarz_config_default`, `ls_precond_schwarz`), passing strict C99 (`-Wall -Wextra -Werror -pedantic`) and C++17 `ctest` across CUDA and Vulkan SPIR-V.
  - 15/15 multi-backend integration tests passing across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU/WGSL (`f32`), 6/6 Python `pytest` suites passing, and head-to-head benchmarks against native CUDA 12.8 (`cuSPARSE 12.8` CSR/`SLICED_ELL`/`BLOCKED_ELL`) + `cuDSS 0.7.0`.

---

## Tier 17 — GPU Optimization & Nonlinear Solvers [Implemented]

Provides turnkey, GPU-resident nonlinear optimization and quadratic programming solvers built directly on top of `libresparse`'s sparse direct, Schur complement, Krylov, and equilibration infrastructure:

- **GPU Nonlinear Least-Squares (`Levenberg–Marquardt` & `Trust-Region Dogleg`, `src/nlls.rs`)**
  - High-level `LevenbergMarquardtSolver` and `DoglegSolver` supporting pluggable linear subproblem backends: `DenseCholesky` / `DenseQr`, `SparseCholesky` / `SparseQr` (using cached `CsrTransposePlan` + `CsrSpgemmPlan` + Tier 15 zero-reanalysis `SparseCholesky::factorize_shifted_diag` with zero per-iteration host round-trips), `BlockSchurEliminator` (`DenseSchur` / `SparseSchur` / `IterativeSchur` via `solve_block_schur`), and matrix-free `Lsqr` / `Lsmr`.
  - Built-in fused shared-memory GPU IRLS **robust loss kernels** (`eval_robust_loss_and_weights`: `Trivial`, `Huber`, `Cauchy`, `SoftL1`, `Arctan`, `Tukey` — native hardware `ln`/`atan` on `f32`, SPIR-V-safe 53-bit polynomials on `f64`, achieving **321.6 GB/s** `f32` / **180.5 GB/s** `f64`), GPU Jacobi column scaling, Nielsen smooth damping / Powell trust-region Dogleg updates, and exact parity with native `cuBLAS + cuSOLVER`.
- **Jacobian-Free Newton–Krylov (`JFNK`) & Anderson Acceleration (`src/nonlinear.rs`)**
  - `JfnkSolver`: Newton–Krylov nonlinear root-finder $F(x) = 0$ with forward/central Pernice–Walker finite-difference JVPs (plus optional analytic `eval_jvp` override), Eisenstat–Walker `Choice1`/`Choice2`/`Fixed` forcing terms, safeguarded Armijo quadratic–cubic backtracking line search, reusable Krylov workspaces (`Gmres`/`Fgmres`/`BiCgStab`) with inexact-operator stagnation detection, and pluggable right preconditioners (`AmgPreconditioner`, `ParIlu0Preconditioner`, `Ilut`, `AdditiveSchwarz`, lagging `SparseLu`). Runs **3.35×–3.67× faster** unpreconditioned and up to **55.3× faster** with AMG (`5.14 ms` `f64`, `4.10 ms` `f32`) vs native CUDA unpreconditioned JFNK on 2D Bratu (`64×64`).
  - `AndersonAccelerator`: GPU-resident Anderson mixing `AA(m)` with incremental GPU thin QR ($\Delta F = Q R$) updated via BLAS-2 CGS2 orthogonalization and Givens column deletion, regularized small $m \times m$ `f64` least-squares solves, condition-number column dropping, damping $\beta$, step safeguarding, and periodic restart.
- **GPU ADMM / Primal-Dual Quadratic Programming Solver (`src/admm_qp.rs`)**
  - `AdmmQpSolver` solving convex QPs $\min \frac{1}{2} x^T P x + q^T x$ s.t. $l \le A x \le u$ using GPU Ruiz equilibration, a single KKT `SparseLdlt` factorization (with zero-reanalysis `factorize_shifted_diag` on adaptive $\rho$ updates), over-relaxed ADMM iterations with zero per-iteration host syncs, primal/dual infeasibility detection, `update_q` / `update_bounds` / `warm_start`, and optional active-set solution polishing to machine precision (`pr = 0`, `dr = 1.78e-15`). Beats native CUDA 12.8 `cuDSS 0.7.0` ADMM across **setup (1.84×–2.18×)**, **cold solve (1.10×–1.70×)**, and **warm-start (1.21×–2.74×)** on `64×64` and `128×128` optimal-control QPs (with Vulkan SPIR-V also outperforming native CUDA `cuDSS` on `128×128` setup and warm-start).
- **Multi-Backend Tests, C99/C++11 ABI & Python `PyO3` Bindings (`tests/tier17.rs`, `capi/src/tier17.rs`, `python/src/tier17.rs`)**
  - 15/15 multi-backend Rust integration tests passing across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU/WGSL (`f32`); full C99/C++17 ABI (`-Wall -Wextra -Werror -pedantic` `ctest`) and 12/12 Python `pytest` suites passing.

---

## Tier 18 — Randomized NLA & Tensor Decompositions [Planned]

Completes modern randomized numerical linear algebra and multilinear tensor compression for kernel methods, uncertainty quantification, and high-dimensional scientific computing:

- **Randomized Nyström & Nyström-PCG Preconditioner**
  - `nystrom_approx` (shifted & truncated Nyström low-rank approximation of large SPD sparse/matrix-free operators using GPU Gaussian/SRHT sketching + Cholesky-QR2 stabilization) and `NystromPreconditioner` (Frangella–Tropp–Udell Nyström-PCG) accelerating kernel ridge regression, Gaussian Processes, and regularized inverse problems.
- **Interpolative (`ID`) & `CUR` Decompositions**
  - `interpolative_decomp` and `cur_decomp` built on GPU `geqp3` and randomized sketching to compute structure-preserving column/row subset factorizations $A \approx C U R$.
- **Stochastic Trace & Diagonal Estimation (`Hutch++` / `XTrace`)**
  - `hutchpp_trace` and `xtrace_diag`: variance-reduced randomized estimators combining randomized range finding (`rSVD` / sketching) with Rademacher/Gaussian Hutchinson probes for $\operatorname{tr}(A)$, $\operatorname{tr}(f(A))$ (via Lanczos quadrature / `expmv`), and matrix-free $\operatorname{diag}(A)$ estimation.
- **GPU Tensor Decompositions (`Tucker / HOSVD`, `CP-ALS`, `TT-SVD`)**
  - `DenseTensor<R, F>` container with GPU mode-$n$ unfolding/folding and mode-$n$ tensor-matrix product (`ttm`).
  - **Tucker / HOSVD & HOOI (`hosvd`, `tucker_hooi`)**: Sequentially truncated higher-order SVD and alternating orthogonal iteration reusing GPU `gesvd` / `rSVD`.
  - **CP-ALS (`cp_als`)**: Canonical polyadic decomposition via GPU MTTKRP (Matricized Tensor Times Khatri–Rao Product) and batched normal equations.
  - **Tensor-Train SVD (`tt_svd`, `tt_round`)**: Sequential SVD compression and rounding for high-order scientific tensors.

---

## Phase V1 — Package Architecture, Modularization & Release Engineering [Planned]

Once the feature roadmap above is complete, focus shifts fully to packaging, API polish, build ergonomics, documentation, and production distribution for `v1.0.0`:

- **Workspace & Feature-Flag Modularization**
  - Organize domain modules behind clean Cargo feature flags (with sensible presets like `default`, `cusparse-compat`, `cudss-compat`, `dense`, `spectral`, `complex`, `control`, `optim`, `tensor`, `full`) so downstream users only compile the subsystems they need, drastically cutting compile times and binary footprint.
- **API Ergonomics & Consistency Audit**
  - Unify `GpuContext` convenience methods, builder/config conventions, `#[must_use]` annotations, workspace reuse patterns, and error taxonomy across Tiers 1–18; enforce strict semver visibility (`pub` vs `pub(crate)` vs `low_level`).
- **Documentation, Examples & `cuSPARSE`/`cuDSS` Migration Guides**
  - Complete `rustdoc` with runnable doctests, end-to-end cookbook examples (FEM elasticity, Ceres-style BA, Helmholtz acoustics, GNN SDDMM, LQR/MPC, OSQP QP), and side-by-side **"Migrating from NVIDIA `cuSPARSE` & `cuDSS` to `libresparse`"** reference tables.
- **Distribution, ABI Versioning & Multi-Backend CI**
  - Publish `libresparse` on `crates.io`; ship versioned `libresparse-capi` C99/C++17 packages (`.so`/`.dylib`/`.dll`, `pkg-config`, CMake `find_package(libresparse)`); publish `maturin`-built Python wheels to PyPI.
  - Automated CI matrix covering CUDA, Vulkan (Lavapipe/RADV), WebGPU, macOS Metal, strict C99/C++17 `ctest`, Python/DLPack tests, and automated benchmark regression tracking.

---

## Post-v1.0 Horizon [Future]

Items intentionally scoped beyond `v1.0.0` so single-node packaging stays focused and clean:

- **Multi-Stream Async Execution**: Tracking upstream CubeCL multi-stream / async GEMM support (`libresparse #1`) to unlock true concurrent supernode streams and overlapped host-device transfers.
- **Multi-GPU & Distributed Linear Algebra (`cuDSS MG` / `cuSPARSE Mg`)**: Multi-device distributed `SpMV`/`SpMM`, Krylov solvers, and distributed multifrontal direct solvers across NVLink/PCIe/MPI.
- **Low-Precision Tensor Core Mixed-Precision (`f16` / `bf16` / `tf32`)**: Hardware Tensor Core acceleration for `gemm`, `spmm`, `sddmm`, and mixed-precision iterative refinement.

---

## `cuSPARSE` & `cuDSS` Replacement Coverage Summary

| Capability Area | NVIDIA Reference | Status in `libresparse` |
|---|---|---|
| CSR32 / CSR64 `SpMV`, `SpMM`, `SpGEMM`, `GeAM`, `Transpose`, `SpSV` | `cuSPARSE` 12.x | **Implemented** (Tiers 1, 4, 5, 13; `SpGEMM 64I` exceeds `cuSPARSE`) |
| BSR & VBSR `SpMV`, `SpMM`, `SpSV`, `SpGEMM`, `IC(0)`, `ILU(0)` | `cuSPARSE` 12.x | **Implemented** (Tiers 5, 7, 8) |
| Complex CSR/Dense BLAS L1–L3, `SpMV`, `SpMM`, `SpSV`, `SpGEMM`, `GeAM`, `64I`, `BSR`, `IC(0)`/`ILU(0)` | `cuSPARSE` / `cuBLAS` | **Implemented** (Tiers 12, 15) |
| `SpSM` (multi-RHS `SpTRSV`), `SDDMM`, `SpVec` L1, `CSC`, Sparse↔Dense, Prune | `cuSPARSE` 12.x | **Implemented** (Tier 15) |
| Batched Tridiagonal (`gtsv2`) & Pentadiagonal (`gpsv`) | `cuSPARSE` 12.x | **Implemented** (Tier 15) |
| `Blocked-ELL` / `SELL-C-σ` Formats | `cuSPARSE` 12.x | **Implemented** (Tier 16) |
| Sparse Direct Cholesky, Indefinite $LDL^T$ (Real/Hermitian/Complex-Sym), Unsymmetric LU, Multifrontal QR (`i32` & `i64`) | `cuDSS` 0.7.x (`+ QR`) | **Implemented** (Tiers 3, 5, 6, 10, 12, 13, 15) |
| Fill-Reducing Orderings (`AMD`, `NestedDissection`, `COLAMD`, `RCM`) & `MC64`/Ruiz Equilibration | `cuDSS` 0.7.x | **Implemented** (Tiers 3, 5, 6, 10) |
| Batched Sparse Direct (`CUDSS_BATCH`), General `SchurMode`, Built-In IR, Diagnostics/`logdet`/Takahashi $\operatorname{diag}(A^{-1})$, Shifted Refactorization, Hybrid Memory | `cuDSS` 0.7.x | **Implemented** (Tier 15) |
| GPU Nonlinear Least-Squares (`LM`/`Dogleg`), `JFNK` + `Anderson`, & GPU ADMM QP | `Ceres` / `PETSc` / `OSQP` | **Implemented** (Tier 17) |
| Multi-GPU Distributed (`cuDSS MG` / `cuSPARSE Mg`) | `cuDSS MG` | **Post-v1.0 Horizon** |




