---
outline: [2, 3]
---

# C / C++ API Reference

Complete reference generated directly from [`capi/include/libresparse.h`](https://github.com/greenbrettmichael/libresparse/blob/main/capi/include/libresparse.h): **674** exported `LS_API` functions, **44** fixed-width descriptor enums, **55** opaque handles, **62** POD configuration/report structs, and **4** callback typedefs.

> Looking for build instructions, CMake / `pkg-config` integration, or a step-by-step quickstart? See the [C / C++ ABI Guide](/bindings/c-cpp).

## Reference Sections

| Page | Coverage | Functions |
| --- | --- | ---: |
| [Overview, Status & Types](/api-c/) | Status codes, diagnostics, enums, opaque handles, POD structs & callbacks | 7 |
| [Core, Dense, Batched & Tensor Cores](/api-c/core-and-dense) | Contexts, vectors, dense & batched BLAS/LAPACK, iterative refinement, Tensor Cores | 117 |
| [Sparse, Direct, Banded & Krylov](/api-c/sparse-and-solvers) | CSR/BSR/SELL-C-σ/Blocked-ELL, SpBLAS, multifrontal direct, banded, preconditioners, Krylov | 243 |
| [Spectral, Complex, Opt & Multi-GPU](/api-c/spectral-complex-opt) | Complex algebra, matrix functions, control, NLLS/JFNK/ADMM, Nyström, ID/CUR, tensors, trace, multi-GPU | 307 |

## ABI Conventions

C99 / C++11 ABI for libresparse — portable GPU dense and sparse linear algebra.

Supported GPU backends (selected at runtime via `ls_backend_t`):
  - CUDA (`LS_BACKEND_CUDA`, f32 + f64)
  - AMD HIP / ROCm (`LS_BACKEND_HIP`, f32 + f64)
  - Apple Metal (`LS_BACKEND_METAL` via wgpu-msl, `LS_BACKEND_METAL_NATIVE` via objc2-metal, f32)
  - Vulkan / WGPU-SPIRV (`LS_BACKEND_WGPU_SPIRV`, f32 + f64 where supported)
  - WebGPU / WGSL (`LS_BACKEND_WGPU`, f32)

Conventions:
  - All functions returning `ls_status_t` return `LS_OK` (`0`) on success and a negative
    error code on failure. Call `ls_last_error_message()` on the same thread for a
    detailed diagnostic string.
  - Dense matrices (`ls_dense_t`, `ls_batched_t`) are stored in column-major order on GPU
    (BLAS/LAPACK convention); both column-major and row-major host upload/download helpers
    are provided.
  - Sparse matrices (`ls_csr_t`) use 0-based 32-bit CSR indices (`int32_t`). Symmetric
    matrices may be uploaded directly from a single stored triangle via
    `ls_csr_from_symmetric_triangle_f64()` / `ls_csr_from_symmetric_triangle_f32()`
    (e.g., Ceres Solver normal equations), and numeric values may be updated in-place
    without re-running symbolic analysis.
  - All `ls_*_destroy()` functions accept `NULL` as a safe no-op.
  - Panics never unwind across the C ABI boundary (`LS_ERR_PANIC` is returned instead).

## Status Codes & Diagnostics

Signed 32-bit return status code for libresparse C ABI functions.

Zero (`LS_OK`) indicates success; negative values denote structured failure
modes. Detailed human-readable diagnostics are recorded in thread-local
storage and retrieved via `ls_last_error_message()`.

| Constant | Value | Meaning |
| --- | ---: | --- |
| `LS_OK` | `0` | Operation completed successfully. |
| `LS_ERR_NULL_POINTER` | `-1` | A required pointer argument was `NULL`. |
| `LS_ERR_INVALID_ARG` | `-2` | An argument value or enum constant was invalid or out of range. |
| `LS_ERR_DIMENSION_MISMATCH` | `-3` | Input or output vector/matrix dimensions are incompatible. |
| `LS_ERR_BACKEND_UNAVAILABLE` | `-4` | The requested GPU backend is not compiled in or no compatible device was found. |
| `LS_ERR_BACKEND_MISMATCH` | `-5` | Handles created on different GPU backends were mixed in a single call. |
| `LS_ERR_DTYPE_MISMATCH` | `-6` | Operands have incompatible floating-point dtypes (`f32` vs `f64`). |
| `LS_ERR_UNSUPPORTED_PRECISION` | `-7` | The active GPU backend does not support the requested precision (e.g., `f64` on WebGPU/WGSL). |
| `LS_ERR_NOT_FACTORIZED` | `-8` | Solve or query was invoked on a factorization handle before numeric factorization. |
| `LS_ERR_NOT_POSITIVE_DEFINITE` | `-9` | Cholesky factorization encountered a non-positive pivot (matrix is not SPD/HPD). |
| `LS_ERR_SINGULAR_MATRIX` | `-10` | A zero or numerically singular pivot was encountered during factorization or triangular solve. |
| `LS_ERR_NON_CONVERGENCE` | `-11` | An iterative solver or matrix-function iteration reached its iteration limit without converging. |
| `LS_ERR_NUMERICAL_BREAKDOWN` | `-12` | A Krylov or nonlinear solver suffered numerical breakdown (e.g., division by zero, NaN/Inf). |
| `LS_ERR_INVALID_CSR` | `-13` | A CSR/CSC/BSR/COO sparsity structure failed validation (unsorted pointers, out-of-bounds indices, etc.). |
| `LS_ERR_INVALID_MATRIX` | `-14` | A matrix violated an algorithmic precondition (e.g., non-square, non-symmetric, invalid shape). |
| `LS_ERR_DEVICE_ERROR` | `-15` | An underlying GPU runtime, memory allocation, or kernel launch error occurred. |
| `LS_ERR_CALLBACK_FAILED` | `-16` | A user-supplied callback returned a non-zero error status. |
| `LS_ERR_PANIC` | `-99` | An internal panic was caught at the FFI boundary (panics never unwind into C/C++). |

### `ls_version`

```c
LS_API const char* ls_version(void);
```

Return the NUL-terminated semantic version string of the linked libresparse library
(e.g., `"0.1.0"`).

**Returns:** Static NUL-terminated ASCII version string; never `NULL`.

### `ls_version_major`

```c
LS_API uint32_t    ls_version_major(void);
```

Return the major component of the linked libresparse semantic version.

**Returns:** Major version number.

### `ls_version_minor`

```c
LS_API uint32_t    ls_version_minor(void);
```

Return the minor component of the linked libresparse semantic version.

**Returns:** Minor version number.

### `ls_version_patch`

```c
LS_API uint32_t    ls_version_patch(void);
```

Return the patch component of the linked libresparse semantic version.

**Returns:** Patch version number.

### `ls_last_error_message`

```c
LS_API const char* ls_last_error_message(void);
```

Return a NUL-terminated UTF-8 string describing the most recent error on the
calling thread, or `""` if the last call succeeded. Pointer remains valid
until the next libresparse call on the same thread.

**Returns:** Thread-local error message string; never `NULL`.

### `ls_clear_last_error`

```c
LS_API void        ls_clear_last_error(void);
```

Clear the thread-local error message buffer on the calling thread.

### `ls_status_name`

```c
LS_API const char* ls_status_name(ls_status_t status);
```

Map a numeric `ls_status_t` code to its symbolic constant name (e.g., `"LS_OK"`).

**Parameters**

- `status` — Status code to format.

**Returns:** Static NUL-terminated ASCII name, or `"LS_ERR_UNKNOWN"` for unrecognized codes.

## Descriptor Enums & Constants

### `ls_backend_t`

```c
typedef int32_t ls_backend_t;
```

GPU execution backend selector passed to `ls_context_create()`.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_BACKEND_AUTO` | `0` | Automatically pick the best available compiled GPU backend (CUDA -> HIP -> Metal -> WGPU-SPIRV -> WGPU). |
| `LS_BACKEND_CUDA` | `1` | NVIDIA CUDA backend (supports both `f32` and `f64`). |
| `LS_BACKEND_WGPU` | `2` | Portable WebGPU / WGSL backend (supports `f32`). |
| `LS_BACKEND_WGPU_SPIRV` | `3` | Vulkan / WGPU SPIR-V backend (supports `f32` and native `f64` where hardware provides `shaderFloat64`). |
| `LS_BACKEND_HIP` | `4` | AMD HIP / ROCm backend (supports both `f32` and `f64`). |
| `LS_BACKEND_METAL` | `5` | Apple Metal MSL backend via wgpu (supports `f32` and Apple Silicon simdgroup_matrix). |
| `LS_BACKEND_METAL_NATIVE` | `6` | Native Apple Metal backend via objc2-metal (macOS/iOS only; supports `f32`). |

### `ls_dtype_t`

```c
typedef int32_t ls_dtype_t;
```

Floating-point element precision selector for vectors, matrices, tensors, and solvers.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_DTYPE_F32` | `0` | IEEE 754 single-precision (`float`, 32-bit). |
| `LS_DTYPE_F64` | `1` | IEEE 754 double-precision (`double`, 64-bit). |

### `ls_transpose_t`

```c
typedef int32_t ls_transpose_t;
```

Real matrix transposition operation `op(A)`.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_NO_TRANS` | `0` | Non-transposed operator: `op(A) = A`. |
| `LS_TRANS` | `1` | Transposed operator: `op(A) = Aᵀ`. |

### `ls_uplo_t`

```c
typedef int32_t ls_uplo_t;
```

Triangle selector for symmetric, Hermitian, or triangular matrices.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_LOWER` | `0` | Lower triangular part (`i ≥ j`). |
| `LS_UPPER` | `1` | Upper triangular part (`i ≤ j`). |

### `ls_diag_t`

```c
typedef int32_t ls_diag_t;
```

Diagonal assumption for triangular matrix solves (`TRSV`, `TRSM`, `SpTRSV`, `SpSM`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_NON_UNIT` | `0` | Use explicit diagonal entries stored in the matrix. |
| `LS_UNIT` | `1` | Assume unit diagonal (`1`) and ignore stored diagonal entries. |

### `ls_side_t`

```c
typedef int32_t ls_side_t;
```

Multiplication side selector for left vs. right triangular or orthogonal operations.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_LEFT` | `0` | Apply operator on the left: `op(A) X` or `op(A)⁻¹ B`. |
| `LS_RIGHT` | `1` | Apply operator on the right: `X op(A)` or `B op(A)⁻¹`. |

### `ls_ordering_t`

```c
typedef int32_t ls_ordering_t;
```

Fill-reducing permutation ordering for sparse direct factorizations and incomplete factorizations.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_ORDERING_AMD` | `0` | Approximate Minimum Degree (AMD; Amestoy, Davis & Duff 1996) — default for symmetric problems. |
| `LS_ORDERING_NATURAL` | `1` | Identity (natural) ordering; no permutation applied. |
| `LS_ORDERING_NESTED_DISSECTION` | `2` | Multilevel Nested Dissection (ND) — preferred for large 2D/3D PDE meshes and multi-GPU solves. |
| `LS_ORDERING_COLAMD` | `3` | Column Approximate Minimum Degree (COLAMD; Davis et al. 2004) — ideal for non-symmetric LU and QR. |
| `LS_ORDERING_RCM` | `4` | Reverse Cuthill-McKee (RCM; George & Liu 1981) — minimizes matrix bandwidth for ILU/IC and banded solves. |

### `ls_eig_job_t`

```c
typedef int32_t ls_eig_job_t;
```

Computation mode for dense symmetric/Hermitian eigensolvers (`SYEVD`, `SYGVD`, `HEEVD`, `HEGVD`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_EIG_VALUES_ONLY` | `0` | Compute eigenvalues only. |
| `LS_EIG_VALUES_AND_VECTORS` | `1` | Compute both eigenvalues and orthonormal/unitary eigenvectors. |

### `ls_gen_eig_type_t`

```c
typedef int32_t ls_gen_eig_type_t;
```

Problem formulation selector for generalized symmetric/Hermitian-definite eigensolvers (`SYGVD`, `HEGVD`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_GEN_EIG_AX_LAMBDA_BX` | `1` | Standard pencil: `A x = λ B x` (with `B` SPD/HPD). |
| `LS_GEN_EIG_ABX_LAMBDA_X` | `2` | Product pencil: `A B x = λ x` (with `B` SPD/HPD). |
| `LS_GEN_EIG_BAX_LAMBDA_X` | `3` | Product pencil: `B A x = λ x` (with `B` SPD/HPD). |

### `ls_svd_job_t`

```c
typedef int32_t ls_svd_job_t;
```

Computation mode for thin Singular Value Decomposition (`GESVD`, `ZGESVD`, batched `GESVD`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_SVD_VALUES_ONLY` | `0` | Compute singular values `s` only. |
| `LS_SVD_THIN_VECTORS` | `1` | Compute singular values `s` together with thin singular vectors `U` (`m × k`) and `Vᵀ` / `Vᴴ` (`k × n`), where `k = min(m, n)`. |

### `ls_amg_method_t`

```c
typedef int32_t ls_amg_method_t;
```

Algebraic Multigrid (AMG) coarsening and prolongation construction method.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_AMG_SMOOTHED_AGGREGATION` | `0` | Smoothed Aggregation AMG (SA-AMG; Vaněk, Mandel & Brezina 1996) — default for elliptic SPD PDEs. |
| `LS_AMG_CLASSICAL` | `1` | Classical Ruge-Stüben AMG (Ruge & Stüben 1987) with C/F splitting and direct interpolation. |

### `ls_amg_cycle_t`

```c
typedef int32_t ls_amg_cycle_t;
```

Multigrid cycle schedule controlling coarse-grid recursion per preconditioner application.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_AMG_CYCLE_V` | `0` | Standard V-cycle (one recursive visit per coarse level; lowest cost per application). |
| `LS_AMG_CYCLE_W` | `1` | W-cycle (two recursive visits per coarse level; stronger convergence on anisotropic/hard problems). |
| `LS_AMG_CYCLE_K` | `2` | K-cycle (Notay & Vassilevski 2008; Krylov-accelerated nonlinear coarse-level recursion; pair with FCG/FGMRES). |

### `ls_eigen_target_t`

```c
typedef int32_t ls_eigen_target_t;
```

Spectral target region for sparse symmetric eigensolvers (`LOBPCG`, `Lanczos`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_EIG_SMALLEST_ALGEBRAIC` | `0` | Compute the `k` algebraically smallest eigenvalues (`λ_min`). |
| `LS_EIG_LARGEST_ALGEBRAIC` | `1` | Compute the `k` algebraically largest eigenvalues (`λ_max`). |
| `LS_EIG_LARGEST_MAGNITUDE` | `2` | Compute the `k` eigenvalues of largest absolute magnitude (`\|λ\|`). |
| `LS_EIG_SMALLEST_MAGNITUDE` | `3` | Compute the `k` eigenvalues of smallest absolute magnitude (`\|λ\|`). |

### `ls_nonsym_eigen_target_t`

```c
typedef int32_t ls_nonsym_eigen_target_t;
```

Spectral target region for sparse non-symmetric eigensolvers (`Arnoldi`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_NSEIG_LARGEST_MAGNITUDE` | `0` | Compute the `k` eigenvalues with largest modulus `\|λ\|`. |
| `LS_NSEIG_SMALLEST_MAGNITUDE` | `1` | Compute the `k` eigenvalues with smallest modulus `\|λ\|`. |
| `LS_NSEIG_LARGEST_REAL` | `2` | Compute the `k` eigenvalues with largest real part `Re(λ)` (stability/bifurcation analysis). |
| `LS_NSEIG_SMALLEST_REAL` | `3` | Compute the `k` eigenvalues with smallest real part `Re(λ)`. |
| `LS_NSEIG_LARGEST_IMAG` | `4` | Compute the `k` eigenvalues with largest imaginary magnitude `\|Im(λ)\|` (oscillatory modes). |

### `ls_equil_method_t`

```c
typedef int32_t ls_equil_method_t;
```

Row/column diagonal equilibration scaling algorithm (`D_r A D_c`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_EQUIL_NONE` | `0` | No equilibration (`D_r = I`, `D_c = I`). |
| `LS_EQUIL_RUIZ_INF` | `1` | Ruiz infinity-norm equilibration (Ruiz 2001): drives row and column `ℓ_∞` norms to `1`. |
| `LS_EQUIL_RUIZ_L2` | `2` | Ruiz Euclidean (`ℓ₂`) equilibration: drives row and column `ℓ₂` norms to `1`. |
| `LS_EQUIL_SINKHORN_L1` | `3` | Sinkhorn-Knopp `ℓ₁` equilibration (Knight 2008): drives row and column `ℓ₁` norms to `1`. |
| `LS_EQUIL_MC64` | `4` | MC64 maximum-product scaling & bipartite matching (Duff & Koster 2001): places unit-modulus entries on the diagonal with `\|A_ij\| ≤ 1`. |

### `ls_schur_job_t`

```c
typedef int32_t ls_schur_job_t;
```

Computation mode for real Schur decomposition (`GEES`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_SCHUR_ONLY` | `0` | Compute the quasi-upper-triangular Schur form `T` and eigenvalues only. |
| `LS_SCHUR_AND_VECTORS` | `1` | Compute both `T` and the orthogonal Schur vector matrix `Q` (`A = Q T Qᵀ`). |

### `ls_geev_job_t`

```c
typedef int32_t ls_geev_job_t;
```

Eigenvector computation selector for non-symmetric dense eigensolver (`GEEV`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_GEEV_NONE` | `0` | Do not compute the corresponding left or right eigenvector matrix. |
| `LS_GEEV_COMPUTE` | `1` | Compute the corresponding left (`V_L`) or right (`V_R`) eigenvector matrix. |

### `ls_update_sign_t`

```c
typedef int32_t ls_update_sign_t;
```

Sign selector for rank-1 Cholesky update or downdate (`A ± x xᵀ`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_UPDATE_ADD` | `0` | Rank-1 update: `A' = A + x xᵀ`. |
| `LS_UPDATE_SUB` | `1` | Rank-1 downdate: `A' = A − x xᵀ` (fails with `LS_ERR_NOT_POSITIVE_DEFINITE` if non-SPD). |

### `ls_complex_op_t`

```c
typedef int32_t ls_complex_op_t;
```

Complex matrix transposition / Hermitian adjoint operation `op(A)`.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_COMPLEX_NO_TRANS` | `0` | Non-transposed: `op(A) = A`. |
| `LS_COMPLEX_TRANS` | `1` | Transpose without conjugation: `op(A) = Aᵀ`. |
| `LS_COMPLEX_CONJ_TRANS` | `2` | Conjugate transpose (Hermitian adjoint): `op(A) = Aᴴ = Āᵀ`. |

### `ls_complex_symmetry_t`

```c
typedef int32_t ls_complex_symmetry_t;
```

Symmetry convention for complex sparse `L D Lᴴ` / `L D Lᵀ` factorization.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_COMPLEX_HERMITIAN` | `0` | Hermitian indefinite (`A = Aᴴ`, factorized as `P A Pᵀ = L D Lᴴ` with real inertia). |
| `LS_COMPLEX_SYMMETRIC` | `1` | Complex-symmetric non-Hermitian (`A = Aᵀ`, factorized as `P A Pᵀ = L D Lᵀ`, e.g., Helmholtz/RF electromagnetics). |

### `ls_gpu_memory_kind_t`

```c
typedef int32_t ls_gpu_memory_kind_t;
```

Native GPU buffer handle kind exported by zero-copy interop views.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_GPU_MEM_CUDA_PTR` | `0` | Raw CUDA device pointer (`CUdeviceptr` cast to `uint64_t`). |
| `LS_GPU_MEM_WGPU_BUFFER` | `1` | WebGPU (`wgpu`Buffer``) native handle. |
| `LS_GPU_MEM_VULKAN_BUFFER` | `2` | Vulkan (`VkBuffer`) native handle. |

### `ls_care_method_t`

```c
typedef int32_t ls_care_method_t;
```

Algorithm selector for Continuous-Time Algebraic Riccati Equation (`CARE`) solver `ls_care()`.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_CARE_AUTO` | `0` | Automatically pick between Hamiltonian Schur and matrix sign-function iteration based on dimension. |
| `LS_CARE_SCHUR` | `1` | Ordered real Schur decomposition of the `2n × 2n` Hamiltonian pencil (Laub 1979). |
| `LS_CARE_SIGN_FUNCTION` | `2` | Matrix sign-function iteration (Roberts 1980; Benner & Byers 2006) — GPU GEMM/LU dominant. |

### `ls_schur_factor_kind_t`

```c
typedef int32_t ls_schur_factor_kind_t;
```

Interior-block factorization kind used by `ls_sparse_schur_analyze()` to eliminate `A_II`.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_SCHUR_CHOLESKY` | `0` | Symmetric positive definite Cholesky factorization of `A_II`. |
| `LS_SCHUR_LDLT` | `1` | Symmetric indefinite `L D Lᵀ` factorization of `A_II`. |
| `LS_SCHUR_LU` | `2` | General non-symmetric LU factorization of `A_II`. |

### `ls_schwarz_variant_t`

```c
typedef int32_t ls_schwarz_variant_t;
```

Overlapping Schwarz domain-decomposition aggregation variant.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_SCHWARZ_RESTRICTED` | `0` | Restricted Additive Schwarz (`RAS`; Cai & Sarkis 1999) — generally faster convergence than AS. |
| `LS_SCHWARZ_ADDITIVE` | `1` | Standard symmetric Additive Schwarz (`AS`) — preserves symmetry for SPD systems with PCG. |
| `LS_SCHWARZ_SCALED_ADDITIVE` | `2` | Partition-of-unity weighted Additive Schwarz (`AS` scaled by overlap multiplicity). |

### `ls_local_solver_kind_t`

```c
typedef int32_t ls_local_solver_kind_t;
```

Local subdomain direct solver selection for Additive Schwarz.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_LOCAL_SOLVER_AUTO` | `0` | Automatically choose Cholesky for symmetric patterns or LU for general matrices. |
| `LS_LOCAL_SOLVER_CHOLESKY` | `1` | Force sparse/dense Cholesky factorization on each local subdomain block. |
| `LS_LOCAL_SOLVER_LU` | `2` | Force sparse/dense LU factorization on each local subdomain block. |

### `ls_coarse_space_kind_t`

```c
typedef int32_t ls_coarse_space_kind_t;
```

Second-level coarse-space correction strategy for scalable two-level Schwarz.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_COARSE_NONE` | `0` | One-level overlapping Schwarz (no coarse-space correction). |
| `LS_COARSE_NICOLAIDES` | `1` | Nicolaides piecewise-constant coarse space (1 mode per subdomain; Nicolaides 1987). |
| `LS_COARSE_SPECTRAL` | `2` | GenEO / local spectral coarse space using lowest generalized eigenmodes per subdomain. |
| `LS_COARSE_SCHUR_INTERFACE` | `3` | Schur-complement interface coarse space coupled across subdomain boundaries. |

### `ls_robust_loss_kind_t`

```c
typedef int32_t ls_robust_loss_kind_t;
```

Robust M-estimator loss kernel `ρ(s)` applied to squared residual block norms
`s = ‖r_i‖₂²` via Iteratively Reweighted Least Squares (`IRLS`; Triggs et al. 2000).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_LOSS_TRIVIAL` | `0` | Ordinary least squares: `ρ(s) = s`. |
| `LS_LOSS_HUBER` | `1` | Huber loss: quadratic for `√s <= δ`, linear for `√s > δ`. |
| `LS_LOSS_CAUCHY` | `2` | Cauchy (Lorentzian) loss: `ρ(s) = δ² log(1 + s / δ²)`. |
| `LS_LOSS_SOFT_L1` | `3` | Smooth L1 (Charbonnier) loss: `ρ(s) = 2 δ² (√(1 + s / δ²) - 1)`. |
| `LS_LOSS_ARCTAN` | `4` | Arctangent loss: `ρ(s) = δ² atan(s / δ²)`. |
| `LS_LOSS_TUKEY` | `5` | Tukey biweight redescending loss (completely rejects outliers beyond `δ`). |

### `ls_nlls_linear_solver_t`

```c
typedef int32_t ls_nlls_linear_solver_t;
```

Inner linear solver strategy for Levenberg-Marquardt and Dogleg trust-region steps.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_NLLS_LINEAR_AUTO` | `0` | Automatic selection based on Jacobian storage (dense vs. CSR) and dimensions. |
| `LS_NLLS_LINEAR_DENSE_CHOLESKY` | `1` | Dense normal-equations Cholesky solve `(Jᵀ W J + λ D²) Δx = -Jᵀ W r`. |
| `LS_NLLS_LINEAR_DENSE_QR` | `2` | Dense QR solve on the augmented damped Jacobian `[√W J; √λ D]`. |
| `LS_NLLS_LINEAR_SPARSE_CHOLESKY` | `3` | Sparse Cholesky solve on normal equations `Jᵀ W J + λ D²`. |
| `LS_NLLS_LINEAR_SPARSE_QR` | `4` | Sparse QR solve on the augmented damped Jacobian. |
| `LS_NLLS_LINEAR_LSQR` | `5` | Iterative matrix-free `LSQR` solve on the damped Jacobian. |
| `LS_NLLS_LINEAR_LSMR` | `6` | Iterative matrix-free `LSMR` solve on the damped Jacobian. |

### `ls_nlls_termination_t`

```c
typedef int32_t ls_nlls_termination_t;
```

Stopping reason reported in `ls_nlls_report_t`termination``.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_NLLS_TERM_GRAD_TOL` | `0` | Converged: infinity/2-norm of gradient `‖Jᵀ W r‖ <= grad_tol`. |
| `LS_NLLS_TERM_STEP_TOL` | `1` | Converged: relative step norm `‖Δx‖ <= step_tol * (‖x‖ + step_tol)`. |
| `LS_NLLS_TERM_COST_TOL` | `2` | Converged: relative cost decrease `ΔF / max(1, F) <= cost_tol`. |
| `LS_NLLS_TERM_MAX_ITERS` | `3` | Terminated without meeting tolerance after `max_iters` outer iterations. |
| `LS_NLLS_TERM_NUMERICAL_FAILURE` | `4` | Aborted due to NaN/Inf evaluation, rank deficiency, or step failure. |

### `ls_forcing_strategy_t`

```c
typedef int32_t ls_forcing_strategy_t;
```

Eisenstat-Walker (1996) inexact Newton forcing-term strategy for JFNK.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_FORCING_FIXED` | `0` | Constant forcing term `η_k = forcing_eta_0`. |
| `LS_FORCING_CHOICE1` | `1` | Eisenstat-Walker Choice 1: adaptive based on actual vs. linearized residual reduction. |
| `LS_FORCING_CHOICE2` | `2` | Eisenstat-Walker Choice 2: `η_k = γ (‖F(x_k)‖ / ‖F(x_{k-1})‖)^α` with safeguarding. |

### `ls_jfnk_krylov_t`

```c
typedef int32_t ls_jfnk_krylov_t;
```

Inner Krylov method for Jacobian-Free Newton-Krylov (`JFNK`) linear subproblems.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_JFNK_GMRES` | `0` | Restarted right-preconditioned `GMRES(m)`. |
| `LS_JFNK_FGMRES` | `1` | Flexible `FGMRES(m)` supporting variable/nonlinear preconditioners. |
| `LS_JFNK_BICGSTAB` | `2` | `BiCGSTAB` (short-recurrence, constant memory). |

### `ls_fd_scheme_t`

```c
typedef int32_t ls_fd_scheme_t;
```

Finite-difference stencil used for matrix-free JVP `J(x) v` when `eval_jvp == NULL`.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_FD_FORWARD` | `0` | First-order forward difference `(F(x + ε v) - F(x)) / ε` (1 extra `F` evaluation per JVP). |
| `LS_FD_CENTRAL` | `1` | Second-order central difference `(F(x + ε v) - F(x - ε v)) / (2 ε)` (2 `F` evaluations per JVP). |

### `ls_qp_status_t`

```c
typedef int32_t ls_qp_status_t;
```

Termination status of the GPU ADMM Quadratic Programming solver.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_QP_SOLVED` | `0` | Optimal primal-dual solution found within `eps_abs` / `eps_rel`. |
| `LS_QP_SOLVED_INACCURATE` | `1` | Terminated near optimum with relaxed accuracy after polishing or max iterations. |
| `LS_QP_PRIMAL_INFEASIBLE` | `2` | Primal infeasibility certificate detected (`A x ∈ [l, u]` has no solution). |
| `LS_QP_DUAL_INFEASIBLE` | `3` | Dual infeasibility (unbounded below) certificate detected. |
| `LS_QP_MAX_ITERS_REACHED` | `4` | Iteration limit `max_iters` reached without certification. |

### `ls_nystrom_sketch_t`

```c
typedef int32_t ls_nystrom_sketch_t;
```

Sketching distribution for the randomized Nyström low-rank PSD approximation.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_NYSTROM_GAUSSIAN` | `0` | Dense i.i.d. standard Gaussian test matrix `Ω ~ N(0, 1)`. |
| `LS_NYSTROM_SRHT` | `1` | Subsampled Randomized Hadamard Transform (`SRHT`) for `O(n² log ℓ)` sketching on dense operators. |

### `ls_cp_init_t`

```c
typedef int32_t ls_cp_init_t;
```

Factor initialization strategy for `CP-ALS`.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_CP_INIT_HOSVD` | `0` | Initialize factor matrices from leading left singular vectors of mode unfoldings (`HOSVD`). |
| `LS_CP_INIT_RANDOM` | `1` | Initialize factor matrices with deterministic pseudorandom entries. |

### `ls_id_side_t`

```c
typedef int32_t ls_id_side_t;
```

Side selector for Interpolative Decomposition (`ID`).

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_ID_COLUMN` | `0` | Column ID: `A ≈ A[:, J] P` selecting `k` skeleton columns. |
| `LS_ID_ROW` | `1` | Row ID: `A ≈ P A[I, :]` selecting `k` skeleton rows. |

### `ls_id_method_t`

```c
typedef int32_t ls_id_method_t;
```

Skeleton selection algorithm for ID and CUR factorizations.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_ID_DIRECT` | `0` | Deterministic column-pivoted QR (`QRCP`) directly on `A` (or `Aᵀ`). |
| `LS_ID_RANDOMIZED` | `1` | Randomized range sketching followed by `QRCP` on the compressed sketch (Martinsson et al. 2011). |

### `ls_cur_core_method_t`

```c
typedef int32_t ls_cur_core_method_t;
```

Core matrix `U` computation method for CUR factorizations `A ≈ C U R`.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_CUR_LEAST_SQUARES` | `0` | Minimum-Frobenius-norm optimal core `U = C⁺ A R⁺` (Mahoney & Drineas 2009; Stewart 1999). |
| `LS_CUR_INTERSECTION` | `1` | Fast pseudoinverse of the submatrix intersection `U = (A[I, J])⁺` (Goreinov et al. 1997). |

### `ls_probe_dist_t`

```c
typedef int32_t ls_probe_dist_t;
```

Random probe vector distribution for stochastic trace and diagonal estimators.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_PROBE_RADEMACHER` | `0` | Independent Rademacher entries `±1` (minimum variance for diagonal entries). |
| `LS_PROBE_GAUSSIAN` | `1` | Independent standard normal entries `N(0, 1)`. |
| `LS_PROBE_SPHERE` | `2` | Uniformly distributed on the radius-`√n` sphere (`‖ω‖₂ = √n`, optimal for XTrace). |

### `ls_matfun_kind_t`

```c
typedef int32_t ls_matfun_kind_t;
```

Scalar matrix function `f(A)` supported by implicit Hutch++ / SLQ trace estimators.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_MATFUN_LOG` | `0` | Log-determinant `tr(log(A)) = log det(A)` for SPD `A`. |
| `LS_MATFUN_EXP` | `1` | Exponential trace `tr(exp(param * A))` (partition function / Estrada index). |
| `LS_MATFUN_INV` | `2` | Inverse trace `tr((A + param * I)⁻¹)` (resolvent / generalized cross-validation). |
| `LS_MATFUN_SQRT` | `3` | Square-root trace `tr(A^(1/2))` (nuclear norm for PSD `A`). |
| `LS_MATFUN_POW` | `4` | Fractional power trace `tr(A^param)` (Schatten-`p` norm / spectral moments). |
| `LS_MATFUN_ENTROPY` | `5` | Von Neumann entropy `-tr(A log(A))` for PSD density operators `A`. |

### `ls_low_precision_t`

```c
typedef int32_t ls_low_precision_t;
```

Low-precision Tensor Core / MMA compute format selector.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_LOWP_NONE` | `-1` | Disabled — use native full-precision `f32`/`f64` arithmetic. |
| `LS_LOWP_F16` | `0` | IEEE-754 binary16 (`f16`) inputs with `f32` accumulation (SM 7.0+ Volta / Tensor Cores). |
| `LS_LOWP_BF16` | `1` | Brain floating-point (`bf16`) inputs with `f32` accumulation (SM 8.0+ Ampere+; same exponent range as `f32`). |
| `LS_LOWP_TF32` | `2` | TensorFloat-32 (`tf32`, 19-bit) inputs with `f32` accumulation (SM 8.0+ Ampere+). |

### `ls_refinement_strategy_t`

```c
typedef int32_t ls_refinement_strategy_t;
```

Iterative refinement update strategy for low-precision mixed-precision solvers.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_REFINEMENT_CLASSICAL` | `0` | Classical stationary iterative refinement `x_{k+1} = x_k + M⁻¹ r_k` (requires `κ(A) < u_low⁻¹`). |
| `LS_REFINEMENT_GMRES_IR` | `1` | Preconditioned `GMRES-IR` (Carson & Higham 2018), converging even for `κ(A)` up to `u_low⁻¹ u_work⁻¹/²`. |

### `ls_dist_precond_t`

```c
typedef int32_t ls_dist_precond_t;
```

Distributed / multi-GPU preconditioner selector for `ls_mg_*_solve` Krylov solvers.

| Constant | Value | Description |
| --- | ---: | --- |
| `LS_DIST_PRECOND_IDENTITY` | `0` | No preconditioning (`M = I`). |
| `LS_DIST_PRECOND_JACOBI` | `1` | Distributed diagonal Jacobi preconditioning. |
| `LS_DIST_PRECOND_BLOCK_JACOBI_IC0` | `2` | Block-Jacobi with per-GPU local `IC(0)` incomplete Cholesky factorizations. |
| `LS_DIST_PRECOND_BLOCK_JACOBI_ILU0` | `3` | Block-Jacobi with per-GPU local `ILU(0)` incomplete LU factorizations. |
| `LS_DIST_PRECOND_BLOCK_JACOBI_CHOLESKY` | `4` | Block-Jacobi with per-GPU exact sparse Cholesky subdomain solves. |
| `LS_DIST_PRECOND_BLOCK_JACOBI_LU` | `5` | Block-Jacobi with per-GPU exact sparse LU subdomain solves. |
| `LS_DIST_PRECOND_RAS` | `6` | Distributed overlapping Restricted Additive Schwarz (`RAS`) across GPU partitions. |

## Opaque Handles

All opaque handles are heap-allocated GPU or solver objects owned by the caller and released via their matching `ls_*_destroy()` function (passing `NULL` is always a safe no-op).

| Handle Typedef | Description |
| --- | --- |
| `ls_context_t` | Opaque GPU execution context owning the device handle, command queue/stream, and internal kernel cache. Shared across all data containers and solvers created on the same backend. Free with `ls_context_destroy()`. |
| `ls_vec_t` | Opaque 1D dense real vector stored in GPU device memory (`f32` or `f64`). Free with `ls_vec_destroy()`. |
| `ls_dense_t` | Opaque 2D dense real matrix stored in column-major (BLAS/LAPACK) order in GPU device memory. Free with `ls_dense_destroy()`. |
| `ls_csr_t` | Opaque Compressed Sparse Row (CSR) real matrix in GPU memory using 0-based 32-bit `int32_t` row pointers and column indices. Supports zero-allocation numeric value updates while keeping its sparsity pattern ID intact. Free with `ls_csr_destroy()`. |
| `ls_batched_t` | Opaque strided-batched collection of `batch_count` equal-sized dense real matrices stored contiguously in column-major order per slice on GPU for high-throughput batched BLAS, Cholesky, LU, QR, EVD, and SVD. Free with `ls_batched_destroy()`. |
| `ls_batched_lu_pivots_t` | Opaque pivot-index array produced by `ls_getrf_strided_batched()` and consumed by `ls_getrs_strided_batched()` / `ls_getrs_vec_strided_batched()`. Free with `ls_batched_lu_pivots_destroy()`. |
| `ls_dense_lu_t` | Opaque reusable dense LU factorization (`P A = L U`) with partial pivoting on GPU for solving multiple right-hand sides or repeated refactorizations of general square dense systems. Free with `ls_dense_lu_destroy()`. |
| `ls_sparse_cholesky_t` | Opaque GPU supernodal sparse Cholesky solver (`P A Pᵀ = L Lᵀ`) for symmetric positive definite (SPD) systems (e.g., FEM elliptic PDEs, normal equations, Gaussian processes). Separates one-time symbolic analysis from repeated numeric factorizations and triangular solves. Free with `ls_sparse_cholesky_destroy()`. |
| `ls_sparse_ldlt_t` | Opaque GPU supernodal sparse Bunch-Kaufman `L D Lᵀ` solver (`P A Pᵀ = L D Lᵀ` with 1×1 and 2×2 pivots) for symmetric indefinite systems (KKT saddle-point systems, interior-point methods, acoustic Helmholtz). Reports exact matrix inertia. Free with `ls_sparse_ldlt_destroy()`. |
| `ls_sparse_lu_t` | Opaque GPU supernodal sparse LU solver (`P A Q = L U`) with static/partial pivoting and optional MC64 maximum-weight matching for general non-symmetric sparse systems (CFD, circuit simulation, coupled multiphysics). Free with `ls_sparse_lu_destroy()`. |
| `ls_sparse_qr_t` | Opaque GPU multifrontal sparse Householder QR solver (`A Q_c = Q R`) for overdetermined sparse linear least-squares problems (`min_x ‖A x − b‖₂`) and rank-revealing factorizations. Free with `ls_sparse_qr_destroy()`. |
| `ls_precond_t` | Opaque real preconditioner handle (`z ← M⁻¹ r`) usable with all real Krylov iterative solvers and eigensolvers (Identity, Jacobi, Block-Jacobi, IC(0)/ILU(0), IC(k)/ILU(k), ILUT, ParILU(0), ParIC(0), AMG, SPAI, AINV, Additive Schwarz, Nyström, or custom callback). Free with `ls_precond_destroy()`. |
| `ls_csr_transpose_pair_t` | Opaque pair storing a sparse CSR matrix `A` alongside its explicit CSR transpose `Aᵀ` (plus scatter map for fast in-place value updates), enabling high-bandwidth `A x` and `Aᵀ y` products in `ls_cgnr_solve()` for sparse least-squares and Levenberg-Marquardt solves. Free with `ls_csr_transpose_pair_destroy()`. |
| `ls_bsr_t` | Opaque Block Sparse Row (BSR) real matrix on GPU with uniform `b × b` dense blocks, maximizing register reuse in vector PDEs (elasticity, CFD, structural FEA). Free with `ls_bsr_destroy()`. |
| `ls_dense_ldlt_t` | Opaque dense symmetric indefinite Bunch-Kaufman `L D Lᵀ` factorization (`P A Pᵀ = L D Lᵀ`) on GPU with exact inertia reporting. Free with `ls_dense_ldlt_destroy()`. |
| `ls_complex_vec_t` | Opaque 1D dense complex vector (`c32` or `c64` backed by split or interleaved GPU storage). Free with `ls_complex_vec_destroy()`. |
| `ls_complex_dense_t` | Opaque 2D dense column-major complex matrix (`c32` or `c64`) in GPU memory. Free with `ls_complex_dense_destroy()`. |
| `ls_complex_csr_t` | Opaque 0-based 32-bit CSR complex sparse matrix (`c32` or `c64`) in GPU memory. Free with `ls_complex_csr_destroy()`. |
| `ls_complex_sparse_cholesky_t` | Opaque GPU supernodal sparse Hermitian positive definite Cholesky solver (`P A Pᵀ = L Lᴴ`). Free with `ls_complex_sparse_cholesky_destroy()`. |
| `ls_complex_sparse_ldlt_t` | Opaque GPU supernodal complex sparse `L D Lᴴ` (Hermitian) or `L D Lᵀ` (complex-symmetric) direct solver for wave, acoustic, and electromagnetic systems. Free with `ls_complex_sparse_ldlt_destroy()`. |
| `ls_complex_sparse_lu_t` | Opaque GPU supernodal complex sparse LU solver (`P A Q = L U`) for general non-Hermitian complex sparse linear systems. Free with `ls_complex_sparse_lu_destroy()`. |
| `ls_complex_sparse_qr_t` | Opaque GPU multifrontal complex sparse QR solver (`A P = Q R`) for overdetermined complex least-squares systems (`min_x ‖A x − b‖₂`). Free with `ls_complex_sparse_qr_destroy()`. |
| `ls_complex_precond_t` | Opaque complex preconditioner handle (`z ← M⁻¹ r`) supporting Identity, Jacobi, IC(0), and ILU(0) for complex Krylov solvers (`ZPCG`, `ZBiCGSTAB`, `ZMINRES`, `ZCOCG`, `ZGMRES`). Free with `ls_complex_precond_destroy()`. |
| `ls_csr64_t` | Opaque 64-bit-indexed (`int64_t`) CSR real sparse matrix on GPU supporting graphs and meshes exceeding `2³¹ − 1` non-zeros or rows/columns. Free with `ls_csr64_destroy()`. |
| `ls_tri_analysis64_t` | Opaque level-schedule symbolic analysis handle for 64-bit-indexed sparse triangular solves (`ls_csr64_sptrsv`). Free with `ls_tri_analysis64_destroy()`. |
| `ls_sparse_cholesky64_t` | Opaque 64-bit-indexed GPU supernodal sparse Cholesky solver (`P A Pᵀ = L Lᵀ`). Free with `ls_sparse_cholesky64_destroy()`. |
| `ls_sparse_ldlt64_t` | Opaque 64-bit-indexed GPU supernodal sparse symmetric indefinite `L D Lᵀ` solver. Free with `ls_sparse_ldlt64_destroy()`. |
| `ls_sparse_lu64_t` | Opaque 64-bit-indexed GPU supernodal sparse non-symmetric LU solver (`P A Q = L U`). Free with `ls_sparse_lu64_destroy()`. |
| `ls_sparse_qr64_t` | Opaque 64-bit-indexed GPU multifrontal sparse QR solver (`A P = Q R`). Free with `ls_sparse_qr64_destroy()`. |
| `ls_gpu_buf_view_t` | Opaque lifetime guard keeping an exported raw GPU buffer handle valid for zero-copy interoperability with external CUDA/Vulkan/WebGPU kernels (e.g., DLPack, PyTorch, JAX). Free with `ls_gpu_buf_view_destroy()`. |
| `ls_sparse_vec_t` | Opaque sparse 1D vector on GPU storing `(indices, values)` pairs for gather, scatter, sparse-dense inner product (`SpVV`), `AXPBY`, and Givens rotations. Free with `ls_sparse_vec_destroy()`. |
| `ls_csc_t` | Opaque Compressed Sparse Column (CSC) real matrix on GPU with 0-based 32-bit indices. Free with `ls_csc_destroy()`. |
| `ls_coo_t` | Opaque Coordinate (COO) triplet real sparse matrix on GPU with 0-based 32-bit indices. Free with `ls_coo_destroy()`. |
| `ls_complex_csc_t` | Opaque Compressed Sparse Column (CSC) complex sparse matrix on GPU. Free with `ls_complex_csc_destroy()`. |
| `ls_complex_bsr_t` | Opaque Block Sparse Row (BSR) complex sparse matrix on GPU with uniform `b × b` dense blocks. Free with `ls_complex_bsr_destroy()`. |
| `ls_complex_csr64_t` | Opaque 64-bit-indexed (`int64_t`) CSR complex sparse matrix on GPU. Free with `ls_complex_csr64_destroy()`. |
| `ls_sparse_schur_t` | Opaque GPU sparse Schur-complement solver partitioning `A` into interior (`I`) and interface (`S`) unknowns to form `S_comp = A_SS − A_SI A_II⁻¹ A_IS` for substructuring, bundle adjustment, and domain decomposition. Free with `ls_sparse_schur_destroy()`. |
| `ls_batched_sparse_cholesky_t` | Opaque batched sparse Cholesky solver factorizing and solving a uniform-pattern batch of SPD CSR matrices simultaneously on GPU (e.g., stochastic FEM, ensemble MPC). Free with `ls_batched_sparse_cholesky_destroy()`. |
| `ls_batched_sparse_ldlt_t` | Opaque batched sparse symmetric indefinite `L D Lᵀ` solver for uniform-pattern batches of symmetric indefinite CSR matrices. Free with `ls_batched_sparse_ldlt_destroy()`. |
| `ls_batched_sparse_lu_t` | Opaque batched sparse non-symmetric LU solver for uniform-pattern batches of general CSR matrices. Free with `ls_batched_sparse_lu_destroy()`. |
| `ls_hybrid_sparse_cholesky_t` | Opaque hybrid host/device out-of-core supernodal sparse Cholesky solver capable of factorizing matrices whose factors exceed GPU VRAM by staging slabs between host and device. Free with `ls_hybrid_sparse_cholesky_destroy()`. |
| `ls_sellcs_t` | Opaque Sliced ELLPACK (`SELL-C-σ`; Kreutzer et al. 2014) sparse matrix on GPU delivering coalesced, low-padding SpMV/SpMM on irregular meshes and graphs. Free with `ls_sellcs_destroy()`. |
| `ls_blocked_ell_t` | Opaque Blocked-ELL sparse matrix on GPU storing uniform `b × b` dense blocks per padded ELL row for high-throughput SpMV/SpMM and Tensor Core workloads. Free with `ls_blocked_ell_destroy()`. |
| `ls_anderson_t` | Opaque GPU Anderson Acceleration (Type-II AA; Walker & Ni 2011) handle accelerating fixed-point iterations `x_{k+1} = G(x_k)` via windowed least-squares mixing with condition-number safeguarding. Free with `ls_anderson_destroy()`. |
| `ls_admm_qp_t` | Opaque GPU OSQP-style ADMM quadratic programming solver (Stellato et al. 2020) solving `min ½ xᵀ P x + qᵀ x` subject to `l ≤ A x ≤ u` with cached KKT factorization, Ruiz equilibration, adaptive `ρ`, warm-starting, and active-set polishing. Free with `ls_admm_qp_destroy()`. |
| `ls_tensor_t` | Opaque handle to an N-dimensional GPU dense tensor stored in Fortran (mode-0 fastest) order. |
| `ls_tucker_t` | Opaque handle to a Tucker decomposition `X ≈ G ×₁ U₁ ×₂ U₂ … ×_d U_d`. |
| `ls_cp_t` | Opaque handle to a Canonical Polyadic (`CP`) decomposition `X ≈ ∑_r λ_r a_r^(1) ∘ … ∘ a_r^(d)`. |
| `ls_tt_t` | Opaque handle to a Tensor-Train (`TT`) decomposition `X(i₁,…,i_d) = G₁(i₁) G₂(i₂) … G_d(i_d)`. |
| `ls_id_t` | Opaque handle to a Column or Row Interpolative Decomposition (`A ≈ C P` or `A ≈ P R`). |
| `ls_cur_t` | Opaque handle to a CUR matrix factorization `A ≈ C U R` built from actual columns and rows. |
| `ls_mg_context_t` | Opaque handle to a multi-GPU execution context spanning multiple CUDA or WebGPU devices. |
| `ls_mg_sparse_cholesky_t` | Opaque handle to a multi-GPU nested-dissection / multifrontal sparse Cholesky solver. |
| `ls_mg_sparse_ldlt_t` | Opaque handle to a multi-GPU symmetric indefinite sparse `L D Lᵀ` solver. |
| `ls_mg_sparse_lu_t` | Opaque handle to a multi-GPU general nonsymmetric sparse LU solver. |

## Callback Function Pointer Typedefs

### `ls_apply_fn`

```c
typedef ls_status_t (*ls_apply_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_vec_t*           y,
    void*               user_data
);
```

Callback signature for custom matrix-free linear operators (`y ← A x`), preconditioners
(`z ← M⁻¹ r`), nonlinear residuals (`r ← F(x)`), and fixed-point maps (`g ← G(x)`).

The `ctx`, `x`, and `y` handles are borrowed for the duration of the callback;
do NOT call `ls_context_destroy()` or `ls_vec_destroy()` on them, and do NOT retain
pointers to them after returning.

**Parameters**

- `ctx` — Borrowed GPU execution context.
- `x` — Borrowed input GPU vector.
- `y` — Borrowed output GPU vector to overwrite with the operator result.
- `user_data` — Opaque caller-supplied context pointer passed through unchanged.

**Returns:** `LS_OK` (`0`) on success, or any negative `ls_status_t` to abort the enclosing solver with `LS_ERR_CALLBACK_FAILED`.

### `ls_nlls_dense_jac_fn`

```c
typedef ls_status_t (*ls_nlls_dense_jac_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_dense_t**        out_jac,
    void*               user_data
);
```

User callback evaluating the dense `m × n` Jacobian matrix `J(x)` for nonlinear
least-squares optimization.

The callback must allocate `*out_jac` (e.g., via `ls_dense_from_col_major_f64()` or
`ls_dense_from_col_major_f32()`); ownership transfers to the solver, which destroys it.

**Parameters**

- `ctx` — Active GPU execution context.
- `x` — Current parameter vector of length `n`.
- `out_jac` — Must be set to a newly allocated `m × n` dense matrix `J(x)`.
- `user_data` — Opaque user context pointer passed to the solver.

**Returns:** `LS_OK` on success, or an error code to abort optimization.

### `ls_nlls_csr_jac_fn`

```c
typedef ls_status_t (*ls_nlls_csr_jac_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_csr_t**          out_jac,
    void*               user_data
);
```

User callback evaluating the sparse `m × n` CSR Jacobian matrix `J(x)` for nonlinear
least-squares optimization.

Ownership of `*out_jac` transfers to the solver, which destroys it after use.

**Parameters**

- `ctx` — Active GPU execution context.
- `x` — Current parameter vector of length `n`.
- `out_jac` — Must be set to a newly allocated `m × n` CSR matrix `J(x)`.
- `user_data` — Opaque user context pointer passed to the solver.

**Returns:** `LS_OK` on success, or an error code to abort optimization.

### `ls_jfnk_jvp_fn`

```c
typedef ls_status_t (*ls_jfnk_jvp_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    const ls_vec_t*     v,
    ls_vec_t*           jv,
    void*               user_data
);
```

User callback evaluating an analytic Jacobian-vector product `jv = J(x) v` for JFNK.

**Parameters**

- `ctx` — Active GPU execution context.
- `x` — Current Newton iterate of length `dim`.
- `v` — Direction vector of length `dim`.
- `jv` — Pre-allocated output vector of length `dim` to receive `J(x) v`.
- `user_data` — Opaque user context pointer passed to `ls_jfnk_solve()`.

**Returns:** `LS_OK` on success, or an error code to abort the solve.

## POD Configuration & Report Structs

### `ls_iterative_config_t`

Convergence and iteration controls for standard Krylov solvers (PCG, CGNR, BiCGSTAB, MINRES).
Initialize with `ls_iterative_config_default()` before overriding individual fields.

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum number of Krylov iterations before terminating with `LS_ERR_NON_CONVERGENCE`. |
| `rtol` | `double rtol` | Relative residual stopping tolerance (`‖r‖₂ ≤ max(atol, rtol · ‖b‖₂)`). |
| `atol` | `double atol` | Absolute residual stopping tolerance (`‖r‖₂ ≤ atol`). |
| `check_interval` | `size_t check_interval` | Interval (in iterations) between explicit residual norm checks (`1` checks every iteration). |

### `ls_gmres_config_t`

Configuration parameters for restarted GMRES and Flexible GMRES (FGMRES).
Initialize with `ls_gmres_config_default()` before overriding individual fields.

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum total Arnoldi iterations across all restart cycles. |
| `restart` | `size_t restart` | Restart subspace dimension `m` (Krylov basis vectors retained per cycle). |
| `rtol` | `double rtol` | Relative residual stopping tolerance (`‖r‖₂ ≤ max(atol, rtol · ‖b‖₂)`). |
| `atol` | `double atol` | Absolute residual stopping tolerance. |
| `reorthogonalize` | `int reorthogonalize` | Non-zero to perform classical/modified Gram-Schmidt reorthogonalization (DGKS) for numerical stability. |

### `ls_solve_report_t`

Convergence diagnostics returned by Krylov iterative solvers.

| Field | Declaration | Description |
| --- | --- | --- |
| `iterations` | `size_t iterations` | Number of Krylov iterations performed. |
| `residual_norm` | `double residual_norm` | Final Euclidean residual norm `‖b − A x‖₂`. |
| `relative_residual` | `double relative_residual` | Final relative residual norm `‖b − A x‖₂ / ‖b‖₂`. |
| `converged` | `int converged` | Non-zero (`1`) if stopping tolerances were satisfied; `0` otherwise. |

### `ls_refinement_config_t`

Configuration parameters for mixed-precision iterative refinement (`f32` factorization
refined to `f64` accuracy). Initialize with `ls_refinement_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum number of iterative refinement steps. |
| `rtol` | `double rtol` | Relative residual convergence tolerance in working (`f64`) precision. |
| `atol` | `double atol` | Absolute residual convergence tolerance in working (`f64`) precision. |

### `ls_refinement_report_t`

Convergence diagnostics returned by mixed-precision iterative refinement routines.

| Field | Declaration | Description |
| --- | --- | --- |
| `iterations` | `size_t iterations` | Number of refinement iterations executed. |
| `residual_norm` | `double residual_norm` | Final residual norm `‖b − A x‖₂` in working precision. |
| `relative_residual` | `double relative_residual` | Final relative residual norm `‖b − A x‖₂ / ‖b‖₂`. |
| `converged` | `int converged` | Non-zero (`1`) if convergence criteria were met; `0` otherwise. |

### `ls_ldlt_config_t`

Pivoting and regularization controls for sparse symmetric indefinite `L D Lᵀ` factorization.
Initialize with `ls_ldlt_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `pivot_threshold` | `double pivot_threshold` | Bunch-Kaufman threshold pivoting parameter `u ∈ (0, 1]` controlling stability vs. fill-in (default `0.01`). |
| `static_reg` | `double static_reg` | Static diagonal regularization `ε ≥ 0` added to near-zero pivots to prevent breakdown (`0.0` disables). |

### `ls_inertia_t`

Exact Sylvester inertia `(n₊, n₋, n₀)` of a symmetric matrix `A = L D Lᵀ`, giving the
counts of positive, negative, and zero eigenvalues (computed directly from the 1×1 and 2×2
diagonal blocks of `D`).

| Field | Declaration | Description |
| --- | --- | --- |
| `positive` | `size_t positive` | Number of strictly positive eigenvalues. |
| `negative` | `size_t negative` | Number of strictly negative eigenvalues. |
| `zero` | `size_t zero` | Number of zero (singular) eigenvalues. |

### `ls_sparse_lu_config_t`

Configuration parameters for sparse non-symmetric LU factorization (`P A Q = L U`).
Initialize with `ls_sparse_lu_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `ordering` | `ls_ordering_t ordering` | Fill-reducing column permutation strategy (e.g., `LS_ORDERING_COLAMD` or `LS_ORDERING_AMD`). |
| `use_matching` | `int use_matching` | Non-zero to enable MC64 maximum-weight bipartite matching (Duff & Koster 2001) to place large entries on the diagonal before pivoting. |
| `pivot_perturbation` | `double pivot_perturbation` | Static pivot perturbation threshold `ε ≥ 0` for replacing tiny pivots (`0.0` uses default/no perturbation). |

### `ls_complex64_t`

Double-precision complex scalar `z = re + i · im` passed by value across the C ABI.

| Field | Declaration | Description |
| --- | --- | --- |
| `re` | `double re` | Real part `Re(z)`. |
| `im` | `double im` | Imaginary part `Im(z)`. |

### `ls_amg_config_t`

Configuration parameters for Algebraic Multigrid (`AMG`) preconditioner construction
(Vaněk, Mandel & Brezina 1996; Ruge & Stüben 1987). Initialize with `ls_amg_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `method` | `ls_amg_method_t method` | Coarsening/prolongation method (`LS_AMG_SMOOTHED_AGGREGATION` or `LS_AMG_CLASSICAL`). |
| `cycle` | `ls_amg_cycle_t cycle` | Multigrid cycle type (`LS_AMG_CYCLE_V`, `LS_AMG_CYCLE_W`, or `LS_AMG_CYCLE_K`). |
| `pre_sweeps` | `size_t pre_sweeps` | Number of pre-smoothing sweeps per multigrid level. |
| `post_sweeps` | `size_t post_sweeps` | Number of post-smoothing sweeps per multigrid level. |
| `strength_threshold` | `double strength_threshold` | Strong-connection threshold `θ ∈ (0, 1)` used to filter weak off-diagonal couplings. |
| `chebyshev_degree` | `size_t chebyshev_degree` | Polynomial Chebyshev smoother degree (when `> 0`; `0` uses damped Jacobi smoothing). |

### `ls_fcg_config_t`

Configuration parameters for Flexible Conjugate Gradient (`FCG(m)`; Notay 2000), allowing
variable/nonlinear SPD preconditioners such as K-cycle AMG. Initialize with `ls_fcg_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum number of FCG iterations. |
| `truncation` | `size_t truncation` | Truncation window `m_max` of previous `A`-orthogonal search directions retained. |
| `rtol` | `double rtol` | Relative residual stopping tolerance. |
| `atol` | `double atol` | Absolute residual stopping tolerance. |

### `ls_idrs_config_t`

Configuration parameters for Induced Dimension Reduction (`IDR(s)`; Sonneveld & van Gijzen 2008)
for general non-symmetric linear systems. Initialize with `ls_idrs_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum number of matrix-vector products / iterations. |
| `s` | `size_t s` | Shadow subspace dimension `s ≥ 1` (typically `s = 4` or `s = 8`). |
| `rtol` | `double rtol` | Relative residual stopping tolerance. |
| `atol` | `double atol` | Absolute residual stopping tolerance. |
| `angle` | `double angle` | Angle parameter `ω_angle ∈ [0, 1]` safeguarding the smoothing parameter `ω` against near-orthogonality (typically `0.7`). |

### `ls_lobpcg_config_t`

Configuration parameters for Locally Optimal Block Preconditioned Conjugate Gradient
(`LOBPCG`; Knyazev 2001) symmetric sparse eigensolver. Initialize with `ls_lobpcg_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `num_eigenvalues` | `size_t num_eigenvalues` | Number of extreme eigenpairs `k` requested. |
| `block_size` | `size_t block_size` | Search block width (`≥ num_eigenvalues`; extra columns accelerate convergence for clustered spectra). |
| `target` | `ls_eigen_target_t target` | Spectral target (`LS_EIG_SMALLEST_ALGEBRAIC`, `LS_EIG_LARGEST_ALGEBRAIC`, etc.). |
| `tol` | `double tol` | Relative eigenresidual convergence tolerance `‖A v − λ v‖₂ / (‖A‖ · ‖v‖₂)`. |
| `max_iter` | `size_t max_iter` | Maximum number of LOBPCG block iterations. |
| `seed` | `uint64_t seed` | Deterministic PRNG seed for initial trial subspace generation. |

### `ls_lanczos_config_t`

Configuration parameters for Thick-Restart Lanczos symmetric sparse eigensolver
(Wu & Simon 2000). Initialize with `ls_lanczos_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `num_eigenvalues` | `size_t num_eigenvalues` | Number of desired eigenpairs `k`. |
| `target` | `ls_eigen_target_t target` | Spectral target region (`ls_eigen_target_t`). |
| `ncv` | `size_t ncv` | Krylov subspace dimension (`ncv > num_eigenvalues`; `0` chooses an automatic size). |
| `tol` | `double tol` | Relative Ritz residual tolerance. |
| `max_restarts` | `size_t max_restarts` | Maximum number of thick-restart cycles. |
| `seed` | `uint64_t seed` | Deterministic PRNG seed for the starting Lanczos vector. |

### `ls_arnoldi_config_t`

Configuration parameters for Implicitly Restarted / Krylov-Schur Arnoldi non-symmetric
sparse eigensolver (Stewart 2001, Lehoucq & Sorensen 1996). Initialize with `ls_arnoldi_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `num_eigenvalues` | `size_t num_eigenvalues` | Number of desired complex eigenpairs `k`. |
| `target` | `ls_nonsym_eigen_target_t target` | Spectral target region (`ls_nonsym_eigen_target_t`). |
| `ncv` | `size_t ncv` | Krylov-Schur subspace dimension (`ncv > num_eigenvalues`; `0` chooses an automatic size). |
| `tol` | `double tol` | Relative Schur/Ritz residual tolerance. |
| `max_restarts` | `size_t max_restarts` | Maximum number of Krylov-Schur restart cycles. |
| `seed` | `uint64_t seed` | Deterministic PRNG seed for the starting Arnoldi vector. |

### `ls_rsvd_config_t`

Configuration parameters for Randomized Singular Value Decomposition (`rSVD`; Halko,
Martinsson & Tropp 2011). Initialize with `ls_rsvd_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `rank` | `size_t rank` | Target low-rank approximation rank `k`. |
| `oversampling` | `size_t oversampling` | Oversampling parameter `p` (sample matrix has `k + p` columns; typically `10`). |
| `power_iters` | `size_t power_iters` | Number of subspace power iterations `q` (improves accuracy for slowly decaying spectra). |
| `seed` | `uint64_t seed` | Deterministic PRNG seed for the random Gaussian test matrix `Ω`. |

### `ls_iluk_config_t`

Configuration parameters for level-of-fill Incomplete LU `ILU(k)` and Incomplete Cholesky
`IC(k)` preconditioners (Saad 2003). Initialize with `ls_iluk_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `fill_level` | `size_t fill_level` | Allowed symbolic fill level `k ≥ 0` (`0` reproduces zero-fill `ILU(0)` / `IC(0)`). |
| `ordering` | `ls_ordering_t ordering` | Fill-reducing/bandwidth-minimizing ordering applied before factorization (e.g., `LS_ORDERING_RCM`). |
| `use_par_factor` | `int use_par_factor` | Non-zero to compute numeric factors via asynchronous fixed-point sweeps (Chow & Patel 2015) instead of sequential level-scheduled factorization. |
| `par_sweeps` | `size_t par_sweeps` | Number of parallel fixed-point sweeps when `use_par_factor != 0`. |
| `diag_shift` | `double diag_shift` | Non-negative diagonal shift `σ ≥ 0` added to improve robustness on near-singular / indefinite matrices. |

### `ls_ilut_config_t`

Configuration parameters for dual-threshold Incomplete LU `ILUT(τ, p)` (Saad 1994).
Initialize with `ls_ilut_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `drop_tol` | `double drop_tol` | Relative drop tolerance `τ`: entries smaller than `τ · ‖row_i‖` are discarded. |
| `max_fill_per_row` | `size_t max_fill_per_row` | Maximum number of largest fill entries `p` kept per row in `L` and in `U`. |
| `pivot_tol` | `double pivot_tol` | Partial pivoting threshold `∈ [0, 1]` (non-zero enables column/row pivoting in `ILUTP`). |
| `ordering` | `ls_ordering_t ordering` | Ordering applied prior to `ILUT` factorization. |
| `equilibration` | `ls_equil_method_t equilibration` | Pre-factorization equilibration scaling applied to `A` (`ls_equil_method_t`). |

### `ls_par_ilu_config_t`

Configuration parameters for fine-grained parallel `ParILU(0)` / `ParIC(0)` preconditioners
(Chow & Patel 2015) with asynchronous GPU fixed-point factorization and Jacobi triangular sweeps.
Initialize with `ls_par_ilu_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `sweeps` | `size_t sweeps` | Number of parallel fixed-point factorization sweeps on GPU. |
| `jacobi_apply_sweeps` | `size_t jacobi_apply_sweeps` | Number of damped/exact Jacobi triangular-solve sweeps per preconditioner apply (`0` uses exact level-scheduled SpTRSV). |
| `diag_shift` | `double diag_shift` | Non-negative diagonal shift `σ ≥ 0` for stability on weakly diagonally dominant systems. |
| `ordering` | `ls_ordering_t ordering` | Ordering applied prior to symbolic pattern extraction. |

### `ls_spai_config_t`

Configuration parameters for Sparse Approximate Inverse (`SPAI`; Grote & Huckle 1997)
minimizing `‖A M − I‖_F` over a prescribed sparsity pattern (`M` applied via pure SpMV).
Initialize with `ls_spai_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `power_of_a` | `size_t power_of_a` | Matrix power `p ≥ 1` whose sparsity pattern (`pattern(Aᵖ)`) defines allowed non-zeros of `M`. |
| `regularization` | `double regularization` | Tikhonov regularization `λ ≥ 0` added to each local column least-squares normal system. |

### `ls_ainv_config_t`

Configuration parameters for Factorized Sparse Approximate Inverse (`AINV` / `SAINV`;
Benzi, Meyer & Tůma 1996), constructing `A⁻¹ ≈ Z D⁻¹ Wᵀ` via `A`-biconjugation.
Initialize with `ls_ainv_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `drop_tol` | `double drop_tol` | Drop tolerance `τ` for pruning small entries in the inverse factors `Z` and `W`. |
| `max_nnz_per_col` | `size_t max_nnz_per_col` | Maximum number of non-zeros retained per column of `Z` / `W`. |
| `symmetric` | `int symmetric` | Non-zero to use symmetric SPD `SAINV` (`Z D⁻¹ Zᵀ`); `0` for general non-symmetric `AINV`. |
| `ordering` | `ls_ordering_t ordering` | Reordering strategy applied before biconjugation. |

### `ls_equilibration_config_t`

Configuration parameters for matrix equilibration via `ls_equilibrate_csr()`.
Initialize with `ls_equilibration_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `method` | `ls_equil_method_t method` | Equilibration algorithm (`LS_EQUIL_RUIZ_INF`, `LS_EQUIL_RUIZ_L2`, `LS_EQUIL_SINKHORN_L1`, `LS_EQUIL_MC64`). |
| `max_iters` | `size_t max_iters` | Maximum number of iterative scaling sweeps. |
| `tol` | `double tol` | Convergence tolerance on deviation of row/column norms from unity. |
| `symmetric` | `int symmetric` | Non-zero to enforce symmetric scaling `D_r = D_c` (preserves symmetry of `D A D`). |

### `ls_sqrtm_config_t`

Configuration parameters for coupled Denman-Beavers / Newton matrix square root (`A^{1/2}`
and `A^{-1/2}`; Higham 2008). Initialize with `ls_sqrtm_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum number of Denman-Beavers / Newton iterations. |
| `tol` | `double tol` | Relative residual tolerance `‖X² − A‖_F / ‖A‖_F`. |
| `determinantal_scaling` | `int determinantal_scaling` | Non-zero to enable determinantal scaling accelerating convergence on ill-conditioned spectra. |

### `ls_polar_config_t`

Configuration parameters for QDWH / Newton-Schulz polar decomposition (`A = U H`;
Nakatsukasa, Bai & Gygi 2010). Initialize with `ls_polar_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum number of QDWH iterations (typically converges in `≤ 6` steps even for `κ = 10¹⁶`). |
| `tol` | `double tol` | Convergence tolerance on orthogonality `‖Uᵀ U − I‖_F` and iterate change. |
| `initial_lower_bound` | `double initial_lower_bound` | Optional lower bound estimate on the smallest singular value `σ_min(A) / σ_max(A)` (`≤ 0.0` estimates automatically). |

### `ls_expmv_config_t`

Configuration parameters for Krylov matrix exponential action `w = exp(t A) v`
(Sidje 1998 Expokit / Saad 1992). Initialize with `ls_expmv_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `krylov_dim` | `size_t krylov_dim` | Arnoldi/Lanczos Krylov subspace dimension `m` per substep. |
| `tol` | `double tol` | Local/global error tolerance controlling adaptive time-stepping. |
| `max_substeps` | `size_t max_substeps` | Maximum number of adaptive time substeps permitted. |
| `norm_hint` | `double norm_hint` | Optional upper bound on `‖A‖` (`≤ 0.0` estimates automatically). |

### `ls_expmv_report_t`

Convergence and cost diagnostics returned by `ls_expmv_csr()`, `ls_expmv_symmetric_csr()`,
and `ls_zexpmv_csr()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `substeps` | `size_t substeps` | Number of adaptive time substeps taken to reach `t`. |
| `matvecs` | `size_t matvecs` | Total number of sparse matrix-vector products performed. |
| `error_estimate` | `double error_estimate` | Estimated global approximation error. |
| `converged` | `int converged` | Non-zero (`1`) if `t` was reached within tolerance; `0` otherwise. |

### `ls_gpu_buffer_desc_t`

Raw GPU memory descriptor returned by zero-copy export functions (`ls_*_export_gpu_buf`).

| Field | Declaration | Description |
| --- | --- | --- |
| `kind` | `ls_gpu_memory_kind_t kind` | Backend handle type (`LS_GPU_MEM_CUDA_PTR`, `LS_GPU_MEM_WGPU_BUFFER`, or `LS_GPU_MEM_VULKAN_BUFFER`). |
| `device_id` | `int32_t device_id` | Zero-based GPU device ordinal owning the memory. |
| `handle` | `uint64_t handle` | Raw backend buffer handle or `CUdeviceptr` cast to `uint64_t`. |
| `offset_bytes` | `uint64_t offset_bytes` | Byte offset from the base of `handle` to the first element. |
| `size_bytes` | `uint64_t size_bytes` | Extent of the exported buffer slice in bytes. |

### `ls_riccati_config_t`

Configuration parameters for Continuous (`CARE`) and Discrete (`DARE`) Algebraic Riccati
Equation solvers (Laub 1979, Benner & Byers 2006). Initialize with `ls_riccati_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `care_method` | `ls_care_method_t care_method` | Algorithm used by `ls_care()` (ignored by `ls_dare()`). |
| `tol` | `double tol` | Stopping tolerance on relative Riccati residual norm. |
| `max_iters` | `size_t max_iters` | Maximum number of sign-function / doubling iterations. |
| `newton_polish_steps` | `size_t newton_polish_steps` | Number of Kleinman-Newton polishing steps applied after the initial solve (`0` disables). |

### `ls_riccati_report_t`

Convergence diagnostics returned by `ls_care()` and `ls_dare()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `residual_norm` | `double residual_norm` | Relative residual norm of the algebraic Riccati equation at the computed solution `X`. |
| `iterations` | `size_t iterations` | Number of main iterations performed. |
| `converged` | `int converged` | Non-zero (`1`) if residual tolerance was satisfied; `0` otherwise. |

### `ls_logm_config_t`

Configuration parameters for inverse scaling-and-squaring matrix logarithm (`log(A)`) and
fractional matrix power (`Aᵖ`; Al-Mohy & Higham 2012, Higham 2008). Initialize with `ls_logm_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `max_sqrt_steps` | `size_t max_sqrt_steps` | Maximum number of repeated square-root steps taken to bring `A` close to `I`. |
| `theta` | `double theta` | Threshold `θ` controlling when `‖A^{1/2ˢ} − I‖` is small enough for Padé approximation (`≤ 0.0` uses optimal Padé threshold). |
| `sqrt_tol` | `double sqrt_tol` | Convergence tolerance passed to the inner Denman-Beavers square-root iteration. |
| `sqrt_max_iters` | `size_t sqrt_max_iters` | Maximum iterations for each inner matrix square root. |

### `ls_eksm_config_t`

Configuration parameters for Extended Krylov Subspace Method (`EKSM`; Simoncini 2007)
low-rank sparse Lyapunov and Sylvester solvers. Initialize with `ls_eksm_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `tol` | `double tol` | Relative Lyapunov/Sylvester residual tolerance. |
| `max_iters` | `size_t max_iters` | Maximum number of extended Krylov iterations (each step adds `A` and `A⁻¹` blocks). |
| `trunc_tol` | `double trunc_tol` | SVD truncation tolerance for compressing the low-rank solution factor `Z` (`X ≈ Z Zᵀ`). |
| `max_rank` | `size_t max_rank` | Hard cap on the number of columns (rank) retained in the compressed solution factor (`0` = uncapped). |
| `symmetric_negative_definite` | `int symmetric_negative_definite` | Non-zero when `A` is symmetric negative definite (uses sparse Cholesky on `-A` instead of sparse LU). |
| `ordering` | `ls_ordering_t ordering` | Fill-reducing ordering for the sparse direct factorization of `A`. |

### `ls_adi_config_t`

Configuration parameters for Low-Rank Cholesky-Factor Alternating Direction Implicit
(`LR-CF-ADI`; Penzl 2000, Benner et al. 2013) sparse Lyapunov solver. Initialize with `ls_adi_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `tol` | `double tol` | Relative Lyapunov residual tolerance. |
| `max_iters` | `size_t max_iters` | Maximum number of ADI shift iterations. |
| `num_auto_shifts` | `size_t num_auto_shifts` | Number of Wachspress / Ritz ADI shifts generated automatically when caller passes `shifts == NULL`. |
| `trunc_tol` | `double trunc_tol` | Column compression truncation tolerance for low-rank factor `Z`. |
| `max_rank` | `size_t max_rank` | Hard cap on columns retained in `Z` (`0` = uncapped). |
| `symmetric_negative_definite` | `int symmetric_negative_definite` | Non-zero when `A` is symmetric negative definite (uses sparse Cholesky on `-A + p I`). |
| `ordering` | `ls_ordering_t ordering` | Fill-reducing ordering for the shifted sparse solves `(A + p_k I)⁻¹`. |

### `ls_low_rank_report_t`

Convergence and compression diagnostics returned by low-rank Lyapunov and Sylvester solvers
(`ls_lyap_low_rank_eksm`, `ls_lyap_low_rank_adi`, `ls_sylvester_low_rank_eksm`).

| Field | Declaration | Description |
| --- | --- | --- |
| `residual_norm` | `double residual_norm` | Final relative residual norm `‖A X + X Aᵀ + B Bᵀ‖_F / ‖B Bᵀ‖_F` (or Sylvester analog). |
| `iterations` | `size_t iterations` | Number of EKSM / ADI iterations executed. |
| `rank` | `size_t rank` | Numerical rank (column count) of the returned low-rank factor. |
| `converged` | `int converged` | Non-zero (`1`) if stopping tolerance was satisfied; `0` otherwise. |

### `ls_memory_estimate_t`

Symbolic host/device memory footprint estimate for sparse direct solvers (cuDSS parity).

| Field | Declaration | Description |
| --- | --- | --- |
| `host_bytes` | `size_t host_bytes` | Estimated host RAM required in bytes. |
| `device_bytes` | `size_t device_bytes` | Total estimated GPU device memory required in bytes (`factor_bytes + workspace_bytes`). |
| `factor_bytes` | `size_t factor_bytes` | Estimated GPU bytes required to store the numeric factors (`L`, `D`, `U`). |
| `workspace_bytes` | `size_t workspace_bytes` | Estimated peak transient GPU scratch workspace in bytes during factorization/solve. |

### `ls_logdet_result_t`

Log-determinant result `(sign, log |det(A)|)` computed from sparse direct factors without
floating-point overflow or underflow, so `det(A) = sign · exp(log_abs_det)`.

| Field | Declaration | Description |
| --- | --- | --- |
| `sign` | `double sign` | Sign of the determinant (`+1.0`, `-1.0`, or `0.0` if singular). |
| `log_abs_det` | `double log_abs_det` | Natural logarithm `ln \|det(A)\|` (`-∞` if singular). |

### `ls_ir_config_t`

Configuration parameters for built-in fixed-precision iterative refinement on sparse direct
solvers (`ls_sparse_*_solve_refined`). Initialize with `ls_ir_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `max_steps` | `size_t max_steps` | Maximum number of iterative refinement steps. |
| `rtol` | `double rtol` | Target relative residual tolerance `‖b − A x‖₂ / ‖b‖₂`. |

### `ls_ir_report_t`

Convergence diagnostics returned by built-in sparse direct iterative refinement routines.

| Field | Declaration | Description |
| --- | --- | --- |
| `steps` | `size_t steps` | Number of refinement steps executed. |
| `initial_rel_residual` | `double initial_rel_residual` | Relative residual norm immediately after the initial direct solve (`step 0`). |
| `final_rel_residual` | `double final_rel_residual` | Final relative residual norm after refinement. |
| `converged` | `int converged` | Non-zero (`1`) if `final_rel_residual ≤ rtol`; `0` otherwise. |

### `ls_hybrid_memory_config_t`

Memory budget controls for hybrid host/device out-of-core sparse Cholesky
(`ls_hybrid_sparse_cholesky_*`). Initialize with `ls_hybrid_memory_config_default()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `device_memory_limit_bytes` | `size_t device_memory_limit_bytes` | Maximum GPU device memory budget in bytes (`0` auto-detects available VRAM). |
| `enable_hybrid_mode` | `int enable_hybrid_mode` | Non-zero to permit staging supernodal factor slabs in host RAM when factors exceed `device_memory_limit_bytes`. |

### `ls_hybrid_stats_t`

Runtime memory and slab-staging statistics reported by `ls_hybrid_sparse_cholesky_stats()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `used_hybrid_mode` | `int used_hybrid_mode` | Non-zero (`1`) if out-of-core host staging was activated; `0` if the solve fit entirely in VRAM. |
| `num_slabs` | `size_t num_slabs` | Number of factor slabs partitioned for host/device streaming. |
| `peak_device_bytes` | `size_t peak_device_bytes` | Peak GPU device memory consumed in bytes. |
| `host_staged_bytes` | `size_t host_staged_bytes` | Total factor bytes staged in host RAM. |

### `ls_sellcs_config_t`

Configuration parameters for the Sliced ELLPACK (`SELL-C-σ`) GPU sparse matrix format
(Kreutzer et al. 2014).

| Field | Declaration | Description |
| --- | --- | --- |
| `slice_size` | `size_t slice_size` | Number of rows per warp/SIMD slice `C` (typically 32 on NVIDIA GPUs). |
| `sigma` | `size_t sigma` | Row-sorting window size `σ` (multiple of `slice_size`; `1` disables sorting). |

### `ls_schwarz_config_t`

Configuration for the overlapping Additive Schwarz / Restricted Additive Schwarz
domain-decomposition preconditioner (Toselli & Widlund 2005).

| Field | Declaration | Description |
| --- | --- | --- |
| `num_subdomains` | `size_t num_subdomains` | Number of graph-partitioned subdomains `N_s` (`0` selects automatically). |
| `overlap` | `size_t overlap` | Algebraic overlap depth `δ` in graph hops (`0` = block Jacobi). |
| `variant` | `ls_schwarz_variant_t variant` | `LS_SCHWARZ_RESTRICTED`, `LS_SCHWARZ_ADDITIVE`, or `LS_SCHWARZ_SCALED_ADDITIVE`. |
| `local_solver` | `ls_local_solver_kind_t local_solver` | Local subdomain factorization method. |
| `coarse_space` | `ls_coarse_space_kind_t coarse_space` | Optional second-level coarse space for mesh-independent convergence. |
| `coarse_modes_per_subdomain` | `size_t coarse_modes_per_subdomain` | Number of eigenmodes per subdomain when `coarse_space == LS_COARSE_SPECTRAL`. |
| `multiplicative_coarse` | `int multiplicative_coarse` | Non-zero for hybrid multiplicative coarse correction, zero for additive. |
| `use_gpu_batched` | `int use_gpu_batched` | Non-zero to solve local subdomain blocks concurrently via GPU batched kernels. |

### `ls_lm_config_t`

Configuration for GPU Levenberg-Marquardt nonlinear least-squares optimization
`min_x ½ ∑_i ρ(‖r_i(x)‖₂²)` (Marquardt 1963; Moré 1978; Madsen, Nielsen & Tingleff 2004).

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum outer LM iterations. |
| `grad_tol` | `double grad_tol` | Gradient norm convergence tolerance `‖g‖_∞ <= grad_tol`. |
| `step_tol` | `double step_tol` | Relative parameter step convergence tolerance. |
| `cost_tol` | `double cost_tol` | Relative objective change convergence tolerance. |
| `initial_lambda` | `double initial_lambda` | Initial damping factor `λ₀ > 0`. |
| `min_lambda` | `double min_lambda` | Lower clamp on damping factor `λ`. |
| `max_lambda` | `double max_lambda` | Upper clamp on damping factor `λ`. |
| `max_inner_rejections` | `size_t max_inner_rejections` | Maximum rejected damping increases per outer iteration. |
| `jacobi_scaling` | `int jacobi_scaling` | Non-zero to use Marquardt diagonal column scaling `D_jj = ‖J_{:,j}‖₂`. |
| `min_diagonal` | `double min_diagonal` | Lower clamp on diagonal scaling entries `D_jj`. |
| `max_diagonal` | `double max_diagonal` | Upper clamp on diagonal scaling entries `D_jj`. |
| `loss_kind` | `ls_robust_loss_kind_t loss_kind` | Robust M-estimator loss kernel (`LS_LOSS_TRIVIAL` for standard NLLS). |
| `loss_delta` | `double loss_delta` | Scale parameter `δ > 0` for robust loss kernels. |
| `linear_solver` | `ls_nlls_linear_solver_t linear_solver` | Linear solver for damped trust-region subproblems. |
| `ordering` | `ls_ordering_t ordering` | Fill-reducing ordering for sparse direct inner solvers. |
| `linear_rtol` | `double linear_rtol` | Relative tolerance for iterative (`LSQR`/`LSMR`) inner solves. |
| `linear_max_iters` | `size_t linear_max_iters` | Maximum iterations for iterative inner solves. |

### `ls_dogleg_config_t`

Configuration for Powell's Dogleg trust-region nonlinear least-squares solver
(Powell 1970; Nocedal & Wright 2006).

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum outer trust-region iterations. |
| `grad_tol` | `double grad_tol` | Gradient norm convergence tolerance. |
| `step_tol` | `double step_tol` | Relative parameter step convergence tolerance. |
| `cost_tol` | `double cost_tol` | Relative objective change convergence tolerance. |
| `initial_radius` | `double initial_radius` | Initial trust-region radius `Δ₀ > 0`. |
| `min_radius` | `double min_radius` | Minimum trust-region radius before termination. |
| `max_radius` | `double max_radius` | Maximum trust-region radius cap. |
| `eta` | `double eta` | Step acceptance threshold on gain ratio `ρ > η` (typically `0.05`–`0.1`). |
| `max_inner_rejections` | `size_t max_inner_rejections` | Maximum consecutive radius contractions per outer iteration. |
| `gn_reg` | `double gn_reg` | Small diagonal Tikhonov regularization for Gauss-Newton step stability. |
| `jacobi_scaling` | `int jacobi_scaling` | Non-zero to apply diagonal column scaling to trust region. |
| `min_diagonal` | `double min_diagonal` | Lower clamp on diagonal scaling entries. |
| `max_diagonal` | `double max_diagonal` | Upper clamp on diagonal scaling entries. |
| `loss_kind` | `ls_robust_loss_kind_t loss_kind` | Robust loss kernel (`LS_LOSS_TRIVIAL` for standard NLLS). |
| `loss_delta` | `double loss_delta` | Scale parameter `δ > 0` for robust loss kernels. |
| `linear_solver` | `ls_nlls_linear_solver_t linear_solver` | Inner linear solver for the Gauss-Newton step. |
| `ordering` | `ls_ordering_t ordering` | Fill-reducing ordering for sparse direct inner solvers. |
| `linear_rtol` | `double linear_rtol` | Relative tolerance for iterative inner solves. |
| `linear_max_iters` | `size_t linear_max_iters` | Maximum iterations for iterative inner solves. |

### `ls_nlls_report_t`

Diagnostic report populated by Levenberg-Marquardt and Dogleg NLLS solvers.

| Field | Declaration | Description |
| --- | --- | --- |
| `converged` | `int converged` | Non-zero if a convergence criterion was met. |
| `termination` | `ls_nlls_termination_t termination` | Specific stopping reason (`LS_NLLS_TERM_*`). |
| `iterations` | `size_t iterations` | Outer iterations completed. |
| `residual_evals` | `size_t residual_evals` | Total residual callback evaluations. |
| `jacobian_evals` | `size_t jacobian_evals` | Total Jacobian callback evaluations. |
| `linear_solves` | `size_t linear_solves` | Total inner linear subproblem solves. |
| `initial_cost` | `double initial_cost` | Objective value `½ ∑ ρ(‖r_i(x₀)‖²)` at entry. |
| `final_cost` | `double final_cost` | Objective value at termination. |
| `grad_norm` | `double grad_norm` | Final gradient norm `‖Jᵀ W r‖`. |
| `final_trust_param` | `double final_trust_param` | Final damping `λ` (LM) or trust-region radius `Δ` (Dogleg). |

### `ls_jfnk_config_t`

Configuration for the Jacobian-Free Newton-Krylov (`JFNK`) nonlinear root finder
solving `F(x) = 0` (Knoll & Keyes 2004; Eisenstat & Walker 1996).

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum outer Newton iterations. |
| `atol` | `double atol` | Absolute residual tolerance `‖F(x)‖₂ <= atol`. |
| `rtol` | `double rtol` | Relative residual tolerance `‖F(x)‖₂ <= rtol * ‖F(x₀)‖₂`. |
| `step_tol` | `double step_tol` | Relative step-size stopping tolerance. |
| `forcing_strategy` | `ls_forcing_strategy_t forcing_strategy` | Inexact Newton forcing-term rule (`LS_FORCING_*`). |
| `forcing_eta_0` | `double forcing_eta_0` | Initial / fixed forcing parameter `η₀ ∈ (0, 1)`. |
| `forcing_eta_max` | `double forcing_eta_max` | Upper cap `η_max < 1` on adaptive forcing terms. |
| `forcing_gamma` | `double forcing_gamma` | Multiplier `γ ∈ (0, 1]` for Eisenstat-Walker Choice 2. |
| `forcing_alpha` | `double forcing_alpha` | Exponent `α ∈ (1, 2]` for Eisenstat-Walker Choice 2. |
| `krylov_method` | `ls_jfnk_krylov_t krylov_method` | Inner Krylov solver (`LS_JFNK_GMRES`, `FGMRES`, or `BICGSTAB`). |
| `krylov_restart` | `size_t krylov_restart` | Restart dimension `m` for `GMRES`/`FGMRES`. |
| `max_krylov_iters` | `size_t max_krylov_iters` | Maximum inner Krylov iterations per Newton step. |
| `fd_scheme` | `ls_fd_scheme_t fd_scheme` | Finite-difference JVP stencil when `eval_jvp == NULL`. |
| `fd_eps` | `double fd_eps` | Base perturbation step (`<= 0.0` uses automatic Brown-Saad scaling). |
| `max_line_search_steps` | `size_t max_line_search_steps` | Maximum backtracking Armijo line-search trials per Newton step. |
| `armijo_c1` | `double armijo_c1` | Armijo sufficient-decrease constant `c₁ ∈ (0, 1)` (typically `1e-4`). |
| `min_alpha` | `double min_alpha` | Minimum allowed line-search step length `α_min`. |
| `precond_refresh_interval` | `size_t precond_refresh_interval` | Preconditioner refresh cadence (`0` = never refresh internally). |

### `ls_jfnk_report_t`

Diagnostic report populated by `ls_jfnk_solve()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `converged` | `int converged` | Non-zero if residual or step tolerance was satisfied. |
| `iterations` | `size_t iterations` | Outer Newton iterations performed. |
| `function_evals` | `size_t function_evals` | Total `eval_residual` invocations (including finite-difference JVPs and line search). |
| `jvp_evals` | `size_t jvp_evals` | Total Jacobian-vector products evaluated. |
| `linear_iters` | `size_t linear_iters` | Cumulative inner Krylov iterations across all Newton steps. |
| `initial_residual` | `double initial_residual` | Initial residual norm `‖F(x₀)‖₂`. |
| `final_residual` | `double final_residual` | Final residual norm `‖F(x)‖₂`. |
| `final_step_norm` | `double final_step_norm` | Norm `‖Δx‖₂` of the last accepted Newton step. |

### `ls_anderson_config_t`

Configuration for GPU Anderson Acceleration (`AA(m)`) of fixed-point iterations
`x_{k+1} = g(x_k)` (Anderson 1965; Walker & Ni 2011; Pollock, Rebholz & Xiao 2019).

| Field | Declaration | Description |
| --- | --- | --- |
| `history` | `size_t history` | History window depth `m` (number of previous differences stored). |
| `beta` | `double beta` | Mixing/damping parameter `β ∈ (0, 1]` (`1.0` = undamped). |
| `reg` | `double reg` | Tikhonov regularization added to the small `m × m` normal/QR system. |
| `max_cond` | `double max_cond` | Condition-number threshold triggering column drop or restart. |
| `safeguard_factor` | `double safeguard_factor` | Fallback factor: revert to Picard step if extrapolated residual exceeds `safeguard_factor * ‖f_k‖`. |
| `restart_interval` | `size_t restart_interval` | Periodic history flush interval (`0` = no periodic restart). |
| `max_iters` | `size_t max_iters` | Maximum fixed-point iterations for `ls_anderson_solve()`. |
| `atol` | `double atol` | Absolute fixed-point residual tolerance `‖g(x) - x‖₂ <= atol`. |
| `rtol` | `double rtol` | Relative fixed-point residual tolerance `‖g(x) - x‖₂ <= rtol * ‖g(x₀) - x₀‖₂`. |

### `ls_anderson_report_t`

Diagnostic report populated by `ls_anderson_solve()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `converged` | `int converged` | Non-zero if fixed-point tolerance was reached. |
| `iterations` | `size_t iterations` | Fixed-point iterations completed. |
| `initial_residual` | `double initial_residual` | Initial residual norm `‖g(x₀) - x₀‖₂`. |
| `final_residual` | `double final_residual` | Final residual norm `‖g(x) - x‖₂`. |
| `restarts` | `size_t restarts` | Number of history restarts triggered. |
| `safeguard_fallbacks` | `size_t safeguard_fallbacks` | Number of times the safeguard fell back to a damped Picard step. |

### `ls_admm_qp_config_t`

Configuration for the OSQP-style GPU Alternating Direction Method of Multipliers (`ADMM`)
convex quadratic programming solver (Stellato et al. 2020) for:
`min_x  ½ xᵀ P x + qᵀ x   subject to   l <= A x <= u`.

| Field | Declaration | Description |
| --- | --- | --- |
| `max_iters` | `size_t max_iters` | Maximum ADMM iterations. |
| `eps_abs` | `double eps_abs` | Absolute primal/dual optimality tolerance. |
| `eps_rel` | `double eps_rel` | Relative primal/dual optimality tolerance. |
| `eps_prim_inf` | `double eps_prim_inf` | Primal infeasibility detection tolerance. |
| `eps_dual_inf` | `double eps_dual_inf` | Dual infeasibility detection tolerance. |
| `alpha` | `double alpha` | Over-relaxation parameter `α ∈ (0, 2)` (default `1.6`). |
| `rho` | `double rho` | Initial ADMM penalty parameter `ρ > 0`. |
| `rho_min` | `double rho_min` | Lower bound for adaptive `ρ` updates. |
| `rho_max` | `double rho_max` | Upper bound for adaptive `ρ` updates. |
| `sigma` | `double sigma` | Primal proximal regularization `σ > 0` (typically `1e-6`). |
| `adaptive_rho` | `int adaptive_rho` | Non-zero to dynamically rebalance `ρ` from primal/dual residual ratio. |
| `adaptive_rho_tolerance` | `double adaptive_rho_tolerance` | Minimum multiplicative ratio before triggering a `ρ` refactorization. |
| `check_interval` | `size_t check_interval` | Residual/termination check cadence in iterations (typically `25`). |
| `scaling_iters` | `size_t scaling_iters` | Number of modified Ruiz equilibration passes during setup (`0` disables). |
| `polish` | `int polish` | Non-zero to run active-set KKT solution polishing after ADMM convergence. |
| `polish_delta` | `double polish_delta` | Regularization `δ` for the active-set polish KKT factorization. |
| `polish_refine_iter` | `size_t polish_refine_iter` | Iterative refinement steps during KKT polishing. |
| `ordering` | `ls_ordering_t ordering` | Fill-reducing ordering for the sparse `LDLᵀ` KKT solver. |

### `ls_admm_qp_report_t`

Diagnostic report populated by `ls_admm_qp_solve()`.

| Field | Declaration | Description |
| --- | --- | --- |
| `status` | `ls_qp_status_t status` | Solver termination status (`LS_QP_*`). |
| `iterations` | `size_t iterations` | Total ADMM iterations executed. |
| `rho_updates` | `size_t rho_updates` | Number of adaptive `ρ` updates and KKT refactorizations. |
| `obj_val` | `double obj_val` | Primal objective value `½ xᵀ P x + qᵀ x` at termination. |
| `prim_res` | `double prim_res` | Infinity-norm primal residual `‖A x - z‖_∞`. |
| `dual_res` | `double dual_res` | Infinity-norm dual residual `‖P x + q + Aᵀ y‖_∞`. |
| `polished` | `int polished` | Non-zero if active-set KKT polishing succeeded and improved the solution. |

### `ls_nystrom_config_t`

Configuration for the randomized Nyström approximation `A_nys = U Λ Uᵀ ≈ A` of a symmetric
positive semidefinite operator `A` (Tropp et al. 2017; Frangella, Tropp & Udell 2023).

| Field | Declaration | Description |
| --- | --- | --- |
| `rank` | `size_t rank` | Target Nyström approximation rank `k`. |
| `oversampling` | `size_t oversampling` | Extra sketch columns `p` (`ℓ = k + p`) to stabilize subspace capture. |
| `shift` | `double shift` | Numerical stabilization shift `ν` (`< 0.0` selects adaptive machine-precision shift). |
| `power_iters` | `size_t power_iters` | Optional subspace power iterations `q` (`0` = single pass; `1`–`2` sharpens slow decay). |
| `sketch` | `ls_nystrom_sketch_t sketch` | Test matrix distribution (`LS_NYSTROM_GAUSSIAN` or `LS_NYSTROM_SRHT`). |
| `seed` | `uint64_t seed` | Deterministic PRNG seed for reproducible sketches. |

### `ls_tucker_config_t`

Configuration for Sequentially Truncated HOSVD (`ST-HOSVD`; Vannieuwenhoven, Vandebril &
Meerbergen 2012) and Higher-Order Orthogonal Iteration (`HOOI`; De Lathauwer et al. 2000).

| Field | Declaration | Description |
| --- | --- | --- |
| `rel_tol` | `double rel_tol` | `< 0.0` uses explicit `ranks[]`; `>= 0.0` enables adaptive truncation `‖X - X̂‖_F <= rel_tol * ‖X‖_F`. |
| `max_iters` | `size_t max_iters` | Maximum alternating HOOI sweeps (unused by single-pass `ls_hosvd`). |
| `tol` | `double tol` | HOOI relative core-norm change convergence tolerance. |
| `use_rsvd` | `int use_rsvd` | Non-zero to use randomized SVD for mode unfoldings (faster for large tensors). |
| `oversampling` | `size_t oversampling` | Randomized SVD oversampling parameter when `use_rsvd != 0`. |
| `power_iters` | `size_t power_iters` | Randomized SVD power iterations when `use_rsvd != 0`. |
| `seed` | `uint64_t seed` | Deterministic PRNG seed for randomized mode SVDs. |

### `ls_cp_config_t`

Configuration for Canonical Polyadic Alternating Least Squares (`CP-ALS`; Kolda & Bader 2009).

| Field | Declaration | Description |
| --- | --- | --- |
| `rank` | `size_t rank` | Target CP rank `R >= 1`. |
| `max_iters` | `size_t max_iters` | Maximum ALS sweeps across all modes. |
| `tol` | `double tol` | Relative fit-change stopping tolerance. |
| `init` | `ls_cp_init_t init` | Factor initialization method (`LS_CP_INIT_HOSVD` or `LS_CP_INIT_RANDOM`). |
| `regularization` | `double regularization` | Optional Tikhonov damping `λ >= 0` added to the Gram Hadamard matrix. |
| `seed` | `uint64_t seed` | Deterministic PRNG seed when `init == LS_CP_INIT_RANDOM`. |

### `ls_tt_config_t`

Configuration for Tensor-Train SVD (`TT-SVD`) and TT-rounding (Oseledets 2011).

| Field | Declaration | Description |
| --- | --- | --- |
| `rel_tol` | `double rel_tol` | Target global relative Frobenius error `ε >= 0` (per-step threshold `ε / √(d - 1)`). |
| `max_rank` | `size_t max_rank` | Maximum allowed TT bond rank `r_k` (`0` = uncapped). |
| `use_rsvd` | `int use_rsvd` | Non-zero to accelerate unfolding SVDs via randomized SVD. |
| `oversampling` | `size_t oversampling` | Randomized SVD oversampling count. |
| `power_iters` | `size_t power_iters` | Randomized SVD power iterations. |
| `seed` | `uint64_t seed` | Deterministic PRNG seed for randomized SVDs. |

### `ls_id_config_t`

Configuration for GPU Interpolative Decomposition (`ID`; Cheng et al. 2005; Martinsson,
Rokhlin & Tygert 2011).

| Field | Declaration | Description |
| --- | --- | --- |
| `rank` | `size_t rank` | Target (or maximum) skeleton rank `k`. |
| `side` | `ls_id_side_t side` | `LS_ID_COLUMN` (`A ≈ C P`) or `LS_ID_ROW` (`A ≈ P R`). |
| `method` | `ls_id_method_t method` | `LS_ID_DIRECT` (`QRCP`) or `LS_ID_RANDOMIZED`. |
| `oversampling` | `size_t oversampling` | Extra sketch columns when `method == LS_ID_RANDOMIZED`. |
| `power_iters` | `size_t power_iters` | Subspace power iterations when `method == LS_ID_RANDOMIZED`. |
| `tol` | `double tol` | `< 0.0` disables adaptive tolerance (fixed `rank`); `>= 0.0` truncates at relative `R_kk / R_00 <= tol`. |
| `seed` | `uint64_t seed` | Deterministic PRNG seed for randomized ID. |

### `ls_cur_config_t`

Configuration for GPU CUR matrix factorization `A ≈ C U R` using actual matrix columns `C`
and rows `R` (Mahoney & Drineas 2009; Sorensen & Embree 2016).

| Field | Declaration | Description |
| --- | --- | --- |
| `col_rank` | `size_t col_rank` | Target number of skeleton columns `k_c` in `C`. |
| `row_rank` | `size_t row_rank` | Target number of skeleton rows `k_r` in `R` (`0` defaults to `col_rank`). |
| `method` | `ls_id_method_t method` | `LS_ID_DIRECT` or `LS_ID_RANDOMIZED` index selection. |
| `core_method` | `ls_cur_core_method_t core_method` | `LS_CUR_LEAST_SQUARES` (`C⁺ A R⁺`) or `LS_CUR_INTERSECTION` (`A[I,J]⁺`). |
| `oversampling` | `size_t oversampling` | Oversampling for randomized selection. |
| `power_iters` | `size_t power_iters` | Power iterations for randomized selection. |
| `tol` | `double tol` | `< 0.0` disables adaptive rank truncation. |
| `rcond` | `double rcond` | Relative singular-value cutoff for pseudoinverse (`< 0.0` uses `max(k_c, k_r) * eps`). |
| `seed` | `uint64_t seed` | Deterministic PRNG seed. |

### `ls_hutchpp_config_t`

Configuration for the variance-reduced `Hutch++` stochastic trace estimator
(Meyer, Musco, Musco & Woodruff 2021), achieving `O(1/m)` error with `m` matvecs
instead of Hutchinson's `O(1/√m)`.

| Field | Declaration | Description |
| --- | --- | --- |
| `sketch_dim` | `size_t sketch_dim` | Subspace sketch dimension `s` (uses `2 s` matvecs for exact low-rank trace). |
| `num_probes` | `size_t num_probes` | Number of Hutchinson residual probes `g` on the deflated operator `(I - Q Qᵀ) A (I - Q Qᵀ)`. |
| `power_iters` | `size_t power_iters` | Optional subspace power iterations `q` to sharpen range basis `Q`. |
| `distribution` | `ls_probe_dist_t distribution` | Probe distribution (`LS_PROBE_RADEMACHER`, `GAUSSIAN`, or `SPHERE`). |
| `seed` | `uint64_t seed` | Deterministic PRNG seed. |

### `ls_matfun_trace_config_t`

Configuration for implicit matrix-function trace estimation `tr(f(A))` combining `Hutch++`
variance reduction with Stochastic Lanczos Quadrature (`SLQ`; Ubaru, Chen & Saad 2017;
Persson, Cortinovis & Kressner 2022).

| Field | Declaration | Description |
| --- | --- | --- |
| `hutchpp` | `ls_hutchpp_config_t hutchpp` | Underlying `Hutch++` sketch and probe parameters. |
| `lanczos_steps` | `size_t lanczos_steps` | Number of Lanczos quadrature steps per quadratic form `vᵀ f(A) v`. |
| `sketch_function` | `int sketch_function` | Subspace sketching mode: `< 0` auto-selects, `0` sketches `A S`, `> 0` sketches `f(A) S`. |

### `ls_xtrace_config_t`

Configuration for exchangeability-based `XTrace` and `XDiag` estimators
(Epperly, Tropp & Webber 2024), reusing every test vector for both low-rank deflation
and trace/diagonal estimation via leave-one-out orthogonalization.

| Field | Declaration | Description |
| --- | --- | --- |
| `num_samples` | `size_t num_samples` | Number of test vectors `m` (`>= 2`). |
| `distribution` | `ls_probe_dist_t distribution` | Probe distribution (`LS_PROBE_SPHERE` default for XTrace, `LS_PROBE_RADEMACHER` for XDiag). |
| `seed` | `uint64_t seed` | Deterministic PRNG seed. |

### `ls_trace_result_t`

Output summary returned by `Hutch++`, `SLQ`, `XTrace`, and `XDiag` estimators.

| Field | Declaration | Description |
| --- | --- | --- |
| `trace` | `double trace` | Total trace estimate `low_rank_trace + residual_trace`. |
| `std_error` | `double std_error` | Empirical standard error estimate of `trace`. |
| `low_rank_trace` | `double low_rank_trace` | Deterministic trace contribution from the captured low-rank subspace. |
| `residual_trace` | `double residual_trace` | Stochastic trace contribution from the deflated residual. |
| `matvecs` | `size_t matvecs` | Total matrix-vector products consumed. |
| `sketch_rank` | `size_t sketch_rank` | Effective orthonormal basis rank used for deflation. |

### `ls_tensor_core_capabilities_t`

Hardware Tensor Core / cooperative-matrix capability flags for an active GPU context.

| Field | Declaration | Description |
| --- | --- | --- |
| `f16_f32` | `int f16_f32` | Non-zero if hardware `f16 × f16 -> f32` Tensor Core MMA is supported. |
| `bf16_f32` | `int bf16_f32` | Non-zero if hardware `bf16 × bf16 -> f32` Tensor Core MMA is supported. |
| `tf32_f32` | `int tf32_f32` | Non-zero if hardware `tf32 × tf32 -> f32` Tensor Core MMA is supported. |
| `f16_f16` | `int f16_f16` | Non-zero if hardware `f16 × f16 -> f16` Tensor Core MMA is supported. |

### `ls_lowp_refinement_config_t`

Configuration for three-precision Tensor Core iterative refinement (`f16`/`bf16`/`tf32`
factorization accelerated to full `f32` or `f64` accuracy; Carson & Higham 2018).

| Field | Declaration | Description |
| --- | --- | --- |
| `precision` | `ls_low_precision_t precision` | Low-precision factorization/GEMM format (`LS_LOWP_F16`, `BF16`, or `TF32`). |
| `strategy` | `ls_refinement_strategy_t strategy` | `LS_REFINEMENT_CLASSICAL` or `LS_REFINEMENT_GMRES_IR` (recommended for `f16`/`bf16`). |
| `equilibrate` | `int equilibrate` | Non-zero to apply Ruiz/diagonal equilibration before low-precision conversion (avoids `f16` overflow). |
| `max_iters` | `size_t max_iters` | Maximum outer iterative refinement steps. |
| `gmres_restart` | `size_t gmres_restart` | Restart dimension `m` when `strategy == LS_REFINEMENT_GMRES_IR`. |
| `rtol` | `double rtol` | Target relative backward residual tolerance. |
| `atol` | `double atol` | Target absolute residual tolerance. |
